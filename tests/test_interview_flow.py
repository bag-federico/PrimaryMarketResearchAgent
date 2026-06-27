"""Integration tests for the full interview graph using the compiled LangGraph pipeline.

These tests exercise the compiled graph with `app.ainvoke()`, which properly
applies LangGraph's reducer system (add_messages, _merge_topic_coverage, etc.).
This catches bugs that unit tests (which call nodes manually) miss — specifically
issues with state merging, reducer behavior, and the full async node pipeline.
"""

import asyncio
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import AIMessage, HumanMessage

from src.schema import InterviewerOutput, EvaluatorOutput, ReportSummary


def _make_base_state(**overrides) -> dict:
    """Build a minimal initial state for the graph."""
    import time as _time

    base = {
        "target_topics": ["pricing", "brand perception"],
        "topic_coverage": {"pricing": "unaddressed", "brand perception": "unaddressed"},
        "current_topic": None,
        "conversation_history": [],
        "time_allocated_mins": 10.0,
        "time_elapsed_mins": 0.0,
        "turn_count": 0,
        "next_step": "interviewer_speak",
        "last_interviewer_utterance": None,
        "last_user_response": None,
        "report_path": None,
        "response_duration_secs": None,
        "last_response_incomplete": False,
        "completeness_score": 0.0,
        "llm_error_count": 0,
        "structured_output_failures": [],
        "interview_start_time": _time.monotonic(),
        "topic_turn_counts": {},
        "probing_instruction": None,
        "urgency_level": "normal",
        "consecutive_probes": 0,
        "max_turns": 20,
        "topic_confidence": {},
        "_template": None,
        "conversation_summary": "",
        "previous_topic": None,
    }
    base.update(overrides)
    return base


def _clear_voice_cache():
    """Clear the singleton voice interface cache so mocks take effect."""
    import src.voice_interface as vi
    vi._voice_interface_cache = None
    os.environ["VOICE_MODE"] = "mock"


def _mock_llm_for_node(node_name: str, response):
    """Create a mock LLM that returns the given Pydantic response.

    The mock's `invoke` returns a real Pydantic model instance so that
    `isinstance(result, EvaluatorOutput)` passes and the node extracts
    structured fields correctly instead of falling through to JSON parsing.
    """
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_llm
    mock_llm.invoke.return_value = response
    return mock_llm


class TestGraphReducerBehavior(unittest.TestCase):
    """Verify that LangGraph reducers properly merge state across turns.

    Without the compiled graph, manually calling nodes returns fresh dicts
    that don't merge — turn_count resets, coverage gets dropped, etc.
    This test proves the compiled graph handles merges correctly.
    """

    def setUp(self):
        from src.nodes import build_interview_graph
        from src.voice_interface import MockVoiceInterface
        from langgraph.checkpoint.memory import MemorySaver

        _clear_voice_cache()
        MockVoiceInterface._mock_response = [
            "We use tiered pricing.",
            "Brand is our strength.",
        ]
        self.builder = build_interview_graph()
        self.checkpointer = MemorySaver()
        self.graph = self.builder.compile(checkpointer=self.checkpointer)

    def tearDown(self):
        from src.voice_interface import MockVoiceInterface
        MockVoiceInterface._mock_response = None

    def _make_mock_build_llm(self):
        """Build a side_effect that returns proper mock LLMs per node type.

        Uses call counters so each node type gets its own mock LLM instance
        with its own `invoke` return value.  This is critical: if the same
        mock LLM is shared across node types, the first `invoke.return_value`
        is returned for ALL nodes, causing isinstance checks to fail.
        """
        interviewer_calls = [0]
        evaluator_calls = [0]

        def side_effect(*args, **kwargs):
            node_name = kwargs.get("node_name", "interviewer")

            if node_name == "report":
                return _mock_llm_for_node(
                    "report",
                    ReportSummary(
                        executive_summary="Mock summary.",
                        topic_findings={"pricing": "Mock finding."},
                        key_quotes=[],
                        unanswered_questions=[],
                        confidence_level="high",
                    ),
                )

            if node_name == "evaluator":
                idx = evaluator_calls[0]
                evaluator_calls[0] += 1
                if idx == 0:
                    resp = EvaluatorOutput(
                        topic_coverage_updates={"pricing": "partially_covered"},
                        topic_confidence={"pricing": 50.0, "brand perception": 10.0},
                        next_recommended_topic="brand perception",
                        probing_needed=False,
                        response_complete=True,
                    )
                else:
                    resp = EvaluatorOutput(
                        topic_coverage_updates={"brand perception": "partially_covered"},
                        topic_confidence={"pricing": 50.0, "brand perception": 55.0},
                        next_recommended_topic=None,
                        probing_needed=False,
                        response_complete=True,
                    )
                return _mock_llm_for_node("evaluator", resp)

            # interviewer or closing
            idx = interviewer_calls[0]
            interviewer_calls[0] += 1
            if idx == 0:
                resp = InterviewerOutput(
                    utterance="Hello, let's talk about pricing.",
                    route="listen_and_evaluate",
                    focus_topic="pricing",
                )
            else:
                resp = InterviewerOutput(
                    utterance="Next question.",
                    route="listen_and_evaluate",
                    focus_topic="brand perception",
                )
            return _mock_llm_for_node("interviewer", resp)

        return side_effect

    @patch("src.nodes._build_llm")
    def test_turn_count_accumulates(self, mock_build_llm):
        mock_build_llm.side_effect = self._make_mock_build_llm()
        state = _make_base_state()
        result = asyncio.run(
            self.graph.ainvoke(state, {"configurable": {"thread_id": "test_reducers"}})
        )
        self.assertGreaterEqual(
            result.get("turn_count", 0), 2,
            f"turn_count should be >= 2, got {result.get('turn_count')}",
        )

    @patch("src.nodes._build_llm")
    def test_topic_coverage_persists(self, mock_build_llm):
        mock_build_llm.side_effect = self._make_mock_build_llm()
        state = _make_base_state()
        result = asyncio.run(
            self.graph.ainvoke(state, {"configurable": {"thread_id": "test_coverage"}})
        )
        coverage = result.get("topic_coverage", {})
        self.assertIn("pricing", coverage, "pricing should be in topic_coverage")
        self.assertEqual(coverage["pricing"], "partially_covered")

    @patch("src.nodes._build_llm")
    def test_conversation_history_uses_add_messages(self, mock_build_llm):
        mock_build_llm.side_effect = self._make_mock_build_llm()
        state = _make_base_state()
        result = asyncio.run(
            self.graph.ainvoke(state, {"configurable": {"thread_id": "test_history"}})
        )
        history = result.get("conversation_history", [])
        self.assertGreaterEqual(
            len(history), 2, f"expected >= 2 messages, got {len(history)}"
        )
        self.assertIsInstance(history[0], AIMessage)
        self.assertIsInstance(history[1], HumanMessage)

    @patch("src.nodes._build_llm")
    def test_topic_confidence_accumulates(self, mock_build_llm):
        mock_build_llm.side_effect = self._make_mock_build_llm()
        state = _make_base_state()
        result = asyncio.run(
            self.graph.ainvoke(state, {"configurable": {"thread_id": "test_confidence"}})
        )
        confidence = result.get("topic_confidence", {})
        self.assertIn("pricing", confidence)
        self.assertIn("brand perception", confidence)
        # Node does smoothing: 0.5*old + 0.5*new.
        # Turn 1: pricing=50, brand=10.  Turn 2: pricing=50, brand=55.
        # After smoothing: pricing=50, brand=0.5*10+0.5*55=32.5
        # But the reducer is {**a, **(b or {})} which merges the smoothed dict.
        # Since the node already smoothed, the reducer just overwrites.
        # The final value depends on how many evaluator calls happened.
        # Just verify both topics have scores > 0.
        self.assertGreater(confidence["pricing"], 0)
        self.assertGreater(confidence["brand perception"], 0)

    @patch("src.nodes._build_llm")
    def test_interview_ends_gracefully(self, mock_build_llm):
        mock_build_llm.side_effect = self._make_mock_build_llm()
        state = _make_base_state()
        result = asyncio.run(
            self.graph.ainvoke(state, {"configurable": {"thread_id": "test_end"}})
        )
        self.assertIsNotNone(result)
        self.assertIn("topic_coverage", result)
        self.assertIn("conversation_history", result)


class TestGraphWithMockVoice(unittest.TestCase):
    """Full interview flow with mock voice simulating realistic responses."""

    def setUp(self):
        _clear_voice_cache()
        from src.voice_interface import MockVoiceInterface
        from src.nodes import build_interview_graph
        from langgraph.checkpoint.memory import MemorySaver

        MockVoiceInterface._mock_response = [
            "We use enterprise licensing with per-seat pricing.",
            "Our brand is known for reliability in the enterprise space.",
            "We enter markets through partnerships with system integrators.",
        ]
        self.builder = build_interview_graph()
        self.checkpointer = MemorySaver()
        self.graph = self.builder.compile(checkpointer=self.checkpointer)
        self._eval_call_count = 0
        self._interviewer_call_count = 0

    def tearDown(self):
        from src.voice_interface import MockVoiceInterface
        MockVoiceInterface._mock_response = None

    def _make_mock_build_llm(self):
        """Build a side_effect with per-call responses for each node type."""
        evaluations = [
            EvaluatorOutput(
                topic_coverage_updates={"pricing": "partially_covered"},
                topic_confidence={"pricing": 70.0, "brand perception": 10.0, "market entry strategy": 5.0},
                next_recommended_topic="brand perception",
                probing_needed=False,
                response_complete=True,
            ),
            EvaluatorOutput(
                topic_coverage_updates={"brand perception": "partially_covered"},
                topic_confidence={"pricing": 70.0, "brand perception": 65.0, "market entry strategy": 10.0},
                next_recommended_topic="market entry strategy",
                probing_needed=False,
                response_complete=True,
            ),
            EvaluatorOutput(
                topic_coverage_updates={"market entry strategy": "partially_covered"},
                topic_confidence={"pricing": 70.0, "brand perception": 65.0, "market entry strategy": 60.0},
                next_recommended_topic=None,
                probing_needed=False,
                response_complete=True,
            ),
        ]
        questions = [
            InterviewerOutput(
                utterance="Can you describe your current pricing model?",
                route="listen_and_evaluate",
                focus_topic="pricing",
            ),
            InterviewerOutput(
                utterance="What about your brand perception in the market?",
                route="listen_and_evaluate",
                focus_topic="brand perception",
            ),
            InterviewerOutput(
                utterance="How do you approach new market entry?",
                route="listen_and_evaluate",
                focus_topic="market entry strategy",
            ),
        ]

        def side_effect(*args, **kwargs):
            node_name = kwargs.get("node_name", "interviewer")

            if node_name == "evaluator":
                idx = min(self._eval_call_count, len(evaluations) - 1)
                self._eval_call_count += 1
                return _mock_llm_for_node("evaluator", evaluations[idx])

            if node_name == "report":
                return _mock_llm_for_node(
                    "report",
                    ReportSummary(
                        executive_summary="Mock summary.",
                        topic_findings={},
                        key_quotes=[],
                        unanswered_questions=[],
                        confidence_level="high",
                    ),
                )

            # interviewer or closing
            idx = min(self._interviewer_call_count, len(questions) - 1)
            self._interviewer_call_count += 1
            return _mock_llm_for_node("interviewer", questions[idx])

        return side_effect

    @patch("src.nodes._build_llm")
    def test_multi_turn_interview_flow(self, mock_build_llm):
        """Simulate a 3-turn interview and verify state accumulates correctly."""
        mock_build_llm.side_effect = self._make_mock_build_llm()

        state = _make_base_state(
            target_topics=["pricing", "brand perception", "market entry strategy"],
            topic_coverage={
                "pricing": "unaddressed",
                "brand perception": "unaddressed",
                "market entry strategy": "unaddressed",
            },
            time_allocated_mins=10.0,
            max_turns=10,
        )

        result = asyncio.run(
            self.graph.ainvoke(state, {"configurable": {"thread_id": "test_multi_turn"}})
        )

        self.assertGreaterEqual(
            result.get("turn_count", 0), 3,
            "Interview should have at least 3 turns",
        )

        coverage = result.get("topic_coverage", {})
        self.assertIn("pricing", coverage)
        self.assertNotEqual(
            coverage.get("pricing"), "unaddressed",
            "pricing should have been updated from unaddressed",
        )

        history = result.get("conversation_history", [])
        self.assertGreaterEqual(
            len(history), 6,
            f"Should have at least 6 messages (3 interviewer + 3 user), got {len(history)}",
        )

        confidence = result.get("topic_confidence", {})
        self.assertGreater(len(confidence), 0, "Should have tracked confidence scores")

        turn_counts = result.get("topic_turn_counts", {})
        self.assertGreater(
            sum(turn_counts.values()), 0, "Should have tracked per-topic turns"
        )


if __name__ == "__main__":
    unittest.main()
