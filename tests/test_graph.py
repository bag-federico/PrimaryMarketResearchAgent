"""Unit tests for graph logic: routing, topic selection, time checks."""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.schema import InterviewState


def _make_state(**overrides) -> InterviewState:
    """Build a minimal InterviewState with sensible defaults."""
    base: InterviewState = {
        "target_topics": ["topic_a", "topic_b"],
        "topic_coverage": {"topic_a": "unaddressed", "topic_b": "unaddressed"},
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
        "interview_start_time": 0.0,
        "topic_turn_counts": {},
        "probing_instruction": None,
        "urgency_level": "normal",
        "consecutive_probes": 0,
        "max_turns": 20,
        "conversation_summary": "",
    }
    base.update(overrides)
    return base


class TestRouteGraph(unittest.TestCase):
    """Test the route_graph conditional router."""

    def setUp(self):
        from src.nodes import route_graph
        self.route = route_graph
        # Always clear stop signal
        import threading
        self._stop_event = threading.Event()

    def test_routes_listen_and_evaluate_by_default(self):
        state = _make_state(next_step="interviewer_speak", turn_count=1)
        self.assertEqual(self.route(state), "listen_and_evaluate")

    def test_routes_generate_report_on_end(self):
        state = _make_state(next_step="end", turn_count=5)
        self.assertEqual(self.route(state), "generate_report")

    def test_routes_generate_report_when_time_up(self):
        state = _make_state(time_allocated_mins=5.0, time_elapsed_mins=5.1, turn_count=5)
        self.assertEqual(self.route(state), "generate_report")

    def test_routes_generate_report_when_all_covered_with_min_turns(self):
        state = _make_state(
            topic_coverage={"topic_a": "fully_covered", "topic_b": "fully_covered"},
            turn_count=3,
        )
        self.assertEqual(self.route(state), "generate_report")

    def test_does_not_route_when_all_covered_but_too_few_turns(self):
        """_is_all_covered requires MIN_TURNS_BEFORE_END (default 3)."""
        state = _make_state(
            topic_coverage={"topic_a": "fully_covered", "topic_b": "fully_covered"},
            turn_count=2,
        )
        self.assertEqual(self.route(state), "listen_and_evaluate")

    def test_routes_generate_report_on_max_turns(self):
        state = _make_state(turn_count=20, max_turns=20)
        self.assertEqual(self.route(state), "generate_report")

    def test_routes_force_topic_switch_on_excessive_probes(self):
        """When consecutive_probes hits the default MAX (5), route to force_topic_switch."""
        state = _make_state(consecutive_probes=5, max_turns=20)
        self.assertEqual(self.route(state), "force_topic_switch")

    def test_routes_listen_and_evaluate_below_probe_limit(self):
        """Below the probe limit, the interview continues normally."""
        state = _make_state(consecutive_probes=3, max_turns=20)
        self.assertEqual(self.route(state), "listen_and_evaluate")

    def test_routes_generate_report_on_minimum_coverage(self):
        """When 3/4+ topics are addressed and MIN_TURNS_BEFORE_END is met, end gracefully."""
        state = _make_state(
            topic_coverage={"topic_a": "fully_covered", "topic_b": "partially_covered", "topic_c": "fully_covered", "topic_d": "unaddressed"},
            turn_count=3,
        )
        self.assertEqual(self.route(state), "generate_report")

    def test_does_not_route_on_minimum_coverage_below_threshold(self):
        """2/3 topics addressed < 3/4 threshold — should continue, not end."""
        state = _make_state(
            topic_coverage={"topic_a": "fully_covered", "topic_b": "partially_covered", "topic_c": "unaddressed"},
            turn_count=3,
        )
        self.assertEqual(self.route(state), "listen_and_evaluate")

    def test_does_not_route_on_minimum_coverage_with_few_turns(self):
        """Minimum coverage alone is not enough — need MIN_TURNS_BEFORE_END."""
        state = _make_state(
            topic_coverage={"topic_a": "fully_covered", "topic_b": "partially_covered", "topic_c": "unaddressed"},
            turn_count=2,
        )
        self.assertEqual(self.route(state), "listen_and_evaluate")


class TestPickNextTopic(unittest.TestCase):
    """Test legacy topic selection."""

    def setUp(self):
        from src.nodes import _pick_next_topic
        self.pick = _pick_next_topic

    def test_picks_unaddressed_first(self):
        state = _make_state(
            topic_coverage={"a": "fully_covered", "b": "unaddressed", "c": "partially_covered"},
        )
        self.assertEqual(self.pick(state), "b")

    def test_picks_partially_covered_when_all_addressed(self):
        state = _make_state(
            topic_coverage={"a": "fully_covered", "b": "partially_covered"},
        )
        self.assertEqual(self.pick(state), "b")

    def test_returns_none_when_all_fully_covered(self):
        state = _make_state(
            topic_coverage={"a": "fully_covered", "b": "fully_covered"},
        )
        self.assertIsNone(self.pick(state))


class TestStrategicTopicSelection(unittest.TestCase):
    """Test strategic topic selection (Phase 15a)."""

    def setUp(self):
        from src.nodes import _strategic_topic_selection
        self.pick = _strategic_topic_selection

    def test_prioritizes_unaddressed(self):
        state = _make_state(
            topic_coverage={"a": "partially_covered", "b": "unaddressed"},
        )
        self.assertEqual(self.pick(state), "b")

    def test_respects_topic_priority_order(self):
        os.environ["TOPIC_PRIORITY_ORDER"] = "b,a"
        try:
            state = _make_state(
                topic_coverage={"a": "unaddressed", "b": "unaddressed"},
            )
            self.assertEqual(self.pick(state), "b")
        finally:
            del os.environ["TOPIC_PRIORITY_ORDER"]

    def test_falls_back_to_fully_covered_when_others_done(self):
        state = _make_state(
            topic_coverage={"a": "fully_covered", "b": "fully_covered", "c": "fully_covered"},
        )
        self.assertIsNotNone(self.pick(state))


class TestIsTimeUp(unittest.TestCase):
    """Test time budget check."""

    def setUp(self):
        from src.nodes import _is_time_up
        self.is_up = _is_time_up

    def test_time_not_up(self):
        state = _make_state(time_allocated_mins=10.0, time_elapsed_mins=5.0)
        self.assertFalse(self.is_up(state))

    def test_time_up(self):
        state = _make_state(time_allocated_mins=10.0, time_elapsed_mins=10.1)
        self.assertTrue(self.is_up(state))

    def test_time_exactly_at_limit(self):
        state = _make_state(time_allocated_mins=10.0, time_elapsed_mins=10.0)
        self.assertTrue(self.is_up(state))


class TestHistoryToText(unittest.TestCase):
    """Test conversation history flattening."""

    def setUp(self):
        from src.nodes import _history_to_text
        self.to_text = _history_to_text

    def test_empty_history(self):
        result = self.to_text([])
        self.assertEqual(result, "(no conversation yet)")

    def test_single_message(self):
        from langchain_core.messages import HumanMessage
        msg = HumanMessage(content="Hello")
        result = self.to_text([msg])
        self.assertIn("[HUMAN]: Hello", result)

    def test_mixed_messages(self):
        from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
        msgs = [
            SystemMessage(content="You are a researcher"),
            HumanMessage(content="Hi"),
            AIMessage(content="Hello, I'm a researcher"),
        ]
        result = self.to_text(msgs)
        self.assertIn("[SYSTEM]: You are a researcher", result)
        self.assertIn("[HUMAN]: Hi", result)
        self.assertIn("[AI]: Hello, I'm a researcher", result)


class TestIsAllCovered(unittest.TestCase):
    """Test all-covered check with MIN_TURNS_BEFORE_END guard."""

    def setUp(self):
        from src.nodes import _is_all_covered
        self.is_covered = _is_all_covered

    def test_empty_coverage(self):
        """Empty coverage with turn_count < MIN_TURNS_BEFORE_END returns False."""
        state = _make_state(topic_coverage={}, turn_count=0)
        self.assertFalse(self.is_covered(state))

    def test_empty_coverage_above_min_turns(self):
        """Empty coverage with turn_count >= MIN_TURNS_BEFORE_END returns True."""
        state = _make_state(topic_coverage={}, turn_count=5)
        self.assertTrue(self.is_covered(state))

    def test_all_covered_above_min_turns(self):
        state = _make_state(
            topic_coverage={"a": "fully_covered", "b": "fully_covered"},
            turn_count=3,
        )
        self.assertTrue(self.is_covered(state))

    def test_not_all_covered(self):
        state = _make_state(
            topic_coverage={"a": "fully_covered", "b": "partially_covered"},
            turn_count=5,
        )
        self.assertFalse(self.is_covered(state))

    def test_per_topic_min_turns_met(self):
        """All topics fully_covered with sufficient per-topic turns returns True."""
        from src.templates import InterviewTemplate, TopicTemplate
        template = InterviewTemplate(
            name="test",
            topics=[
                TopicTemplate(name="a", min_turns=2),
                TopicTemplate(name="b", min_turns=1),
            ],
        )
        state = _make_state(
            topic_coverage={"a": "fully_covered", "b": "fully_covered"},
            topic_turn_counts={"a": 2, "b": 1},
            _template=template,
        )
        self.assertTrue(self.is_covered(state))

    def test_per_topic_min_turns_not_met(self):
        """Topic fully_covered but below per-topic min_turns returns False."""
        from src.templates import InterviewTemplate, TopicTemplate
        template = InterviewTemplate(
            name="test",
            topics=[
                TopicTemplate(name="a", min_turns=3),
                TopicTemplate(name="b", min_turns=1),
            ],
        )
        state = _make_state(
            topic_coverage={"a": "fully_covered", "b": "fully_covered"},
            topic_turn_counts={"a": 1, "b": 1},
            _template=template,
        )
        self.assertFalse(self.is_covered(state))

    def test_per_topic_min_turns_default(self):
        """Topic with default min_turns=1 is covered after one turn."""
        from src.templates import InterviewTemplate, TopicTemplate
        template = InterviewTemplate(
            name="test",
            topics=[TopicTemplate(name="a")],  # default min_turns=1
        )
        state = _make_state(
            topic_coverage={"a": "fully_covered"},
            topic_turn_counts={"a": 1},
            _template=template,
        )
        self.assertTrue(self.is_covered(state))

    def test_per_topic_min_turns_missing_from_coverage(self):
        """Template topic not in coverage dict returns False."""
        from src.templates import InterviewTemplate, TopicTemplate
        template = InterviewTemplate(
            name="test",
            topics=[TopicTemplate(name="a"), TopicTemplate(name="b")],
        )
        state = _make_state(
            topic_coverage={"a": "fully_covered"},  # b missing
            topic_turn_counts={"a": 1},
            _template=template,
        )
        self.assertFalse(self.is_covered(state))


class TestHasMinimumCoverage(unittest.TestCase):
    """Test minimum coverage check for graceful termination."""

    def setUp(self):
        from src.nodes import _has_minimum_coverage
        self.has_coverage = _has_minimum_coverage

    def test_empty_coverage_returns_true(self):
        state = _make_state(topic_coverage={})
        self.assertTrue(self.has_coverage(state))

    def test_all_unaddressed_returns_false(self):
        """0/3 topics addressed < 3/4 threshold."""
        state = _make_state(topic_coverage={"a": "unaddressed", "b": "unaddressed", "c": "unaddressed"})
        self.assertFalse(self.has_coverage(state))

    def test_one_third_addressed_returns_false(self):
        """1/3 topics addressed < 3/4 threshold."""
        state = _make_state(topic_coverage={"a": "fully_covered", "b": "unaddressed", "c": "unaddressed"})
        self.assertFalse(self.has_coverage(state))

    def test_two_thirds_addressed_returns_false(self):
        """2/3 topics addressed < 3/4 threshold (ceiling: ceil(3*3/4)=3)."""
        state = _make_state(topic_coverage={"a": "fully_covered", "b": "partially_covered", "c": "unaddressed"})
        self.assertFalse(self.has_coverage(state))

    def test_three_quarters_addressed_returns_true(self):
        """3/4 topics addressed >= 3/4 threshold (ceiling: ceil(4*3/4)=3)."""
        state = _make_state(topic_coverage={"a": "fully_covered", "b": "partially_covered", "c": "fully_covered", "d": "unaddressed"})
        self.assertTrue(self.has_coverage(state))

    def test_all_addressed_returns_true(self):
        state = _make_state(topic_coverage={"a": "fully_covered", "b": "fully_covered"})
        self.assertTrue(self.has_coverage(state))

    def test_single_topic_addressed_returns_true(self):
        """1/1 = 100% >= 3/4."""
        state = _make_state(topic_coverage={"a": "partially_covered"})
        self.assertTrue(self.has_coverage(state))


class TestForceTopicSwitchNode(unittest.TestCase):
    """Test force_topic_switch_node resets probe counter and picks new topic."""

    def test_resets_consecutive_probes(self):
        from src.nodes import force_topic_switch_node
        state = _make_state(
            consecutive_probes=5,
            topic_coverage={"a": "fully_covered", "b": "partially_covered"},
        )
        result = force_topic_switch_node(state)
        self.assertEqual(result["consecutive_probes"], 0)

    def test_picks_new_topic(self):
        from src.nodes import force_topic_switch_node
        state = _make_state(
            consecutive_probes=5,
            topic_coverage={"a": "fully_covered", "b": "partially_covered"},
        )
        result = force_topic_switch_node(state)
        self.assertEqual(result["current_topic"], "b")

    def test_clears_probing_instruction(self):
        from src.nodes import force_topic_switch_node
        state = _make_state(
            consecutive_probes=5,
            probing_instruction="Probe deeper on: pricing",
        )
        result = force_topic_switch_node(state)
        self.assertIsNone(result["probing_instruction"])


class TestKeywordMatchCoverage(unittest.TestCase):
    """Test keyword matching fallback for topic coverage detection."""

    def setUp(self):
        from src.nodes import _keyword_match_coverage
        self.match = _keyword_match_coverage

    def test_matches_topic_word(self):
        result = self.match("We use enterprise licensing for pricing", ["pricing sensitivity", "brand perception"])
        self.assertIn("pricing sensitivity", result)

    def test_no_match(self):
        result = self.match("We focus on partnerships and M&A", ["pricing sensitivity", "brand perception"])
        self.assertEqual(result, {})

    def test_case_insensitive(self):
        result = self.match("PRICING is our main concern", ["pricing sensitivity"])
        self.assertIn("pricing sensitivity", result)

    def test_empty_response(self):
        result = self.match("", ["pricing"])
        self.assertEqual(result, {})

    def test_empty_topics(self):
        result = self.match("some response", [])
        self.assertEqual(result, {})

    def test_short_words_ignored(self):
        result = self.match("a b c d e", ["pricing sensitivity"])
        self.assertEqual(result, {})


class TestTemplates(unittest.TestCase):
    """Test template loading and utilities."""

    def test_flat_topics_to_template(self):
        from src.templates import flat_topics_to_template
        t = flat_topics_to_template(["pricing", "brand", "entry"])
        self.assertEqual(t.name, "Default")
        self.assertEqual(t.topic_names, ["pricing", "brand", "entry"])
        self.assertEqual(len(t.topics), 3)
        self.assertEqual(t.topics[0].min_turns, 1)

    def test_topic_template_defaults(self):
        from src.templates import TopicTemplate
        tt = TopicTemplate(name="test")
        self.assertEqual(tt.name, "test")
        self.assertEqual(tt.description, "")
        self.assertEqual(tt.sub_questions, [])
        self.assertEqual(tt.min_turns, 1)
        self.assertEqual(tt.priority, 999)

    def test_interview_template_get_by_name(self):
        from src.templates import InterviewTemplate, TopicTemplate
        topics = [TopicTemplate(name="a"), TopicTemplate(name="b")]
        t = InterviewTemplate(name="test", topics=topics)
        self.assertEqual(t.get_by_name("a").name, "a")
        self.assertIsNone(t.get_by_name("nonexistent"))


class TestBuildHistoryContext(unittest.TestCase):
    """Test the sliding window history context builder (Phase 24)."""

    def setUp(self):
        from src.nodes import _build_history_context
        self.build = _build_history_context

    def test_empty_history(self):
        result = self.build([], "")
        self.assertEqual(result, "(no conversation yet)")

    def test_single_turn(self):
        from langchain_core.messages import HumanMessage, AIMessage
        history = [
            HumanMessage(content="I manage software purchasing for a 200-person company."),
            AIMessage(content="Thanks. Can you tell me about your current software budget?"),
        ]
        result = self.build(history, "")
        self.assertIn("Interviewee:", result)
        self.assertIn("Interviewer:", result)
        self.assertIn("Recent Conversation", result)

    def test_respects_window_size(self):
        from langchain_core.messages import HumanMessage, AIMessage
        # Build 20 turns = 40 messages
        history = []
        for i in range(1, 21):
            history.append(HumanMessage(content=f"Response turn {i}"))
            history.append(AIMessage(content=f"Question turn {i}"))
        result = self.build(history, "", window_size=3)
        # When no summary exists, shows placeholder
        self.assertIn("(No previously covered topics yet.)", result)
        self.assertIn("Recent Conversation", result)
        # Should only include last 3 turns (6 messages)
        self.assertIn("Response turn 20", result)
        self.assertIn("Response turn 18", result)
        # Older turns should NOT be present
        self.assertNotIn("Response turn 10", result)
        self.assertNotIn("Question turn 10", result)

    def test_window_size_with_summary(self):
        """When summary exists, shows 'Previously Covered Topics:' section."""
        from langchain_core.messages import HumanMessage, AIMessage
        history = []
        for i in range(1, 21):
            history.append(HumanMessage(content=f"Response turn {i}"))
            history.append(AIMessage(content=f"Question turn {i}"))
        summary = "The respondent discussed pricing models and vendor selection."
        result = self.build(history, summary, window_size=3)
        self.assertIn("Previously Covered Topics:", result)
        self.assertIn(summary, result)

    def test_summary_section_included(self):
        from langchain_core.messages import HumanMessage, AIMessage
        history = [
            HumanMessage(content="First response"),
            AIMessage(content="First question"),
        ]
        summary = "The respondent has experience with enterprise software procurement."
        result = self.build(history, summary)
        self.assertIn("Previously Covered Topics:", result)
        self.assertIn(summary, result)

    def test_no_system_messages_in_output(self):
        from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
        history = [
            SystemMessage(content="You are a researcher"),
            HumanMessage(content="Hello"),
            AIMessage(content="Hi, how can I help?"),
        ]
        result = self.build(history, "")
        self.assertNotIn("SYSTEM", result)
        self.assertIn("Interviewee", result)
        self.assertIn("Interviewer", result)


class TestVoiceStopCommandInNode(unittest.TestCase):
    """Test node-level voice-first stop command handling (Phase 25)."""

    def setUp(self):
        import threading
        self._stop_event = threading.Event()
        # Import and patch the stop event
        import src.nodes as nodes_module
        nodes_module._stop_requested = self._stop_event

    def tearDown(self):
        import src.nodes as nodes_module
        # Clear the stop event so subsequent tests are not affected
        self._stop_event.clear()

    def test_is_stop_requested_after_voice_stop(self):
        """When stop_interview() is called, is_stop_requested() returns True."""
        from src.nodes import stop_interview, is_stop_requested
        self._stop_event.clear()
        stop_interview()
        self.assertTrue(is_stop_requested())

    @patch("src.nodes.get_voice_interface")
    def test_listen_and_evaluate_returns_end_on_voice_stop(self, mock_get_voice):
        """listen_and_evaluate_node returns end when voice stop was confirmed."""
        from src.nodes import listen_and_evaluate_node, stop_interview, is_stop_requested
        import asyncio

        self._stop_event.clear()

        # Mock voice: speak_async is a no-op, listen_and_transcribe_async
        # simulates the voice interface confirming a stop command by
        # calling stop_interview() and returning empty string.
        async def mock_speak(text):
            pass

        async def mock_listen():
            # Simulate the voice interface confirmation flow:
            # 1. Detect stop command in transcript
            # 2. Play confirmation prompt
            # 3. Confirm -> call stop_interview()
            stop_interview()  # Voice interface confirms stop
            return ""

        mock_voice_instance = MagicMock()
        mock_voice_instance.speak_async = mock_speak
        mock_voice_instance.listen_and_transcribe_async = mock_listen
        mock_voice_instance._last_response_duration_secs = None
        mock_get_voice.return_value = mock_voice_instance

        state = _make_state(
            last_interviewer_utterance="How do you handle pricing?",
            conversation_history=[],
        )

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                listen_and_evaluate_node(state)
            )
            # The node should detect stop_interview() was called and return end
            self.assertEqual(result["next_step"], "end")
            self.assertEqual(result["last_user_response"], "(ended via voice command)")
        finally:
            loop.close()


if __name__ == "__main__":
    unittest.main()
