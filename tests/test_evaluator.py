"""Unit tests for EvaluatorOutput Pydantic model and coverage merge logic."""

import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.schema import EvaluatorOutput, CoverageUpdate, _merge_topic_coverage


class TestCoverageUpdate(unittest.TestCase):
    """Test the CoverageUpdate Pydantic model."""

    def test_valid_unaddressed(self):
        cu = CoverageUpdate(topic="pricing", status="unaddressed")
        self.assertEqual(cu.topic, "pricing")
        self.assertEqual(cu.status, "unaddressed")

    def test_valid_fully_covered(self):
        cu = CoverageUpdate(topic="pricing", status="fully_covered")
        self.assertEqual(cu.status, "fully_covered")

    def test_invalid_status_rejected(self):
        with self.assertRaises(Exception):
            CoverageUpdate(topic="pricing", status="invalid_status")


class TestEvaluatorOutput(unittest.TestCase):
    """Test the EvaluatorOutput Pydantic model."""

    def test_defaults(self):
        eo = EvaluatorOutput()
        self.assertEqual(eo.topic_coverage_updates, {})
        self.assertIsNone(eo.next_recommended_topic)
        self.assertFalse(eo.probing_needed)
        self.assertIsNone(eo.probing_hint)
        self.assertTrue(eo.response_complete)
        self.assertIsNone(eo.incompleteness_reason)
        self.assertEqual(eo.completeness_score, 100.0)

    def test_full_output(self):
        eo = EvaluatorOutput(
            topic_coverage_updates={"pricing": "partially_covered"},
            next_recommended_topic="brand perception",
            probing_needed=True,
            probing_hint="Ask about specific pricing tiers",
            response_complete=True,
        )
        self.assertEqual(eo.topic_coverage_updates["pricing"], "partially_covered")
        self.assertTrue(eo.probing_needed)

    def test_incomplete_response(self):
        eo = EvaluatorOutput(
            response_complete=False,
            incompleteness_reason="truncated_mid_sentence",
        )
        self.assertFalse(eo.response_complete)
        self.assertEqual(eo.incompleteness_reason, "truncated_mid_sentence")

    def test_from_dict(self):
        data = {
            "topic_coverage_updates": {"pricing": "fully_covered", "brand": "partially_covered"},
            "next_recommended_topic": None,
            "probing_needed": False,
            "probing_hint": None,
            "response_complete": True,
            "incompleteness_reason": None,
        }
        eo = EvaluatorOutput(**data)
        self.assertEqual(len(eo.topic_coverage_updates), 2)

    def test_topic_confidence_defaults_empty(self):
        eo = EvaluatorOutput()
        self.assertEqual(eo.topic_confidence, {})

    def test_topic_confidence_with_scores(self):
        eo = EvaluatorOutput(
            topic_coverage_updates={"pricing": "partially_covered"},
            topic_confidence={"pricing": 55.0, "brand perception": 20.0, "market entry": 85.0},
        )
        self.assertEqual(eo.topic_confidence["pricing"], 55.0)
        self.assertEqual(eo.topic_confidence["brand perception"], 20.0)
        self.assertEqual(eo.topic_confidence["market entry"], 85.0)

    def test_topic_confidence_from_dict(self):
        data = {
            "topic_coverage_updates": {"pricing": "fully_covered"},
            "topic_confidence": {"pricing": 90.0, "brand perception": 40.0},
            "response_complete": True,
        }
        eo = EvaluatorOutput(**data)
        self.assertEqual(eo.topic_confidence["pricing"], 90.0)
        self.assertEqual(eo.topic_confidence["brand perception"], 40.0)

    def test_topic_confidence_boundary_values(self):
        eo = EvaluatorOutput(topic_confidence={"low": 0.0, "high": 100.0})
        self.assertEqual(eo.topic_confidence["low"], 0.0)
        self.assertEqual(eo.topic_confidence["high"], 100.0)

    def test_completeness_score_defaults_to_100(self):
        eo = EvaluatorOutput()
        self.assertEqual(eo.completeness_score, 100.0)

    def test_completeness_score_thin_response(self):
        """A very thin response scores 0-30."""
        eo = EvaluatorOutput(completeness_score=15.0, response_complete=False)
        self.assertEqual(eo.completeness_score, 15.0)
        self.assertFalse(eo.response_complete)

    def test_completeness_score_partial_response(self):
        """A partial response scores 31-60."""
        eo = EvaluatorOutput(completeness_score=45.0, response_complete=True)
        self.assertEqual(eo.completeness_score, 45.0)
        self.assertTrue(eo.response_complete)

    def test_completeness_score_substantive_response(self):
        """A substantive response scores 81-100."""
        eo = EvaluatorOutput(completeness_score=90.0, response_complete=True)
        self.assertEqual(eo.completeness_score, 90.0)
        self.assertTrue(eo.response_complete)

    def test_completeness_score_boundary_values(self):
        eo = EvaluatorOutput(completeness_score=0.0)
        self.assertEqual(eo.completeness_score, 0.0)
        eo = EvaluatorOutput(completeness_score=100.0)
        self.assertEqual(eo.completeness_score, 100.0)

    def test_completeness_score_from_dict(self):
        data = {
            "topic_coverage_updates": {"pricing": "partially_covered"},
            "completeness_score": 72.0,
            "response_complete": True,
        }
        eo = EvaluatorOutput(**data)
        self.assertEqual(eo.completeness_score, 72.0)


class TestMergeTopicCoverage(unittest.TestCase):
    """Test the _merge_topic_coverage reducer."""

    def test_upgrades_status(self):
        old = {"pricing": "unaddressed"}
        new = {"pricing": "partially_covered"}
        result = _merge_topic_coverage(old, new)
        self.assertEqual(result["pricing"], "partially_covered")

    def test_no_downgrade(self):
        old = {"pricing": "fully_covered"}
        new = {"pricing": "unaddressed"}
        result = _merge_topic_coverage(old, new)
        self.assertEqual(result["pricing"], "fully_covered")

    def test_new_topic_added(self):
        old = {"pricing": "partially_covered"}
        new = {"brand": "partially_covered"}
        result = _merge_topic_coverage(old, new)
        self.assertEqual(result["pricing"], "partially_covered")
        self.assertEqual(result["brand"], "partially_covered")

    def test_empty_old(self):
        result = _merge_topic_coverage({}, {"pricing": "partially_covered"})
        self.assertEqual(result["pricing"], "partially_covered")

    def test_empty_new(self):
        result = _merge_topic_coverage({"pricing": "partially_covered"}, {})
        self.assertEqual(result["pricing"], "partially_covered")

    def test_multi_stage_upgrade(self):
        """unaddressed -> partially_covered -> fully_covered."""
        r1 = _merge_topic_coverage({"p": "unaddressed"}, {"p": "partially_covered"})
        self.assertEqual(r1["p"], "partially_covered")
        r2 = _merge_topic_coverage(r1, {"p": "fully_covered"})
        self.assertEqual(r2["p"], "fully_covered")
        # Try to downgrade again
        r3 = _merge_topic_coverage(r2, {"p": "unaddressed"})
        self.assertEqual(r3["p"], "fully_covered")


if __name__ == "__main__":
    unittest.main()
