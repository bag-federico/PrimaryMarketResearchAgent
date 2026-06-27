"""Unit tests for VADConfig, load_vad_config, and formatting helpers."""

import os
import unittest
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.voice_interface import VADConfig, load_vad_config
from src.nodes import _format_topic_coverage


class TestVADConfig(unittest.TestCase):
    """Test VADConfig defaults."""

    def test_default_silence_timeout(self):
        cfg = VADConfig()
        self.assertEqual(cfg.silence_timeout, 10.0)

    def test_default_speech_threshold(self):
        cfg = VADConfig()
        self.assertEqual(cfg.speech_threshold, 0.03)

    def test_default_noise_margin(self):
        cfg = VADConfig()
        self.assertEqual(cfg.noise_margin, 2.0)

    def test_default_max_recording(self):
        cfg = VADConfig()
        self.assertEqual(cfg.max_recording_secs, 60.0)

    def test_default_post_roll(self):
        cfg = VADConfig()
        self.assertEqual(cfg.post_roll, 0.5)


class TestLoadVadConfig(unittest.TestCase):
    """Test env var resolution for VADConfig."""

    def setUp(self):
        # Save original env
        self._orig_env = {}
        for key in ["VOICE_NOISE_MARGIN", "VOICE_SILENCE_TIMEOUT",
                     "VOICE_MAX_RECORDING_SECS", "VOICE_VAD_PRE_ROLL",
                     "VOICE_VAD_POST_ROLL", "VOICE_VAD_ADAPTIVE_WINDOW",
                     "VOICE_VAD_HYSTERESIS_MULTIPLIER", "VOICE_VAD_NOISE_WINDOW"]:
            self._orig_env[key] = os.environ.pop(key, None)

    def tearDown(self):
        # Restore original env
        for key, val in self._orig_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    def test_defaults(self):
        cfg = load_vad_config()
        self.assertEqual(cfg.silence_timeout, 10.0)
        self.assertEqual(cfg.noise_margin, 2.0)
        self.assertEqual(cfg.max_recording_secs, 60.0)

    def test_env_override(self):
        os.environ["VOICE_SILENCE_TIMEOUT"] = "15.0"
        os.environ["VOICE_SPEECH_THRESHOLD"] = "0.01"
        cfg = load_vad_config()
        self.assertEqual(cfg.silence_timeout, 15.0)
        self.assertEqual(cfg.speech_threshold, 0.01)

    def test_invalid_env_falls_back_to_default(self):
        os.environ["VOICE_NOISE_MARGIN"] = "not_a_number"
        cfg = load_vad_config()
        self.assertEqual(cfg.noise_margin, 2.0)  # falls back to default


class TestFormatTopicCoverage(unittest.TestCase):
    """Test _format_topic_coverage output."""

    def test_empty_dict(self):
        result = _format_topic_coverage({})
        self.assertEqual(result, "")

    def test_single_topic(self):
        result = _format_topic_coverage({"pricing": "partially_covered"})
        self.assertEqual(result, "  - pricing: partially_covered")

    def test_multiple_topics(self):
        result = _format_topic_coverage({
            "pricing": "fully_covered",
            "brand": "unaddressed",
            "entry": "partially_covered",
        })
        lines = result.strip().split("\n")
        self.assertEqual(len(lines), 3)
        self.assertIn("pricing: fully_covered", lines[0])
        self.assertIn("brand: unaddressed", lines[1])
        self.assertIn("entry: partially_covered", lines[2])


class TestMockVoiceInterface(unittest.TestCase):
    """Test MockVoiceInterface basic behavior."""

    def test_speak_prints(self):
        from src.voice_interface import MockVoiceInterface
        voice = MockVoiceInterface()
        # Should not raise
        voice.speak("Hello")

    def test_listen_returns_string(self):
        from io import StringIO
        from src.voice_interface import MockVoiceInterface
        voice = MockVoiceInterface()
        # Simulate user typing a response
        old_stdin = sys.stdin
        sys.stdin = StringIO("test response\n")
        try:
            result = voice.listen_and_transcribe()
        except EOFError:
            result = ""
        finally:
            sys.stdin = old_stdin
        self.assertIsInstance(result, str)
        self.assertEqual(result, "test response")


class TestVoiceStopCommand(unittest.TestCase):
    """Test voice-first stop command detection (Phase 25)."""

    def setUp(self):
        from src.voice_interface import MockVoiceInterface
        self.voice = MockVoiceInterface()

    def test_stop_command_exact_match(self):
        self.assertTrue(self.voice._is_stop_command("stop interview"))
        self.assertTrue(self.voice._is_stop_command("end interview"))
        self.assertTrue(self.voice._is_stop_command("end session"))
        self.assertTrue(self.voice._is_stop_command("that's all"))
        self.assertTrue(self.voice._is_stop_command("done"))
        self.assertTrue(self.voice._is_stop_command("stop"))

    def test_stop_command_case_insensitive(self):
        self.assertTrue(self.voice._is_stop_command("STOP INTERVIEW"))
        self.assertTrue(self.voice._is_stop_command("End Session"))
        self.assertTrue(self.voice._is_stop_command("  DONE  "))

    def test_stop_command_substring(self):
        self.assertTrue(self.voice._is_stop_command("I want to stop interview now"))
        self.assertTrue(self.voice._is_stop_command("let's end session"))

    def test_non_stop_commands(self):
        self.assertFalse(self.voice._is_stop_command("I use enterprise licensing"))
        self.assertFalse(self.voice._is_stop_command("pricing is important"))
        self.assertFalse(self.voice._is_stop_command("we focus on partnerships"))
        self.assertFalse(self.voice._is_stop_command("it depends"))

    def test_confirmation_responses(self):
        self.assertTrue(self.voice._is_confirmation_response("yes"))
        self.assertTrue(self.voice._is_confirmation_response("yeah"))
        self.assertTrue(self.voice._is_confirmation_response("sure"))
        self.assertTrue(self.voice._is_confirmation_response("ok"))
        self.assertTrue(self.voice._is_confirmation_response("okay"))

    def test_continue_responses(self):
        self.assertTrue(self.voice._is_continue_response("continue"))
        self.assertTrue(self.voice._is_continue_response("no"))
        self.assertTrue(self.voice._is_continue_response("keep going"))
        self.assertTrue(self.voice._is_continue_response("not yet"))

    def test_ambiguous_is_neither(self):
        self.assertFalse(self.voice._is_confirmation_response("maybe later"))
        self.assertFalse(self.voice._is_continue_response("maybe later"))


class TestVADCalibration(unittest.TestCase):
    """Test per-user VAD calibration (Phase 27)."""

    def test_vad_config_has_calibrated_field(self):
        cfg = VADConfig()
        self.assertFalse(cfg.calibrated)

    def test_vad_config_calibrated_flag(self):
        cfg = VADConfig(speech_threshold=0.01, calibrated=True)
        self.assertTrue(cfg.calibrated)
        self.assertEqual(cfg.speech_threshold, 0.01)

    def test_mock_calibrate_is_noop(self):
        from src.voice_interface import MockVoiceInterface
        voice = MockVoiceInterface()
        result = voice.calibrate()
        self.assertIsNone(result)

    def test_skip_calibration_env_var(self):
        """VOICE_SKIP_CALIBRATION=1 should skip calibration."""
        os.environ["VOICE_SKIP_CALIBRATION"] = "1"
        try:
            from src.voice_interface import AIVoiceInterface
            # AIVoiceInterface.__init__ will try to access audio devices,
            # but _calibrate_speech_threshold should skip before that.
            # We test by calling the method directly on a mock.
            from unittest.mock import MagicMock, patch
            import numpy as np

            mock_self = MagicMock()
            mock_self._vad_config.speech_threshold = 0.015
            mock_self._vad_config.calibrated = False
            mock_self._speech_threshold = None
            result = AIVoiceInterface._calibrate_speech_threshold(mock_self)
            self.assertIsNone(result)
        finally:
            os.environ.pop("VOICE_SKIP_CALIBRATION", None)

    def test_env_threshold_override(self):
        """VOICE_SPEECH_THRESHOLD should override calibration."""
        os.environ["VOICE_SPEECH_THRESHOLD"] = "0.02"
        try:
            from src.voice_interface import AIVoiceInterface
            from unittest.mock import MagicMock

            mock_self = MagicMock()
            mock_self._vad_config.speech_threshold = 0.015
            mock_self._vad_config.calibrated = False
            mock_self._speech_threshold = None
            result = AIVoiceInterface._calibrate_speech_threshold(mock_self)
            self.assertEqual(result, 0.02)
            self.assertEqual(mock_self._vad_config.speech_threshold, 0.02)
        finally:
            os.environ.pop("VOICE_SPEECH_THRESHOLD", None)


if __name__ == "__main__":
    unittest.main()
