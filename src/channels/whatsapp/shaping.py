"""
WhatsApp message shaping (Phase 40c).

WhatsApp has different UX constraints than voice:
  - No TTS reading — markdown, asterisks, and lists can be confusing
  - Small screen — long blocks are hard to scan
  - Rate limits — one message every 3s in sandbox mode

Shaping rules (applied to interviewer utterances before sending):
  1. Strip all markdown (asterisks, backticks, dashes used as bullets)
  2. Ensure at most one question mark per message
  3. Keep to ≤2 sentences (split longer utterances)
  4. Remove structural markers ("First,", "Second,", "To summarize,")

Post-processor runs AFTER shaping to clean any remaining artifacts.
"""

from __future__ import annotations

import re


class WhatsAppShaper:
    """Transforms interviewer utterances for WhatsApp delivery."""

    def shape(self, text: str) -> str:
        """Apply all shaping rules and return the cleaned text."""
        result = text.strip()
        result = self._strip_markdown(result)
        result = self._limit_questions(result)
        result = self._limit_sentences(result)
        result = self._remove_structural_markers(result)
        result = result.strip()
        return result

    def _strip_markdown(self, text: str) -> str:
        """Remove markdown formatting that doesn't make sense in WhatsApp."""
        # Bold: **text** or *text*
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
        text = re.sub(r"\*(.+?)\*", r"\1", text)
        # Italic: __text__ or _text_
        text = re.sub(r"__(.+?)__", r"\1", text)
        text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text)
        # Code: `text`
        text = re.sub(r"`(.+?)`", r"\1", text)
        # Strikethrough: ~~text~~
        text = re.sub(r"~~(.+?)~~", r"\1", text)
        # Remove horizontal rules
        text = re.sub(r"^-{3,}$", "", text, flags=re.MULTILINE)
        # Remove blockquotes
        text = re.sub(r"^>\s+", "", text, flags=re.MULTILINE)
        # Remove list markers (-, *, +) at line start
        text = re.sub(r"^\s*[-*+]\s+", "  - ", text, flags=re.MULTILINE)
        # Remove numbered list markers
        text = re.sub(r"^\s*\d+\.\s+", "  ", text, flags=re.MULTILINE)
        return text

    def _limit_questions(self, text: str) -> str:
        """Ensure at most one question mark in the text."""
        question_positions = [m.start() for m in re.finditer(r"\?", text)]
        if len(question_positions) <= 1:
            return text
        # Replace all but the last question mark with a period
        last_q = question_positions[-1]
        parts = []
        prev = 0
        for pos in question_positions[:-1]:
            chunk = text[prev:pos + 1]
            chunk = chunk.rstrip("?").rstrip() + "."
            parts.append(chunk)
            prev = pos + 1
        parts.append(text[prev:])
        return "".join(parts)

    def _limit_sentences(self, text: str, max_sentences: int = 2) -> str:
        """Limit to max_sentences — WhatsApp is for brief messages."""
        # Split on sentence boundaries (.!? followed by space or end)
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if len(sentences) <= max_sentences:
            return text
        # Keep the last max_sentences sentences (usually the most important)
        return " ".join(sentences[-max_sentences:])

    def _remove_structural_markers(self, text: str) -> str:
        """Remove structural markers that feel robotic on WhatsApp."""
        markers = [
            r"^\s*(First|Second|Third|Fourth|Fifth|Next|Finally)[,.\s]+",
            r"^\s*(To summarize|In summary|To conclude)[,.\s]+",
            r"^\s*(Additionally|Furthermore|Moreover|Also)[,.\s]+",
            r"^\s*(However|Nevertheless|Nonetheless|Nonetheless)[,.\s]+",
        ]
        for marker in markers:
            text = re.sub(marker, "", text, flags=re.IGNORECASE)
        return text
