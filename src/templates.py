"""
Interview templates for configurable topic structures.

Supports YAML template files with topic-specific sub-questions,
probing strategies, and time allocations. Falls back to flat topic
lists when no template is provided.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from src import logger


@dataclass
class TopicTemplate:
    """Template configuration for a single interview topic."""

    name: str
    description: str = ""
    sub_questions: list[str] = field(default_factory=list)
    min_turns: int = 1
    priority: int = 999


@dataclass
class InterviewTemplate:
    """Complete interview template with topics and global settings."""

    name: str
    topics: list[TopicTemplate] = field(default_factory=list)
    time_allocated_mins: float = 10.0

    @property
    def topic_names(self) -> list[str]:
        return [t.name for t in self.topics]

    def get_by_name(self, name: str) -> TopicTemplate | None:
        for t in self.topics:
            if t.name == name:
                return t
        return None


def _load_yaml(path: str) -> dict:
    """Load a YAML file, supporting both PyYAML and a minimal fallback parser."""
    try:
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        pass

    # Minimal YAML parser for the subset we use (no nested lists beyond 2 levels)
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    result: dict = {}
    current_list_key: str | None = None
    current_list: list[str] = []

    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(raw_line) - len(raw_line.lstrip())

        if indent >= 6 and stripped.startswith("- "):
            # List item at sub-topic level
            item = stripped[2:].strip().strip('"').strip("'")
            current_list.append(item)
        elif indent >= 2 and stripped.startswith("- "):
            # New list at topic level — flush previous list
            if current_list_key and current_list:
                result[current_list_key] = current_list
            current_list_key = None
            current_list = []
        elif ":" in stripped and indent < 4:
            # Top-level or topic-level key
            if current_list_key and current_list:
                result[current_list_key] = current_list
                current_list = []
            key, _, val = stripped.partition(":")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if val:
                result[key] = val
            else:
                result[key] = {}
                current_list_key = key
        elif ":" in stripped and indent >= 4:
            # Nested key under topic
            if current_list_key and current_list:
                result[current_list_key] = current_list
                current_list = []
            current_list_key = None
            key, _, val = stripped.partition(":")
            result[key.strip()] = val.strip().strip('"').strip("'")

    if current_list_key and current_list:
        result[current_list_key] = current_list

    return result


def load_template(path: str) -> InterviewTemplate:
    """Load an InterviewTemplate from a YAML file.

    Args:
        path: Path to the YAML template file.

    Returns:
        An InterviewTemplate instance.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Template file not found: {path}")

    data = _load_yaml(str(path))

    name = data.get("name", path.stem)
    time_mins = float(data.get("time_allocated_mins", 10))

    topics_data = data.get("topics", [])
    topics = []
    for t in topics_data:
        topics.append(
            TopicTemplate(
                name=t.get("name", ""),
                description=t.get("description", ""),
                sub_questions=t.get("sub_questions", []),
                min_turns=int(t.get("min_turns", 1)),
                priority=int(t.get("priority", 999)),
            )
        )

    return InterviewTemplate(name=name, topics=topics, time_allocated_mins=time_mins)


def flat_topics_to_template(topics: list[str]) -> InterviewTemplate:
    """Convert a flat list of topic strings into a default InterviewTemplate.

    This ensures backward compatibility: when no template file is provided,
    flat topic names are wrapped in TopicTemplate objects with default settings.
    """
    topic_templates = []
    for name in topics:
        topic_templates.append(
            TopicTemplate(
                name=name,
                description=f"Research topic: {name}",
                sub_questions=[],
                min_turns=1,
                priority=999,
            )
        )
    return InterviewTemplate(name="Default", topics=topic_templates, time_allocated_mins=10.0)


def get_template_for_state(state: dict) -> InterviewTemplate | None:
    """Retrieve the template from interview state, or None if not set."""
    template_data = state.get("_template")
    if isinstance(template_data, InterviewTemplate):
        return template_data
    return None
