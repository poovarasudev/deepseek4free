"""Parse DeepSeek's Server-Sent-Events stream into normalized events.

DeepSeek's web stream has shifted formats over time. This parser tolerates two:

1. **Path/value format** (current): ``{"v": "text", "p": "response/content"}``.
   The ``p`` (path) sets the *target* of subsequent appends and persists until
   the next ``p``. Paths containing ``thinking`` carry reasoning tokens; paths
   containing ``content`` carry the answer. A terminal event arrives as a dict
   value with ``status == "FINISHED"``.

2. **OpenAI-style ``choices`` format** (legacy/fallback):
   ``{"choices": [{"delta": {...}, "finish_reason": ...}]}``.

The parser is intentionally forgiving: unknown shapes yield ``None`` instead of
raising, so a single odd frame never aborts a stream.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

_DATA_PREFIX = b"data:"


@dataclass
class StreamEvent:
    """A normalized streaming delta."""

    content: str = ""
    # "content" -> answer tokens; "thinking" -> reasoning tokens.
    kind: str = "content"
    finish_reason: Optional[str] = None

    @property
    def is_finish(self) -> bool:
        return self.finish_reason is not None


class ChunkParser:
    """Stateful parser; one instance per streaming response."""

    def __init__(self) -> None:
        # Default to answer content until a path says otherwise.
        self._path = "response/content"

    def parse(self, raw: bytes) -> Optional[StreamEvent]:
        if not raw:
            return None
        if not raw.startswith(_DATA_PREFIX):
            return None

        payload = raw[len(_DATA_PREFIX) :].strip()
        if not payload or payload == b"[DONE]":
            return StreamEvent(finish_reason="stop") if payload == b"[DONE]" else None

        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None

        # Format 2: OpenAI-style choices.
        if data.get("choices"):
            return self._parse_choices(data)

        # Format 1: path/value.
        return self._parse_path_value(data)

    def _parse_choices(self, data: dict) -> Optional[StreamEvent]:
        choice = data["choices"][0]
        delta = choice.get("delta", {}) or {}
        finish = choice.get("finish_reason")
        kind = "thinking" if delta.get("type") == "thinking" else "content"
        return StreamEvent(
            content=delta.get("content", "") or "",
            kind=kind,
            finish_reason="stop" if finish else None,
        )

    def _parse_path_value(self, data: dict) -> Optional[StreamEvent]:
        path = data.get("p")
        if isinstance(path, str):
            self._path = path

        value = data.get("v")

        # Terminal status frame.
        if isinstance(value, dict):
            status = value.get("status")
            if status in ("FINISHED", "FINISH", "STOPPED"):
                return StreamEvent(finish_reason="stop")
            return None

        if isinstance(value, str):
            kind = "thinking" if "thinking" in self._path else "content"
            return StreamEvent(content=value, kind=kind)

        return None
