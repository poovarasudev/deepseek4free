"""Flatten an OpenAI ``messages`` array into a single DeepSeek prompt.

DeepSeek's web endpoint is stateful (history lives server-side behind a session
id). To present a *stateless* OpenAI-compatible surface, every request starts a
fresh session and replays the whole conversation as one role-tagged prompt. This
keeps each call self-contained — no hidden server state leaks between apps that
share a token.
"""

from __future__ import annotations

from typing import Any, Dict, List

_ROLE_LABELS = {
    "system": "System",
    "user": "User",
    "assistant": "Assistant",
    "tool": "Tool",
    "function": "Function",
}


def _content_to_text(content: Any) -> str:
    """Handle both plain strings and OpenAI multimodal content-part lists."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                # {"type": "text", "text": "..."}
                if part.get("type") == "text" and part.get("text"):
                    parts.append(str(part["text"]))
                elif "text" in part and part["text"]:
                    parts.append(str(part["text"]))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return str(content)


def flatten_messages(messages: List[Dict[str, Any]]) -> str:
    """Render messages into a single prompt the model should continue from.

    A single user message is sent as-is (most common case, lowest overhead).
    Multi-turn conversations are rendered with role labels and a trailing
    ``Assistant:`` cue so the model continues in the assistant voice.
    """
    if not messages:
        raise ValueError("messages must contain at least one message")

    normalized = [
        (str(m.get("role", "user")), _content_to_text(m.get("content")))
        for m in messages
    ]

    # Fast path: a single user turn needs no role scaffolding.
    if len(normalized) == 1 and normalized[0][0] == "user":
        return normalized[0][1]

    lines: List[str] = []
    for role, text in normalized:
        if not text:
            continue
        label = _ROLE_LABELS.get(role, role.capitalize())
        lines.append(f"{label}: {text}")

    lines.append("Assistant:")
    return "\n\n".join(lines)


__all__ = ["flatten_messages"]
