"""Helpers that turn native :class:`StreamEvent`s into OpenAI-shaped objects.

Shared by the sync and async clients so the mapping logic lives in exactly one
place; only the iteration (for vs async for) differs between them.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Optional, Tuple

from ._chunks import StreamEvent
from .types import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    Choice,
    ChoiceDelta,
    ChunkChoice,
)


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


def resolve_flags(
    model: str,
    thinking: Optional[bool],
    search: Optional[bool],
    extra_body: Optional[Dict[str, Any]],
) -> Tuple[bool, bool]:
    """Resolve thinking/search flags by precedence: arg > extra_body > model default."""
    extra_body = extra_body or {}

    if thinking is None:
        thinking = extra_body.get("thinking")
    if thinking is None:
        # deepseek-reasoner implies the thinking stream is on by default.
        thinking = "reasoner" in model.lower()

    if search is None:
        search = extra_body.get("search")
    if search is None:
        search = False

    return bool(thinking), bool(search)


def event_to_chunk(
    model: str, completion_id: str, created: int, event: StreamEvent
) -> ChatCompletionChunk:
    delta = ChoiceDelta()
    if event.kind == "thinking":
        delta.reasoning_content = event.content
    else:
        delta.content = event.content
    return ChatCompletionChunk(
        id=completion_id,
        created=created,
        model=model,
        choices=[ChunkChoice(index=0, delta=delta, finish_reason=event.finish_reason)],
    )


class CompletionAccumulator:
    """Collect streamed events into a single non-streaming ChatCompletion."""

    def __init__(self, model: str, completion_id: str, created: int):
        self._model = model
        self._id = completion_id
        self._created = created
        self._content: list[str] = []
        self._thinking: list[str] = []
        self._finish_reason: Optional[str] = None

    def add(self, event: StreamEvent) -> None:
        if event.kind == "thinking":
            if event.content:
                self._thinking.append(event.content)
        elif event.content:
            self._content.append(event.content)
        if event.finish_reason:
            self._finish_reason = event.finish_reason

    def build(self) -> ChatCompletion:
        message = ChatCompletionMessage(
            role="assistant",
            content="".join(self._content),
            reasoning_content="".join(self._thinking) or None,
        )
        return ChatCompletion(
            id=self._id,
            created=self._created,
            model=self._model,
            choices=[
                Choice(
                    index=0,
                    message=message,
                    finish_reason=self._finish_reason or "stop",
                )
            ],
        )


def start() -> Tuple[str, int]:
    return new_completion_id(), int(time.time())
