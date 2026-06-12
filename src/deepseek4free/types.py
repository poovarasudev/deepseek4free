"""OpenAI-shaped response types.

These mirror the attribute layout of the ``openai>=1.0`` SDK objects closely
enough that code written for OpenAI (``resp.choices[0].message.content``,
``chunk.choices[0].delta.content``) works unchanged. ``model_dump()`` is
provided for callers that expect dict output.

DeepSeek's reasoning tokens are exposed as ``reasoning_content`` — the same field
name DeepSeek uses in its official API — on both messages and deltas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional


@dataclass
class ChatCompletionMessage:
    role: str = "assistant"
    content: Optional[str] = None
    reasoning_content: Optional[str] = None


@dataclass
class Choice:
    index: int = 0
    message: ChatCompletionMessage = field(default_factory=ChatCompletionMessage)
    finish_reason: Optional[str] = None


@dataclass
class ChatCompletion:
    id: str = ""
    created: int = 0
    model: str = "deepseek-chat"
    choices: List[Choice] = field(default_factory=list)
    object: str = "chat.completion"

    def model_dump(self) -> dict:
        return asdict(self)


@dataclass
class ChoiceDelta:
    role: Optional[str] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None


@dataclass
class ChunkChoice:
    index: int = 0
    delta: ChoiceDelta = field(default_factory=ChoiceDelta)
    finish_reason: Optional[str] = None


@dataclass
class ChatCompletionChunk:
    id: str = ""
    created: int = 0
    model: str = "deepseek-chat"
    choices: List[ChunkChoice] = field(default_factory=list)
    object: str = "chat.completion.chunk"

    def model_dump(self) -> dict:
        return asdict(self)


__all__ = [
    "ChatCompletionMessage",
    "Choice",
    "ChatCompletion",
    "ChoiceDelta",
    "ChunkChoice",
    "ChatCompletionChunk",
]
