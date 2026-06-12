"""Client tests with a fake session layer — no network, no live token."""

import pytest

from deepseek4free import AsyncDeepSeek, DeepSeek
from deepseek4free._chunks import StreamEvent


class FakeSession:
    """Stand-in for DeepSeekSession that replays canned events."""

    def __init__(self, events):
        self._events = events
        self.last_flags = None

    def create_session(self):
        return "fake-session-id"

    def completion(self, session_id, prompt, *, thinking=False, search=False, parent_message_id=None):
        self.last_flags = {"thinking": thinking, "search": search, "prompt": prompt}
        for ev in self._events:
            yield ev


class FakeAsyncSession:
    def __init__(self, events):
        self._events = events
        self.last_flags = None

    async def create_session(self):
        return "fake-session-id"

    async def completion(self, session_id, prompt, *, thinking=False, search=False, parent_message_id=None):
        self.last_flags = {"thinking": thinking, "search": search, "prompt": prompt}
        for ev in self._events:
            yield ev


EVENTS = [
    StreamEvent(content="Let me think", kind="thinking"),
    StreamEvent(content="Hello", kind="content"),
    StreamEvent(content=" world", kind="content"),
    StreamEvent(finish_reason="stop"),
]


def _client_with(events):
    client = DeepSeek(auth_token="dummy")
    client._session_layer = FakeSession(events)
    return client


def test_non_streaming_aggregates_content_and_reasoning():
    client = _client_with(EVENTS)
    resp = client.chat.completions.create(
        messages=[{"role": "user", "content": "hi"}], model="deepseek-chat"
    )
    assert resp.choices[0].message.content == "Hello world"
    assert resp.choices[0].message.reasoning_content == "Let me think"
    assert resp.choices[0].finish_reason == "stop"
    assert resp.object == "chat.completion"


def test_streaming_yields_openai_chunks():
    client = _client_with(EVENTS)
    chunks = list(
        client.chat.completions.create(
            messages=[{"role": "user", "content": "hi"}], stream=True
        )
    )
    contents = "".join(c.choices[0].delta.content or "" for c in chunks)
    reasoning = "".join(c.choices[0].delta.reasoning_content or "" for c in chunks)
    assert contents == "Hello world"
    assert reasoning == "Let me think"
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert chunks[0].object == "chat.completion.chunk"


def test_reasoner_model_enables_thinking_by_default():
    client = _client_with(EVENTS)
    client.chat.completions.create(
        messages=[{"role": "user", "content": "hi"}], model="deepseek-reasoner"
    )
    assert client._session_layer.last_flags["thinking"] is True


def test_extra_body_toggles_search():
    client = _client_with(EVENTS)
    client.chat.completions.create(
        messages=[{"role": "user", "content": "hi"}],
        extra_body={"search": True},
    )
    assert client._session_layer.last_flags["search"] is True


def test_model_dump_is_dict():
    client = _client_with(EVENTS)
    resp = client.chat.completions.create(messages=[{"role": "user", "content": "hi"}])
    dumped = resp.model_dump()
    assert dumped["choices"][0]["message"]["content"] == "Hello world"


@pytest.mark.asyncio
async def test_async_non_streaming():
    client = AsyncDeepSeek(auth_token="dummy")
    client._session_layer = FakeAsyncSession(EVENTS)
    resp = await client.chat.completions.create(
        messages=[{"role": "user", "content": "hi"}]
    )
    assert resp.choices[0].message.content == "Hello world"
    assert resp.choices[0].message.reasoning_content == "Let me think"


@pytest.mark.asyncio
async def test_async_streaming():
    client = AsyncDeepSeek(auth_token="dummy")
    client._session_layer = FakeAsyncSession(EVENTS)
    stream = await client.chat.completions.create(
        messages=[{"role": "user", "content": "hi"}], stream=True
    )
    contents = ""
    async for chunk in stream:
        contents += chunk.choices[0].delta.content or ""
    assert contents == "Hello world"
