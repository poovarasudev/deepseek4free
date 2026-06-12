from deepseek4free._chunks import ChunkParser


def test_path_value_content():
    p = ChunkParser()
    ev = p.parse(b'data: {"v":"hello","p":"response/content"}')
    assert ev.content == "hello"
    assert ev.kind == "content"
    assert ev.finish_reason is None


def test_path_persists_between_frames():
    p = ChunkParser()
    p.parse(b'data: {"p":"response/thinking_content","v":"reason 1"}')
    # No path on the second frame -> should still be thinking.
    ev = p.parse(b'data: {"v":"reason 2"}')
    assert ev.kind == "thinking"
    assert ev.content == "reason 2"


def test_finish_status_frame():
    p = ChunkParser()
    ev = p.parse(b'data: {"v":{"status":"FINISHED"}}')
    assert ev.is_finish
    assert ev.finish_reason == "stop"


def test_done_sentinel():
    p = ChunkParser()
    ev = p.parse(b"data: [DONE]")
    assert ev.is_finish


def test_openai_choices_format():
    p = ChunkParser()
    ev = p.parse(
        b'data: {"choices":[{"delta":{"content":"hi","type":"text"},"finish_reason":null}]}'
    )
    assert ev.content == "hi"
    assert ev.kind == "content"


def test_garbage_is_tolerated():
    p = ChunkParser()
    assert p.parse(b"data: not-json") is None
    assert p.parse(b"") is None
    assert p.parse(b"event: ping") is None
