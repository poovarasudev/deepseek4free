from deepseek4free._messages import flatten_messages

import pytest


def test_single_user_message_is_passthrough():
    assert flatten_messages([{"role": "user", "content": "hi"}]) == "hi"


def test_multi_turn_gets_role_labels_and_assistant_cue():
    out = flatten_messages(
        [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Bye"},
        ]
    )
    assert "System: Be terse." in out
    assert "User: Hello" in out
    assert "Assistant: Hi" in out
    assert out.rstrip().endswith("Assistant:")


def test_multimodal_content_parts_are_flattened():
    out = flatten_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "part one"},
                    {"type": "text", "text": "part two"},
                ],
            }
        ]
    )
    assert "part one" in out and "part two" in out


def test_empty_messages_raises():
    with pytest.raises(ValueError):
        flatten_messages([])
