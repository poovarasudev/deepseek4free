"""Opt-in native API: stateful, threaded sessions with raw thinking/content events.

Use this when you want DeepSeek's server-side conversation history (via
parent_message_id) instead of the stateless OpenAI-compatible surface.
"""

import os

from deepseek4free import DeepSeek

with DeepSeek(auth_token=os.getenv("DEEPSEEK_AUTH_TOKEN")) as client:
    session_id = client.sessions.create()

    for event in client.sessions.completion(
        session_id, "Tell me about neural networks", thinking=True
    ):
        prefix = "🤔 " if event.kind == "thinking" else ""
        if event.content:
            print(f"{prefix}{event.content}", end="", flush=True)
    print()
