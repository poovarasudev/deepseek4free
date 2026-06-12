"""Streaming with the reasoning (thinking) stream surfaced as reasoning_content."""

import os

from deepseek4free import DeepSeek

with DeepSeek(auth_token=os.getenv("DEEPSEEK_AUTH_TOKEN")) as client:
    stream = client.chat.completions.create(
        model="deepseek-reasoner",  # reasoner -> thinking on by default
        messages=[{"role": "user", "content": "Explain quantum computing briefly."}],
        stream=True,
        # search=True,  # uncomment to enable web search
    )
    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.reasoning_content:
            print(f"\033[90m{delta.reasoning_content}\033[0m", end="", flush=True)
        if delta.content:
            print(delta.content, end="", flush=True)
    print()
