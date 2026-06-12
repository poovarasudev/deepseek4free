"""Basic non-streaming usage — drop-in OpenAI shape.

Set DEEPSEEK_AUTH_TOKEN (and DEEPSEEK_COOKIES if behind Cloudflare) first.
"""

import os

from deepseek4free import DeepSeek

with DeepSeek(auth_token=os.getenv("DEEPSEEK_AUTH_TOKEN")) as client:
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": "What is Python in one sentence?"},
        ],
    )
    print(resp.choices[0].message.content)
