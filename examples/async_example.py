"""Async streaming usage."""

import asyncio
import os

from deepseek4free import AsyncDeepSeek


async def main() -> None:
    async with AsyncDeepSeek(auth_token=os.getenv("DEEPSEEK_AUTH_TOKEN")) as client:
        stream = await client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "Give me three startup ideas."}],
            stream=True,
        )
        async for chunk in stream:
            print(chunk.choices[0].delta.content or "", end="", flush=True)
        print()


if __name__ == "__main__":
    asyncio.run(main())
