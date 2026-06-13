import os
import sys
import asyncio
from deepseek4free import AsyncDeepSeek

async def main():
    print("--- Case 6: Async Streaming with Reasoning AND Search ---")
    if not os.getenv("DEEPSEEK_AUTH_TOKEN"):
        print("Please set DEEPSEEK_AUTH_TOKEN environment variable.")
        sys.exit(1)
        
    async with AsyncDeepSeek(auth_token=os.getenv("DEEPSEEK_AUTH_TOKEN")) as client:
        stream = await client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "Explain how black holes evaporate, step by step."}],
            stream=True,
            thinking=True,
            search=True,
        )
        print("\n[Async Streaming Output]")
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.reasoning_content:
                print(f"\033[90m{delta.reasoning_content}\033[0m", end="", flush=True)
            if delta.content:
                print(delta.content, end="", flush=True)
        print("\n\nDone.")

if __name__ == "__main__":
    asyncio.run(main())
