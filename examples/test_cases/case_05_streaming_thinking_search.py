import os
import sys
from deepseek4free import DeepSeek

def main():
    print("--- Case 5: Streaming Output with Reasoning AND Search ---")
    if not os.getenv("DEEPSEEK_AUTH_TOKEN"):
        print("Please set DEEPSEEK_AUTH_TOKEN environment variable.")
        sys.exit(1)
        
    with DeepSeek(auth_token=os.getenv("DEEPSEEK_AUTH_TOKEN")) as client:
        stream = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "Explain the significance of the latest SpaceX Starship flight."}],
            stream=True,
            thinking=True,
            search=True,
        )
        print("\n[Streaming Output]")
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.reasoning_content:
                print(f"\033[90m{delta.reasoning_content}\033[0m", end="", flush=True)
            if delta.content:
                # Content will start printing after reasoning is completed
                print(delta.content, end="", flush=True)
        print("\n\nDone.")

if __name__ == "__main__":
    main()
