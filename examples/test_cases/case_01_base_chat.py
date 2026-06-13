import os
import sys
from deepseek4free import DeepSeek

def main():
    print("--- Case 1: Base Chat (No reasoning, no search) ---")
    if not os.getenv("DEEPSEEK_AUTH_TOKEN"):
        print("Please set DEEPSEEK_AUTH_TOKEN environment variable.")
        sys.exit(1)
        
    with DeepSeek(auth_token=os.getenv("DEEPSEEK_AUTH_TOKEN")) as client:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            thinking=False,
            search=False,
        )
        print("\n[Final Output]")
        print(resp.choices[0].message.content)

if __name__ == "__main__":
    main()
