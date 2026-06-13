import os
import sys
from deepseek4free import DeepSeek

def main():
    print("--- Case 4: Chat with Reasoning AND Search enabled ---")
    if not os.getenv("DEEPSEEK_AUTH_TOKEN"):
        print("Please set DEEPSEEK_AUTH_TOKEN environment variable.")
        sys.exit(1)
        
    with DeepSeek(auth_token=os.getenv("DEEPSEEK_AUTH_TOKEN")) as client:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "Who won the recent men's Wimbledon, and what was their strategy?"}],
            thinking=True,
            search=True,
        )
        print("\n[Reasoning]")
        print(f"\033[90m{resp.choices[0].message.reasoning_content}\033[0m\n")
        print("\n[Final Output]")
        print(resp.choices[0].message.content)

if __name__ == "__main__":
    main()
