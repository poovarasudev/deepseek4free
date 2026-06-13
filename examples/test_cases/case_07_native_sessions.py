import os
import sys
from deepseek4free import DeepSeek

def main():
    print("--- Case 7: Native Stateful Sessions with Reasoning AND Search ---")
    if not os.getenv("DEEPSEEK_AUTH_TOKEN"):
        print("Please set DEEPSEEK_AUTH_TOKEN environment variable.")
        sys.exit(1)
        
    with DeepSeek(auth_token=os.getenv("DEEPSEEK_AUTH_TOKEN")) as client:
        session_id = client.sessions.create()
        print(f"Session ID created: {session_id}")
        
        events = client.sessions.completion(
            session_id, 
            prompt="What is the latest major news in autonomous driving?", 
            thinking=True, 
            search=True
        )
        
        print("\n[Native Session Stream]")
        has_content_started = False
        for event in events:
            # Native events have kind='thinking' or 'content'
            if event.kind == "thinking" and event.content:
                print(f"\033[90m{event.content}\033[0m", end="", flush=True)
            elif event.kind == "content" and event.content:
                if not has_content_started:
                    print("\n")  # separates thinking and content visually
                    has_content_started = True
                print(f"{event.content}", end="", flush=True)
        print("\n\nDone.")

if __name__ == "__main__":
    main()
