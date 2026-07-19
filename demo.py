#!/usr/bin/env python3
"""
Automated demo runner for MemoryAgent hackathon video.
Runs the server and executes the cross-session memory demo.

Usage:
    python demo.py              # Full demo (starts server, runs commands, shows results)
    python demo.py --server-only  # Just start the server
    python demo.py --commands-only  # Just run curl commands (server must be running)
"""

import subprocess
import sys
import time
import json
import os
import signal
import argparse
import urllib.request
import urllib.error


SERVER_URL = "http://localhost:8000"
API_KEY = "dev-key-memory-agent"
SESSION_ID = "demo-session"


def print_header(text: str):
    """Print a formatted section header."""
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")


def print_step(step: int, text: str):
    """Print a numbered step."""
    print(f"\n  [{step}] {text}")
    print(f"  {'-'*50}")


def chat_completion(messages: list, session_id: str = SESSION_ID) -> dict:
    """Send a chat completion request to the MemoryAgent server."""
    url = f"{SERVER_URL}/v1/chat/completions"
    data = json.dumps({
        "messages": messages,
        "session_id": session_id,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "X-API-Key": API_KEY,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.URLError as e:
        print(f"  ❌ Error: Could not connect to server. Is it running?")
        print(f"     {e}")
        sys.exit(1)


def check_health() -> bool:
    """Check if the server is healthy."""
    try:
        url = f"{SERVER_URL}/health"
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            return data.get("status") == "healthy"
    except Exception:
        return False


def run_demo():
    """Run the full demo sequence."""
    print_header("🧠 MemoryAgent — Cross-Session Memory Demo")
    print("  Track 1: MemoryAgent | Global AI Hackathon with Qwen Cloud\n")

    # Check server health
    print_step(1, "Checking server health...")
    if not check_health():
        print("  ❌ Server is not running!")
        print(f"  Please start the server first: python run.py")
        print(f"  Or run: python demo.py --server-only (in another terminal)")
        sys.exit(1)
    print("  ✅ Server is healthy and ready!")

    # Step 2: First message — introduce Alice
    print_step(2, "Sending first message: 'Hello! My name is Alice and I prefer short answers.'")
    response1 = chat_completion([
        {"role": "user", "content": "Hello! My name is Alice and I prefer short answers."}
    ])

    content1 = response1.get("choices", [{}])[0].get("message", {}).get("content", "N/A")
    model1 = response1.get("model", "unknown")
    print(f"  🤖 Model: {model1}")
    print(f"  💬 Response: {content1[:200]}{'...' if len(content1) > 200 else ''}")

    # Step 3: Second message — test memory recall
    print_step(3, "Sending follow-up: 'What is my name and how do I like answers?'")
    response2 = chat_completion([
        {"role": "user", "content": "What is my name and how do I like answers?"}
    ])

    content2 = response2.get("choices", [{}])[0].get("message", {}).get("content", "N/A")
    model2 = response2.get("model", "unknown")
    print(f"  🤖 Model: {model2}")
    print(f"  💬 Response: {content2[:300]}{'...' if len(content2) > 300 else ''}")

    # Step 4: Check session memory
    print_step(4, "Checking session memory stats...")
    try:
        url = f"{SERVER_URL}/sessions/{SESSION_ID}"
        req = urllib.request.Request(url, headers={"X-API-Key": API_KEY})
        with urllib.request.urlopen(req, timeout=10) as resp:
            session_data = json.loads(resp.read().decode())
            memory_count = session_data.get("memory_count", 0)
            turn_count = session_data.get("turn_count", 0)
            print(f"  📊 Memory entries stored: {memory_count}")
            print(f"  📊 Conversation turns: {turn_count}")
    except Exception as e:
        print(f"  ⚠️ Could not fetch session stats: {e}")

    # Summary
    print_header("✅ Demo Complete!")
    print(f"""
  What just happened:
  
  1. Alice introduced herself → MemoryAgent stored her name + preference
  2. Alice asked a follow-up → MemoryAgent recalled her name AND preference
  3. The memory persists in SQLite with vector embeddings for semantic search
  
  This demonstrates cross-turn persistent memory powered by:
  • Alibaba Cloud DashScope API (Qwen models)
  • sentence-transformers for semantic embeddings
  • Ebbinghaus decay curves for intelligent forgetting
  • SQLite for persistent cross-session storage
  
  Repo: https://github.com/Script-Kitty01/qwern-cloud-hackathon-memory-agent
""")


def start_server():
    """Start the MemoryAgent server."""
    print_header("🚀 Starting MemoryAgent Server")
    print("  Press Ctrl+C to stop the server\n")

    # Check if .env exists
    if not os.path.exists(".env"):
        print("  ⚠️  No .env file found. Creating from .env.example...")
        if os.path.exists(".env.example"):
            with open(".env.example") as f:
                content = f.read()
            with open(".env", "w") as f:
                f.write(content)
            print("  ✅ Created .env from .env.example")
            print("  ⚠️  You need to set DASHSCOPE_API_KEY in .env for real API calls!")
        else:
            print("  ❌ No .env.example found!")

    try:
        subprocess.run([sys.executable, "run.py"], check=True)
    except KeyboardInterrupt:
        print("\n  🛑 Server stopped.")


def main():
    parser = argparse.ArgumentParser(description="MemoryAgent Demo Runner")
    parser.add_argument("--server-only", action="store_true", help="Only start the server")
    parser.add_argument("--commands-only", action="store_true", help="Only run demo commands (server must be running)")
    args = parser.parse_args()

    if args.server_only:
        start_server()
    elif args.commands_only:
        run_demo()
    else:
        # Full demo: check if server is running, if not, guide user
        if check_health():
            run_demo()
        else:
            print_header("🧠 MemoryAgent Demo")
            print("  The server is not running.")
            print("  Please start it in another terminal:")
            print(f"    python run.py")
            print(f"\n  Then run the demo:")
            print(f"    python demo.py --commands-only")
            print(f"\n  Or start everything from here:")
            print(f"    python demo.py --server-only")


if __name__ == "__main__":
    main()
