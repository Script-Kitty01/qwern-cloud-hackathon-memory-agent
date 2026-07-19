#!/usr/bin/env python3
"""MemoryAgent — Qwen Cloud powered memory-augmented LLM gateway.

Usage:
    python run.py              # Start server on default port 8000
    python run.py --port 8080  # Start on custom port
    python run.py --debug      # Enable debug mode
"""

import argparse
import uvicorn


def main():
    parser = argparse.ArgumentParser(description="MemoryAgent — Qwen Cloud Hackathon")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    uvicorn.run(
        "memory_agent.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload or args.debug,
        log_level="debug" if args.debug else "info",
    )


if __name__ == "__main__":
    main()
