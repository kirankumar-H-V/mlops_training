#!/usr/bin/env python3
"""Send a prompt to a locally running Ollama server."""

from __future__ import annotations

import argparse
import json
import sys
from urllib import error, request


def send_prompt(prompt: str, model: str, host: str, timeout: int) -> str:
    url = f"{host.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            parsed = json.loads(body)
    except error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP error {exc.code}: {details}") from exc
    except error.URLError as exc:
        raise RuntimeError(
            f"Could not connect to Ollama at {host}. Is Ollama running?"
        ) from exc

    text = parsed.get("response")
    if text is None:
        raise RuntimeError(f"Unexpected response from Ollama: {parsed}")
    return text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send a prompt to a local Ollama server and print the response."
    )
    parser.add_argument("prompt", help="Prompt text to send to the model")
    parser.add_argument(
        "--model",
        default="llama2",
        help="Ollama model name (default: llama3.2)",
    )
    parser.add_argument(
        "--host",
        default="http://127.0.0.1:11434",
        help="Ollama host URL (default: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Request timeout in seconds (default: 120)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        response = send_prompt(
            prompt=args.prompt,
            model=args.model,
            host=args.host,
            timeout=args.timeout,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(response)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
