"""Measure a running engine server at different numbers of simultaneous users.

    python bench.py [--url http://127.0.0.1:8080] [--users 1 2 4 8 16]

Works with any OpenAI-compatible server that reports usage when streaming.
Uses only the standard library.
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from statistics import median

TOPICS = ["a dragon", "the sea", "a lost key", "a train", "winter", "a robot", "two sisters", "the moon"]


def ask(url, topic, tokens):
    """Returns (seconds to first text, tokens written)."""
    body = {
        "messages": [{"role": "user", "content": f"Write a long story about {topic}."}],
        "temperature": 0, "max_tokens": tokens, "stream": True, "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start, first, written = time.perf_counter(), None, 0
    with urllib.request.urlopen(request, timeout=300) as reply:
        for line in reply:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("usage"):
                written = event["usage"]["completion_tokens"]
            elif first is None and event["choices"][0]["delta"].get("content"):
                first = time.perf_counter() - start
    return first, written


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--users", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--requests", type=int, help="per row; default is the number of users, at least 4")
    parser.add_argument("--tokens", type=int, default=50)
    args = parser.parse_args()
    ask(args.url, "warming up", 5)
    print("users  tokens/s total  tokens/s each  first text (median)")
    for users in args.users:
        count = args.requests or max(users, 4)
        start = time.perf_counter()
        with ThreadPoolExecutor(users) as pool:
            jobs = [pool.submit(ask, args.url, TOPICS[i % len(TOPICS)], args.tokens) for i in range(count)]
            results = [j.result() for j in jobs]
        rate = sum(n for _, n in results) / (time.perf_counter() - start)
        active = min(users, count)
        print(f"{users:5}  {rate:14.1f}  {rate / active:13.1f}  {median(f for f, _ in results):18.2f}s")


if __name__ == "__main__":
    main()
