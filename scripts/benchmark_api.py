"""End-to-end API latency: send one image to /verify many times (after a warm-up) and report each step's timing.

Usage (with the service running, e.g. in Docker):
    python scripts/benchmark_api.py ~/Desktop/me1.jpg --runs 50
"""

import argparse
import time
from pathlib import Path

import httpx

from livecheck.benchmark import summarize_ms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path, help="JPEG image to send")
    parser.add_argument("--url", default="http://localhost:8000/verify")
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = {"file": (args.image.name, args.image.read_bytes(), "image/jpeg")}
    step_times: dict[str, list[float]] = {}
    request_times: list[float] = []

    with httpx.Client(timeout=60) as client:
        for _ in range(args.warmup):
            client.post(args.url, files=files).raise_for_status()
        for _ in range(args.runs):
            started = time.perf_counter()
            response = client.post(args.url, files=files)
            request_times.append((time.perf_counter() - started) * 1000)
            response.raise_for_status()
            for step, ms in response.json()["timings_ms"].items():
                step_times.setdefault(step, []).append(ms)

    print(f"{args.runs} requests to {args.url} (after {args.warmup} warm-up requests)\n")
    print(f"{'step':<24}{'p50 ms':>10}{'p95 ms':>10}")
    rows = [(step, summarize_ms(times)) for step, times in step_times.items()]
    rows.append(("request (client side)", summarize_ms(request_times)))
    for step, summary in rows:
        print(f"{step:<24}{summary['p50_ms']:>10.1f}{summary['p95_ms']:>10.1f}")


if __name__ == "__main__":
    main()
