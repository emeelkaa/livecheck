"""Latency measurement: warm up, repeat, and report the median and 95th percentile in milliseconds."""

import time
from collections.abc import Callable, Sequence

import numpy as np

from livecheck import config


def summarize_ms(times_ms: Sequence[float]) -> dict[str, float]:
    """Median, 95th percentile and mean of a list of timings (milliseconds)."""
    times = np.asarray(times_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "mean_ms": float(times.mean()),
        "runs": len(times),
    }


def measure_ms(
    run: Callable[[], object], runs: int = config.BENCHMARK_RUNS, warmup: int = config.BENCHMARK_WARMUP
) -> dict[str, float]:
    """Call `run` warmup times untimed, then `runs` times timed; return the timing summary."""
    for _ in range(warmup):
        run()
    times = []
    for _ in range(runs):
        started = time.perf_counter()
        run()
        times.append((time.perf_counter() - started) * 1000)
    return summarize_ms(times)
