"""Timing + comparison-table helpers.

When TVM is not installed we cannot lower and run a real TVM kernel, so we time
*numpy reference kernels whose loop granularity mirrors each schedule*: the
naive schedule runs element/row Python loops, the tiled schedule runs blocked
numpy matmuls, the fully-optimized schedule collapses to a single BLAS call.
That makes the measured speedups reflect the same structural change the TVM
schedule primitive performs (fewer Python-level iterations, larger contiguous
SIMD/BLAS work), which is exactly the effect we want to demonstrate.
"""

from __future__ import annotations

import time
from typing import Callable, List, Sequence

import numpy as np


def time_kernel(fn: Callable, args: Sequence, repeats: int = 5,
                warmup: int = 1) -> float:
    """Return the best wall-clock time of ``fn(*args)`` in milliseconds.

    Best-of-N (not mean) to suppress OS scheduling noise — standard practice
    for micro-benchmarks.
    """
    for _ in range(max(0, warmup)):
        fn(*args)
    best = float("inf")
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        fn(*args)
        dt = time.perf_counter() - t0
        best = min(best, dt)
    return best * 1e3


def verify(fn: Callable, args: Sequence, reference: np.ndarray,
           atol: float = 1e-3) -> bool:
    """Check a kernel against a reference output (honesty check for the table)."""
    try:
        out = fn(*args)
        return bool(np.allclose(out, reference, atol=atol, rtol=1e-3))
    except Exception:
        return False


class Benchmarker:
    """Runs a list of :class:`~explorer.schedule_demo.ScheduleCase` and times them."""

    def __init__(self, operands: Sequence, repeats: int = 5):
        self.operands = list(operands)
        self.repeats = repeats

    def run(self, cases: List, reference: np.ndarray = None,
            naive_index: int = 0) -> List:
        """Time every case, fill in ``time_ms``/``speedup``, return the cases."""
        for c in cases:
            c.time_ms = time_kernel(c.kernel, self.operands, repeats=self.repeats)
            if reference is not None:
                c.verified = verify(c.kernel, self.operands, reference)
            else:
                c.verified = None
        naive_time = cases[naive_index].time_ms
        for c in cases:
            c.speedup = naive_time / c.time_ms if c.time_ms else None
        return cases


def comparison_table(cases: List, title: str = "") -> str:
    """Render a Schedule | Time | Speedup | Arith Intensity table."""
    lines: List[str] = []
    if title:
        lines.append(title)
        lines.append("=" * max(len(title), 10))
    header = f"{'Schedule':<26} | {'Time (ms)':>10} | {'Speedup':>8} | {'Arith Intensity':>15} | Verified"
    lines.append(header)
    lines.append("-" * len(header))
    for c in cases:
        speed = f"{c.speedup:.2f}x" if c.speedup else "  n/a"
        ai = c.arithmetic_intensity
        verified = getattr(c, "verified", None)
        vmark = "ok" if verified else ("-" if verified is None else "FAIL")
        lines.append(
            f"{c.name:<26} | {c.time_ms:>10.2f} | {speed:>8} | {ai:>15.2f} | {vmark}")
    return "\n".join(lines)


def best_case(cases: List):
    """Return the fastest case."""
    return min(cases, key=lambda c: (c.time_ms if c.time_ms else float("inf")))
