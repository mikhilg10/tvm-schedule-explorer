"""Schedule case model + pretty printing, and the arithmetic-intensity model.

A :class:`ScheduleCase` bundles everything we want to show for one schedule:
the human description, the loop nest (built with the primitives in
:mod:`explorer.tir_printer`), the numpy kernel used to actually time it, and a
``tile`` factor that drives the arithmetic-intensity estimate.

Arithmetic-intensity model
---------------------------
We use the classic blocked-GEMM roofline result.  For a square cache tile of
size ``T`` each of the three operands (A, B, C — float32, 4 bytes) is brought
in once and then reused for ``T`` useful multiply-adds before being evicted.
So ``T`` useful FLOPs amortize ``3 * 4 = 12`` bytes of DRAM traffic:

    AI(T) = T / 12   FLOP per byte

This reproduces the canonical teaching numbers: naive (``T = 1``) -> 0.08,
tiled by 32 (``T = 32``) -> 2.67.  GEMV is handled specially because its weight
matrix has no reuse, so it stays memory-bound regardless of tiling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from .tir_printer import LoopNest

# Detect a real TVM install once, at import time.  The schedule modules use
# this to switch between real `te.create_schedule` lowering and the simulator.
try:  # pragma: no cover - depends on environment
    import tvm  # noqa: F401
    HAS_TVM = True
    TVM_VERSION = getattr(tvm, "__version__", "unknown")
except Exception:  # ImportError or a broken install
    HAS_TVM = False
    TVM_VERSION = None


def arithmetic_intensity(tile: int, model: str = "matmul") -> float:
    """Estimated arithmetic intensity (FLOP/byte) for a given cache tile.

    ``model`` selects the traffic model: ``"matmul"``/``"conv"`` use the blocked
    ``T / 12`` reuse model; ``"gemv"`` is pinned to ~0.5 because the matrix is
    streamed once with no reuse (memory-bound), so tiling cannot raise it.
    """
    if model == "gemv":
        return 0.5
    return round(tile / 12.0, 2)


@dataclass
class ScheduleCase:
    """One schedule variant of an operator."""

    name: str
    description: str
    loop_nest: LoopNest
    kernel: Callable          # callable(*operands) -> np.ndarray result
    tile: int = 1             # cache tile factor feeding the AI model
    ai_model: str = "matmul"
    notes: str = ""
    # Filled in by the benchmarker after timing.
    time_ms: Optional[float] = field(default=None)
    speedup: Optional[float] = field(default=None)

    @property
    def arithmetic_intensity(self) -> float:
        return arithmetic_intensity(self.tile, self.ai_model)


def print_case(case: ScheduleCase, show_speedup: bool = True) -> None:
    """Pretty-print a single schedule case (name, transform, loop nest, metrics)."""
    print(f"=== SCHEDULE: {case.name} ===")
    print(f"What it does: {case.description}")
    print(f"Transform: {case.loop_nest.transform_summary()}")
    print()
    print("Loop nest:")
    print(case.loop_nest.render())
    print()
    if show_speedup and case.time_ms is not None:
        speed = f"{case.speedup:.2f}x" if case.speedup else "n/a"
        print(f"Time: {case.time_ms:.2f} ms   |   Speedup vs naive: {speed}")
    ai = case.arithmetic_intensity
    print(f"Arithmetic intensity: ~{ai:.2f} FLOP/byte "
          f"(cache tile = {case.tile})")
    if case.notes:
        print(f"Note: {case.notes}")
    print()
