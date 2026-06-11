"""Three schedules for y[M] = A[M, K] @ x[K] (matrix-vector product).

GEMV is the textbook *memory-bound* kernel: every element of A is read exactly
once and never reused, so its arithmetic intensity is pinned near 0.5 FLOP/byte
no matter how you schedule it.  Scheduling can remove interpreter/loop overhead
and add SIMD, but it cannot lift GEMV off the memory roofline the way tiling
lifts matmul.  That contrast is the point of including it here.

    1. naive       row-at-a-time dot products
    2. vectorized  single SIMD/BLAS gemv
    3. blocked     tile the rows so x stays hot in cache across a block
"""

from __future__ import annotations

import numpy as np

from explorer.schedule_demo import ScheduleCase
from explorer.tir_printer import Axis, LoopNest


# --------------------------------------------------------------------- kernels
def gemv_naive(A, x):
    M = A.shape[0]
    y = np.empty(M, dtype=A.dtype)
    for i in range(M):
        y[i] = np.dot(A[i], x)          # one Python iteration per output row
    return y


def gemv_vectorized(A, x):
    return A @ x                         # single BLAS gemv call


def gemv_blocked(A, x, t=256):
    M = A.shape[0]
    y = np.empty(M, dtype=A.dtype)
    for i0 in range(0, M, t):            # x reused across the whole row block
        y[i0:i0 + t] = A[i0:i0 + t] @ x
    return y


# ------------------------------------------------------------------ loop nests
def _base_nest() -> LoopNest:
    return LoopNest(
        axes=[Axis("i", "M"), Axis("k", "K", kind="reduce")],
        body="y[i] += A[i, k] * x[k]",
        name="gemv",
    )


def _naive_nest():
    return _base_nest()


def _vectorized_nest():
    n = _base_nest()
    n.vectorize("k")                     # SIMD reduction over k
    return n


def _blocked_nest():
    n = _base_nest()
    n.split("i", 256)
    n.reorder("i_outer", "i_inner", "k")
    n.vectorize("k")
    return n


def get_cases(M=4096, K=4096):
    """Return the three GEMV schedule cases."""
    return [
        ScheduleCase(
            "Naive", "Row-at-a-time dot products in a Python loop",
            _naive_nest(), gemv_naive, tile=1, ai_model="gemv",
            notes="Interpreter overhead per row dominates."),
        ScheduleCase(
            "Vectorized", "Single SIMD/BLAS gemv over the whole matrix",
            _vectorized_nest(), gemv_vectorized, tile=1, ai_model="gemv",
            notes="Removes Python overhead; hits the memory roofline."),
        ScheduleCase(
            "Blocked", "Tile rows so x stays hot in cache across each block",
            _blocked_nest(), gemv_blocked, tile=1, ai_model="gemv",
            notes="AI stays ~0.5 -- GEMV is memory-bound, tiling can't change that."),
    ]
