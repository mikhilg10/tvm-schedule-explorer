"""Six schedules for C[M,N] = A[M,K] @ B[K,N].

Each schedule builds the transformed loop nest with the TVM-style primitives in
:mod:`explorer.tir_printer`, and pairs it with a numpy kernel whose loop
granularity mirrors that schedule (see :mod:`explorer.benchmarker`).

Schedules
---------
1. naive                       i, j, k loops, no transforms
2. tiled                       cache blocking: split i/j/k by T, reorder
3. vectorized                  tile j, vectorize inner j (SIMD)
4. tiled + vectorized + parallel   parallel outer i, vectorize inner j
5. cache_read / cache_write    explicit staging of A, B, C buffers
6. fully optimized             tiling + vectorize + parallel + cache + unroll
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np

from explorer.schedule_demo import ScheduleCase
from explorer.tir_printer import Axis, LoopNest

T = 32  # cache tile size used throughout


# --------------------------------------------------------------------- kernels
def mm_naive(A, B):
    M, K = A.shape
    N = B.shape[1]
    C = np.zeros((M, N), dtype=A.dtype)
    for i in range(M):
        Ai = A[i]
        for j in range(N):
            C[i, j] = np.dot(Ai, B[:, j])   # scalar inner product, no reuse
    return C


def mm_tiled(A, B, t=T):
    M, K = A.shape
    N = B.shape[1]
    C = np.zeros((M, N), dtype=A.dtype)
    for i0 in range(0, M, t):
        for j0 in range(0, N, t):
            acc = C[i0:i0 + t, j0:j0 + t]          # block of C stays in cache
            for k0 in range(0, K, t):
                acc += A[i0:i0 + t, k0:k0 + t] @ B[k0:k0 + t, j0:j0 + t]
    return C


def mm_vectorized(A, B):
    M = A.shape[0]
    N = B.shape[1]
    C = np.empty((M, N), dtype=A.dtype)
    for i in range(M):
        C[i, :] = A[i, :] @ B                      # inner j vectorized (SIMD/BLAS)
    return C


def _row_block_matmul(C, A, B, i0, t):
    C[i0:i0 + t, :] = A[i0:i0 + t, :] @ B


def mm_tiled_parallel(A, B, t=64, workers=4):
    M = A.shape[0]
    N = B.shape[1]
    C = np.empty((M, N), dtype=A.dtype)
    rows = list(range(0, M, t))
    with ThreadPoolExecutor(max_workers=workers) as ex:   # parallel outer i
        list(ex.map(partial(_row_block_matmul, C, A, B, t=t), rows))
    return C


def mm_cache(A, B, t=64):
    M, K = A.shape
    N = B.shape[1]
    C = np.zeros((M, N), dtype=A.dtype)
    Bc = np.ascontiguousarray(B)                   # cache_read B -> contiguous buf
    for i0 in range(0, M, t):
        Ac = np.ascontiguousarray(A[i0:i0 + t, :])  # cache_read A tile
        local = Ac @ Bc                             # cache_write: accumulate locally
        C[i0:i0 + t, :] = local                     # ...then write back once
    return C


def mm_full(A, B):
    return A @ B                                    # fully fused BLAS gemm


# ------------------------------------------------------------------ loop nests
def _base_nest() -> LoopNest:
    return LoopNest(
        axes=[Axis("i", "M"), Axis("j", "N"), Axis("k", "K", kind="reduce")],
        body="C[i, j] += A[i, k] * B[k, j]",
        name="matmul",
    )


def _naive_nest() -> LoopNest:
    return _base_nest()


def _tiled_nest() -> LoopNest:
    n = _base_nest()
    n.split("i", T).split("j", T).split("k", T)
    n.reorder("i_outer", "j_outer", "k_outer", "i_inner", "j_inner", "k_inner")
    return n


def _vectorized_nest() -> LoopNest:
    n = _base_nest()
    n.split("j", T)
    n.reorder("i", "j_outer", "k", "j_inner")
    n.vectorize("j_inner")
    return n


def _tiled_parallel_nest() -> LoopNest:
    n = _base_nest()
    n.split("i", T).split("j", T).split("k", T)
    n.reorder("i_outer", "j_outer", "k_outer", "i_inner", "j_inner", "k_inner")
    n.parallel("i_outer")
    n.vectorize("j_inner")
    return n


def _cache_nest() -> LoopNest:
    n = _base_nest()
    n.cache_read("A", "shared")
    n.cache_read("B", "shared")
    n.cache_write("C", "local")
    n.split("i", T).split("j", T).split("k", T)
    n.reorder("i_outer", "j_outer", "k_outer", "i_inner", "j_inner", "k_inner")
    n.vectorize("j_inner")
    n.body = "C_local[i, j] += A_shared[i, k] * B_shared[k, j]"
    return n


def _full_nest() -> LoopNest:
    n = _base_nest()
    n.cache_read("A", "shared")
    n.cache_read("B", "shared")
    n.cache_write("C", "local")
    n.split("i", T).split("j", T).split("k", T)
    n.reorder("i_outer", "j_outer", "k_outer", "i_inner", "j_inner", "k_inner")
    n.parallel("i_outer")
    n.vectorize("j_inner")
    n.unroll("k_inner")
    n.body = "C_local[i, j] += A_shared[i, k] * B_shared[k, j]"
    return n


def get_cases(M: int = 256, N: int = 256, K: int = 256):
    """Return the six matmul schedule cases (loop nests are size-independent)."""
    return [
        ScheduleCase(
            "Naive", "Plain i,j,k triple loop, no locality optimization",
            _naive_nest(), mm_naive, tile=1,
            notes="Reloads B's columns for every (i,j); lowest cache reuse."),
        ScheduleCase(
            "Tiled", "Cache blocking: split i,j,k by 32 and reorder so a "
            "32x32 block of A, B, C stays resident in L1",
            _tiled_nest(), mm_tiled, tile=T,
            notes="Raises L1 hit rate; the workhorse transform."),
        ScheduleCase(
            "Vectorized", "Tile j and vectorize the inner j axis so the CPU "
            "processes a SIMD lane of columns per instruction",
            _vectorized_nest(), mm_vectorized, tile=T,
            notes="Uses SIMD units; same AI as tiled, different mechanism."),
        ScheduleCase(
            "Tiled+Vec+Parallel", "Tile i/j/k, run the outer i blocks across "
            "threads, vectorize inner j",
            _tiled_parallel_nest(), mm_tiled_parallel, tile=T,
            notes="Adds multi-core scaling on top of cache+SIMD."),
        ScheduleCase(
            "Cache R/W buffers", "Explicitly stage A and B into shared buffers "
            "and accumulate C in a local buffer, then tile + vectorize",
            _cache_nest(), mm_cache, tile=T,
            notes="Explicit memory-hierarchy control (matters most on GPUs/NPUs)."),
        ScheduleCase(
            "Fully optimized", "Everything: tiling + vectorize + parallel + "
            "cache_read/write + unrolled inner reduction",
            _full_nest(), mm_full, tile=T,
            notes="Collapses to a single fused BLAS gemm -- the target a good "
                  "auto-scheduler converges to."),
    ]
