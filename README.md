# TVM Schedule Explorer

Demonstrates **TVM schedule primitives** and their effect on loop-nest
structure and performance for common ML operators (matmul, conv2d, GEMV).

For every schedule the tool prints the **transformed loop nest** (the TIR you
would get from applying the primitives), the **measured runtime**, the
**speedup vs the naive schedule**, and an **arithmetic-intensity** estimate so
you can reason about the roofline.

It runs in two modes, auto-detected at import:

* **Real TVM** — if `tvm` is importable, the schedule modules use it for
  genuine `te.compute` / `te.create_schedule` lowering.
* **numpy simulation** (default when TVM has no wheel for your platform) — a
  small pure-Python **TIR simulator** reproduces the exact loop transformations
  each primitive performs, and timings come from numpy reference kernels whose
  loop granularity mirrors each schedule (naive = element/row Python loops,
  tiled = blocked numpy matmuls, fully optimized = a single fused BLAS call).
  Every kernel is checked against a reference output, so the `Verified` column
  confirms the numbers are honest.

## Schedules demonstrated

**Matmul** (6): naive → tiled → vectorized → tiled+vectorized+parallel →
cache_read/write → fully optimized

**Conv2d** (4): naive → tiled+vectorized rows → im2col+matmul → fully optimized

**GEMV** (3): naive → vectorized → blocked

## Schedule primitives covered

`split`, `reorder`, `fuse`, `vectorize`, `parallel`, `unroll`, `cache_read`,
`cache_write` (and `compute_at`-style staging via the cache buffers).

## Project layout

```
tvm-schedule-explorer/
├── explorer/
│   ├── tir_printer.py     # loop-nest IR + schedule-primitive engine + printer
│   ├── schedule_demo.py   # ScheduleCase model, printing, arithmetic-intensity model
│   └── benchmarker.py     # timing, verification, comparison tables
├── schedules/
│   ├── matmul_schedules.py
│   ├── conv2d_schedules.py
│   └── gemv_schedules.py
├── examples/
│   └── compare_all.py     # run everything, print tables + winner + compiler choice
└── README.md
```

## Run

```bash
pip install apache-tvm numpy   # apache-tvm is optional; numpy is all you need
python examples/compare_all.py            # full run (matmul/conv2d/gemv @ 256/34/4096)
python examples/compare_all.py --quick    # smaller sizes, fast smoke run
python examples/compare_all.py --no-nests # tables only, skip the loop nests
```

## Example output (numpy-simulation backend)

```
MATMUL  C[256,256] = A[256,256] @ B[256,256] -- comparison
Schedule                   |  Time (ms) |  Speedup | Arith Intensity | Verified
-------------------------------------------------------------------------------
Naive                      |      28.91 |    1.00x |            0.08 | ok
Tiled                      |       0.76 |   38.15x |            2.67 | ok
Vectorized                 |      18.29 |    1.58x |            2.67 | ok
Tiled+Vec+Parallel         |       1.05 |   27.43x |            2.67 | ok
Cache R/W buffers          |       0.45 |   63.72x |            2.67 | ok
Fully optimized            |       0.22 |  130.39x |            2.67 | ok
```

(Absolute times depend on your CPU/BLAS; the *relative* ladder is the point.)

## How the loop nest is transformed

`split` an axis, `reorder` for locality, `vectorize`/`parallel`/`unroll` to
annotate, `cache_read`/`cache_write` to stage operands. For example the **Tiled**
matmul schedule turns

```
for i in range(M):
  for j in range(N):
    for k in range(K):          # reduction axis
      C[i, j] += A[i, k] * B[k, j]
```

into

```
for i_outer in range(M//32):
  for j_outer in range(N//32):
    for k_outer in range(K//32):       # reduction axis
      for i_inner in range(32):
        for j_inner in range(32):
          for k_inner in range(32):    # reduction axis
            i = i_outer*32 + i_inner
            j = j_outer*32 + j_inner
            k = k_outer*32 + k_inner
            C[i, j] += A[i, k] * B[k, j]
```

## Arithmetic-intensity model

We use the standard blocked-GEMM roofline result. For a square cache tile of
size `T`, each of the three float32 operands (A, B, C) is loaded once and reused
for `T` useful multiply-adds, so `T` FLOPs amortize `3 × 4 = 12` bytes:

```
AI(T) = T / 12   FLOP / byte
```

This reproduces the canonical numbers: naive (`T=1`) ≈ 0.08, tiled by 32 ≈ 2.67.
GEMV is pinned near **0.5** because its matrix is streamed once with **no reuse**
— it is memory-bound, so tiling cannot raise its arithmetic intensity. That
contrast (compute-bound matmul/conv vs memory-bound GEMV) is one of the lessons
the tool is built to show.

## What an auto-scheduler does

TVM's auto-schedulers (**Ansor**, **MetaSchedule**) search the space of these
exact primitives automatically and converge toward the "fully optimized"
schedule. This tool composes them by hand so you can see *what* the search is
searching over and *why* each transform helps.
