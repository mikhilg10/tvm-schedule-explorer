"""Run every schedule for matmul, conv2d and GEMV, then print comparison tables.

Usage:
    python examples/compare_all.py            # full run (default sizes)
    python examples/compare_all.py --quick    # smaller sizes / fewer repeats

For each operator it prints:
  * the BEFORE/AFTER loop nests for every schedule,
  * a Schedule | Time | Speedup | Arith Intensity table,
  * which schedule wins and why,
  * what an auto-scheduler (TVM Ansor / MetaSchedule) would pick automatically.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# Make output render on legacy Windows consoles (cp1252) as well as utf-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Allow running as `python examples/compare_all.py` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from explorer.schedule_demo import HAS_TVM, TVM_VERSION, print_case  # noqa: E402
from explorer.benchmarker import Benchmarker, comparison_table, best_case  # noqa: E402
from schedules import matmul_schedules, conv2d_schedules, gemv_schedules  # noqa: E402


def banner(text: str) -> None:
    print()
    print("#" * 72)
    print("# " + text)
    print("#" * 72)
    print()


def run_operator(title, cases, operands, reference, compiler_choice,
                 win_reason, show_nests=True):
    banner(title)
    if show_nests:
        for c in cases:
            print_case(c, show_speedup=False)
    bench = Benchmarker(operands, repeats=5)
    bench.run(cases, reference=reference, naive_index=0)
    print(comparison_table(cases, title=f"{title} -- comparison"))
    print()
    winner = best_case(cases)
    print(f">> Winner: {winner.name}  "
          f"({winner.speedup:.1f}x faster than naive)")
    print(f"   Why: {win_reason}")
    print(f"   Auto-scheduler would pick: {compiler_choice}")
    print()
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="smaller problem sizes for a fast smoke run")
    parser.add_argument("--no-nests", action="store_true",
                        help="skip printing the loop nests, just show tables")
    args = parser.parse_args()

    print("TVM Schedule Explorer -- comparing schedule primitives")
    if HAS_TVM:
        print(f"Backend: real TVM {TVM_VERSION} (te.create_schedule + lowering)")
    else:
        print("Backend: numpy simulation (TVM not installed) -- loop nests are "
              "modeled by the\n         pure-Python TIR simulator; timings come "
              "from numpy reference kernels\n         whose granularity mirrors "
              "each schedule.")
    rng = np.random.default_rng(0)
    show = not args.no_nests

    # ---------------------------------------------------------------- matmul
    M = N = K = 128 if args.quick else 256
    A = rng.standard_normal((M, K), dtype=np.float32)
    B = rng.standard_normal((K, N), dtype=np.float32)
    ref_mm = A @ B
    run_operator(
        f"MATMUL  C[{M},{N}] = A[{M},{K}] @ B[{K},{N}]",
        matmul_schedules.get_cases(M, N, K), (A, B), ref_mm,
        compiler_choice="tiling + register blocking + vectorize + parallel "
                        "(converges to the 'Fully optimized' schedule)",
        win_reason="cache blocking + SIMD + multi-core keep the FPUs fed; a "
                   "single fused gemm has the most contiguous work and the "
                   "fewest interpreter/loop boundaries.",
        show_nests=show)

    # ---------------------------------------------------------------- conv2d
    if args.quick:
        Cin, Hh, OCh = 3, 18, 8
    else:
        Cin, Hh, OCh = 3, 34, 16
    X = rng.standard_normal((1, Cin, Hh, Hh), dtype=np.float32)
    Wt = rng.standard_normal((OCh, Cin, 3, 3), dtype=np.float32)
    ref_conv = conv2d_schedules.conv_full(X, Wt)
    run_operator(
        f"CONV2D  X[1,{Cin},{Hh},{Hh}] * W[{OCh},{Cin},3,3]",
        conv2d_schedules.get_cases(N=1, C=Cin, H=Hh, Wd=Hh, OC=OCh, KH=3, KW=3),
        (X, Wt), ref_conv,
        compiler_choice="im2col/implicit-GEMM lowering + tiling + vectorize "
                        "(the 'Fully optimized' schedule)",
        win_reason="lowering conv to a dense GEMM unlocks all the matmul "
                   "optimizations (blocking, SIMD, BLAS) and amortizes weight "
                   "reuse across every output pixel.",
        show_nests=show)

    # ------------------------------------------------------------------ gemv
    Mg = Kg = 2048 if args.quick else 4096
    Ag = rng.standard_normal((Mg, Kg), dtype=np.float32)
    xg = rng.standard_normal(Kg, dtype=np.float32)
    ref_gemv = Ag @ xg
    run_operator(
        f"GEMV    y[{Mg}] = A[{Mg},{Kg}] @ x[{Kg}]",
        gemv_schedules.get_cases(Mg, Kg), (Ag, xg), ref_gemv,
        compiler_choice="vectorize + parallel only -- no point tiling for reuse",
        win_reason="GEMV is memory-bound (AI ~0.5): every matrix element is "
                   "read once, so removing Python overhead and using SIMD/BLAS "
                   "is all that helps -- tiling for cache reuse buys nothing.",
        show_nests=show)

    # ----------------------------------------------------------------- recap
    banner("TAKEAWAYS")
    print("* Matmul & conv2d are compute-bound: tiling raises arithmetic "
          "intensity from")
    print("  ~0.08 to ~2.67 FLOP/byte, moving the kernel off the memory "
          "roofline. Big wins.")
    print("* GEMV is memory-bound: scheduling removes overhead but AI stays "
          "~0.5. Small wins.")
    print("* The 'fully optimized' schedule is what TVM's auto-schedulers "
          "(Ansor / MetaSchedule)")
    print("  search toward automatically -- this tool shows the primitives they "
          "compose by hand.")
    print()


if __name__ == "__main__":
    main()
