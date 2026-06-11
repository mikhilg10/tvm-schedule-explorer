"""Four schedules for a 2D convolution Y = conv2d(X, W) (valid, stride 1).

Shapes: X[N, C, H, W], weight[OC, C, KH, KW], output[N, OC, OH, OW].

The ladder mirrors how convolution is actually optimized in practice:
    1. naive          7-deep loop nest, one output pixel at a time
    2. tiled          block the spatial (oh, ow) loops; vectorize a row
    3. vectorized     im2col + matmul (the standard lowering), SIMD inner
    4. fully optimized im2col + a single batched BLAS gemm
"""

from __future__ import annotations

import numpy as np

from explorer.schedule_demo import ScheduleCase
from explorer.tir_printer import Axis, LoopNest


# --------------------------------------------------------------------- kernels
def conv_naive(X, W):
    N, C, H, Wd = X.shape
    OC, _, KH, KW = W.shape
    OH, OW = H - KH + 1, Wd - KW + 1
    Y = np.zeros((N, OC, OH, OW), dtype=X.dtype)
    for n in range(N):
        for oc in range(OC):
            for oh in range(OH):
                for ow in range(OW):
                    patch = X[n, :, oh:oh + KH, ow:ow + KW]
                    Y[n, oc, oh, ow] = np.sum(patch * W[oc])
    return Y


def conv_tiled(X, W):
    """Vectorize each output row: build that row's patches and matmul by W."""
    N, C, H, Wd = X.shape
    OC, _, KH, KW = W.shape
    OH, OW = H - KH + 1, Wd - KW + 1
    Wm = W.reshape(OC, -1).T                      # (C*KH*KW, OC)
    Y = np.zeros((N, OC, OH, OW), dtype=X.dtype)
    for n in range(N):
        for oh in range(OH):
            patches = np.stack(
                [X[n, :, oh:oh + KH, ow:ow + KW].reshape(-1) for ow in range(OW)])
            Y[n, :, oh, :] = (patches @ Wm).T     # (OW, OC) -> (OC, OW)
    return Y


def _im2col(X, KH, KW):
    N, C, H, Wd = X.shape
    OH, OW = H - KH + 1, Wd - KW + 1
    col = np.empty((N, C, KH, KW, OH, OW), dtype=X.dtype)
    for kh in range(KH):
        for kw in range(KW):
            col[:, :, kh, kw, :, :] = X[:, :, kh:kh + OH, kw:kw + OW]
    return col.reshape(N, C * KH * KW, OH * OW)


def conv_im2col(X, W):
    N, C, H, Wd = X.shape
    OC, _, KH, KW = W.shape
    OH, OW = H - KH + 1, Wd - KW + 1
    cols = _im2col(X, KH, KW)                      # (N, C*KH*KW, OH*OW)
    Wm = W.reshape(OC, -1)                         # (OC, C*KH*KW)
    Y = np.empty((N, OC, OH * OW), dtype=X.dtype)
    for n in range(N):
        Y[n] = Wm @ cols[n]
    return Y.reshape(N, OC, OH, OW)


def conv_full(X, W):
    N, C, H, Wd = X.shape
    OC, _, KH, KW = W.shape
    OH, OW = H - KH + 1, Wd - KW + 1
    cols = _im2col(X, KH, KW)
    Wm = W.reshape(OC, -1)
    Y = np.matmul(Wm, cols)                        # broadcast over batch, one gemm
    return Y.reshape(N, OC, OH, OW)


# ------------------------------------------------------------------ loop nests
def _base_nest() -> LoopNest:
    return LoopNest(
        axes=[
            Axis("n", "N"), Axis("oc", "OC"), Axis("oh", "OH"), Axis("ow", "OW"),
            Axis("ic", "C", kind="reduce"),
            Axis("kh", "KH", kind="reduce"),
            Axis("kw", "KW", kind="reduce"),
        ],
        body="Y[n,oc,oh,ow] += X[n,ic,oh+kh,ow+kw] * W[oc,ic,kh,kw]",
        name="conv2d",
    )


def _naive_nest():
    return _base_nest()


def _tiled_nest():
    n = _base_nest()
    n.split("oh", 4).split("ow", 4)
    n.reorder("n", "oc", "oh_outer", "ow_outer", "oh_inner", "ow_inner",
              "ic", "kh", "kw")
    n.vectorize("ow_inner")
    return n


def _vectorized_nest():
    n = _base_nest()
    # im2col view: fold the reduction (ic,kh,kw) into one axis, vectorize ow.
    n.fuse("kh", "kw")
    n.reorder("n", "oc", "oh", "ic", "kh_kw_fused", "ow")
    n.vectorize("ow")
    n.body = "Y[n,oc,oh,ow] += Xcol[n, (ic*KH*KW + kh_kw_fused), oh*OW+ow] * Wmat[oc, ...]"
    return n


def _full_nest():
    n = _base_nest()
    n.cache_read("X", "shared")
    n.cache_read("W", "shared")
    n.cache_write("Y", "local")
    # im2col -> gemm: fuse spatial into one axis, reduction into one axis.
    n.fuse("oh", "ow")
    n.fuse("kh", "kw")
    n.parallel("oc")
    n.vectorize("oh_ow_fused")
    n.unroll("kh_kw_fused")
    n.body = "Y_local[n,oc,p] += Xcol_shared[n, kred, p] * Wmat_shared[oc, kred]"
    return n


def get_cases(N=1, C=3, H=34, Wd=34, OC=16, KH=3, KW=3):
    """Return the four conv2d schedule cases."""
    return [
        ScheduleCase(
            "Naive", "7-deep loop nest, one output pixel at a time",
            _naive_nest(), conv_naive, tile=1, ai_model="conv",
            notes="No reuse of input patches or weights across pixels."),
        ScheduleCase(
            "Tiled+Vec rows", "Block the spatial loops and vectorize an output "
            "row against the (flattened) weight matrix",
            _tiled_nest(), conv_tiled, tile=8, ai_model="conv",
            notes="Reuses the weight matrix across a row of outputs."),
        ScheduleCase(
            "im2col + matmul", "Lower the convolution to im2col + GEMM and "
            "vectorize the inner spatial axis",
            _vectorized_nest(), conv_im2col, tile=8, ai_model="conv",
            notes="The standard CPU/GPU lowering; turns conv into a matmul."),
        ScheduleCase(
            "Fully optimized", "im2col + a single batched BLAS gemm with "
            "cache staging, parallel OC, vectorized spatial, unrolled reduction",
            _full_nest(), conv_full, tile=16, ai_model="conv",
            notes="One dense gemm -- what a library kernel (cuDNN/oneDNN) does."),
    ]
