"""A tiny TIR-like loop-nest IR and pretty printer.

This is the "simulator" half of the project: it models the loop nest of a
compute op as an ordered list of :class:`Axis` objects plus a body statement,
and implements the same schedule primitives that TVM exposes
(``split``, ``reorder``, ``fuse``, ``vectorize``, ``parallel``, ``unroll``,
``cache_read``, ``cache_write``).  Applying a primitive mutates the loop nest
exactly the way TVM's ``te`` schedule would, so printing the nest before and
after a primitive shows the transformation a real TVM schedule performs.

Extents are kept as *strings* (e.g. ``"M"``, ``"M//32"``, ``"32"``) so the
printed nest reads like the symbolic TIR you would see from ``tvm.lower``.
"""

from __future__ import annotations

from typing import List, Optional


class Axis:
    """One loop axis in the nest.

    ``annotation`` mirrors a TVM loop annotation: ``"vectorized (SIMD)"``,
    ``"parallel (multi-thread)"`` or ``"unrolled"``.  ``kind`` is ``"spatial"``
    or ``"reduce"`` purely for display.
    """

    def __init__(self, name: str, extent: str, kind: str = "spatial",
                 annotation: Optional[str] = None):
        self.name = name
        self.extent = str(extent)
        self.kind = kind
        self.annotation = annotation

    def clone(self) -> "Axis":
        return Axis(self.name, self.extent, self.kind, self.annotation)


class LoopNest:
    """An ordered loop nest with a body statement.

    The class implements TVM-style schedule primitives that transform the nest
    in place.  Each primitive also appends a human-readable entry to
    :attr:`transforms` so a caller can print the exact sequence applied.
    """

    def __init__(self, axes: List[Axis], body: str, name: str = "compute"):
        self.axes: List[Axis] = [a.clone() for a in axes]
        self.body = body
        self.name = name
        self.transforms: List[str] = []
        self.reconstructions: List[str] = []   # e.g. "i = i_outer*32 + i_inner"
        self.buffers: List[str] = []            # cache_read / cache_write decls

    # ------------------------------------------------------------------ utils
    def _index(self, axis_name: str) -> int:
        for idx, ax in enumerate(self.axes):
            if ax.name == axis_name:
                return idx
        raise KeyError(f"no loop axis named {axis_name!r}; have "
                       f"{[a.name for a in self.axes]}")

    def _add_reconstruction(self, original: str, expr: str) -> None:
        line = f"{original} = {expr}"
        if line not in self.reconstructions:
            self.reconstructions.append(line)

    # ------------------------------------------------------------- primitives
    def split(self, axis_name: str, factor: int) -> "LoopNest":
        """Split ``axis_name`` into ``(<axis>_outer, <axis>_inner)`` by ``factor``."""
        idx = self._index(axis_name)
        ax = self.axes[idx]
        outer = Axis(f"{axis_name}_outer", f"{ax.extent}//{factor}", ax.kind)
        inner = Axis(f"{axis_name}_inner", f"{factor}", ax.kind)
        self.axes[idx:idx + 1] = [outer, inner]
        # The original index var is rebuilt from the two new axes.
        self._add_reconstruction(axis_name, f"{outer.name}*{factor} + {inner.name}")
        self.transforms.append(f"split({axis_name}, factor={factor})")
        return self

    def reorder(self, *order: str) -> "LoopNest":
        """Reorder the named axes into the given order (other axes stay put)."""
        positions = sorted(self._index(n) for n in order)
        wanted = [self.axes[self._index(n)] for n in order]
        for pos, ax in zip(positions, wanted):
            self.axes[pos] = ax
        self.transforms.append("reorder(" + ", ".join(order) + ")")
        return self

    def fuse(self, outer_name: str, inner_name: str) -> "LoopNest":
        """Fuse two adjacent axes into a single ``<a>_<b>_fused`` axis."""
        i = self._index(outer_name)
        j = self._index(inner_name)
        if j != i + 1:
            raise ValueError("fuse requires adjacent axes "
                             f"({outer_name!r}, {inner_name!r})")
        a, b = self.axes[i], self.axes[j]
        fused = Axis(f"{a.name}_{b.name}_fused", f"{a.extent}*{b.extent}", a.kind)
        self.axes[i:j + 1] = [fused]
        self._add_reconstruction(a.name, f"{fused.name} // ({b.extent})")
        self._add_reconstruction(b.name, f"{fused.name} % ({b.extent})")
        self.transforms.append(f"fuse({outer_name}, {inner_name})")
        return self

    def _annotate(self, axis_name: str, annotation: str, prim: str) -> "LoopNest":
        self.axes[self._index(axis_name)].annotation = annotation
        self.transforms.append(f"{prim}({axis_name})")
        return self

    def vectorize(self, axis_name: str) -> "LoopNest":
        return self._annotate(axis_name, "vectorized (SIMD)", "vectorize")

    def parallel(self, axis_name: str) -> "LoopNest":
        return self._annotate(axis_name, "parallel (multi-thread)", "parallel")

    def unroll(self, axis_name: str) -> "LoopNest":
        return self._annotate(axis_name, "unrolled", "unroll")

    def cache_read(self, tensor: str, scope: str = "shared") -> "LoopNest":
        buf = f"{tensor}_{scope}"
        self.buffers.append(
            f"{buf} = cache_read({tensor}, scope='{scope}')"
            f"   # stage {tensor} tile into {scope} (fast) memory")
        self.transforms.append(f"cache_read({tensor}, '{scope}')")
        return self

    def cache_write(self, tensor: str, scope: str = "local") -> "LoopNest":
        buf = f"{tensor}_{scope}"
        self.buffers.append(
            f"{buf} = cache_write({tensor}, scope='{scope}')"
            f"   # accumulate {tensor} in {scope} (register/cache), write back once")
        self.transforms.append(f"cache_write({tensor}, '{scope}')")
        return self

    # ----------------------------------------------------------------- render
    def render(self, indent: str = "  ") -> str:
        lines: List[str] = []
        for decl in self.buffers:
            lines.append(decl)
        if self.buffers:
            lines.append("")
        depth = 0
        for ax in self.axes:
            note = f"   # {ax.annotation}" if ax.annotation else ""
            if ax.kind == "reduce" and not ax.annotation:
                note = "   # reduction axis"
            lines.append(f"{indent * depth}for {ax.name} in range({ax.extent}):{note}")
            depth += 1
        for rec in self.reconstructions:
            lines.append(f"{indent * depth}{rec}")
        lines.append(f"{indent * depth}{self.body}")
        return "\n".join(lines)

    def transform_summary(self) -> str:
        return "; ".join(self.transforms) if self.transforms else "(none -- naive)"
