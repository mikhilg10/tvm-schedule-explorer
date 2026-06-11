"""TVM Schedule Explorer — core package.

Exposes the loop-nest IR / printer, the schedule-primitive engine, and the
numpy benchmarker. Everything works with or without a real TVM install; when
TVM is importable the schedule files use it for real `te.create_schedule`
lowering, otherwise the pure-Python simulator below reproduces the same loop
transformations.
"""

from .tir_printer import Axis, LoopNest
from .schedule_demo import HAS_TVM, ScheduleCase, print_case, arithmetic_intensity
from .benchmarker import time_kernel, Benchmarker

__all__ = [
    "Axis",
    "LoopNest",
    "HAS_TVM",
    "ScheduleCase",
    "print_case",
    "arithmetic_intensity",
    "time_kernel",
    "Benchmarker",
]

__version__ = "0.1.0"
