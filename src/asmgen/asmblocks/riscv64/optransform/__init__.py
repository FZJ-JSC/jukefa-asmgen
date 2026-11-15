"""
RISC-V arithmetic: F and D on floating-point registers (fadd, fmul, fmadd),
the general-register operations (add, sub, mul, shift) carried beside them
"""
from .base import riscv64_opd3_base
from .scalar import riscv64_add, riscv64_mul, riscv64_shift, riscv64_sub
from .fadd import riscv64_fadd
from .fmul import riscv64_fmul
from .fma import riscv64_fma

__all__ = [
    "riscv64_opd3_base",
    "riscv64_fadd", "riscv64_fmul", "riscv64_fma",
    "riscv64_add", "riscv64_sub", "riscv64_mul", "riscv64_shift",
]
