# ------------------------------------------------------------------------------
# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# ------------------------------------------------------------------------------
"""
RISC-V scalar opd3 base case: F and D arithmetic on floating-point registers

The same object serves the general-register arithmetic the code generator
needs (loop counters, address walks, immediates): its `scalar_class`'s
signatures are offered beside the floating-point ones and a call whose
destination is a general register goes to it, as NEON's and SVE's opd3
operations carry AArch64's.
"""

from collections.abc import Callable
from typing import Any

from ....registers import adt_is_float, asm_data_type as adt
from ....registers import data_reg, greg_base
from ...op import operand_modifier as opd_mod
from ...op import optransform, optransform_modifier as mod
from ...op.scalar import scalar_operands
from ..types import FCDT_SUFFIXES
from .signatures import FP_DTS, make_riscv64_opd3_signatures


class riscv64_opd3_base(optransform):
    """
    RISC-V scalar arithmetic on floating-point registers, with the general
    register arithmetic carried beside it
    """
    #: the base ISA's operation for general registers (add, mul, shift): a
    #: member whose signatures are offered too and to which calls with them go
    scalar_class = None
    #: the mnemonic's base - fadd, fmul, fmadd
    inst_base = "invalid"
    #: whether the instruction's destination is also its last source (FMA)
    accumulates = False

    def __init__(self, asmwrap: Callable[[str], str]):
        self.asmwrap = asmwrap
        self.signatures = make_riscv64_opd3_signatures(supports_np=self.supports_np())
        self.scalar_op: optransform | None = self.scalar_class(asmwrap=asmwrap) \
            if self.scalar_class else None

    def supports_np(self) -> bool:
        """Whether the operation has a negated-product form (FNMSUB)"""
        return False

    def all_signatures(self) -> list:
        return [*self.signatures,
                *(self.scalar_op.all_signatures() if self.scalar_op else [])]

    def diagnose_failure(self,
                         modifiers: set[mod],
                         operand_modifiers: dict[str,set[opd_mod]],
                         kwargs: dict[str,Any],
                         dts: dict[str,adt]):
        typed = [dt for dt in dts.values() if dt is not None]
        if any(not adt_is_float(dt) for dt in typed):
            if self.scalar_op is not None:
                # a general register's call: the base ISA's operation names the fault
                return self.scalar_op.diagnose_failure(modifiers, operand_modifiers, kwargs, dts)
            raise ValueError(
                f"{type(self).__name__} takes floating-point registers only: "
                f"RISC-V has no general-register {self.inst_base}")
        for dt in typed:
            if dt in FP_DTS:
                continue
            hint = " (half precision needs Zfh)" if adt.HALF == dt else ""
            raise ValueError(
                f"{type(self).__name__} has no {dt.name} form: RISC-V's F and D "
                f"extensions cover {', '.join(d.name for d in FP_DTS)}{hint}")

    def mnemonic(self, modifiers: set[mod]) -> str:
        """The instruction for a call: NP is the negated product's (FMA's)"""
        _ = modifiers # explicitly unused: no base instruction reads them
        return self.inst_base

    def build_operands(self, *,
                       adreg: data_reg, bdreg: data_reg, cdreg: data_reg,
                       **_) -> tuple[str,str,str]:
        """
        The three operands as the instruction names them: rd, rs1, rs2 - an
        accumulating instruction naming its destination again as its addend
        """
        return (f"{adreg}", f"{bdreg}", f"{cdreg}")

    def implementation(self, *,
                       adreg: data_reg, bdreg: data_reg = None, cdreg: data_reg,
                       a_dt: adt, b_dt: adt = None, c_dt: adt = None,
                       modifiers: set[mod] = None,
                       operand_modifiers: dict[str,set[opd_mod]] = None,
                       **kwargs) -> str:
        # general registers: the base ISA's arithmetic, not the FP one
        if self.scalar_op is not None and isinstance(cdreg, greg_base):
            # pylint: disable-next=not-callable
            return self.scalar_op(adreg=adreg, bdreg=bdreg, cdreg=cdreg,
                                  a_dt=a_dt, b_dt=b_dt, c_dt=c_dt,
                                  modifiers=modifiers,
                                  operand_modifiers=operand_modifiers,
                                  **scalar_operands(kwargs))
        modifiers = modifiers or set()

        a, b, c = self.build_operands(adreg=adreg, bdreg=bdreg, cdreg=cdreg,
                                      a_dt=a_dt, b_dt=b_dt, c_dt=c_dt,
                                      modifiers=modifiers)
        inst = f"{self.mnemonic(modifiers)}.{FCDT_SUFFIXES[a_dt]}"
        # rd, rs1, rs2 and, where the instruction accumulates into rd, rd again
        operands = f"{c},{a},{b},{c}" if self.accumulates else f"{c},{a},{b}"
        return self.asmwrap(f"{inst} {operands}")
