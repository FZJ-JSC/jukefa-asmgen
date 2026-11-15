# ------------------------------------------------------------------------------
# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# ------------------------------------------------------------------------------
"""
RISC-V fused multiply-add: fmadd.d, fmadd.s and the negated product's
fnmsub.d, fnmsub.s

The instruction names its destination twice - rd is its addend - so c = a*b + c
is one instruction: F and D have the four-operand form and the three-operand
one with rd = rs3, of which this writes the explicit four.
"""

from ....registers import asm_data_type as adt
from ...op import operand_modifier as opd_mod
from ...op import optransform_modifier as mod
from .base import riscv64_opd3_base


class riscv64_fma(riscv64_opd3_base):
    """
    rd = rs1 * rs2 + rd; NP is fnmsub's -(rs1 * rs2) + rd
    """
    #: no general-register FMA: a call with one is a mistake, not a form
    scalar_class = None
    inst_base = "fmadd"
    accumulates = True

    def supports_np(self) -> bool:
        # c = -(a*b) + c is fnmsub's
        return True

    def mnemonic(self, modifiers: set[mod]) -> str:
        return "fnmsub" if mod.NP in modifiers else self.inst_base

    def diagnose_failure(self,
                         modifiers: set[mod],
                         operand_modifiers: dict[str,set[opd_mod]],
                         kwargs: dict,
                         dts: dict[str,adt]):
        super().diagnose_failure(modifiers, operand_modifiers, kwargs, dts)
        if mod.NA in modifiers or mod.NX in modifiers:
            raise ValueError("RISC-V fma negates the product only (NP, fnmsub)")
        if mod.MULC in modifiers:
            raise ValueError("RISC-V fma has no multiplicand-in-C form")
