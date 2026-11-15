# ------------------------------------------------------------------------------
# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# ------------------------------------------------------------------------------
"""
RISC-V floating-point add: fadd.d, fadd.s
"""

from ....registers import asm_data_type as adt
from ...op import operand_modifier as opd_mod
from ...op import optransform_modifier as mod
from .scalar import riscv64_add as riscv64_gp_add
from .base import riscv64_opd3_base
from .signatures import FP_DTS

class riscv64_fadd(riscv64_opd3_base):
    """
    rd = rs1 + rs2 in a floating-point register; a general register's add
    (add, addi, shNadd) where the destination is one
    """
    scalar_class = riscv64_gp_add
    inst_base = "fadd"

    def diagnose_failure(self,
                         modifiers: set[mod],
                         operand_modifiers: dict[str,set[opd_mod]],
                         kwargs: dict,
                         dts: dict[str,adt]):
        super().diagnose_failure(modifiers, operand_modifiers, kwargs, dts)
        if mod.NP in modifiers and all(dt is None or dt in FP_DTS for dt in dts.values()):
            raise ValueError("RISC-V fadd has no negated form (negate the operand instead)")
