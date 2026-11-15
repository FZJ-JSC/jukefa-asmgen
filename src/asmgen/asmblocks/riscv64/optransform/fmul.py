# ------------------------------------------------------------------------------
# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# ------------------------------------------------------------------------------
"""
RISC-V floating-point multiply: fmul.d, fmul.s
"""

from ....registers import asm_data_type as adt
from ...op import operand_modifier as opd_mod
from ...op import optransform_modifier as mod
from .scalar import riscv64_mul as riscv64_gp_mul
from .base import riscv64_opd3_base
from .signatures import FP_DTS


class riscv64_fmul(riscv64_opd3_base):
    """
    rd = rs1 * rs2 in a floating-point register; the general register's mul
    where the destination is one
    """
    scalar_class = riscv64_gp_mul
    inst_base = "fmul"

    def diagnose_failure(self,
                         modifiers: set[mod],
                         operand_modifiers: dict[str,set[opd_mod]],
                         kwargs: dict,
                         dts: dict[str,adt]):
        super().diagnose_failure(modifiers, operand_modifiers, kwargs, dts)
        if mod.NP in modifiers and all(dt is None or dt in FP_DTS for dt in dts.values()):
            raise ValueError("RISC-V fmul has no negated form (fnmsub's is the FMA's)")
