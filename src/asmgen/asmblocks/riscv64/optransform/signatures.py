# ------------------------------------------------------------------------------
# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# ------------------------------------------------------------------------------
"""
Valid signatures for RISC-V's scalar arithmetic: F and D

The floating-point extensions' arithmetic works on single registers - there is
no lane, no broadcast and no vector operand - so a signature is one data type
on three floating-point registers. Half precision is Zfh's and the 8-bit
formats are storage only: neither is offered here.
"""

from ....registers import asm_data_type as adt
from ...op import operand_role as orl
from ...op import operand_shape as osh
from ...op import operand_type as ot
from ...op import operation_signature as sig
from ...op import optransform_modifier as mod
from ...op import register_type as rt

#: what F and D give: FP64 needs D, FP32 F
FP_DTS = (adt.FP64, adt.FP32)


def make_riscv64_opd3_signatures(*, supports_np: bool = False) -> list[sig]:
    """
    Generate signatures for RISC-V's scalar floating-point arithmetic

    :param supports_np: whether the operation has a negated-product form
                        (fnmsub: c = -(a*b) + c)
    """
    mods = [set()] + ([{mod.NP}] if supports_np else [])

    return [
        sig(
            modifiers=m,
            structural_params={},
            operands={
                'adreg': osh(ot.REGISTER, orl.DATA, rt.FP, dt),
                'bdreg': osh(ot.REGISTER, orl.DATA, rt.FP, dt),
                'cdreg': osh(ot.REGISTER, orl.DATA, rt.FP, dt),
                }
        )
        for dt in FP_DTS
        for m in mods
    ]
