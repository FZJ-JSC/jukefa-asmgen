# ------------------------------------------------------------------------------
# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# ------------------------------------------------------------------------------
"""
Contains the base class for riscv64 opd3 tests: F and D arithmetic on
floating-point registers, and the general-register operations beside it
"""
import unittest

from asmgen.asmblocks.riscv64 import riscv64
from asmgen.registers import asm_data_type as adt


class test_riscv64_opd3_base(unittest.TestCase):
    """Base setup for riscv64 opd3 tests"""
    def setUp(self):
        self.gen = riscv64()
        self.gen.set_output_inline(yesno=False)
        self.gen.set_features([])

        # floating-point registers: A, B and the accumulator
        self.f0 = self.gen.freg(0, dt=adt.FP64)
        self.f1 = self.gen.freg(1, dt=adt.FP64)
        self.f2 = self.gen.freg(2, dt=adt.FP64)

        # general registers, for the arithmetic carried beside the FP one
        self.x1 = self.gen.greg(1)
        self.x2 = self.gen.greg(2)
        self.x3 = self.gen.greg(3)

    def fp(self, op, dt):
        """The call an operation makes on three floating-point registers"""
        return op(adreg=self.f0, bdreg=self.f1, cdreg=self.f2,
                  a_dt=dt, b_dt=dt, c_dt=dt)

    def gp(self, op, **kwargs):
        """The call an operation makes on general registers, UINT64"""
        call = dict(adreg=self.x1, bdreg=self.x2, cdreg=self.x3,
                    a_dt=adt.UINT64, b_dt=adt.UINT64, c_dt=adt.UINT64)
        call.update(kwargs)
        return op(**call)
