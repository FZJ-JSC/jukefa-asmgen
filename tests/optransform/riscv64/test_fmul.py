# ------------------------------------------------------------------------------
# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# ------------------------------------------------------------------------------
"""
Tests riscv64 floating-point multiply (fmul.d, fmul.s) and the general
register's mul carried beside it
"""

from asmgen.asmblocks.op import optransform_modifier as mod
from asmgen.registers import asm_data_type as adt

from .test_riscv64_opd3 import test_riscv64_opd3_base


class test_riscv64_fmul(test_riscv64_opd3_base):
    """
    Testsuite for riscv64's fmul
    """

    def test_standard_fmul(self):
        """
        F and D, on three floating-point registers
        """
        cases = [
            (adt.FP64, "fmul.d f2,f0,f1\n"),
            (adt.FP32, "fmul.s f2,f0,f1\n"),
        ]
        for dt, expected in cases:
            with self.subTest(dt=dt.name):
                self.assertEqual(expected, self.fp(self.gen.mul, dt))

    def test_general_register_mul(self):
        """
        The general register's mul (M), no immediate form
        """
        self.assertEqual("mul t3,t1,t2\n", self.gp(self.gen.mul))
        self.assertIsNone(self.gen.mul.fits(adreg=self.x1, bimm=4, cdreg=self.x3,
                                            a_dt=adt.UINT64, c_dt=adt.UINT64))

    def test_invalid_configurations(self):
        """
        Half precision is Zfh's; a multiply has no negated form
        """
        with self.subTest(error="half precision"):
            with self.assertRaisesRegex(ValueError, "has no HALF form.*needs Zfh"):
                self.fp(self.gen.mul, adt.HALF)
        with self.subTest(error="negated form"):
            with self.assertRaisesRegex(ValueError, "fmul has no negated form"):
                self.gen.mul(adreg=self.f0, bdreg=self.f1, cdreg=self.f2,
                             a_dt=adt.FP64, b_dt=adt.FP64, c_dt=adt.FP64,
                             modifiers={mod.NP})
