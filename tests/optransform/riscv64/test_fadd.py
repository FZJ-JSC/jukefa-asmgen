# ------------------------------------------------------------------------------
# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# ------------------------------------------------------------------------------
"""
Tests riscv64 floating-point add (fadd.d, fadd.s) and the general register's
add carried beside it
"""

from asmgen.asmblocks.op import operand_modifier as opd_mod
from asmgen.asmblocks.op import optransform_modifier as mod
from asmgen.registers import asm_data_type as adt

from .test_riscv64_opd3 import test_riscv64_opd3_base


class test_riscv64_fadd(test_riscv64_opd3_base):
    """
    Testsuite for riscv64's fadd
    """

    def test_standard_fadd(self):
        """
        F and D, on three floating-point registers
        """
        cases = [
            (adt.FP64, "fadd.d f2,f0,f1\n"),
            (adt.FP32, "fadd.s f2,f0,f1\n"),
        ]
        for dt, expected in cases:
            with self.subTest(dt=dt.name):
                self.assertEqual(expected, self.fp(self.gen.add, dt))

    def test_general_registers(self):
        """
        The same operation serves the code generator's general-register
        arithmetic: add, addi and - with Zba on - shNadd
        """
        self.assertEqual("add t3,t1,t2\n", self.gp(self.gen.add))
        self.assertEqual("add t3,t1,16\n",
                         self.gen.add(adreg=self.x1, bimm=16, cdreg=self.x3,
                                      a_dt=adt.UINT64, c_dt=adt.UINT64))
        self.assertEqual("add t3,t1,-2048\n",
                         self.gen.add(adreg=self.x1, bimm=-2048, cdreg=self.x3,
                                      a_dt=adt.UINT64, c_dt=adt.UINT64))

    def test_zba_is_gated(self):
        """
        shNadd is Zba's: hidden until the feature is on
        """
        shifted = dict(operand_modifiers={'bdreg': {opd_mod.ISHIFT}}, bdreg_shift=2)
        self.assertIsNone(self.gen.add.fits(**dict(
            adreg=self.x1, bdreg=self.x2, cdreg=self.x3,
            a_dt=adt.UINT64, b_dt=adt.UINT64, c_dt=adt.UINT64, **shifted)))
        self.gen.set_features(["ZBA"])
        self.assertEqual("sh2add t3,t2,t1\n", self.gp(self.gen.add, **shifted))

    def test_invalid_configurations(self):
        """
        Half precision is Zfh's; an add has no negated form; an immediate has
        addi's 12 bits
        """
        with self.subTest(error="half precision"):
            with self.assertRaisesRegex(ValueError, "has no HALF form.*needs Zfh"):
                self.fp(self.gen.add, adt.HALF)
        with self.subTest(error="negated form"):
            with self.assertRaisesRegex(ValueError, "fadd has no negated form"):
                self.gen.add(adreg=self.f0, bdreg=self.f1, cdreg=self.f2,
                             a_dt=adt.FP64, b_dt=adt.FP64, c_dt=adt.FP64,
                             modifiers={mod.NP})
        with self.subTest(error="immediate too large"):
            with self.assertRaisesRegex(ValueError, "bimm must be <= 2047"):
                self.gen.add(adreg=self.x1, bimm=4096, cdreg=self.x3,
                             a_dt=adt.UINT64, c_dt=adt.UINT64)
