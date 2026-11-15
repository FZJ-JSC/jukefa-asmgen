# ------------------------------------------------------------------------------
# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# ------------------------------------------------------------------------------
"""
Tests riscv64 fused multiply-add (fmadd.d, fmadd.s) and its negated-product
form (fnmsub.d, fnmsub.s)
"""

from asmgen.asmblocks.op import optransform_modifier as mod
from asmgen.registers import asm_data_type as adt

from .test_riscv64_opd3 import test_riscv64_opd3_base


class test_riscv64_fma(test_riscv64_opd3_base):
    """
    Testsuite for riscv64's fmadd
    """

    def test_standard_fma(self):
        """
        F and D: rd is the addend and the destination, the fourth operand
        """
        cases = [
            (adt.FP64, "fmadd.d f2,f0,f1,f2\n"),
            (adt.FP32, "fmadd.s f2,f0,f1,f2\n"),
        ]
        for dt, expected in cases:
            with self.subTest(dt=dt.name):
                self.assertEqual(expected, self.fp(self.gen.fma, dt))

    def test_negated_product(self):
        """
        NP - c = -(a*b) + c - is fnmsub's
        """
        self.assertEqual(
            "fnmsub.d f2,f0,f1,f2\n",
            self.gen.fma(adreg=self.f0, bdreg=self.f1, cdreg=self.f2,
                         a_dt=adt.FP64, b_dt=adt.FP64, c_dt=adt.FP64,
                         modifiers={mod.NP}))

    def test_invalid_configurations(self):
        """
        Half precision is Zfh's; there is no general-register FMA and no other
        negation than the product's
        """
        with self.subTest(error="half precision"):
            with self.assertRaisesRegex(ValueError, "has no HALF form.*needs Zfh"):
                self.fp(self.gen.fma, adt.HALF)
        with self.subTest(error="general registers"):
            with self.assertRaisesRegex(ValueError, "floating-point registers only"):
                self.gp(self.gen.fma)
        with self.subTest(error="negated addend"):
            with self.assertRaisesRegex(ValueError, "negates the product only"):
                self.gen.fma(adreg=self.f0, bdreg=self.f1, cdreg=self.f2,
                             a_dt=adt.FP64, b_dt=adt.FP64, c_dt=adt.FP64,
                             modifiers={mod.NA})
        with self.subTest(error="negated everything"):
            with self.assertRaisesRegex(ValueError, "negates the product only"):
                self.gen.fma(adreg=self.f0, bdreg=self.f1, cdreg=self.f2,
                             a_dt=adt.FP64, b_dt=adt.FP64, c_dt=adt.FP64,
                             modifiers={mod.NX})
        with self.subTest(error="multiplicand in C"):
            with self.assertRaisesRegex(ValueError, "no multiplicand-in-C form"):
                self.gen.fma(adreg=self.f0, bdreg=self.f1, cdreg=self.f2,
                             a_dt=adt.FP64, b_dt=adt.FP64, c_dt=adt.FP64,
                             modifiers={mod.MULC})
