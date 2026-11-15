"""
kiterkleft: k / d and k % d into two registers, the divisor an immediate (an
unroll factor) or a register holding it - a vector length is only known at run
time, so the SME packing kernels hand over cntd's count
"""

import unittest

from asmgen.asmblocks.avx import fma256
from asmgen.asmblocks.neon import neon
from asmgen.asmblocks.rvv import rvv
from asmgen.asmblocks.sme import sme


def lines(block: str) -> list[str]:
    """
    An asmblock's instructions, one per line, as the generator writes them
    (each wrapped in quotes with its newline and tab escaped, for the writer)
    :param block: the block kiterkleft returned
    :return: its instructions
    """
    return [l.strip() for l in block.replace('"', "").replace("\\n", "\n")
            .replace("\\t", "").splitlines() if l.strip()]


class test_kiterkleft(unittest.TestCase):
    """The unroll and its remainder, from a constant and from a register"""

    def test_a_constant_unroll_shifts_when_it_is_a_power_of_two(self):
        g = neon()
        self.assertEqual(["and x1,x0,#3", "lsr x0,x0,#2"],
                         lines(g.kiterkleft(kreg=g.greg(0), kleftreg=g.greg(1),
                                            tmpreg=g.greg(2), unroll=4)))

    def test_a_constant_unroll_divides_when_it_is_not(self):
        g = neon()
        self.assertEqual(["mov x1,#3", "udiv x2,x0,x1", "msub x1,x2,x1,x0", "mov x0,x2"],
                         lines(g.kiterkleft(kreg=g.greg(0), kleftreg=g.greg(1),
                                            tmpreg=g.greg(2), unroll=3)))

    def test_a_registers_count_divides_by_it(self):
        # SME: cntd's count in a register - the tile count n / VL, and the
        # columns the mask has to take, n % VL
        g = sme()
        self.assertEqual(["udiv x2,x0,x3", "msub x1,x2,x3,x0", "mov x0,x2"],
                         lines(g.kiterkleft(kreg=g.greg(0), kleftreg=g.greg(1),
                                            tmpreg=g.greg(2), unroll=g.greg(3))))

    def test_riscv_divides_by_a_register_too(self):
        # the remainder first: divu writes over the dividend
        g = rvv()
        self.assertEqual(["remu t1,t0,t3", "divu t0,t0,t3"],
                         lines(g.kiterkleft(kreg=g.greg(0), kleftreg=g.greg(1),
                                            tmpreg=g.greg(2), unroll=g.greg(3))))

    def test_x86_has_no_run_time_divisor(self):
        # its vector length is a constant: div takes edx:eax, which the
        # surrounding code holds - refuse rather than clobber
        g = fma256()
        with self.assertRaises(NotImplementedError):
            g.kiterkleft(kreg=g.greg(0), kleftreg=g.greg(1),
                         tmpreg=g.greg(2), unroll=g.greg(3))


if __name__ == "__main__":
    unittest.main()
