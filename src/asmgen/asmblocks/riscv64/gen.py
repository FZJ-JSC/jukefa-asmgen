# ------------------------------------------------------------------------------
# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
# Copyright (C) 2021 Stepan Nassyr <s.nassyr@fz-juelich.de>
# Copyright (C) 2021 Stepan Nassyr <s.nassyr@xcpp.org>
# ------------------------------------------------------------------------------
"""
RISC-V 64bit asm generator and related types
"""

from copy import deepcopy

from ...callconv.callconv import callconv
from ...registers import asm_data_type as _ADT
from ...registers import asm_data_type as adt
from ...registers import freg_base, greg_base, treg_base, vreg_base
from ..noarch import asmgen, comparison, compiler_family
from ..op.opset import opset_modifier as _opset_mod
from ..op.optransform import optransform_modifier as _opd3_mod
from .opmem import riscv64_load, riscv64_prefetch, riscv64_store
from .opmove import riscv64_move
from .opset import riscv64_opset
from .optransform import riscv64_fadd, riscv64_fma, riscv64_fmul, riscv64_shift, riscv64_sub
from .types import FCDT_SUFFIXES, FDT_SUFFIXES, riscv64_freg, riscv64_greg

_GP = _ADT.UINT64  # general registers' arithmetic: 64-bit


# pylint: disable=too-many-public-methods

class riscv64(asmgen):
    """
    RISC-V 64bit asmgen implementation
    """

    #: the nop: addi x0, x0, 0
    NOP_BYTES = 4
    NOP_ENCODING = 0x00000013
    #: c.nop, for an offset of 2 mod 4: the C extension (rv64gc)
    SHORT_NOP = (2, 0x0001)

    fdt_suffixes = FDT_SUFFIXES

    fcdt_suffixes = FCDT_SUFFIXES

    #: the features as -march's extensions: Zba's shNadd addressing forms
    FEATURES = ('ZBA',)
    MARCH_EXTENSIONS = {"ZBA": "zba"}


    cb_insts = {
            'NZ' : 'bne',
            'EZ' : 'beq',
            'NE' : 'bne',
            'EQ' : 'beq',
            'LE' : 'ble',
            'GE' : 'bge',
            'LT' : 'blt',
            'GT' : 'bgt',
            }

    def __init__(self):
        super().__init__()
        self.callconvs = {
            "rvg" : callconv(
                param_regs={ 'greg' : list(range(18, 26)),
                             'freg' : list(range(10, 18))},
                caller_save_lists={ 'greg' : [26, # ra
                                              0, 1, 2, 3 , 4, 5, 6, # t0-t6
                                              18, 19, 20, 21, 22, 23, 24, 25 # a0-a7
                                              ],
                                    'freg' : [0, 1, 2, 3, 4, 5, 6, 7,
                                              10, 11, 12, 13, 14, 15, 16, 17,
                                              28, 29, 30, 31]},
                callee_save_lists={ 'greg' : [27, #sp
                                              30, #s0
                                              7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 #s1-s11
                                             ],
                                    'freg' : [8, 9,
                                              18, 19, 20, 21, 22, 23, 24, 25, 26, 27]},
                spreg=27)
            }
        self.default_callconv = "rvg"

        self.load = riscv64_load(asmwrap=self.asmwrap)
        self.store = riscv64_store(asmwrap=self.asmwrap)
        self.prefetch = riscv64_prefetch(asmwrap=self.asmwrap)
        # F and D arithmetic on floating-point registers; each carries the
        # general registers' operation of the same name beside it
        self.fma = riscv64_fma(asmwrap=self.asmwrap)
        self.add = riscv64_fadd(asmwrap=self.asmwrap)
        self.mul = riscv64_fmul(asmwrap=self.asmwrap)
        # the emitter writes loop counters, walkers and addresses through these
        self.sub = riscv64_sub(asmwrap=self.asmwrap)
        self.shift = riscv64_shift(asmwrap=self.asmwrap)
        self.set = riscv64_opset(asmwrap=self.asmwrap)
        self.move = riscv64_move(asmwrap=self.asmwrap)
        # the operations exist: the features that are off hide their signatures
        self._gate_features()

    def compiler_flags(self, compiler : str = "gcc") -> list[str]:
        if "arm" == compiler_family(compiler):
            raise NotImplementedError("armclang targets no RISC-V")
        extensions = sorted(self.MARCH_EXTENSIONS[f] for f in self.enabled_features()
                            if f in self.MARCH_EXTENSIONS)
        return ["-march=" + "_".join(["rv64gc"] + extensions)]

    def create_callconv(self, name : str = "default"):

        if "default" == name:
            name = self.default_callconv

        return deepcopy(self.callconvs[name])

    def greg(self, reg_idx : int) -> greg_base:
        return riscv64_greg(reg_idx)

    def freg(self, reg_idx : int, dt : adt) -> freg_base:
        _ = dt # explicitly unused
        return riscv64_freg(reg_idx)

    def label(self, *, label : str) -> str:
        return self.asmwrap(f"{self.labelstr(label)}:")

    def jump(self, *, label : str) -> str:
        return self.asmwrap(f"j {self.labelstr(label)}")

    def fcb(self, *, reg1, reg2, cmp: comparison, label: str, dt: adt, greg=None) -> str:
        """
        cb on FP registers: equality as floating point, so -0.0 equals 0.0
        and NaN equals nothing
        """
        if reg2 is None or greg is None:
            raise ValueError("RISC-V compares FP registers into a general register: "
                             "pass reg2 and greg")
        lab = self.labelstr(label)
        out = self.asmwrap(f"feq.{self.fcdt_suffixes[dt]} {greg},{reg1},{reg2}")
        if cmp.name in ('EQ', 'EZ'):
            return out + self.asmwrap(f"bnez {greg},{lab}")
        if cmp.name in ('NE', 'NZ'):
            return out + self.asmwrap(f"beqz {greg},{lab}")
        raise NotImplementedError(f"RISC-V FP comparison {cmp.name}")

    def cb(self, *, reg1, reg2, cmp: comparison, label: str,
           dt: adt | None = None, greg: greg_base | None = None) -> str:
        if isinstance(reg1, freg_base):
            return self.fcb(reg1=reg1, reg2=reg2, cmp=cmp, label=label, dt=dt, greg=greg)
        inst = self.cb_insts[cmp.name]
        if reg2 is None:
            return self.asmwrap(f"{inst} {reg1},zero,{self.labelstr(label)}")

        return self.asmwrap(f"{inst} {reg1},{reg2},{self.labelstr(label)}")

    def jzero(self, *, reg : greg_base, label : str) -> str:
        return self.asmwrap(f" beq {reg},zero,{self.labelstr(label)}")

    def jfzero(self, *, freg1 : freg_base, freg2 : freg_base,
               greg : greg_base, label : str,
               dt : adt) -> str:
        dt_suf = self.fdt_suffixes[dt]
        cdt_suf = self.fcdt_suffixes[dt]
        asmblock  = self.asmwrap(f"fmv.{dt_suf}.x {freg2},zero")
        asmblock += self.asmwrap(f"feq.{cdt_suf} {greg},{freg1},{freg2}")
        asmblock += self.asmwrap(f"bnez {greg},{self.labelstr(label)}")
        return asmblock

    def loopbegin(self, *, reg : greg_base, label : str) -> str:
        asmblock  = self.asmwrap(f"{self.labelstr(label)}:")
        asmblock += self.asmwrap(f"addi {reg},{reg},-1")

        return asmblock

    def loopbegin_nz(self, *, reg : greg_base, label : str, labelskip : str) -> str:
        asmblock  = self.asmwrap(f"beq {reg},zero,{self.labelstr(labelskip)}")
        asmblock += self.asmwrap(f"{self.labelstr(label)}:")
        asmblock += self.asmwrap(f"addi {reg},{reg},-1")

        return asmblock

    def loopend(self, *, reg : greg_base, label : str) -> str:
        return self.asmwrap(f"bnez {reg},{self.labelstr(label)}")
    def max_gregs(self) -> int:
        return len(riscv64_greg.names)
    def max_mregs(self):
        return 0
    def max_fregs(self) -> int:
        return len(riscv64_freg.names)
    def max_vregs(self) -> int:
        """No vector registers: the F and D extensions' arithmetic is scalar"""
        return 0
    def max_tregs(self, dt : adt) -> int:
        _ = dt # explicitly unused
        return 0

    @property
    def is_vla(self) -> bool:
        return False

    @property
    def simd_size(self) -> int:
        """
        One element: a scalar kernel's operation covers a single one, and
        everything counted in lanes - a register's elements, a vector's bytes -
        is one. Nothing may allocate a vector register (max_vregs), so no
        vector instruction is formed from it.
        """
        return 1

    def vreg(self, reg_idx : int) -> vreg_base:
        """
        RISC-V's vector registers are RVV's (the rvv generator)

        :param reg_idx: Register index
        :type reg_idx: int
        :return: never - this generator has no vector registers
        :rtype: class:`asmgen.registers.vreg_base`
        """
        raise NotImplementedError(
                f"{type(self).__name__} has no vector registers (RVV's, the rvv generator)")

    def treg(self, reg_idx : int, dt : adt) -> treg_base:
        """
        RISC-V's tile registers are its matrix extensions' (IME, AME)

        :param reg_idx: Register index
        :type reg_idx: int
        :param dt: element data type of the tile
        :type dt: class:`asmgen.registers.asm_data_type`
        :return: never - this generator has no tile registers
        :rtype: class:`asmgen.registers.treg_base`
        """
        raise NotImplementedError(
                f"{type(self).__name__} has no tile registers (the matrix extensions' rows)")

    def supportedby_cpuinfo(self, cpuinfo : str) -> bool:
        """
        rv64 with F and D: the base of the ISA string, before the first
        underscore, names g (which covers f and d) or d itself - rv64imac has
        neither, and rv64imaf has no double-precision loads or arithmetic
        """
        idx = cpuinfo.find("rv64")
        if -1 == idx:
            return False
        extensions = cpuinfo[idx+4:].split()[0].split("_") if cpuinfo[idx+4:].split() else []
        base = extensions[0] if extensions else ""
        return "g" in base or "d" in base


    def kiterkleft_pow2(self, *, kreg : greg_base,
                        kleftreg : greg_base,
                        unroll : int) -> str:
        """
        kiterkleft variant for unroll values that are powers of 2
        
        Can be simplified down to a "right shift" and "and"
        """

        asmblock = ""

        unrollpower = unroll.bit_length()-1

        # Example unroll=4: kleft = k & 0b0111
        asmblock += self.asmwrap(f"andi {kleftreg},{kreg},{unroll-1}")
        # Example unroll=4: k = k >> 2
        asmblock += self.shift(adreg=kreg, bimm=unrollpower, cdreg=kreg, a_dt=_GP, c_dt=_GP, modifiers={_opd3_mod.SHR})

        return asmblock

    def kiterkleft(self, *, kreg : greg_base,
                   kleftreg : greg_base,
                   tmpreg : greg_base,
                   unroll : int | greg_base) -> str:
        """
        kleft = k % unroll, k = k // unroll - the divisor an immediate, or a
        register holding it (a vector length read at run time)
        """
        if isinstance(unroll, greg_base):
            # the remainder before the quotient: divu writes over the dividend
            asmblock = ""
            asmblock += self.asmwrap(f"remu {kleftreg},{kreg},{unroll}")
            asmblock += self.asmwrap(f"divu {kreg},{kreg},{unroll}")
            return asmblock

        if unroll.bit_count() == 1:
            return self.kiterkleft_pow2(kreg=kreg,kleftreg=kleftreg,unroll=unroll)

        # TODO: Division by invariant multiplication


        # DIV version

        asmblock = ""

        asmblock += self.set(dreg=tmpreg, dt=_GP, modifiers={_opset_mod.CONST}, value=unroll)
        # kleft = k % unroll
        asmblock += self.asmwrap(f"remu {kleftreg},{kreg},{tmpreg}")
        # tmp = k // unroll
        asmblock += self.asmwrap(f"divu {kreg},{kreg},{tmpreg}")


        return asmblock

    def reserved_registers(self) -> dict[str, dict[str, int]]:
        # indices as riscv64_greg names them: ra, sp, gp, tp, s0 (fp), zero
        return {"greg": {"ra": 26, "sp": 27, "gp": 28, "tp": 29, "fp": 30, "zero": 31}}
