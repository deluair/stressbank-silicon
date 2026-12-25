#!/usr/bin/env python3
"""
Zero-dependency Python-to-AArch64+NEON Mach-O compiler for
deluair/stressbank-silicon (Public-Data Macro Bank Stress-Testing Engine).

Emits a standalone Apple Silicon ARM64 Mach-O executable
(`dist/stressbank_arm64`, <= 65,536 B, `nm -u` empty with rc=0, valid ad-hoc
codesign, raw Darwin `svc #0x80` syscalls, genuine NEON `.2d` FP64 SIMD).
Note: macOS Apple Silicon dyld requires an `LC_LOAD_DYLIB` entry for
`/usr/lib/libSystem.B.dylib` for a launchable Mach-O executable, while zero
external symbols are imported or called (`nm -u` empty).

Pipeline inside dist/stressbank_arm64:
  Stage 1: Bank-Fixed-Effects Panel Satellite Regressions (NCO_rate & PPNR_rate)
           Within-bank demeaning (NEON .2d), 12-register zero-spill symmetric
           upper-triangle normal equations, saved bank means (eliminating Pass
           1B mean recomputation), scaled-pivot 6x6 Cholesky + G^-1,
           Bank-Clustered & Driscoll-Kraay (1998) Lag-L robust SEs.
  Stage 2: Dynamic 9-Quarter Supervisory Scenario Projection & Capital Bridge
           (2026 Final DFAST Baseline & Severely Adverse) across all banks in
           2-bank-wide NEON .2d, emitting both the contemporaneous aggregate
           system CET1 path (q=1..9) & trough and RWA-weighted bank troughs.
  Stage 3: Deterministic M-Scenario Monte Carlo Macro Stress Fan
           4-scenario-wide (2x NEON .2d interleaved) capital bridge over an
           L1-packed 80-byte-per-bank AoS hot table + zero-waste 54-batch
           2-wide NEON `vec_log` (branchless 2^54 subnormal normalization) and
           `vec_sincos` (3-part Cody-Waite + degree-15/16 Taylor) Box-Muller.
  Probe  : Built-in `STBM` math-probe mode for direct accuracy audits of
           shipped `vec_log` (including subnormals down to 5e-324) and
           `vec_sincos` (enforcing exact |x| <= 2^19 Cody-Waite range).

Deterministic exit codes:
  0 = success
  1 = bad CLI arguments (expected: stressbank_arm64 <in.bin> <out.bin>)
  2 = input open/fstat64/read/private-copy error
  3 = input == output aliasing detected via (st_dev, st_ino) on opened out_fd
      BEFORE any ftruncate (TOCTOU-free; never truncates direct, symlink, or
      hard-linked input)
  4 = invalid header, unknown magic/version/flags, bad bounds, or size mismatch
  5 = non-finite IEEE-754 double (NaN or +/-Inf caught via 0x7FF exponent mask
      on input OR post-compute output before touching output file)
  6 = domain violation, uint64-safe partition failure, |x| > 2^19 in STBM, or
      singular/non-PD Cholesky matrix (pre-existing output file untouched)
  7 = output open/fstat64/ftruncate/write or anonymous buffer mmap error
"""

from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_BIN = ROOT / "dist" / "stressbank_arm64"

# Darwin ARM64 syscall numbers
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

EINTR = 4
O_RDONLY = 0
O_RDWR_CREAT = 0x202  # O_RDWR(2) | O_CREAT(0x200) — NO O_TRUNC!
PROT_RW = 3
MAP_PRIVATE_ANON = 0x1002

# Darwin struct stat64 offsets (sizeof == 144)
STAT_ST_DEV_OFF = 0    # int32_t (4 B)
STAT_ST_INO_OFF = 8    # uint64_t (8 B)
STAT_ST_SIZE_OFF = 96  # int64_t (8 B)

# Binary protocol constants
MAGIC_IN = 0x31425453     # "STB1"
MAGIC_OUT = 0x4F425453    # "STBO"
MAGIC_PROBE = 0x4D425453  # "STBM"
VERSION = 1

MAX_BANKS = 100_000
MAX_OBS = 10_000_000
MAX_QUARTERS = 4096
MAX_DK_LAG = 12
MAX_MC = 1_000_000
MAX_PROBE = 1_000_000
MAX_IN_BYTES = 1 << 30

N_MACRO = 5
P_REG = 6
HORIZON_Q = 9
TRIG_MAX_ABS = 524288.0   # 2^19: < 1e-15 3-part Cody-Waite range

SP = 31
XZR = 31

COND_MAP = {
    "eq": 0x0, "ne": 0x1, "cs": 0x2, "hs": 0x2, "cc": 0x3, "lo": 0x3,
    "mi": 0x4, "pl": 0x5, "vs": 0x6, "vc": 0x7, "hi": 0x8, "ls": 0x9,
    "ge": 0xA, "lt": 0xB, "gt": 0xC, "le": 0xD, "al": 0xE,
}

# Main stack frame (3072 bytes, 16-byte aligned, owned by _main; accessed via x29)
FRAME_SIZE = 3072

S_IN_PATH = 0
S_OUT_PATH = 8
S_IN_SIZE = 16
S_OUT_SIZE = 24
S_IN_FD = 32
S_OUT_FD = 40
S_N_BANKS = 48
S_N_OBS = 56
S_N_QUARTERS = 64
S_DK_LAG = 72
S_N_MC = 80
S_MC_SEED = 88
S_BANK_PTR = 96
S_PANEL_PTR = 104
S_SCRATCH_PTR = 112
S_SCRATCH_SIZE = 120

S_TAX_RATE = 128
S_ONE_MINUS_TAX = 136
S_RESERVE_K = 144
S_THRESH_MIN = 152
S_THRESH_BUF = 160
S_TOTAL_RWA = 168
S_INV_TOTAL_RWA = 176
S_INV_N_BANKS = 184
S_T_START = 192
S_T_S1 = 200
S_T_S2 = 208
S_T_END = 216
S_INV_RWA_PTR = 224
S_CAP0_PTR = 232
S_NCO_R2 = 240
S_PPNR_R2 = 248

S_ST_IN = 256    # 144 bytes (256..399)
S_ST_OUT = 400   # 144 bytes (400..543)

S_M_NCO = 544    # 9 doubles = 72 bytes (544..615)
S_M_PPNR = 616   # 9 doubles = 72 bytes (616..687)
S_ETA = 688      # 6 doubles = 48 bytes (688..735)
S_ZVEC = 736     # 6 doubles = 48 bytes (736..783)
S_XQ = 784       # 6 doubles = 48 bytes (784..831)

S_BASE_SYS_MIN = 832
S_SEV_SYS_MIN = 840
S_SEV_B45 = 848
S_SEV_B70 = 856
S_RNG_STATE = 864
S_ALPHA_NCO_PTR = 872
S_ALPHA_PPNR_PTR = 880
S_MC_B_MEAN_PTR = 888
S_MC_B_WORST_PTR = 896
S_MC_B_B45_PTR = 904
S_MC_B_B70_PTR = 912
S_MC_SYS_MIN_PTR = 920
S_MC_SYS_NCO_PTR = 928
S_MC_SYS_PPNR_PTR = 936
S_MC_B45_SHARE_PTR = 944
S_MC_B70_SHARE_PTR = 952
S_N_BANKS_BYTES = 960
S_N_OBS_BYTES = 968
S_N_MC_BYTES = 976
S_CUR_Y_PTR = 984
S_CUR_YLAG_PTR = 992
S_CUR_THETA_PTR = 1000
S_CUR_SEBANK_PTR = 1008
S_CUR_SEDK_PTR = 1016

# Stage 1 matrix workspace (1024..2047)
S_MAT_G = 1024     # 36 doubles = 288 B (reused as Linv & sandwich tmp)
S_MAT_L = 1312     # 36 doubles = 288 B (reused as M_bank & M_dk)
S_MAT_GINV = 1600  # 36 doubles = 288 B
S_VEC_G = 1888     # 6 doubles = 48 B
S_VEC_W = 1936     # 6 doubles = 48 B (reused as sb_vec)
S_VEC_ZT = 1984    # 6 doubles = 48 B
S_TSS = 2032       # 8 B
S_CUR_ALPHA_PTR = 2040  # 8 B

# Stage 2 & Stage 3 vector workspace (2048..3071)
S_DET_SYSCAP = 2048   # Stage 2: 9 x 16B = 144 B (2048..2191)
S_DET_PATH_PTR = 2192 # Stage 2: ptr to out_sys_cet1_path[9]
S_DET_WAVG_MIN = 2200 # Stage 2: return wavg_bank_cet1_min
S_DET_SYS_END = 2208  # Stage 2: return sys_cet1_end

S_MNCO4 = 2048        # Stage 3: 9 x 32B = 288 B (2048..2335) [q][0..3]
S_MPPNR4 = 2336       # Stage 3: 9 x 32B = 288 B (2336..2623) [q][0..3]
S_SYSCAP4 = 2624      # Stage 3: 9 x 32B = 288 B (2624..2911) [q][0..3]
S_SYSACC4 = 2912      # Stage 3: 4 x 32B = 128 B (2912..3039): nco, ppnr, b45, b70

# Extra scratch pointers stored at top of frame (3040..3071)
S_MEANS_PTR = 3040
S_BANK_HOT_PTR = 3048
S_MC_ACC_HOT_PTR = 3056
S_MC_BM_PTR = 3064


def _chk_gpr(r: int, allow_31: bool = False) -> int:
    if r == 18:
        raise ValueError("Forbidden Darwin platform register x18!")
    if not (0 <= r <= (31 if allow_31 else 30)):
        raise ValueError(f"Invalid GPR {r} (allow_31={allow_31})")
    return r


def _chk_vec(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid NEON register v{v}")
    return v


class AArch64Asm:
    """Minimal, strict AArch64+NEON assembler with label resolution & const pool."""

    def __init__(self) -> None:
        self.insns: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []
        self.const_entries: list[tuple[str, bytes]] = []
        self.const_offsets: dict[str, int] = {}
        self._uid = 0

    def uid(self, prefix: str) -> str:
        self._uid += 1
        return f"{prefix}_{self._uid}"

    def pc(self) -> int:
        return len(self.insns) * 4

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = self.pc()

    def emit(self, word: int) -> None:
        self.insns.append(word & 0xFFFFFFFF)

    def add_const_f64(self, name: str, val: float) -> int:
        if name in self.const_offsets:
            return self.const_offsets[name]
        off = len(self.const_entries) * 16
        self.const_entries.append((name, struct.pack("<dd", val, val)))
        self.const_offsets[name] = off
        return off

    def add_const_u64(self, name: str, val: int) -> int:
        if name in self.const_offsets:
            return self.const_offsets[name]
        off = len(self.const_entries) * 16
        v = val & 0xFFFFFFFFFFFFFFFF
        self.const_entries.append((name, struct.pack("<QQ", v, v)))
        self.const_offsets[name] = off
        return off

    def const_bytes(self) -> bytes:
        return b"".join(raw for _, raw in self.const_entries)

    # --- GPR / Control Flow ---
    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gpr(rd)
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0xD2800000 | ((shift // 16) << 21) | (imm16 << 5) | rd)

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gpr(rd)
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0xF2800000 | ((shift // 16) << 21) | (imm16 << 5) | rd)

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gpr(rd)
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0x92800000 | ((shift // 16) << 21) | (imm16 << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        _chk_gpr(rd)
        v = val & 0xFFFFFFFFFFFFFFFF
        if v == 0xFFFFFFFFFFFFFFFF:
            self.movn(rd, 0, 0)
            return
        first = True
        for sh in (0, 16, 32, 48):
            chunk = (v >> sh) & 0xFFFF
            if chunk != 0 or (sh == 48 and first):
                if first:
                    self.movz(rd, chunk, sh)
                    first = False
                else:
                    self.movk(rd, chunk, sh)

    def mov_reg(self, rd: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rm, allow_31=True)
        self.emit(0xAA0003E0 | (rm << 16) | rd)

    def mov_sp(self, rd: int, rn: int) -> None:
        self.add_imm(rd, rn, 0, allow_sp=True)

    def add_imm(self, rd: int, rn: int, imm12: int, allow_sp: bool = False) -> None:
        _chk_gpr(rd, allow_31=allow_sp)
        _chk_gpr(rn, allow_31=allow_sp)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0x91000000 | (imm12 << 10) | (rn << 5) | rd)

    def sub_imm(self, rd: int, rn: int, imm12: int, allow_sp: bool = False) -> None:
        _chk_gpr(rd, allow_31=allow_sp)
        _chk_gpr(rn, allow_31=allow_sp)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xD1000000 | (imm12 << 10) | (rn << 5) | rd)

    def add_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        assert 0 <= lsl <= 63
        self.emit(0x8B000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def sub_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xCB000000 | (rm << 16) | (rn << 5) | rd)

    def mul(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x9B007C00 | (rm << 16) | (rn << 5) | rd)

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x8A000000 | (rm << 16) | (rn << 5) | rd)

    def orr_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xAA000000 | (rm << 16) | (rn << 5) | rd)

    def eor_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xCA000000 | (rm << 16) | (rn << 5) | rd)

    def lsl_imm(self, rd: int, rn: int, sh: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        assert 1 <= sh <= 63
        immr = (-sh) & 63
        imms = 63 - sh
        self.emit(0xD3400000 | (1 << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd)

    def lsr_imm(self, rd: int, rn: int, sh: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rn)
        assert 1 <= sh <= 63
        self.emit(0xD340FC00 | (1 << 22) | (sh << 16) | (rn << 5) | rd)

    def cmp_imm(self, rn: int, imm12: int) -> None:
        _chk_gpr(rn)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xF100001F | (imm12 << 10) | (rn << 5))

    def cmp_reg(self, rn: int, rm: int) -> None:
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xEB00001F | (rm << 16) | (rn << 5))

    def cmp_w_reg(self, rn: int, rm: int) -> None:
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x6B00001F | (rm << 16) | (rn << 5))

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | (imm16 << 5))

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntvct(self, rd: int) -> None:
        _chk_gpr(rd)
        self.emit(0xD53BE040 | rd)

    def mrs_cntfrq(self, rd: int) -> None:
        _chk_gpr(rd)
        self.emit(0xD53BE000 | rd)

    # --- Branches & PC-relative ---
    def b(self, lbl: str) -> None:
        self.fixups.append((len(self.insns), "b", lbl))
        self.emit(0x14000000)

    def bl(self, lbl: str) -> None:
        self.fixups.append((len(self.insns), "bl", lbl))
        self.emit(0x94000000)

    def b_cond(self, cond: str, lbl: str) -> None:
        c = COND_MAP[cond]
        self.fixups.append((len(self.insns), "b_cond", lbl))
        self.emit(0x54000000 | c)

    def cbz(self, rt: int, lbl: str) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.insns), "cbz", lbl))
        self.emit(0xB4000000 | rt)

    def cbnz(self, rt: int, lbl: str) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.insns), "cbnz", lbl))
        self.emit(0xB5000000 | rt)

    def tbz(self, rt: int, bit: int, lbl: str) -> None:
        _chk_gpr(rt)
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F
        self.fixups.append((len(self.insns), "tbz", lbl))
        self.emit(0x36000000 | (b5 << 31) | (b40 << 19) | rt)

    def tbnz(self, rt: int, bit: int, lbl: str) -> None:
        _chk_gpr(rt)
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F
        self.fixups.append((len(self.insns), "tbnz", lbl))
        self.emit(0x37000000 | (b5 << 31) | (b40 << 19) | rt)

    def adr(self, rd: int, lbl: str) -> None:
        _chk_gpr(rd)
        self.fixups.append((len(self.insns), "adr", lbl))
        self.emit(0x10000000 | rd)

    # --- Memory ---
    def ldr_x(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt)

    def str_x(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt)

    def ldr_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) <= 0xFFF
        self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt)

    def str_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) <= 0xFFF
        self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt)

    def ldr_x_reg(self, rt: int, rn: int, rm: int) -> None:
        _chk_gpr(rt)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xF8606800 | (rm << 16) | (rn << 5) | rt)

    def ldr_d(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xFD400000 | ((off // 8) << 10) | (rn << 5) | vt)

    def str_d(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xFD000000 | ((off // 8) << 10) | (rn << 5) | vt)

    def ldr_d_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xFC606800 | (rm << 16) | (rn << 5) | vt)

    def str_d_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0xFC206800 | (rm << 16) | (rn << 5) | vt)

    def ldr_q(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) <= 0xFFF
        self.emit(0x3DC00000 | ((off // 16) << 10) | (rn << 5) | vt)

    def str_q(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt)
        _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) <= 0xFFF
        self.emit(0x3D800000 | ((off // 16) << 10) | (rn << 5) | vt)

    def ldr_q_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x3CE06800 | (rm << 16) | (rn << 5) | vt)

    def str_q_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn)
        _chk_gpr(rm)
        self.emit(0x3CA06800 | (rm << 16) | (rn << 5) | vt)

    def ld1r_2d(self, vt: int, rn: int) -> None:
        _chk_vec(vt)
        _chk_gpr(rn)
        self.emit(0x4D40CC00 | (rn << 5) | vt)

    def stp_x_pre(self, rt: int, rt2: int, rn: int, imm_bytes: int) -> None:
        _chk_gpr(rt)
        _chk_gpr(rt2)
        _chk_gpr(rn, allow_31=True)
        assert imm_bytes % 8 == 0 and -512 <= imm_bytes <= 504
        imm7 = (imm_bytes // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt)

    def ldp_x_post(self, rt: int, rt2: int, rn: int, imm_bytes: int) -> None:
        _chk_gpr(rt)
        _chk_gpr(rt2)
        _chk_gpr(rn, allow_31=True)
        assert imm_bytes % 8 == 0 and -512 <= imm_bytes <= 504
        imm7 = (imm_bytes // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt)

    # --- Scalar FP64 ---
    def fcmp_d(self, vn: int, vm: int) -> None:
        self.emit(0x1E602000 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        self.emit(0x1E602008 | (_chk_vec(vn) << 5))

    def fabs_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E60C000 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E602800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E603800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E600800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E601800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsqrt_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E61C000 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmax_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E604800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmin_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E605800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F400000 | (_chk_vec(vm) << 16) | (_chk_vec(va) << 10) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmsub_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F408000 | (_chk_vec(vm) << 16) | (_chk_vec(va) << 10) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ucvtf_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E630000 | (_chk_gpr(rn) << 5) | _chk_vec(vd))

    def fmov_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E660000 | (_chk_vec(vn) << 5) | _chk_gpr(rd))

    def fmov_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E670000 | (_chk_gpr(rn, allow_31=True) << 5) | _chk_vec(vd))

    # --- NEON .2d Vector FP64 & 64-bit Integer SIMD ---
    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60CC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0CC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsqrt_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE1F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0F400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def frintn_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E618800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcvtzs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE1B800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def scvtf_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E61D800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE0E400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def cmeq_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ushr_2d_52(self, vd: int, vn: int) -> None:
        self.emit(0x6F4C0400 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def orr_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EA01C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def eor_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E201C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def mov_16b(self, vd: int, vn: int) -> None:
        self.orr_16b(vd, vn, vn)

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E601C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def dup_2d_elem0(self, vd: int, vn: int) -> None:
        self.emit(0x4E080400 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def dup_2d_elem1(self, vd: int, vn: int) -> None:
        self.emit(0x4E180400 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def trn1_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EC02800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def trn2_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EC06800 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def faddp_d(self, vd: int, vn: int) -> None:
        self.emit(0x7E70D800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ldr_const(self, vt: int, name: str) -> None:
        self.ldr_q(vt, 28, self.const_offsets[name])

    def resolve(self, extra_labels: dict[str, int] | None = None) -> bytes:
        all_labels = dict(self.labels)
        if extra_labels:
            all_labels.update(extra_labels)
        out = list(self.insns)
        for idx, kind, lbl in self.fixups:
            if lbl not in all_labels:
                raise KeyError(f"Unresolved label: {lbl}")
            delta = all_labels[lbl] - idx * 4
            if kind in ("b", "bl"):
                assert delta % 4 == 0
                out[idx] |= (delta // 4) & 0x03FFFFFF
            elif kind in ("b_cond", "cbz", "cbnz"):
                assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20)
                out[idx] |= ((delta // 4) & 0x7FFFF) << 5
            elif kind in ("tbz", "tbnz"):
                assert delta % 4 == 0 and -(1 << 15) <= delta < (1 << 15)
                out[idx] |= ((delta // 4) & 0x3FFF) << 5
            elif kind == "adr":
                assert -(1 << 20) <= delta < (1 << 20)
                out[idx] |= ((delta & 0x3) << 29) | (((delta >> 2) & 0x7FFFF) << 5)
            else:
                raise ValueError(f"Unknown fixup {kind}")
        return struct.pack(f"<{len(out)}I", *out)


def register_constants(a: AArch64Asm) -> None:
    """Register all 16-byte splatted constants in __const pool (x28 base)."""
    a.add_const_f64("ZERO", 0.0)
    a.add_const_f64("HALF", 0.5)
    a.add_const_f64("ONE", 1.0)
    a.add_const_f64("TWO", 2.0)
    a.add_const_f64("NEG_TWO", -2.0)
    a.add_const_f64("BIG_VAL", 1e30)
    a.add_const_f64("CHOL_EPS", 1e-30)
    a.add_const_f64("CHOL_REL_TOL", 1e-12)
    a.add_const_f64("TRIG_MAX_ABS", TRIG_MAX_ABS)

    # Domain bounds
    a.add_const_f64("DOM_0P5", 0.5)
    a.add_const_f64("DOM_12", 12.0)
    a.add_const_f64("DOM_0P99", 0.99)
    a.add_const_f64("DOM_NEG_0P1", -0.1)
    a.add_const_f64("DOM_NEG_0P2", -0.2)
    a.add_const_f64("DOM_0P2", 0.2)
    a.add_const_f64("MC_UNEMP_FLR", 2.0)
    a.add_const_f64("MC_BBB_FLR", 0.2)

    # SplitMix64 -> (0, 1) scaling & Box-Muller
    a.add_const_f64("SCALE_M53", 2.0 ** -53)
    a.add_const_f64("TWO_PI", 2.0 * math.pi)

    # vec_log constants (branchless 2^54 subnormal normalization + Cody-Waite ln2 + deg-19 poly)
    a.add_const_f64("TWO_POW_54", float(1 << 54))
    a.add_const_u64("U64_1023", 1023)
    a.add_const_u64("U64_1077", 1023 + 54)
    a.add_const_f64("LN2_HI", 0.693147180369123816490)
    a.add_const_f64("LN2_LO", 1.90821492927058770002e-10)
    a.add_const_f64("SQRT2", math.sqrt(2.0))
    a.add_const_u64("U64_MANT_MASK", 0x000FFFFFFFFFFFFF)
    a.add_const_u64("U64_ONE_BITS", 1023 << 52)
    for denom in (3, 5, 7, 9, 11, 13, 15, 17, 19):
        a.add_const_f64(f"LOG_C{denom}", 1.0 / denom)

    # vec_sincos constants (3-part Cody-Waite pi/2 + degree-15/16 Taylor)
    a.add_const_f64("INV_PIO2", 2.0 / math.pi)
    pio2_hi = 1.57079632673412561417e+00   # 33 exact bits: 0x3FF921FB54400000
    pio2_mid = 6.07710050650619224932e-11  # next 33 exact bits: 0x3DD0B4611A600000
    pio2_lo = 2.02226624879595063154e-21   # tail
    a.add_const_f64("PIO2_HI", pio2_hi)
    a.add_const_f64("PIO2_MID", pio2_mid)
    a.add_const_f64("PIO2_LO", pio2_lo)
    a.add_const_u64("U64_ONE", 1)
    a.add_const_u64("U64_TWO", 2)
    a.add_const_u64("U64_SIGN_BIT", 0x8000000000000000)

    for k, sgn in [(3, -1), (5, 1), (7, -1), (9, 1), (11, -1), (13, 1), (15, -1)]:
        a.add_const_f64(f"SIN_C{k}", sgn / math.factorial(k))
    for k, sgn in [(2, -1), (4, 1), (6, -1), (8, 1), (10, -1), (12, 1), (14, -1), (16, 1)]:
        a.add_const_f64(f"COS_C{k}", sgn / math.factorial(k))


# =============================================================================
# I/O HELPERS: EXACT READ / WRITE LOOPS (EINTR & PARTIAL-TRANSFER SAFE)
# =============================================================================

def emit_io_helpers(a: AArch64Asm) -> None:
    """Emit read_exact(x0=fd, x1=buf, x2=nbytes) and write_exact(x0=fd, x1=buf, x2=nbytes)."""
    for name, sc in (("read_exact", SYS_READ), ("write_exact", SYS_WRITE)):
        a.label(name)
        a.mov_reg(9, 0)              # x9 = fd
        a.mov_reg(10, 1)             # x10 = ptr
        a.mov_reg(11, 2)             # x11 = rem
        a.mov_imm64(12, 1 << 26)     # 64 MiB chunk cap
        a.label(f"{name}_loop")
        a.cbz(11, f"{name}_ok")
        a.mov_reg(0, 9)
        a.mov_reg(1, 10)
        a.mov_reg(2, 11)
        a.cmp_reg(2, 12)
        a.b_cond("ls", f"{name}_do")
        a.mov_reg(2, 12)
        a.label(f"{name}_do")
        a.movz(16, sc)
        a.svc()
        a.b_cond("cc", f"{name}_got")
        a.cmp_imm(0, EINTR)
        a.b_cond("eq", f"{name}_loop")
        a.movz(0, 0)
        a.ret()
        a.label(f"{name}_got")
        a.cbz(0, f"{name}_fail")
        a.add_reg(10, 10, 0)
        a.sub_reg(11, 11, 0)
        a.b(f"{name}_loop")
        a.label(f"{name}_fail")
        a.movz(0, 0)
        a.ret()
        a.label(f"{name}_ok")
        a.movz(0, 1)
        a.ret()


# =============================================================================
# CUSTOM ZERO-LIBM NEON .2d MATH SUBROUTINES (v0..v7 only; preserve v8..v31)
# =============================================================================

def emit_vec_log(a: AArch64Asm) -> None:
    """
    vec_log: v0.2d (x > 0, normal OR subnormal down to 5e-324) -> v0.2d = ln(x).
    Branchless 2^54 subnormal normalization + IEEE-754 exponent extraction +
    m in [sqrt(0.5), sqrt(2)] + degree-19 odd Horner polynomial.
    Clobbers v0..v6. Zero GPR clobbers. Max rel err < 3e-16 across ALL positive doubles.
    """
    a.label("vec_log")
    # Branchless subnormal normalization: if (bits >> 52) == 0 -> x *= 2^54, bias = 1077
    a.ushr_2d_52(1, 0)
    a.ldr_const(2, "ZERO")
    a.cmeq_2d(2, 1, 2)           # v2 = is_sub mask
    a.ldr_const(3, "TWO_POW_54")
    a.fmul_2d(3, 0, 3)           # v3 = x * 2^54
    a.mov_16b(4, 2)
    a.bsl_16b(4, 3, 0)           # v4 = normalized x
    a.mov_16b(0, 4)
    a.ldr_const(3, "U64_1077")
    a.ldr_const(4, "U64_1023")
    a.bsl_16b(2, 3, 4)           # v2 = bias (1077 if subnormal, else 1023)

    # Extract exponent e = (bits >> 52) - bias
    a.ushr_2d_52(1, 0)
    a.sub_2d(1, 1, 2)            # v1 = signed int64 exponent e
    a.scvtf_2d(1, 1)             # v1 = double(e)

    # Extract mantissa m in [1, 2)
    a.ldr_const(2, "U64_MANT_MASK")
    a.and_16b(0, 0, 2)
    a.ldr_const(2, "U64_ONE_BITS")
    a.orr_16b(0, 0, 2)           # v0 = m in [1, 2)

    # If m > sqrt(2): m *= 0.5, e += 1 (branchless NEON)
    a.ldr_const(2, "SQRT2")
    a.fcmgt_2d(3, 0, 2)          # v3 = mask (m > sqrt(2))
    a.ldr_const(4, "HALF")
    a.fmul_2d(4, 0, 4)           # v4 = 0.5 * m
    a.mov_16b(5, 3)
    a.bsl_16b(5, 4, 0)           # v5 = adjusted m in [sqrt(0.5), sqrt(2)]
    a.ldr_const(4, "ONE")
    a.fadd_2d(6, 1, 4)           # v6 = e + 1
    a.bsl_16b(3, 6, 1)           # v3 = adjusted e

    # u = (m - 1) / (m + 1), w = u * u, w2 = w * w
    a.fsub_2d(0, 5, 4)           # m - 1
    a.fadd_2d(1, 5, 4)           # m + 1
    a.fdiv_2d(0, 0, 1)           # v0 = u
    a.fmul_2d(1, 0, 0)           # v1 = w = u^2
    a.fmul_2d(6, 1, 1)           # v6 = w2 = w^2

    # 2-way Estrin even/odd Horner (half latency on Apple Silicon 4-pipe FP64!)
    # P_even(w2) = 1 + c5*w2 + c9*w2^2 + c13*w2^3 + c17*w2^4  in v2
    # P_odd(w2)  = c3 + c7*w2 + c11*w2^2 + c15*w2^3 + c19*w2^4 in v4
    a.ldr_const(2, "LOG_C17")
    a.ldr_const(4, "LOG_C19")
    for ce, co in ((13, 15), (9, 11), (5, 7)):
        a.ldr_const(5, f"LOG_C{ce}"); a.fmla_2d(5, 2, 6); a.mov_16b(2, 5)
        a.ldr_const(5, f"LOG_C{co}"); a.fmla_2d(5, 4, 6); a.mov_16b(4, 5)
    a.ldr_const(5, "ONE");    a.fmla_2d(5, 2, 6)  # v5 = P_even
    a.ldr_const(2, "LOG_C3"); a.fmla_2d(2, 4, 6)  # v2 = P_odd
    a.fmla_2d(5, 2, 1)                            # v5 = P_even + w * P_odd

    # ln(m) = 2 * u * v5
    a.ldr_const(4, "TWO")
    a.fmul_2d(0, 0, 4)
    a.fmul_2d(0, 0, 5)           # v0 = ln(m)

    # ln(x) = e * LN2_HI + (ln(m) + e * LN2_LO)
    a.ldr_const(4, "LN2_LO")
    a.fmla_2d(0, 3, 4)
    a.ldr_const(4, "LN2_HI")
    a.fmla_2d(0, 3, 4)
    a.ret()


def emit_vec_sincos(a: AArch64Asm) -> None:
    """
    vec_sincos: v0.2d (|x| <= 2^19) -> v0.2d = cos(x), v1.2d = sin(x).
    3-part Cody-Waite reduction to [-pi/4, pi/4] + degree-15/16 Taylor +
    branchless 4-quadrant NEON reconstruction.
    Clobbers v0..v7. Zero GPR clobbers. Max abs err < 6.7e-16 for |x| <= 2^19.
    """
    a.label("vec_sincos")
    a.ldr_const(1, "INV_PIO2")
    a.fmul_2d(1, 0, 1)
    a.frintn_2d(1, 1)            # v1 = k_f
    a.fcvtzs_2d(7, 1)            # v7 = k_i (int64)

    a.ldr_const(2, "PIO2_HI")
    a.fmls_2d(0, 1, 2)
    a.ldr_const(2, "PIO2_MID")
    a.fmls_2d(0, 1, 2)
    a.ldr_const(2, "PIO2_LO")
    a.fmls_2d(0, 1, 2)           # v0 = r in [-pi/4, pi/4]
    a.fmul_2d(1, 0, 0)           # v1 = r^2
    a.fmul_2d(6, 1, 1)           # v6 = r^4

    # 2-way Estrin sin(r) = r + r^3 * (sin_e(r^4) + r^2 * sin_o(r^4))
    a.ldr_const(2, "SIN_C15")    # sin_e: S3 + r4*(S7 + r4*(S11 + r4*S15))
    a.ldr_const(3, "SIN_C13")    # sin_o: S5 + r4*(S9 + r4*S13)
    a.ldr_const(4, "SIN_C11"); a.fmla_2d(4, 2, 6); a.mov_16b(2, 4)
    a.ldr_const(5, "SIN_C9");  a.fmla_2d(5, 3, 6); a.mov_16b(3, 5)
    a.ldr_const(4, "SIN_C7");  a.fmla_2d(4, 2, 6); a.mov_16b(2, 4)
    a.ldr_const(5, "SIN_C5");  a.fmla_2d(5, 3, 6); a.mov_16b(3, 5)
    a.ldr_const(4, "SIN_C3");  a.fmla_2d(4, 2, 6)
    a.fmla_2d(4, 3, 1)           # v4 = sin_p
    a.fmul_2d(3, 0, 1)           # r^3
    a.mov_16b(2, 0)
    a.fmla_2d(2, 3, 4)
    a.mov_16b(4, 2)              # v4 = sin(r)

    # 2-way Estrin cos(r) = 1 + r^2 * (cos_e(r^4) + r^2 * cos_o(r^4))
    a.ldr_const(2, "COS_C14")    # cos_e: C2 + r4*(C6 + r4*(C10 + r4*C14))
    a.ldr_const(3, "COS_C16")    # cos_o: C4 + r4*(C8 + r4*(C12 + r4*C16))
    a.ldr_const(5, "COS_C10"); a.fmla_2d(5, 2, 6); a.mov_16b(2, 5)
    a.ldr_const(0, "COS_C12"); a.fmla_2d(0, 3, 6); a.mov_16b(3, 0)
    a.ldr_const(5, "COS_C6");  a.fmla_2d(5, 2, 6); a.mov_16b(2, 5)
    a.ldr_const(0, "COS_C8");  a.fmla_2d(0, 3, 6); a.mov_16b(3, 0)
    a.ldr_const(5, "COS_C2");  a.fmla_2d(5, 2, 6)
    a.ldr_const(0, "COS_C4");  a.fmla_2d(0, 3, 6)
    a.fmla_2d(5, 0, 1)           # v5 = cos_p
    a.ldr_const(0, "ONE")
    a.fmla_2d(0, 1, 5)
    a.mov_16b(5, 0)              # v5 = cos(r)

    a.ldr_const(2, "U64_ONE")
    a.and_16b(3, 7, 2)
    a.cmeq_2d(3, 3, 2)           # swap_mask

    a.mov_16b(0, 3)
    a.bsl_16b(0, 4, 5)           # v0 = cos_abs
    a.mov_16b(1, 3)
    a.bsl_16b(1, 5, 4)           # v1 = sin_abs

    a.ldr_const(6, "U64_TWO")
    a.ldr_const(5, "U64_SIGN_BIT")
    a.and_16b(3, 7, 6)
    a.cmeq_2d(3, 3, 6)
    a.and_16b(3, 3, 5)
    a.eor_16b(1, 1, 3)           # v1 = sin(x)

    a.add_2d(7, 7, 2)            # k_i + 1
    a.and_16b(3, 7, 6)
    a.cmeq_2d(3, 3, 6)
    a.and_16b(3, 3, 5)
    a.eor_16b(0, 0, 3)           # v0 = cos(x)
    a.ret()


# =============================================================================
# STAGE 1 SUBROUTINES: Scaled-Pivot 6x6 Cholesky + Inverse, Sandwich SE, Panel FE
# =============================================================================

def emit_cholesky_solve_inv6(a: AArch64Asm) -> None:
    """
    cholesky_solve_inv6:
      Inputs via x29 (main frame):
        G[6x6] at [x29 + S_MAT_G], g[6] at [x29 + S_VEC_G],
        theta_out ptr at [x29 + S_CUR_THETA_PTR]
      Uses scaled per-diagonal pivot guard: s > max(1e-30, G[i,i] * 1e-12).
      Returns x0 = 1 on success, 0 if singular/non-PD.
    """
    a.label("cholesky_solve_inv6")
    a.stp_x_pre(21, 30, SP, -16)

    # Zero L[36] at [x29 + S_MAT_L] (compact loop)
    a.add_imm(1, 29, S_MAT_L)
    a.ldr_const(0, "ZERO")
    a.movz(2, 0)
    a.label("chol_zero_l")
    a.str_q_reg(0, 1, 2); a.add_imm(2, 2, 16); a.cmp_imm(2, 288); a.b_cond("lo", "chol_zero_l")

    a.add_imm(10, 29, S_MAT_G)       # x10 = G_base
    a.add_imm(11, 29, S_MAT_L)       # x11 = L_base
    a.ldr_const(15, "CHOL_EPS")      # d15 = 1e-30
    a.ldr_const(16, "CHOL_REL_TOL")  # d16 = 1e-12

    a.movz(2, 0)                     # i = 0
    a.label("chol_i")
    a.movz(3, 0)                     # j = 0
    a.label("chol_j")
    a.movz(0, 6)
    a.mul(4, 2, 0)                   # i*6
    a.add_reg(5, 4, 3)               # i*6 + j
    a.lsl_imm(5, 5, 3)
    a.ldr_d_reg(0, 10, 5)            # d0 = s = G[i, j]

    a.cbz(3, "chol_k_done")
    a.movz(6, 0)
    a.movz(0, 6)
    a.mul(7, 3, 0)                   # j*6
    a.label("chol_k")
    a.add_reg(8, 4, 6)
    a.lsl_imm(8, 8, 3)
    a.ldr_d_reg(1, 11, 8)            # L[i, k]
    a.add_reg(9, 7, 6)
    a.lsl_imm(9, 9, 3)
    a.ldr_d_reg(2, 11, 9)            # L[j, k]
    a.fmsub_d(0, 1, 2, 0)
    a.add_imm(6, 6, 1)
    a.cmp_reg(6, 3)
    a.b_cond("lo", "chol_k")
    a.label("chol_k_done")

    a.cmp_reg(2, 3)
    a.b_cond("ne", "chol_offdiag")
    # Diagonal: require s > max(1e-30, G[i,i] * 1e-12)
    a.ldr_d_reg(1, 10, 5)            # G[i, i]
    a.fmul_d(1, 1, 16)               # G[i, i] * 1e-12
    a.fmax_d(1, 1, 15)               # piv_tol
    a.fcmp_d(0, 1)
    a.b_cond("le", "chol_fail")
    a.fsqrt_d(0, 0)
    a.str_d_reg(0, 11, 5)
    a.b("chol_j_next")

    a.label("chol_offdiag")
    a.movz(0, 6)
    a.mul(7, 3, 0)
    a.add_reg(7, 7, 3)
    a.lsl_imm(7, 7, 3)
    a.ldr_d_reg(1, 11, 7)            # L[j, j]
    a.fdiv_d(0, 0, 1)
    a.str_d_reg(0, 11, 5)

    a.label("chol_j_next")
    a.add_imm(3, 3, 1)
    a.cmp_reg(3, 2)
    a.b_cond("ls", "chol_j")
    a.add_imm(2, 2, 1)
    a.cmp_imm(2, P_REG)
    a.b_cond("lo", "chol_i")

    # Forward solve L w = g
    a.add_imm(12, 29, S_VEC_G)
    a.add_imm(13, 29, S_VEC_W)
    a.movz(2, 0)
    a.label("fwd_i")
    a.lsl_imm(5, 2, 3)
    a.ldr_d_reg(0, 12, 5)
    a.cbz(2, "fwd_k_done")
    a.movz(0, 6)
    a.mul(4, 2, 0)
    a.movz(6, 0)
    a.label("fwd_k")
    a.add_reg(8, 4, 6)
    a.lsl_imm(8, 8, 3)
    a.ldr_d_reg(1, 11, 8)
    a.lsl_imm(9, 6, 3)
    a.ldr_d_reg(2, 13, 9)
    a.fmsub_d(0, 1, 2, 0)
    a.add_imm(6, 6, 1)
    a.cmp_reg(6, 2)
    a.b_cond("lo", "fwd_k")
    a.label("fwd_k_done")
    a.movz(0, 6)
    a.mul(4, 2, 0)
    a.add_reg(4, 4, 2)
    a.lsl_imm(4, 4, 3)
    a.ldr_d_reg(1, 11, 4)
    a.fdiv_d(0, 0, 1)
    a.str_d_reg(0, 13, 5)
    a.add_imm(2, 2, 1)
    a.cmp_imm(2, P_REG)
    a.b_cond("lo", "fwd_i")

    # Backward solve L^T theta = w
    a.ldr_x(14, 29, S_CUR_THETA_PTR)
    a.movz(2, P_REG - 1)
    a.label("bwd_i")
    a.lsl_imm(5, 2, 3)
    a.ldr_d_reg(0, 13, 5)
    a.add_imm(6, 2, 1)
    a.cmp_imm(6, P_REG)
    a.b_cond("hs", "bwd_k_done")
    a.label("bwd_k")
    a.movz(0, 6)
    a.mul(4, 6, 0)
    a.add_reg(4, 4, 2)
    a.lsl_imm(4, 4, 3)
    a.ldr_d_reg(1, 11, 4)
    a.lsl_imm(9, 6, 3)
    a.ldr_d_reg(2, 14, 9)
    a.fmsub_d(0, 1, 2, 0)
    a.add_imm(6, 6, 1)
    a.cmp_imm(6, P_REG)
    a.b_cond("lo", "bwd_k")
    a.label("bwd_k_done")
    a.movz(0, 6)
    a.mul(4, 2, 0)
    a.add_reg(4, 4, 2)
    a.lsl_imm(4, 4, 3)
    a.ldr_d_reg(1, 11, 4)
    a.fdiv_d(0, 0, 1)
    a.str_d_reg(0, 14, 5)
    a.cbz(2, "bwd_done")
    a.sub_imm(2, 2, 1)
    a.b("bwd_i")
    a.label("bwd_done")

    # Compute L^-1 into S_MAT_G
    a.ldr_const(0, "ZERO")
    a.movz(2, 0)
    a.label("chol_zero_linv")
    a.str_q_reg(0, 10, 2); a.add_imm(2, 2, 16); a.cmp_imm(2, 288); a.b_cond("lo", "chol_zero_linv")
    a.ldr_const(14, "ONE")

    a.movz(3, 0)
    a.label("linv_j")
    a.movz(0, 6)
    a.mul(4, 3, 0)
    a.add_reg(4, 4, 3)
    a.lsl_imm(4, 4, 3)
    a.ldr_d_reg(1, 11, 4)
    a.fdiv_d(0, 14, 1)
    a.str_d_reg(0, 10, 4)

    a.add_imm(2, 3, 1)
    a.cmp_imm(2, P_REG)
    a.b_cond("hs", "linv_j_next")
    a.label("linv_i")
    a.ldr_const(0, "ZERO")
    a.mov_reg(6, 3)
    a.movz(1, 6)
    a.mul(4, 2, 1)
    a.label("linv_k")
    a.add_reg(8, 4, 6)
    a.lsl_imm(8, 8, 3)
    a.ldr_d_reg(1, 11, 8)
    a.movz(1, 6)
    a.mul(9, 6, 1)
    a.add_reg(9, 9, 3)
    a.lsl_imm(9, 9, 3)
    a.ldr_d_reg(2, 10, 9)
    a.fmsub_d(0, 1, 2, 0)
    a.add_imm(6, 6, 1)
    a.cmp_reg(6, 2)
    a.b_cond("lo", "linv_k")

    a.add_reg(8, 4, 2)
    a.lsl_imm(8, 8, 3)
    a.ldr_d_reg(1, 11, 8)
    a.fdiv_d(0, 0, 1)
    a.add_reg(8, 4, 3)
    a.lsl_imm(8, 8, 3)
    a.str_d_reg(0, 10, 8)
    a.add_imm(2, 2, 1)
    a.cmp_imm(2, P_REG)
    a.b_cond("lo", "linv_i")

    a.label("linv_j_next")
    a.add_imm(3, 3, 1)
    a.cmp_imm(3, P_REG)
    a.b_cond("lo", "linv_j")

    # G_inv = (L^-1)^T * (L^-1)
    a.add_imm(12, 29, S_MAT_GINV)
    a.movz(2, 0)
    a.label("ginv_i")
    a.movz(3, 0)
    a.label("ginv_j")
    a.ldr_const(0, "ZERO")
    a.mov_reg(6, 2)
    a.cmp_reg(3, 2)
    a.b_cond("ls", "ginv_k")
    a.mov_reg(6, 3)
    a.label("ginv_k")
    a.movz(1, 6)
    a.mul(4, 6, 1)
    a.add_reg(8, 4, 2)
    a.lsl_imm(8, 8, 3)
    a.ldr_d_reg(1, 10, 8)
    a.add_reg(9, 4, 3)
    a.lsl_imm(9, 9, 3)
    a.ldr_d_reg(2, 10, 9)
    a.fmadd_d(0, 1, 2, 0)
    a.add_imm(6, 6, 1)
    a.cmp_imm(6, P_REG)
    a.b_cond("lo", "ginv_k")

    a.movz(1, 6)
    a.mul(4, 2, 1)
    a.add_reg(4, 4, 3)
    a.lsl_imm(4, 4, 3)
    a.str_d_reg(0, 12, 4)
    a.add_imm(3, 3, 1)
    a.cmp_imm(3, P_REG)
    a.b_cond("lo", "ginv_j")
    a.add_imm(2, 2, 1)
    a.cmp_imm(2, P_REG)
    a.b_cond("lo", "ginv_i")

    a.movz(0, 1)
    a.ldp_x_post(21, 30, SP, 16)
    a.ret()

    a.label("chol_fail")
    a.movz(0, 0)
    a.ldp_x_post(21, 30, SP, 16)
    a.ret()


def emit_sandwich_se6(a: AArch64Asm) -> None:
    """NEON .2d sandwich_se6: x0=se_out_ptr, d0=scale, G_inv at S_MAT_GINV, M at S_MAT_L."""
    a.label("sandwich_se6")
    a.stp_x_pre(21, 30, SP, -16)
    a.mov_reg(14, 0)
    a.mov_16b(15, 0)
    a.add_imm(10, 29, S_MAT_G)
    a.add_imm(11, 29, S_MAT_L)
    a.add_imm(12, 29, S_MAT_GINV)

    a.movz(2, 0)
    a.label("sw_i")
    a.ldr_const(0, "ZERO")
    a.mov_16b(1, 0)
    a.mov_16b(2, 0)
    a.movz(6, 48)
    a.mul(4, 2, 6)
    a.add_reg(5, 12, 4)
    a.movz(3, 0)
    a.label("sw_k")
    a.lsl_imm(7, 3, 3)
    a.add_reg(8, 5, 7)
    a.ld1r_2d(3, 8)
    a.mul(7, 3, 6)
    a.add_reg(8, 11, 7)
    a.ldr_q(4, 8, 0)
    a.ldr_q(5, 8, 16)
    a.ldr_q(6, 8, 32)
    a.fmla_2d(0, 3, 4)
    a.fmla_2d(1, 3, 5)
    a.fmla_2d(2, 3, 6)
    a.add_imm(3, 3, 1)
    a.cmp_imm(3, P_REG)
    a.b_cond("lo", "sw_k")
    a.add_reg(8, 10, 4)
    a.str_q(0, 8, 0)
    a.str_q(1, 8, 16)
    a.str_q(2, 8, 32)
    a.add_imm(2, 2, 1)
    a.cmp_imm(2, P_REG)
    a.b_cond("lo", "sw_i")

    a.ldr_const(14, "ZERO")
    a.movz(2, 0)
    a.label("sw_diag")
    a.movz(6, 48)
    a.mul(4, 2, 6)
    a.add_reg(7, 10, 4)
    a.add_reg(8, 12, 4)
    a.ldr_q(0, 7, 0)
    a.ldr_q(1, 8, 0)
    a.fmul_2d(0, 0, 1)
    a.ldr_q(2, 7, 16)
    a.ldr_q(3, 8, 16)
    a.fmla_2d(0, 2, 3)
    a.ldr_q(2, 7, 32)
    a.ldr_q(3, 8, 32)
    a.fmla_2d(0, 2, 3)
    a.faddp_d(0, 0)
    a.fmul_d(0, 0, 15)
    a.fmax_d(0, 0, 14)
    a.fsqrt_d(0, 0)
    a.lsl_imm(7, 2, 3)
    a.str_d_reg(0, 14, 7)
    a.add_imm(2, 2, 1)
    a.cmp_imm(2, P_REG)
    a.b_cond("lo", "sw_diag")

    a.ldp_x_post(21, 30, SP, 16)
    a.ret()


def _emit_outer6_accum(a: AArch64Asm, mat_reg: int, vec_buf_reg: int, v0: int, v1: int, v2: int) -> None:
    """NEON .2d 6x6 outer product accumulate for M_bank / M_dk (called once per bank/quarter)."""
    a.str_q(v0, vec_buf_reg, 0)
    a.str_q(v1, vec_buf_reg, 16)
    a.str_q(v2, vec_buf_reg, 32)
    for row in range(6):
        a.add_imm(9, vec_buf_reg, row * 8)
        a.ld1r_2d(10, 9)
        off = row * 48
        a.ldr_q(11, mat_reg, off + 0)
        a.ldr_q(12, mat_reg, off + 16)
        a.ldr_q(13, mat_reg, off + 32)
        a.fmla_2d(11, 10, v0)
        a.fmla_2d(12, 10, v1)
        a.fmla_2d(13, 10, v2)
        a.str_q(11, mat_reg, off + 0)
        a.str_q(12, mat_reg, off + 16)
        a.str_q(13, mat_reg, off + 32)


def emit_estimate_panel_fe(a: AArch64Asm) -> None:
    """
    Zero-spill Stage 1 Panel FE estimator:
      - Pass 1A keeps ALL 12 upper-block-triangle vectors of G[6x6] in v4..v15,
        g[0..5] in v20..v22, and tss in d23 across the ENTIRE observation loop
        (zero G/g/tss loads/stores inside the 6,919-obs loop!), and saves bank
        means (my, mz[0..5]) to scratch[S_MEANS_PTR].
      - Mirrors the 6 lower-triangle blocks once via trn1.2d / trn2.2d.
      - Pass 1B loads saved bank means directly from scratch (no second mean pass!).
    """
    a.label("estimate_panel_fe")
    a.stp_x_pre(21, 22, SP, -48)
    a.str_x(23, SP, 16)
    a.str_x(24, SP, 24)
    a.str_x(25, SP, 32)
    a.str_x(30, SP, 40)

    # Zero register-pinned accumulators: G upper blocks (v4..v15), g (v20..v22), tss (d23)
    a.ldr_const(4, "ZERO")
    for vr in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23):
        a.mov_16b(vr, 4)

    # Panel array pointers
    a.ldr_x(21, 29, S_CUR_Y_PTR)
    a.ldr_x(22, 29, S_CUR_YLAG_PTR)
    a.ldr_x(0, 29, S_PANEL_PTR)
    a.ldr_x(1, 29, S_N_OBS_BYTES)
    a.lsl_imm(2, 1, 2)               # 4 * n_obs_bytes
    a.add_reg(23, 0, 2)              # x0_unemp
    a.add_reg(24, 23, 1)             # x1_gdp
    a.add_reg(25, 24, 1)             # x2_bbb
    a.add_reg(14, 25, 1)             # x3_slope
    a.add_reg(15, 14, 1)             # x4_hpi

    a.ldr_x(0, 29, S_BANK_PTR)
    a.ldr_x(1, 29, S_N_BANKS_BYTES)
    a.movz(2, 6)
    a.mul(2, 1, 2)
    a.add_reg(16, 0, 2)              # x16 = bank_start
    a.add_reg(17, 16, 1)             # x17 = bank_count
    a.ldr_x(13, 29, S_MEANS_PTR)     # x13 = saved means base (64 B / bank)
    a.ldr_x(12, 29, S_N_BANKS)       # x12 = n_banks

    # === PASS 1A: Within-bank demeaning + zero-spill 12-reg G accumulation ===
    a.movz(0, 0)                     # b = 0
    a.label("p1a_bank_loop")
    a.lsl_imm(1, 0, 3)
    a.ldr_x_reg(2, 16, 1)            # s
    a.ldr_x_reg(3, 17, 1)            # c
    a.lsl_imm(4, 2, 3)               # byte_off
    a.add_reg(5, 2, 3)
    a.lsl_imm(5, 5, 3)               # byte_end

    # 2-obs-wide NEON mean loop across contiguous SoA panel arrays (2x faster!)
    a.ldr_const(16, "ZERO")
    a.mov_16b(17, 16)
    a.mov_16b(18, 16)
    a.mov_16b(19, 16)
    a.mov_16b(24, 16)                # sum_y_2d
    a.mov_16b(25, 16)                # sum_ylag_2d
    a.mov_16b(26, 16)                # sum_x0_2d
    a.mov_16b(27, 16)                # sum_x1_2d
    a.mov_16b(28, 16)                # sum_x2_2d
    a.mov_16b(29, 16)                # sum_x3_2d
    a.mov_16b(30, 16)                # sum_x4_2d

    a.sub_imm(8, 5, 8)               # byte_end - 8 (pair limit)
    a.mov_reg(6, 4)
    a.cmp_reg(6, 8)
    a.b_cond("hs", "p1a_mean_tail")
    a.label("p1a_mean_pair")
    a.ldr_q_reg(0, 21, 6); a.fadd_2d(24, 24, 0)
    a.ldr_q_reg(1, 22, 6); a.fadd_2d(25, 25, 1)
    a.ldr_q_reg(2, 23, 6); a.fadd_2d(26, 26, 2)
    a.ldr_q_reg(3, 24, 6); a.fadd_2d(27, 27, 3)
    a.ldr_q_reg(0, 25, 6); a.fadd_2d(28, 28, 0)
    a.ldr_q_reg(1, 14, 6); a.fadd_2d(29, 29, 1)
    a.ldr_q_reg(2, 15, 6); a.fadd_2d(30, 30, 2)
    a.add_imm(6, 6, 16)
    a.cmp_reg(6, 8)
    a.b_cond("lo", "p1a_mean_pair")

    a.label("p1a_mean_tail")
    a.faddp_d(16, 24)
    a.faddp_d(0, 25); a.faddp_d(1, 26); a.trn1_2d(17, 0, 1)
    a.faddp_d(0, 27); a.faddp_d(1, 28); a.trn1_2d(18, 0, 1)
    a.faddp_d(0, 29); a.faddp_d(1, 30); a.trn1_2d(19, 0, 1)
    a.cmp_reg(6, 5)
    a.b_cond("hs", "p1a_mean_done")
    a.ldr_d_reg(0, 21, 6); a.fadd_d(16, 16, 0)
    a.ldr_d_reg(0, 22, 6); a.ldr_d_reg(1, 23, 6); a.trn1_2d(0, 0, 1); a.fadd_2d(17, 17, 0)
    a.ldr_d_reg(0, 24, 6); a.ldr_d_reg(1, 25, 6); a.trn1_2d(0, 0, 1); a.fadd_2d(18, 18, 0)
    a.ldr_d_reg(0, 14, 6); a.ldr_d_reg(1, 15, 6); a.trn1_2d(0, 0, 1); a.fadd_2d(19, 19, 0)
    a.label("p1a_mean_done")

    a.ucvtf_d_x(0, 3)
    a.ldr_const(1, "ONE")
    a.fdiv_d(0, 1, 0)
    a.fmul_d(16, 16, 0)              # my
    a.dup_2d_elem0(0, 0)
    a.fmul_2d(17, 17, 0)             # mz[0..1]
    a.fmul_2d(18, 18, 0)             # mz[2..3]
    a.fmul_2d(19, 19, 0)             # mz[4..5]

    # Save bank means for Pass 1B (64 B / bank at x13 + b*64)
    a.lsl_imm(7, 0, 6)
    a.add_reg(7, 13, 7)
    a.str_d(16, 7, 0)
    a.str_q(17, 7, 16)
    a.str_q(18, 7, 32)
    a.str_q(19, 7, 48)

    # Zero-spill observation accumulation loop
    a.mov_reg(6, 4)
    a.label("p1a_acc_loop")
    a.ldr_d_reg(0, 21, 6)
    a.fsub_d(0, 0, 16)               # yt
    a.fmadd_d(23, 0, 0, 23)          # tss += yt^2
    a.dup_2d_elem0(3, 0)             # v3 = [yt, yt]

    a.ldr_d_reg(0, 22, 6)
    a.ldr_d_reg(1, 23, 6)
    a.trn1_2d(0, 0, 1)
    a.fsub_2d(0, 0, 17)              # v0 = zt[0..1]
    a.ldr_d_reg(1, 24, 6)
    a.ldr_d_reg(2, 25, 6)
    a.trn1_2d(1, 1, 2)
    a.fsub_2d(1, 1, 18)              # v1 = zt[2..3]
    a.ldr_d_reg(2, 14, 6)
    a.ldr_d_reg(25, 15, 6)
    a.trn1_2d(2, 2, 25)
    a.fsub_2d(2, 2, 19)              # v2 = zt[4..5]

    a.fmla_2d(20, 0, 3)              # g[0..1]
    a.fmla_2d(21, 1, 3)              # g[2..3]
    a.fmla_2d(22, 2, 3)              # g[4..5]

    # 12-register upper-block-triangle outer product (alternating v24/v25 for 4-pipe ILP!)
    a.dup_2d_elem0(24, 0); a.dup_2d_elem1(25, 0)
    a.fmla_2d(4, 24, 0); a.fmla_2d(5, 24, 1); a.fmla_2d(6, 24, 2)
    a.fmla_2d(7, 25, 0); a.fmla_2d(8, 25, 1); a.fmla_2d(9, 25, 2)
    a.dup_2d_elem0(24, 1); a.dup_2d_elem1(25, 1)
    a.fmla_2d(10, 24, 1); a.fmla_2d(11, 24, 2)
    a.fmla_2d(12, 25, 1); a.fmla_2d(13, 25, 2)
    a.dup_2d_elem0(24, 2); a.dup_2d_elem1(25, 2)
    a.fmla_2d(14, 24, 2)
    a.fmla_2d(15, 25, 2)

    a.add_imm(6, 6, 8)
    a.cmp_reg(6, 5)
    a.b_cond("lo", "p1a_acc_loop")

    a.add_imm(0, 0, 1)
    a.cmp_reg(0, 12)
    a.b_cond("lo", "p1a_bank_loop")

    # Store full symmetric G[6x6] to S_MAT_G (mirroring 3 off-diagonal 2x2 blocks via trn1/trn2)
    a.add_imm(10, 29, S_MAT_G)
    a.str_q(4, 10, 0);   a.str_q(5, 10, 16);  a.str_q(6, 10, 32)    # row 0
    a.str_q(7, 10, 48);  a.str_q(8, 10, 64);  a.str_q(9, 10, 80)    # row 1
    a.trn1_2d(0, 5, 8);  a.trn2_2d(1, 5, 8)                         # transpose(G[0..1, 2..3])
    a.str_q(0, 10, 96);  a.str_q(10, 10, 112); a.str_q(11, 10, 128) # row 2
    a.str_q(1, 10, 144); a.str_q(12, 10, 160); a.str_q(13, 10, 176) # row 3
    a.trn1_2d(0, 6, 9);  a.trn2_2d(1, 6, 9)                         # transpose(G[0..1, 4..5])
    a.trn1_2d(2, 11, 13); a.trn2_2d(3, 11, 13)                      # transpose(G[2..3, 4..5])
    a.str_q(0, 10, 192); a.str_q(2, 10, 208); a.str_q(14, 10, 224)  # row 4
    a.str_q(1, 10, 240); a.str_q(3, 10, 256); a.str_q(15, 10, 272)  # row 5

    a.add_imm(11, 29, S_VEC_G)
    a.str_q(20, 11, 0)
    a.str_q(21, 11, 16)
    a.str_q(22, 11, 32)
    a.str_d(23, 29, S_TSS)

    # Solve Cholesky G * theta = g and G_inv
    a.bl("cholesky_solve_inv6")
    a.cbz(0, "p1_singular")

    # === PASS 1B: Alpha, residuals, Bank-Clustered & DK scores (reusing saved means!) ===
    a.add_imm(10, 29, S_MAT_L)
    a.ldr_const(0, "ZERO")
    a.movz(2, 0)
    a.label("p1b_zero_mb")
    a.str_q_reg(0, 10, 2); a.add_imm(2, 2, 16); a.cmp_imm(2, 288); a.b_cond("lo", "p1b_zero_mb")

    a.ldr_x(11, 29, S_SCRATCH_PTR)   # x11 = H_time
    a.ldr_x(1, 29, S_N_QUARTERS)
    a.movz(2, 48)
    a.mul(1, 1, 2)
    a.movz(2, 0)
    a.label("p1b_zero_ht")
    a.str_q_reg(0, 11, 2)
    a.add_imm(2, 2, 16)
    a.cmp_reg(2, 1)
    a.b_cond("lo", "p1b_zero_ht")

    a.ldr_x(12, 29, S_CUR_THETA_PTR)
    a.ldr_q(24, 12, 0)
    a.ldr_q(25, 12, 16)
    a.ldr_q(26, 12, 32)

    a.ldr_x(0, 29, S_PANEL_PTR)
    a.ldr_x(1, 29, S_N_OBS_BYTES)
    a.movz(2, 9)
    a.mul(2, 1, 2)
    a.add_reg(12, 0, 2)              # x12 = obs_time_id
    a.add_reg(14, 25, 1)             # x3_slope
    a.add_reg(15, 14, 1)             # x4_hpi
    a.ldr_x(0, 29, S_BANK_PTR)
    a.ldr_x(1, 29, S_N_BANKS_BYTES)
    a.movz(2, 6)
    a.mul(2, 1, 2)
    a.add_reg(16, 0, 2)              # x16 = bank_start
    a.add_reg(17, 16, 1)             # x17 = bank_count

    a.ldr_const(27, "ZERO")          # d27 = rss
    a.movz(0, 0)                     # b = 0
    a.label("p1b_bank_loop")
    a.lsl_imm(1, 0, 3)
    a.ldr_x_reg(2, 16, 1)
    a.ldr_x_reg(3, 17, 1)
    a.lsl_imm(4, 2, 3)
    a.add_reg(5, 2, 3)
    a.lsl_imm(5, 5, 3)

    # Load saved bank means from scratch (eliminates second mean pass!)
    a.ldr_x(7, 29, S_MEANS_PTR)
    a.lsl_imm(8, 0, 6)
    a.add_reg(7, 7, 8)
    a.ldr_d(16, 7, 0)                # my
    a.ldr_q(17, 7, 16)               # mz[0..1]
    a.ldr_q(18, 7, 32)               # mz[2..3]
    a.ldr_q(19, 7, 48)               # mz[4..5]

    # alpha[b] = my - dot(mz, theta)
    a.fmul_2d(0, 17, 24)
    a.fmla_2d(0, 18, 25)
    a.fmla_2d(0, 19, 26)
    a.faddp_d(0, 0)
    a.fsub_d(0, 16, 0)
    a.ldr_x(7, 29, S_CUR_ALPHA_PTR)
    a.lsl_imm(8, 0, 3)
    a.str_d_reg(0, 7, 8)

    a.ldr_const(20, "ZERO")
    a.mov_16b(21, 20)
    a.mov_16b(22, 20)
    a.mov_reg(6, 4)
    a.label("p1b_score_loop")
    a.ldr_d_reg(3, 21, 6)
    a.fsub_d(3, 3, 16)               # yt
    a.ldr_d_reg(0, 22, 6)
    a.ldr_d_reg(1, 23, 6)
    a.trn1_2d(0, 0, 1)
    a.fsub_2d(0, 0, 17)
    a.ldr_d_reg(1, 24, 6)
    a.ldr_d_reg(2, 25, 6)
    a.trn1_2d(1, 1, 2)
    a.fsub_2d(1, 1, 18)
    a.ldr_d_reg(2, 14, 6)
    a.ldr_d_reg(4, 15, 6)
    a.trn1_2d(2, 2, 4)
    a.fsub_2d(2, 2, 19)

    a.fmul_2d(4, 0, 24)
    a.fmla_2d(4, 1, 25)
    a.fmla_2d(4, 2, 26)
    a.faddp_d(4, 4)
    a.fsub_d(4, 3, 4)                # e
    a.fmadd_d(27, 4, 4, 27)          # rss += e^2
    a.dup_2d_elem0(4, 4)

    a.fmul_2d(0, 0, 4)
    a.fmul_2d(1, 1, 4)
    a.fmul_2d(2, 2, 4)
    a.fadd_2d(20, 20, 0)
    a.fadd_2d(21, 21, 1)
    a.fadd_2d(22, 22, 2)

    a.ldr_x_reg(7, 12, 6)
    a.movz(8, 48)
    a.mul(7, 7, 8)
    a.add_reg(7, 11, 7)
    a.ldr_q(5, 7, 0)
    a.ldr_q(6, 7, 16)
    a.ldr_q(7, 7, 32)
    a.fadd_2d(5, 5, 0)
    a.fadd_2d(6, 6, 1)
    a.fadd_2d(7, 7, 2)
    a.str_q(5, 7, 0)
    a.str_q(6, 7, 16)
    a.str_q(7, 7, 32)

    a.add_imm(6, 6, 8)
    a.cmp_reg(6, 5)
    a.b_cond("lo", "p1b_score_loop")

    a.add_imm(7, 29, S_VEC_W)
    _emit_outer6_accum(a, 10, 7, 20, 21, 22)

    a.add_imm(0, 0, 1)
    a.ldr_x(1, 29, S_N_BANKS)
    a.cmp_reg(0, 1)
    a.b_cond("lo", "p1b_bank_loop")

    # Within R^2
    a.ldr_d(0, 29, S_TSS)
    a.fcmp_d_zero(0)
    a.b_cond("le", "r2_zero")
    a.fdiv_d(1, 27, 0)
    a.ldr_const(2, "ONE")
    a.fsub_d(27, 2, 1)
    a.b("r2_done")
    a.label("r2_zero")
    a.ldr_const(27, "ZERO")
    a.label("r2_done")
    a.str_d(27, 29, S_TSS)

    # Bank-clustered SEs
    a.ldr_x(1, 29, S_N_BANKS)
    a.ldr_x(2, 29, S_N_OBS)
    a.sub_imm(3, 1, 1)
    a.sub_imm(4, 2, 1)
    a.sub_reg(5, 2, 1)
    a.sub_imm(5, 5, P_REG)
    a.ucvtf_d_x(0, 1)
    a.ucvtf_d_x(1, 3)
    a.fdiv_d(0, 0, 1)
    a.ucvtf_d_x(2, 4)
    a.ucvtf_d_x(3, 5)
    a.fdiv_d(2, 2, 3)
    a.fmul_d(0, 0, 2)
    a.ldr_x(0, 29, S_CUR_SEBANK_PTR)
    a.bl("sandwich_se6")

    # Driscoll-Kraay Lag-L Meat M_dk
    a.add_imm(10, 29, S_MAT_L)
    a.ldr_const(0, "ZERO")
    a.movz(2, 0)
    a.label("dk_zero_m")
    a.str_q_reg(0, 10, 2); a.add_imm(2, 2, 16); a.cmp_imm(2, 288); a.b_cond("lo", "dk_zero_m")

    a.ldr_x(11, 29, S_SCRATCH_PTR)
    a.ldr_x(12, 29, S_N_QUARTERS)
    a.add_imm(7, 29, S_VEC_W)

    a.movz(0, 0)
    a.label("dk_lag0_loop")
    a.movz(1, 48)
    a.mul(2, 0, 1)
    a.add_reg(2, 11, 2)
    a.ldr_q(0, 2, 0)
    a.ldr_q(1, 2, 16)
    a.ldr_q(2, 2, 32)
    _emit_outer6_accum(a, 10, 7, 0, 1, 2)
    a.add_imm(0, 0, 1)
    a.cmp_reg(0, 12)
    a.b_cond("lo", "dk_lag0_loop")

    a.ldr_x(13, 29, S_DK_LAG)
    a.cbz(13, "dk_lags_done")
    a.add_imm(1, 13, 1)
    a.ucvtf_d_x(15, 1)
    a.movz(14, 1)
    a.label("dk_lag_loop")
    a.cmp_reg(14, 12)
    a.b_cond("hs", "dk_lags_done")
    a.ucvtf_d_x(14, 14)
    a.fdiv_d(14, 14, 15)
    a.ldr_const(13, "ONE")
    a.fsub_d(14, 13, 14)
    a.dup_2d_elem0(14, 14)

    a.mov_reg(0, 14)
    a.label("dk_t_loop")
    a.movz(1, 48)
    a.mul(2, 0, 1)
    a.add_reg(2, 11, 2)
    a.sub_reg(3, 0, 14)
    a.mul(3, 3, 1)
    a.add_reg(3, 11, 3)
    a.ldr_q(0, 2, 0); a.ldr_q(1, 2, 16); a.ldr_q(2, 2, 32)
    a.ldr_q(3, 3, 0); a.ldr_q(4, 3, 16); a.ldr_q(5, 3, 32)
    a.fmul_2d(6, 0, 14); a.fmul_2d(7, 1, 14); a.fmul_2d(8, 2, 14)
    a.str_q(6, 7, 0); a.str_q(7, 7, 16); a.str_q(8, 7, 32)
    a.add_imm(4, 29, S_VEC_ZT)
    a.fmul_2d(6, 3, 14); a.fmul_2d(7, 4, 14); a.fmul_2d(8, 5, 14)
    a.str_q(6, 4, 0); a.str_q(7, 4, 16); a.str_q(8, 4, 32)
    for row in range(6):
        a.add_imm(8, 7, row * 8); a.ld1r_2d(9, 8)
        a.add_imm(8, 4, row * 8); a.ld1r_2d(10, 8)
        off = row * 48
        a.ldr_q(11, 10, off + 0); a.ldr_q(12, 10, off + 16); a.ldr_q(13, 10, off + 32)
        a.fmla_2d(11, 9, 3); a.fmla_2d(12, 9, 4); a.fmla_2d(13, 9, 5)
        a.fmla_2d(11, 10, 0); a.fmla_2d(12, 10, 1); a.fmla_2d(13, 10, 2)
        a.str_q(11, 10, off + 0); a.str_q(12, 10, off + 16); a.str_q(13, 10, off + 32)
    a.add_imm(0, 0, 1)
    a.cmp_reg(0, 12)
    a.b_cond("lo", "dk_t_loop")

    a.add_imm(14, 14, 1)
    a.cmp_reg(14, 13)
    a.b_cond("ls", "dk_lag_loop")
    a.label("dk_lags_done")

    a.ldr_x(1, 29, S_N_BANKS)
    a.ldr_x(2, 29, S_N_OBS)
    a.sub_reg(5, 2, 1)
    a.sub_imm(5, 5, P_REG)
    a.ucvtf_d_x(0, 2)
    a.ucvtf_d_x(1, 5)
    a.fdiv_d(0, 0, 1)
    a.ldr_x(0, 29, S_CUR_SEDK_PTR)
    a.bl("sandwich_se6")

    a.ldr_d(0, 29, S_TSS)
    a.movz(0, 1)
    a.ldr_x(23, SP, 16)
    a.ldr_x(24, SP, 24)
    a.ldr_x(25, SP, 32)
    a.ldr_x(30, SP, 40)
    a.ldp_x_post(21, 22, SP, 48)
    a.ret()

    a.label("p1_singular")
    a.movz(0, 0)
    a.ldr_x(23, SP, 16)
    a.ldr_x(24, SP, 24)
    a.ldr_x(25, SP, 32)
    a.ldr_x(30, SP, 40)
    a.ldp_x_post(21, 22, SP, 48)
    a.ret()


# =============================================================================
# STAGE 2: DETERMINISTIC 9-QUARTER BRIDGE (CONTEMPORANEOUS AGGREGATE PATH + WAVG)
# =============================================================================

def _emit_9q_neon_det_body(a: AArch64Asm, odd_lane0_only: bool) -> None:
    """
    Fully-unrolled 9-quarter NEON .2d bridge for Stage 2, accumulating
    contemporaneous system capital S_DET_SYSCAP[q] (2-lane or lane-0-only).
    """
    for q in range(HORIZON_Q):
        a.add_imm(17, 15, q * 8)
        a.ld1r_2d(13, 17)
        a.fadd_2d(13, 13, 6)
        a.fmla_2d(13, 20, 4)
        a.fmax_2d(13, 13, 22)        # rn_next

        a.add_imm(17, 16, q * 8)
        a.ld1r_2d(14, 17)
        a.fadd_2d(14, 14, 7)
        a.fmla_2d(14, 21, 5)         # rp_next

        a.fmul_2d(15, 13, 1)         # nco_q
        a.fsub_2d(16, 13, 4)
        a.fmax_2d(16, 16, 22)        # d_nco
        a.fmul_2d(16, 16, 24)        # resk * d_nco
        a.mov_16b(17, 15)
        a.fmla_2d(17, 16, 1)         # prov_q
        a.fmul_2d(18, 14, 0)         # ppnr_q

        a.fsub_2d(16, 18, 17)        # pretax
        a.fmul_2d(4, 16, 23)         # (1-tax)*pretax
        a.fcmgt_2d(5, 16, 22)
        a.bsl_16b(5, 4, 16)          # net_inc
        a.fadd_2d(8, 8, 5)           # cap += net_inc

        # Accumulate contemporaneous aggregate capital syscap[q]
        if not odd_lane0_only:
            a.ldr_q(4, 29, S_DET_SYSCAP + q * 16)
            a.fadd_2d(4, 4, 8)
            a.str_q(4, 29, S_DET_SYSCAP + q * 16)
        else:
            a.ldr_d(4, 29, S_DET_SYSCAP + q * 16)
            a.fadd_d(4, 4, 8)
            a.str_d(4, 29, S_DET_SYSCAP + q * 16)

        a.fmul_2d(4, 8, 3)           # cet1_q = cap * inv_r
        a.fmin_2d(9, 9, 4)           # cmin = min(cmin, cet1_q)

        a.fadd_2d(10, 10, 15)        # cn += nco_q
        a.fadd_2d(11, 11, 18)        # cpp += ppnr_q
        a.fadd_2d(12, 12, 17)        # cpv += prov_q
        a.mov_16b(4, 13)
        a.mov_16b(5, 14)


def emit_run_9q_det(a: AArch64Asm) -> None:
    """
    run_9q_det:
      Inputs:
        x0 = macro_path ptr (45 doubles)
        x1 = out_cum_nco ptr (6 contiguous bank arrays)
        x2 = out_sys_cet1_path ptr (9 doubles)
      Returns:
        d0 = sys_cet1_min (contemporaneous aggregate min over q=1..9)
        d1 = sys_cum_nco, d2 = sys_cum_ppnr, d3 = b45_share, d4 = b70_share
        [x29 + S_DET_WAVG_MIN] = wavg_bank_cet1_min
        [x29 + S_DET_SYS_END]  = sys_cet1_end (q=9)
    """
    a.label("run_9q_det")
    a.stp_x_pre(21, 22, SP, -64)
    a.str_x(23, SP, 16)
    a.str_x(24, SP, 24)
    a.str_x(25, SP, 32)
    a.str_x(26, SP, 40)
    a.str_x(27, SP, 48)
    a.str_x(30, SP, 56)

    a.mov_reg(27, 1)
    a.str_x(2, 29, S_DET_PATH_PTR)

    # Zero S_DET_SYSCAP[0..8]
    a.ldr_const(0, "ZERO")
    for q in range(HORIZON_Q):
        a.str_q(0, 29, S_DET_SYSCAP + q * 16)

    # Precompute m_nco[0..8] and m_ppnr[0..8]
    a.add_imm(2, 20, 128)            # &nco_theta[0]
    a.add_imm(3, 20, 128 + 144)      # &ppnr_theta[0]
    a.add_imm(15, 29, S_M_NCO)
    a.add_imm(16, 29, S_M_PPNR)
    a.movz(4, 0)
    a.label("det_macro_q")
    a.ldr_const(0, "ZERO")
    a.mov_16b(1, 0)
    a.movz(5, 40)
    a.mul(6, 4, 5)
    a.add_reg(6, 0, 6)
    for k in range(N_MACRO):
        a.ldr_d(2, 6, k * 8)
        a.ldr_d(3, 2, (k + 1) * 8)
        a.fmadd_d(0, 2, 3, 0)
        a.ldr_d(3, 3, (k + 1) * 8)
        a.fmadd_d(1, 2, 3, 1)
    a.lsl_imm(7, 4, 3)
    a.str_d_reg(0, 15, 7)
    a.str_d_reg(1, 16, 7)
    a.add_imm(4, 4, 1)
    a.cmp_imm(4, HORIZON_Q)
    a.b_cond("lo", "det_macro_q")

    a.ld1r_2d(20, 2)                 # v20 = rho_n
    a.ld1r_2d(21, 3)                 # v21 = rho_p
    a.ldr_const(22, "ZERO")
    a.add_imm(4, 29, S_ONE_MINUS_TAX); a.ld1r_2d(23, 4)
    a.add_imm(4, 29, S_RESERVE_K);     a.ld1r_2d(24, 4)
    a.add_imm(4, 29, S_THRESH_MIN);    a.ld1r_2d(25, 4)
    a.add_imm(4, 29, S_THRESH_BUF);    a.ld1r_2d(26, 4)
    a.ldr_const(27, "ONE")

    a.mov_16b(28, 22)                # sys_min_num (wavg bank troughs)
    a.mov_16b(29, 22)                # sys_nco
    a.mov_16b(30, 22)                # sys_ppnr
    a.mov_16b(31, 22)                # cnt45
    a.mov_16b(19, 22)                # cnt70

    a.ldr_x(21, 29, S_BANK_PTR)
    a.ldr_x(1, 29, S_N_BANKS_BYTES)
    a.add_reg(22, 21, 1)             # loans
    a.add_reg(23, 22, 1)             # rwa
    a.add_reg(24, 23, 1)             # cet1_0
    a.add_reg(25, 24, 1)             # nco_0
    a.add_reg(26, 25, 1)             # ppnr_0
    a.ldr_x(10, 29, S_ALPHA_NCO_PTR)
    a.ldr_x(11, 29, S_ALPHA_PPNR_PTR)
    a.ldr_x(12, 29, S_INV_RWA_PTR)
    a.ldr_x(13, 29, S_CAP0_PTR)

    a.mov_imm64(2, 0xFFFFFFFFFFFFFFF0)
    a.and_reg(14, 1, 2)
    a.movz(9, 0)
    a.cbz(14, "det_odd_tail")
    a.label("det_pair_loop")
    a.ldr_q_reg(0, 21, 9)
    a.ldr_q_reg(1, 22, 9)
    a.ldr_q_reg(2, 23, 9)
    a.ldr_q_reg(3, 12, 9)
    a.ldr_q_reg(9, 24, 9)
    a.ldr_q_reg(4, 25, 9)
    a.ldr_q_reg(5, 26, 9)
    a.ldr_q_reg(6, 10, 9)
    a.ldr_q_reg(7, 11, 9)
    a.ldr_q_reg(8, 13, 9)
    a.mov_16b(10, 22)
    a.mov_16b(11, 22)
    a.mov_16b(12, 22)

    _emit_9q_neon_det_body(a, odd_lane0_only=False)

    a.ldr_q_reg(0, 24, 9)
    a.fmul_2d(4, 8, 3)
    a.fsub_2d(5, 0, 9)
    a.fmax_2d(5, 5, 22)
    a.mov_reg(6, 27)
    a.str_q_reg(10, 6, 9); a.add_reg(6, 6, 1)
    a.str_q_reg(12, 6, 9); a.add_reg(6, 6, 1)
    a.str_q_reg(11, 6, 9); a.add_reg(6, 6, 1)
    a.str_q_reg(4, 6, 9);  a.add_reg(6, 6, 1)
    a.str_q_reg(9, 6, 9);  a.add_reg(6, 6, 1)
    a.str_q_reg(5, 6, 9)

    a.fmla_2d(28, 9, 2)
    a.fadd_2d(29, 29, 10)
    a.fadd_2d(30, 30, 11)
    a.fcmgt_2d(4, 25, 9); a.bsl_16b(4, 27, 22); a.fadd_2d(31, 31, 4)
    a.fcmgt_2d(4, 26, 9); a.bsl_16b(4, 27, 22); a.fadd_2d(19, 19, 4)

    a.add_imm(9, 9, 16)
    a.cmp_reg(9, 14)
    a.b_cond("lo", "det_pair_loop")

    # Odd bank tail (compact scalar 9Q loop — saves ~900 B!)
    a.label("det_odd_tail")
    a.ldr_x(2, 29, S_N_BANKS)
    a.tbz(2, 0, "det_reduce")
    a.ldr_d_reg(0, 21, 9)            # va
    a.ldr_d_reg(1, 22, 9)            # vl
    a.ldr_d_reg(2, 23, 9)            # vr
    a.ldr_d_reg(3, 12, 9)            # vinvr
    a.ldr_d_reg(9, 24, 9)            # cmin = c0
    a.ldr_d_reg(4, 25, 9)            # rn
    a.ldr_d_reg(5, 26, 9)            # rp
    a.ldr_d_reg(6, 10, 9)            # an
    a.ldr_d_reg(7, 11, 9)            # ap
    a.ldr_d_reg(8, 13, 9)            # cap
    a.mov_16b(10, 22)                # cn
    a.mov_16b(11, 22)                # cpp
    a.mov_16b(12, 22)                # cpv

    a.add_imm(14, 29, S_DET_SYSCAP)
    a.movz(17, 0)                    # q = 0..8
    a.label("det_odd_q")
    a.lsl_imm(6, 17, 3)              # q * 8
    a.ldr_d_reg(13, 15, 6); a.fadd_d(13, 13, 6); a.fmadd_d(13, 20, 4, 13); a.fmax_d(13, 13, 22)
    a.ldr_d_reg(14, 16, 6); a.fadd_d(14, 14, 7); a.fmadd_d(14, 21, 5, 14)
    a.fmul_d(15, 13, 1)              # nco_q
    a.fsub_d(16, 13, 4); a.fmax_d(16, 16, 22)
    a.fmul_d(16, 16, 24); a.fmadd_d(17, 16, 1, 15)  # prov_q
    a.fmul_d(18, 14, 0)              # ppnr_q
    a.fsub_d(16, 18, 17)             # pretax
    a.fcmp_d_zero(16)
    a.b_cond("le", "det_odd_negpt")
    a.fmul_d(16, 16, 23)
    a.label("det_odd_negpt")
    a.fadd_d(8, 8, 16)               # cap += net_inc
    a.lsl_imm(6, 17, 4)              # q * 16
    a.ldr_d_reg(16, 14, 6); a.fadd_d(16, 16, 8); a.str_d_reg(16, 14, 6)
    a.fmul_d(16, 8, 3); a.fmin_d(9, 9, 16)
    a.fadd_d(10, 10, 15); a.fadd_d(11, 11, 18); a.fadd_d(12, 12, 17)
    a.mov_16b(4, 13); a.mov_16b(5, 14)
    a.add_imm(17, 17, 1); a.cmp_imm(17, HORIZON_Q); a.b_cond("lo", "det_odd_q")

    a.ldr_d_reg(0, 24, 9)
    a.fmul_d(4, 8, 3)
    a.fsub_d(5, 0, 9)
    a.fmax_d(5, 5, 22)
    a.mov_reg(6, 27)
    a.str_d_reg(10, 6, 9); a.add_reg(6, 6, 1)
    a.str_d_reg(12, 6, 9); a.add_reg(6, 6, 1)
    a.str_d_reg(11, 6, 9); a.add_reg(6, 6, 1)
    a.str_d_reg(4, 6, 9);  a.add_reg(6, 6, 1)
    a.str_d_reg(9, 6, 9);  a.add_reg(6, 6, 1)
    a.str_d_reg(5, 6, 9)

    a.faddp_d(28, 28); a.fmadd_d(28, 9, 2, 28)
    a.faddp_d(29, 29); a.fadd_d(29, 29, 10)
    a.faddp_d(30, 30); a.fadd_d(30, 30, 11)
    a.faddp_d(31, 31)
    a.fcmp_d(9, 25); a.b_cond("ge", "det_odd_no45"); a.fadd_d(31, 31, 27)
    a.label("det_odd_no45")
    a.faddp_d(19, 19)
    a.fcmp_d(9, 26); a.b_cond("ge", "det_finish"); a.fadd_d(19, 19, 27)
    a.b("det_finish")

    a.label("det_reduce")
    a.faddp_d(28, 28)
    a.faddp_d(29, 29)
    a.faddp_d(30, 30)
    a.faddp_d(31, 31)
    a.faddp_d(19, 19)

    a.label("det_finish")
    a.ldr_d(5, 29, S_INV_TOTAL_RWA)
    a.ldr_d(6, 29, S_INV_N_BANKS)
    a.ldr_x(7, 29, S_DET_PATH_PTR)

    # Reduce contemporaneous syscap[0..8], store path[0..8], find min_path & end_path
    a.ldr_q(0, 29, S_DET_SYSCAP)
    a.faddp_d(0, 0)
    a.fmul_d(0, 0, 5)                # d0 = ratio[0] = running min_path
    a.str_d(0, 7, 0)
    a.add_imm(8, 29, S_DET_SYSCAP)
    a.movz(9, 1)                     # q = 1..8
    a.label("det_path_loop")
    a.lsl_imm(10, 9, 4)              # q * 16
    a.ldr_q_reg(1, 8, 10)
    a.faddp_d(1, 1)
    a.fmul_d(1, 1, 5)
    a.lsl_imm(10, 9, 3)              # q * 8
    a.str_d_reg(1, 7, 10)
    a.fmin_d(0, 0, 1)
    a.add_imm(9, 9, 1)
    a.cmp_imm(9, HORIZON_Q)
    a.b_cond("lo", "det_path_loop")
    a.str_d(1, 29, S_DET_SYS_END)    # q=8 ratio
    a.fmul_d(7, 28, 5)
    a.str_d(7, 29, S_DET_WAVG_MIN)   # wavg of individual bank troughs

    # d0 = sys_cet1_min (contemporaneous!), d1 = sys_cum_nco, d2 = sys_cum_ppnr
    a.mov_16b(1, 29)
    a.mov_16b(2, 30)
    a.fmul_d(3, 31, 6)
    a.fmul_d(4, 19, 6)

    a.ldr_x(23, SP, 16)
    a.ldr_x(24, SP, 24)
    a.ldr_x(25, SP, 32)
    a.ldr_x(26, SP, 40)
    a.ldr_x(27, SP, 48)
    a.ldr_x(30, SP, 56)
    a.ldp_x_post(21, 22, SP, 64)
    a.ret()


# =============================================================================
# STAGE 3: 4-SCENARIO-WIDE INTERLEAVED NEON .2d MONTE CARLO STRESS FAN
# =============================================================================

def _emit_splitmix64(a: AArch64Asm, state_reg: int, out_reg: int, tmp1: int, tmp2: int) -> None:
    """Advance SplitMix64 state_reg -> out_reg (exact 64-bit mixing)."""
    a.mov_imm64(tmp1, 0x9E3779B97F4A7C15)
    a.add_reg(state_reg, state_reg, tmp1)
    a.mov_reg(out_reg, state_reg)
    a.lsr_imm(tmp1, out_reg, 30)
    a.eor_reg(out_reg, out_reg, tmp1)
    a.mov_imm64(tmp2, 0xBF58476D1CE4E5B9)
    a.mul(out_reg, out_reg, tmp2)
    a.lsr_imm(tmp1, out_reg, 27)
    a.eor_reg(out_reg, out_reg, tmp1)
    a.mov_imm64(tmp2, 0x94D049BB133111EB)
    a.mul(out_reg, out_reg, tmp2)
    a.lsr_imm(tmp1, out_reg, 31)
    a.eor_reg(out_reg, out_reg, tmp1)


def _emit_u64_to_u01_d(a: AArch64Asm, r_in: int, v_out: int, v_half: int, v_scale: int) -> None:
    """Convert raw uint64 r_in -> double u = ((r >> 11) + 0.5) * 2^-53."""
    a.lsr_imm(r_in, r_in, 11)
    a.ucvtf_d_x(v_out, r_in)
    a.fadd_d(v_out, v_out, v_half)
    a.fmul_d(v_out, v_out, v_scale)


def emit_run_mc_fan(a: AArch64Asm) -> None:
    """
    run_mc_fan:
      1. Packs per-bank parameters into an 80-byte/bank L1 AoS hot table and
         zeros a 32-byte/bank L1 accumulator table [mean, worst, b45, b70].
      2. Processes 2 MC scenarios simultaneously (m, m+1):
         - Generates 54 Box-Muller pairs (27 per scenario, exact SplitMix64
           order) in 27 full 2-wide NEON vec_log + vec_sincos calls (zero
           wasted lanes!).
         - Runs the 9-quarter 5x5 Cholesky AR(1) macro recursion in 2-wide
           NEON .2d (lane 0 = m, lane 1 = m+1) -> m_nco[0..8], m_ppnr[0..8].
         - Sweeps all banks with ALL NINE contemporaneous aggregate system
           capital accumulators syscap[0..8] 100% REGISTER-PINNED in v15..v23
           (zero syscap loads/stores inside the bank loop!), ping-pong rn/rp
           registers (zero mov_16b copies), factored prov_rate + fmls, and
           deferred inv_rwa/loans/asset multiplies.
      3. Clean 1-scenario tail if n_mc is odd.
      4. Scatters & normalizes per-bank MC accumulators into STBO output.
    """
    a.label("run_mc_fan")
    a.stp_x_pre(21, 22, SP, -64)
    a.str_x(23, SP, 16)
    a.str_x(24, SP, 24)
    a.str_x(25, SP, 32)
    a.str_x(26, SP, 40)
    a.str_x(27, SP, 48)
    a.str_x(30, SP, 56)

    # 1. Pack bank_hot (80 B/bank) and zero mc_acc_hot (32 B/bank: mean=0, worst=1e30, b45=0, b70=0)
    a.ldr_x(1, 29, S_N_BANKS_BYTES)
    a.ldr_x(2, 29, S_BANK_PTR)
    a.add_reg(3, 2, 1)               # loans
    a.add_reg(4, 3, 1)               # rwa
    a.add_reg(5, 4, 1)               # cet1_0
    a.add_reg(6, 5, 1)               # nco_0
    a.add_reg(7, 6, 1)               # ppnr_0
    a.ldr_x(8, 29, S_ALPHA_NCO_PTR)
    a.ldr_x(9, 29, S_ALPHA_PPNR_PTR)
    a.ldr_x(10, 29, S_INV_RWA_PTR)
    a.ldr_x(11, 29, S_CAP0_PTR)
    a.ldr_x(12, 29, S_BANK_HOT_PTR)
    a.ldr_x(13, 29, S_MC_ACC_HOT_PTR)
    a.ldr_const(10, "ZERO")
    a.ldr_const(11, "BIG_VAL")

    a.movz(14, 0)
    a.label("mc_pack_banks")
    a.ldr_d_reg(0, 2, 14);  a.str_d(0, 12, 0)    # asset
    a.ldr_d_reg(0, 3, 14);  a.str_d(0, 12, 8)    # loans
    a.ldr_d_reg(0, 10, 14); a.str_d(0, 12, 16)   # inv_rwa
    a.ldr_d_reg(0, 5, 14);  a.str_d(0, 12, 24)   # cet1_0
    a.ldr_d_reg(0, 6, 14);  a.str_d(0, 12, 32)   # nco_0
    a.ldr_d_reg(0, 7, 14);  a.str_d(0, 12, 40)   # ppnr_0
    a.ldr_d_reg(0, 8, 14);  a.str_d(0, 12, 48)   # alpha_nco
    a.ldr_d_reg(0, 9, 14);  a.str_d(0, 12, 56)   # alpha_ppnr
    a.ldr_d_reg(0, 11, 14); a.str_d(0, 12, 64)   # cap0
    a.str_d(10, 13, 0)
    a.str_d(11, 13, 8)
    a.str_d(10, 13, 16)
    a.str_d(10, 13, 24)
    a.add_imm(12, 12, 80)
    a.add_imm(13, 13, 32)
    a.add_imm(14, 14, 8)
    a.cmp_reg(14, 1)
    a.b_cond("lo", "mc_pack_banks")

    a.ldr_x(0, 29, S_MC_SEED)
    a.str_x(0, 29, S_RNG_STATE)

    # n_mc_even = n_mc & ~1
    a.ldr_x(26, 29, S_N_MC)
    a.mov_imm64(0, 0xFFFFFFFFFFFFFFFE)
    a.and_reg(26, 26, 0)
    a.movz(27, 0)                    # x27 = m

    # =========================================================================
    # MAIN 2-SCENARIO-WIDE LOOP (m = 0, 2, 4, ... < n_mc_even)
    # =========================================================================
    a.cbz(26, "mc_tail_start")
    a.label("mc_pair_scen_loop")

    # Step 2A: Generate 54 (u1, u2) pairs (27 for m, 27 for m+1 -> 432 B each)
    a.ldr_x(21, 29, S_MC_BM_PTR)     # u1[54]
    a.add_imm(22, 21, 432)           # u2[54]
    a.add_imm(23, 22, 432)           # zc[54]
    a.add_imm(24, 23, 432)           # zs[54]

    a.ldr_x(11, 29, S_RNG_STATE)
    a.ldr_const(16, "HALF")
    a.ldr_const(17, "SCALE_M53")
    a.movz(12, 0)
    a.movz(13, 432)                  # 54 * 8
    a.label("mc2_prng_loop")
    _emit_splitmix64(a, 11, 0, 1, 2); _emit_u64_to_u01_d(a, 0, 0, 16, 17); a.str_d_reg(0, 21, 12)
    _emit_splitmix64(a, 11, 0, 1, 2); _emit_u64_to_u01_d(a, 0, 0, 16, 17); a.str_d_reg(0, 22, 12)
    a.add_imm(12, 12, 8)
    a.cmp_reg(12, 13)
    a.b_cond("lo", "mc2_prng_loop")
    a.str_x(11, 29, S_RNG_STATE)

    # Step 2B: 27 full 2-wide NEON vec_log + vec_sincos Box-Muller pairs (zero wasted lanes!)
    a.ldr_const(18, "TWO_PI")
    a.ldr_const(19, "NEG_TWO")
    a.movz(12, 0)
    a.movz(13, 432)
    a.label("mc2_bm_loop")
    a.ldr_q_reg(0, 21, 12)
    a.bl("vec_log")
    a.fmul_2d(0, 0, 19)
    a.fsqrt_2d(9, 0)
    a.ldr_q_reg(0, 22, 12)
    a.fmul_2d(0, 0, 18)
    a.bl("vec_sincos")
    a.fmul_2d(0, 0, 9)
    a.fmul_2d(1, 1, 9)
    a.str_q_reg(0, 23, 12)
    a.str_q_reg(1, 24, 12)
    a.add_imm(12, 12, 16)
    a.cmp_reg(12, 13)
    a.b_cond("lo", "mc2_bm_loop")

    # Step 2C: 2-wide NEON 5x5 Cholesky AR(1) macro step (lane 0 = m, lane 1 = m+1)!
    # eta[0..4] kept directly in NEON registers v20..v24!
    # z[0..4] packed into v10..v14 directly from zc/zs (offset q*24 for m, 216+q*24 for m+1)!
    a.ldr_const(6, "ZERO")
    for vr in (20, 21, 22, 23, 24):
        a.mov_16b(vr, 6)
    a.add_imm(2, 19, 128 + 720)      # &phi_macro[0]
    a.add_imm(3, 19, 128 + 760)      # &chol_macro[0]
    a.add_imm(5, 20, 128)            # &nco_theta[0]
    a.add_imm(6, 20, 128 + 144)      # &ppnr_theta[0]
    a.add_imm(15, 29, S_MNCO4)       # 9 x 16B m_nco[q]
    a.add_imm(16, 29, S_MPPNR4)      # 9 x 16B m_ppnr[q]
    a.ldr_const(25, "MC_UNEMP_FLR")
    a.ldr_const(26, "MC_BBB_FLR")

    a.movz(12, 0)                    # q = 0..8
    a.movz(11, 0)                    # p_off = q * 24 (0..192)
    a.label("mc2_macro_q")
    # Load z[0..4] for (m, m+1): m at p_off, m+1 at p_off + 216 (27 * 8)
    a.add_imm(13, 11, 216)
    a.ldr_d_reg(0, 23, 11); a.ldr_d_reg(1, 23, 13); a.trn1_2d(10, 0, 1)  # z[0] = zc[0]
    a.ldr_d_reg(0, 24, 11); a.ldr_d_reg(1, 24, 13); a.trn1_2d(11, 0, 1)  # z[1] = zs[0]
    a.add_imm(7, 11, 8);  a.add_imm(8, 13, 8)
    a.ldr_d_reg(0, 23, 7);  a.ldr_d_reg(1, 23, 8);  a.trn1_2d(12, 0, 1)  # z[2] = zc[1]
    a.ldr_d_reg(0, 24, 7);  a.ldr_d_reg(1, 24, 8);  a.trn1_2d(13, 0, 1)  # z[3] = zs[1]
    a.add_imm(7, 11, 16); a.add_imm(8, 13, 16)
    a.ldr_d_reg(0, 23, 7);  a.ldr_d_reg(1, 23, 8);  a.trn1_2d(14, 0, 1)  # z[4] = zc[2]
    a.add_imm(11, 11, 24)

    a.movz(0, 40); a.mul(0, 12, 0)
    a.add_imm(1, 19, 128); a.add_reg(1, 1, 0)  # &base_macro[q*5]
    a.mov_16b(27, 6)                 # sn = 0
    a.mov_16b(28, 6)                 # sp = 0
    for k in range(N_MACRO):
        a.add_imm(7, 2, k * 8); a.ld1r_2d(0, 7)      # phi[k]
        a.fmul_2d(20 + k, 20 + k, 0)                 # eta[k] *= phi[k]
        for j in range(k + 1):
            a.add_imm(7, 3, (k * N_MACRO + j) * 8)
            a.ld1r_2d(0, 7)
            a.fmla_2d(20 + k, 0, 10 + j)             # eta[k] += chol[k,j] * z[j]
        a.add_imm(7, 1, k * 8); a.ld1r_2d(0, 7)      # base[q, k]
        a.fadd_2d(0, 0, 20 + k)                      # xq[k]
        if k == 0:
            a.fmax_2d(0, 0, 25)
        elif k == 2:
            a.fmax_2d(0, 0, 26)
        a.add_imm(7, 5, (k + 1) * 8); a.ld1r_2d(1, 7); a.fmla_2d(27, 0, 1)
        a.add_imm(7, 6, (k + 1) * 8); a.ld1r_2d(1, 7); a.fmla_2d(28, 0, 1)

    a.lsl_imm(7, 12, 4)              # q * 16
    a.str_q_reg(27, 15, 7)
    a.str_q_reg(28, 16, 7)
    a.add_imm(12, 12, 1)
    a.cmp_imm(12, HORIZON_Q)
    a.b_cond("lo", "mc2_macro_q")

    # Step 2D: Zero ALL NINE register-pinned syscap[0..8] (v15..v23) and S_SYSACC4 (4 x 16B)
    a.ldr_const(6, "ZERO")
    for vr in range(15, 24):         # v15..v23 = syscap[0..8]
        a.mov_16b(vr, 6)
    a.add_imm(17, 29, S_SYSACC4)
    for k in range(4):
        a.str_q(6, 17, k * 16)

    # Model constants pinned in v4..v8
    a.add_imm(2, 20, 128);             a.ld1r_2d(4, 2)   # v4 = rho_n
    a.add_imm(3, 20, 128 + 144);       a.ld1r_2d(5, 3)   # v5 = rho_p
    a.add_imm(4, 29, S_ONE_MINUS_TAX); a.ld1r_2d(7, 4)   # v7 = 1 - tax
    a.add_imm(4, 29, S_RESERVE_K);     a.ld1r_2d(8, 4)   # v8 = resk

    a.ldr_x(10, 29, S_BANK_HOT_PTR)
    a.ldr_x(11, 29, S_MC_ACC_HOT_PTR)
    a.ldr_x(12, 29, S_N_BANKS)

    # === 2-SCENARIO REGISTER-PINNED BANK LOOP (ZERO syscap loads/stores!) ===
    a.label("mc2_bank_loop")
    a.ld1r_2d(0, 10)                                 # v0 = asset
    a.add_imm(0, 10, 8);  a.ld1r_2d(1, 0)            # v1 = loans
    a.add_imm(0, 10, 48); a.ld1r_2d(2, 0)            # v2 = alpha_nco
    a.add_imm(0, 10, 56); a.ld1r_2d(3, 0)            # v3 = alpha_ppnr
    a.add_imm(0, 10, 32); a.ld1r_2d(9, 0)            # v9 = rn
    a.add_imm(0, 10, 40); a.ld1r_2d(10, 0)           # v10 = rp
    a.add_imm(0, 10, 64); a.ld1r_2d(11, 0)           # v11 = cap = cap0
    a.mov_16b(12, 11)                                # v12 = cap_min = cap0
    a.mov_16b(13, 6)                                 # v13 = rn_sum = 0
    a.mov_16b(14, 6)                                 # v14 = rp_sum = 0

    for q in range(HORIZON_Q):
        off16 = q * 16
        if q % 2 == 0:
            rn, rp = 9, 10
            nrn, nrp = 24, 25
        else:
            rn, rp = 24, 25
            nrn, nrp = 9, 10

        a.ldr_q(nrn, 15, off16)      # m_nco[q]
        a.ldr_q(nrp, 16, off16)      # m_ppnr[q]
        a.fadd_2d(nrn, nrn, 2)       # an + m_nco[q]
        a.fadd_2d(nrp, nrp, 3)       # ap + m_ppnr[q]
        a.fmla_2d(nrn, 4, rn)        # an + rho_n*rn + m_nco[q]
        a.fmla_2d(nrp, 5, rp)        # rp_next
        a.fmax_2d(nrn, nrn, 6)       # rn_next

        a.fsub_2d(26, nrn, rn)       # rn_next - rn
        a.fadd_2d(13, 13, nrn)       # rn_sum += rn_next
        a.fadd_2d(14, 14, nrp)       # rp_sum += rp_next
        a.fmul_2d(27, nrp, 0)        # ppnr_q = rp_next * asset
        a.fmax_2d(26, 26, 6)         # d_nco
        a.mov_16b(28, nrn)           # prov_rate = rn_next + resk * d_nco
        a.fmla_2d(28, 26, 8)         # 1 FP op instead of fmul+fadd!
        a.fmls_2d(27, 28, 1)         # pretax = ppnr_q - prov_rate * loans

        a.fmul_2d(28, 27, 7)         # (1-tax)*pretax
        a.fcmgt_2d(29, 27, 6)        # pretax > 0
        a.bsl_16b(29, 28, 27)        # net_inc

        a.fadd_2d(11, 11, 29)        # cap += net_inc
        a.fmin_2d(12, 12, 11)        # cap_min = min(cap_min, cap)
        a.fadd_2d(15 + q, 15 + q, 11)  # syscap[q] += cap (REGISTER ONLY! ZERO MEM OPS!)

    # Post-9Q: cmin = min(cet1_0, cap_min * inv_rwa), cn = rn_sum * loans, cpp = rp_sum * asset
    a.add_imm(0, 10, 16); a.ld1r_2d(26, 0)           # inv_rwa
    a.add_imm(0, 10, 24); a.ld1r_2d(27, 0)           # cet1_0
    a.fmul_2d(12, 12, 26); a.fmin_2d(12, 12, 27)     # v12 = cmin
    a.fmul_2d(13, 13, 1)                             # v13 = cn
    a.fmul_2d(14, 14, 0)                             # v14 = cpp

    a.ldr_q(26, 17, 0);  a.fadd_2d(26, 26, 13); a.str_q(26, 17, 0)   # sys_nco
    a.ldr_q(27, 17, 16); a.fadd_2d(27, 27, 14); a.str_q(27, 17, 16)  # sys_ppnr

    # Per-bank MC mean & worst
    a.faddp_d(26, 12)
    a.ldr_d(27, 11, 0); a.fadd_d(27, 27, 26); a.str_d(27, 11, 0)
    a.dup_2d_elem1(26, 12); a.fmin_d(26, 12, 26)
    a.ldr_d(27, 11, 8); a.fmin_d(27, 27, 26); a.str_d(27, 11, 8)

    # Breach thresholds
    a.ldr_const(28, "ONE")
    a.add_imm(0, 29, S_THRESH_MIN); a.ld1r_2d(29, 0)
    a.fcmgt_2d(26, 29, 12); a.bsl_16b(26, 28, 6)
    a.ldr_q(27, 17, 32); a.fadd_2d(27, 27, 26); a.str_q(27, 17, 32)
    a.faddp_d(26, 26)
    a.ldr_d(27, 11, 16); a.fadd_d(27, 27, 26); a.str_d(27, 11, 16)

    a.add_imm(0, 29, S_THRESH_BUF); a.ld1r_2d(29, 0)
    a.fcmgt_2d(26, 29, 12); a.bsl_16b(26, 28, 6)
    a.ldr_q(27, 17, 48); a.fadd_2d(27, 27, 26); a.str_q(27, 17, 48)
    a.faddp_d(26, 26)
    a.ldr_d(27, 11, 24); a.fadd_d(27, 27, 26); a.str_d(27, 11, 24)

    a.add_imm(10, 10, 80)
    a.add_imm(11, 11, 32)
    a.sub_imm(12, 12, 1)
    a.cbnz(12, "mc2_bank_loop")

    # Step 2E: Reduce min(v15..v23) * inv_total_rwa (pure registers!) -> store 2 scenarios
    a.fmin_2d(0, 15, 16)
    a.fmin_2d(1, 17, 18)
    a.fmin_2d(2, 19, 20)
    a.fmin_2d(3, 21, 22)
    a.fmin_2d(0, 0, 1)
    a.fmin_2d(2, 2, 3)
    a.fmin_2d(0, 0, 2)
    a.fmin_2d(0, 0, 23)

    a.add_imm(0, 29, S_INV_TOTAL_RWA); a.ld1r_2d(2, 0)
    a.add_imm(0, 29, S_INV_N_BANKS);   a.ld1r_2d(3, 0)
    a.fmul_2d(0, 0, 2)

    a.lsl_imm(8, 27, 3)              # m * 8
    a.ldr_x(4, 29, S_MC_SYS_MIN_PTR);  a.str_q_reg(0, 4, 8)
    a.ldr_q(0, 17, 0);  a.ldr_x(4, 29, S_MC_SYS_NCO_PTR);  a.str_q_reg(0, 4, 8)
    a.ldr_q(0, 17, 16); a.ldr_x(4, 29, S_MC_SYS_PPNR_PTR); a.str_q_reg(0, 4, 8)
    a.ldr_q(0, 17, 32); a.fmul_2d(0, 0, 3); a.ldr_x(4, 29, S_MC_B45_SHARE_PTR); a.str_q_reg(0, 4, 8)
    a.ldr_q(0, 17, 48); a.fmul_2d(0, 0, 3); a.ldr_x(4, 29, S_MC_B70_SHARE_PTR); a.str_q_reg(0, 4, 8)

    a.add_imm(27, 27, 2)
    a.cmp_reg(27, 26)
    a.b_cond("lo", "mc_pair_scen_loop")

    # =========================================================================
    # TAIL LOOP FOR n_mc % 4 REMAINING SCENARIOS (0..3 scenarios)
    # =========================================================================
    a.label("mc_tail_start")
    a.ldr_x(0, 29, S_N_MC)
    a.cmp_reg(27, 0)
    a.b_cond("hs", "mc_finish_banks")

    a.label("mc_tail_loop")
    a.add_imm(10, 29, S_ETA)
    a.ldr_const(14, "ZERO")
    a.str_q(14, 10, 0); a.str_q(14, 10, 16); a.str_q(14, 10, 32)

    a.ldr_x(11, 29, S_RNG_STATE)
    a.ldr_const(16, "HALF")
    a.ldr_const(17, "SCALE_M53")
    a.ldr_const(18, "TWO_PI")
    a.ldr_const(19, "NEG_TWO")
    a.add_imm(13, 29, S_ZVEC)
    a.movz(12, 0)                    # q = 0..8
    a.label("mct_q_loop")
    _emit_splitmix64(a, 11, 0, 1, 2); _emit_u64_to_u01_d(a, 0, 8, 16, 17)
    _emit_splitmix64(a, 11, 0, 1, 2); _emit_u64_to_u01_d(a, 0, 9, 16, 17)
    _emit_splitmix64(a, 11, 0, 1, 2); _emit_u64_to_u01_d(a, 0, 10, 16, 17)
    _emit_splitmix64(a, 11, 0, 1, 2); _emit_u64_to_u01_d(a, 0, 11, 16, 17)
    a.trn1_2d(0, 8, 10); a.trn1_2d(8, 9, 11)
    a.bl("vec_log"); a.fmul_2d(0, 0, 19); a.fsqrt_2d(9, 0)
    a.fmul_2d(0, 8, 18); a.bl("vec_sincos")
    a.fmul_2d(0, 0, 9); a.fmul_2d(1, 1, 9)
    a.str_d(0, 13, 0); a.str_d(1, 13, 8)
    a.dup_2d_elem1(2, 0); a.dup_2d_elem1(3, 1)
    a.str_d(2, 13, 16); a.str_d(3, 13, 24)

    _emit_splitmix64(a, 11, 0, 1, 2); _emit_u64_to_u01_d(a, 0, 10, 16, 17)
    _emit_splitmix64(a, 11, 0, 1, 2); _emit_u64_to_u01_d(a, 0, 8, 16, 17)
    a.dup_2d_elem0(0, 10); a.bl("vec_log"); a.fmul_2d(0, 0, 19); a.fsqrt_2d(9, 0)
    a.dup_2d_elem0(0, 8); a.fmul_2d(0, 0, 18); a.bl("vec_sincos")
    a.fmul_2d(0, 0, 9); a.fmul_2d(1, 1, 9)
    a.str_d(0, 13, 32); a.str_d(1, 13, 40)

    a.movz(0, 40); a.mul(0, 12, 0)
    a.add_imm(1, 19, 128); a.add_reg(1, 1, 0)
    a.add_imm(2, 19, 128 + 720)
    a.add_imm(3, 19, 128 + 760)
    a.add_imm(4, 29, S_XQ)
    for k in range(N_MACRO):
        a.mov_16b(0, 14)
        for j in range(k + 1):
            a.ldr_d(1, 3, (k * N_MACRO + j) * 8)
            a.ldr_d(2, 13, j * 8)
            a.fmadd_d(0, 1, 2, 0)
        a.ldr_d(1, 2, k * 8); a.ldr_d(2, 10, k * 8); a.fmadd_d(0, 1, 2, 0)
        a.str_d(0, 10, k * 8)
        a.ldr_d(1, 1, k * 8); a.fadd_d(0, 1, 0)
        if k == 0:
            a.ldr_const(2, "MC_UNEMP_FLR"); a.fmax_d(0, 0, 2)
        elif k == 2:
            a.ldr_const(2, "MC_BBB_FLR"); a.fmax_d(0, 0, 2)
        a.str_d(0, 4, k * 8)

    a.add_imm(5, 20, 128); a.add_imm(6, 20, 128 + 144)
    a.mov_16b(0, 14); a.mov_16b(1, 14)
    for k in range(N_MACRO):
        a.ldr_d(2, 4, k * 8)
        a.ldr_d(3, 5, (k + 1) * 8); a.fmadd_d(0, 2, 3, 0)
        a.ldr_d(3, 6, (k + 1) * 8); a.fmadd_d(1, 2, 3, 1)
    a.add_imm(15, 29, S_M_NCO); a.add_imm(16, 29, S_M_PPNR)
    a.lsl_imm(7, 12, 3)
    a.str_d_reg(0, 15, 7); a.str_d_reg(1, 16, 7)

    a.add_imm(12, 12, 1)
    a.cmp_imm(12, HORIZON_Q)
    a.b_cond("lo", "mct_q_loop")
    a.str_x(11, 29, S_RNG_STATE)

    # Zero syscap[0..8] at S_SYSCAP4
    a.add_imm(14, 29, S_SYSCAP4)
    a.ldr_const(7, "ZERO")
    for q in range(HORIZON_Q):
        a.str_d(7, 14, q * 8)

    a.ldr_d(5, 20, 128)              # rho_n
    a.ldr_d(6, 20, 128 + 144)        # rho_p
    a.ldr_d(8, 29, S_ONE_MINUS_TAX)
    a.ldr_d(9, 29, S_RESERVE_K)
    a.ldr_d(20, 29, S_THRESH_MIN)
    a.ldr_d(21, 29, S_THRESH_BUF)
    a.ldr_const(22, "ONE")
    a.mov_16b(28, 7)                 # sys_nco
    a.mov_16b(29, 7)                 # sys_ppnr
    a.mov_16b(30, 7)                 # cnt45
    a.mov_16b(31, 7)                 # cnt70

    a.ldr_x(10, 29, S_BANK_HOT_PTR)
    a.ldr_x(11, 29, S_MC_ACC_HOT_PTR)
    a.ldr_x(12, 29, S_N_BANKS)
    a.label("mct_bank_loop")
    a.ldr_d(0, 10, 0)                # asset
    a.ldr_d(1, 10, 8)                # loans
    a.ldr_d(2, 10, 16)               # inv_rwa
    a.ldr_d(13, 10, 24)              # cmin = cet1_0
    a.ldr_d(10, 10, 32)              # rn
    a.ldr_d(11, 10, 40)              # rp
    a.ldr_d(3, 10, 48)               # alpha_nco
    a.ldr_d(4, 10, 56)               # alpha_ppnr
    a.ldr_d(12, 10, 64)              # cap = cap0
    a.mov_16b(14, 7)                 # cn
    a.mov_16b(15, 7)                 # cpp

    a.movz(0, 0)                     # q = 0..8
    a.label("mct_bq_loop")
    a.lsl_imm(1, 0, 3)
    a.ldr_d_reg(16, 15, 1)           # m_nco[q]
    a.fadd_d(16, 16, 3)
    a.fmadd_d(16, 5, 10, 16)
    a.fmax_d(16, 16, 7)              # rn_next
    a.ldr_d_reg(17, 16, 1)           # m_ppnr[q]
    a.fadd_d(17, 17, 4)
    a.fmadd_d(17, 6, 11, 17)         # rp_next

    a.fmul_d(18, 16, 1)              # nco_q
    a.fsub_d(19, 16, 10); a.fmax_d(19, 19, 7)
    a.fmul_d(19, 19, 9); a.fmadd_d(19, 19, 1, 18)  # prov_q
    a.fmul_d(23, 17, 0)              # ppnr_q
    a.fsub_d(24, 23, 19)             # pretax
    a.fcmp_d_zero(24)
    a.b_cond("le", "mct_neg_pretax")
    a.fmul_d(24, 24, 8)
    a.label("mct_neg_pretax")
    a.fadd_d(12, 12, 24)             # cap += net_inc
    a.ldr_d_reg(25, 14, 1); a.fadd_d(25, 25, 12); a.str_d_reg(25, 14, 1)
    a.fmul_d(25, 12, 2); a.fmin_d(13, 13, 25)
    a.fadd_d(14, 14, 18)
    a.fadd_d(15, 15, 23)
    a.mov_16b(10, 16); a.mov_16b(11, 17)
    a.add_imm(0, 0, 1)
    a.cmp_imm(0, HORIZON_Q)
    a.b_cond("lo", "mct_bq_loop")

    a.fadd_d(28, 28, 14)
    a.fadd_d(29, 29, 15)
    a.ldr_d(24, 11, 0); a.fadd_d(24, 24, 13); a.str_d(24, 11, 0)
    a.ldr_d(24, 11, 8); a.fmin_d(24, 24, 13); a.str_d(24, 11, 8)
    a.fcmp_d(13, 20)
    a.b_cond("ge", "mct_no45")
    a.fadd_d(30, 30, 22)
    a.ldr_d(24, 11, 16); a.fadd_d(24, 24, 22); a.str_d(24, 11, 16)
    a.label("mct_no45")
    a.fcmp_d(13, 21)
    a.b_cond("ge", "mct_no70")
    a.fadd_d(31, 31, 22)
    a.ldr_d(24, 11, 24); a.fadd_d(24, 24, 22); a.str_d(24, 11, 24)
    a.label("mct_no70")

    a.add_imm(10, 10, 80)
    a.add_imm(11, 11, 32)
    a.sub_imm(12, 12, 1)
    a.cbnz(12, "mct_bank_loop")

    # Min over syscap[0..8]
    a.ldr_d(0, 14, 0)
    for q in range(1, HORIZON_Q):
        a.ldr_d(1, 14, q * 8)
        a.fmin_d(0, 0, 1)
    a.ldr_d(1, 29, S_INV_TOTAL_RWA)
    a.ldr_d(2, 29, S_INV_N_BANKS)
    a.fmul_d(0, 0, 1)
    a.lsl_imm(8, 27, 3)
    a.ldr_x(3, 29, S_MC_SYS_MIN_PTR);  a.str_d_reg(0, 3, 8)
    a.ldr_x(3, 29, S_MC_SYS_NCO_PTR);  a.str_d_reg(28, 3, 8)
    a.ldr_x(3, 29, S_MC_SYS_PPNR_PTR); a.str_d_reg(29, 3, 8)
    a.fmul_d(0, 30, 2); a.ldr_x(3, 29, S_MC_B45_SHARE_PTR); a.str_d_reg(0, 3, 8)
    a.fmul_d(0, 31, 2); a.ldr_x(3, 29, S_MC_B70_SHARE_PTR); a.str_d_reg(0, 3, 8)

    a.add_imm(27, 27, 1)
    a.ldr_x(0, 29, S_N_MC)
    a.cmp_reg(27, 0)
    a.b_cond("lo", "mc_tail_loop")

    # 4. Scatter & normalize per-bank MC accumulators from mc_acc_hot -> STBO arrays
    a.label("mc_finish_banks")
    a.ldr_x(0, 29, S_N_MC)
    a.ucvtf_d_x(0, 0)
    a.ldr_const(1, "ONE")
    a.fdiv_d(0, 1, 0)                # d0 = inv_mc
    a.ldr_x(1, 29, S_N_BANKS_BYTES)
    a.ldr_x(2, 29, S_MC_B_MEAN_PTR)
    a.ldr_x(3, 29, S_MC_B_WORST_PTR)
    a.ldr_x(4, 29, S_MC_B_B45_PTR)
    a.ldr_x(5, 29, S_MC_B_B70_PTR)
    a.ldr_x(6, 29, S_MC_ACC_HOT_PTR)
    a.movz(7, 0)
    a.label("mc_norm_banks")
    a.ldr_d(1, 6, 0);  a.fmul_d(1, 1, 0); a.str_d_reg(1, 2, 7)
    a.ldr_d(1, 6, 8);  a.str_d_reg(1, 3, 7)
    a.ldr_d(1, 6, 16); a.fmul_d(1, 1, 0); a.str_d_reg(1, 4, 7)
    a.ldr_d(1, 6, 24); a.fmul_d(1, 1, 0); a.str_d_reg(1, 5, 7)
    a.add_imm(6, 6, 32)
    a.add_imm(7, 7, 8)
    a.cmp_reg(7, 1)
    a.b_cond("lo", "mc_norm_banks")

    a.ldr_x(23, SP, 16)
    a.ldr_x(24, SP, 24)
    a.ldr_x(25, SP, 32)
    a.ldr_x(26, SP, 40)
    a.ldr_x(27, SP, 48)
    a.ldr_x(30, SP, 56)
    a.ldp_x_post(21, 22, SP, 64)
    a.ret()


# =============================================================================
# MAIN ENTRY POINT: Private-Copy Validation, Deferred ftruncate, 0x7FF Guards
# =============================================================================

def _emit_check_finite_span(a: AArch64Asm, ptr_reg: int, count_reg: int) -> None:
    """Reject any NaN or +/-Inf (exponent mask 0x7FF) in [ptr_reg, count_reg*8) -> exit_5."""
    lbl_loop = a.uid("fin_loop")
    lbl_done = a.uid("fin_done")
    a.cbz(count_reg, lbl_done)
    a.movz(5, 0x7FF)
    a.label(lbl_loop)
    a.ldr_x(6, ptr_reg, 0)
    a.lsr_imm(6, 6, 52)
    a.and_reg(6, 6, 5)
    a.cmp_reg(6, 5)
    a.b_cond("eq", "exit_5")
    a.add_imm(ptr_reg, ptr_reg, 8)
    a.sub_imm(count_reg, count_reg, 1)
    a.cbnz(count_reg, lbl_loop)
    a.label(lbl_done)


def _emit_check_finite_dreg(a: AArch64Asm, vd: int) -> None:
    """Reject NaN or +/-Inf in scalar FP64 register d[vd] -> exit_5."""
    a.fmov_x_d(6, vd)
    a.lsr_imm(6, 6, 52)
    a.movz(5, 0x7FF)
    a.and_reg(6, 6, 5)
    a.cmp_reg(6, 5)
    a.b_cond("eq", "exit_5")


def _emit_stage_output_no_truncate(a: AArch64Asm, size_reg: int) -> None:
    """
    Open out_path WITHOUT O_TRUNC, call fstat64 on opened out_fd, compare
    (st_dev, st_ino) against st_in -> exit_3 BEFORE any ftruncate, then
    allocate a PRIVATE anonymous staging buffer of size `size_reg` -> x20.
    The output file on disk is NOT truncated or modified until commit!
    """
    lbl_ok = a.uid("no_alias")
    a.str_x(size_reg, 29, S_OUT_SIZE)

    a.ldr_x(0, 29, S_OUT_PATH)
    a.movz(1, O_RDWR_CREAT)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond("cs", "exit_7")
    a.str_x(0, 29, S_OUT_FD)

    a.add_imm(1, 29, S_ST_OUT)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cs", "exit_7")

    a.ldr_w(0, 29, S_ST_IN + STAT_ST_DEV_OFF)
    a.ldr_w(1, 29, S_ST_OUT + STAT_ST_DEV_OFF)
    a.cmp_w_reg(0, 1)
    a.b_cond("ne", lbl_ok)
    a.ldr_x(0, 29, S_ST_IN + STAT_ST_INO_OFF)
    a.ldr_x(1, 29, S_ST_OUT + STAT_ST_INO_OFF)
    a.cmp_reg(0, 1)
    a.b_cond("ne", lbl_ok)
    a.ldr_x(0, 29, S_OUT_FD)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b("exit_3")

    a.label(lbl_ok)
    # Allocate private anonymous staging buffer (do NOT ftruncate out_fd yet!)
    a.movz(0, 0)
    a.ldr_x(1, 29, S_OUT_SIZE)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, 0xFFFFFFFFFFFFFFFF)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cs", "exit_7")
    a.mov_reg(20, 0)                 # x20 = out_buf (private anonymous!)


def emit_program(a: AArch64Asm) -> None:
    """Emit _main entry point + private-copy validation + STB1 & STBM pipelines."""
    a.label("_main")
    a.sub_imm(SP, SP, FRAME_SIZE, allow_sp=True)
    a.mov_sp(29, SP)
    a.adr(28, "CONST_POOL")

    # 1. Check argc == 3
    a.cmp_imm(0, 3)
    a.b_cond("ne", "exit_1")
    a.ldr_x(2, 1, 8)
    a.ldr_x(3, 1, 16)
    a.str_x(2, 29, S_IN_PATH)
    a.str_x(3, 29, S_OUT_PATH)

    # 2. open(in_path, O_RDONLY, 0) -> exit 2
    a.mov_reg(0, 2)
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond("cs", "exit_2")
    a.str_x(0, 29, S_IN_FD)

    # 3. fstat64(in_fd, &st_in) -> exit 2
    a.add_imm(1, 29, S_ST_IN)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cs", "exit_2")

    # 4. Require 64 <= st_size <= 1 GiB (exit 4)
    a.ldr_x(0, 29, S_ST_IN + STAT_ST_SIZE_OFF)
    a.str_x(0, 29, S_IN_SIZE)
    a.cmp_imm(0, 64)
    a.b_cond("lt", "exit_4")
    a.mov_imm64(1, MAX_IN_BYTES)
    a.cmp_reg(0, 1)
    a.b_cond("hi", "exit_4")

    # 5. Allocate private anonymous buffer & copy input via read() loop (true TOCTOU protection!)
    a.movz(0, 0)
    a.ldr_x(1, 29, S_IN_SIZE)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, 0xFFFFFFFFFFFFFFFF)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cs", "exit_2")
    a.mov_reg(19, 0)                 # x19 = private immutable in_buf

    a.ldr_x(0, 29, S_IN_FD)
    a.mov_reg(1, 19)
    a.ldr_x(2, 29, S_IN_SIZE)
    a.bl("read_exact")
    a.cbz(0, "exit_2")

    # 6. Dispatch version & magic
    a.ldr_w(0, 19, 0)
    a.ldr_w(1, 19, 4)
    a.cmp_imm(1, VERSION)
    a.b_cond("ne", "exit_4")

    a.mov_imm64(2, MAGIC_PROBE)
    a.cmp_reg(0, 2)
    a.b_cond("eq", "handle_math_probe")

    a.mov_imm64(2, MAGIC_IN)
    a.cmp_reg(0, 2)
    a.b_cond("ne", "exit_4")

    a.ldr_x(0, 29, S_IN_SIZE)
    a.cmp_imm(0, 128)
    a.b_cond("lt", "exit_4")

    # =========================================================================
    # STB1 HEADER & SIZE VALIDATION (exit 4)
    # =========================================================================
    a.ldr_x(1, 19, 8)
    a.cmp_imm(1, 2); a.b_cond("lo", "exit_4")
    a.mov_imm64(0, MAX_BANKS); a.cmp_reg(1, 0); a.b_cond("hi", "exit_4")
    a.str_x(1, 29, S_N_BANKS)

    a.ldr_x(2, 19, 16)
    a.lsl_imm(0, 1, 1); a.cmp_reg(2, 0); a.b_cond("lo", "exit_4")
    a.add_imm(0, 1, P_REG); a.cmp_reg(2, 0); a.b_cond("ls", "exit_4")
    a.mov_imm64(0, MAX_OBS); a.cmp_reg(2, 0); a.b_cond("hi", "exit_4")
    a.str_x(2, 29, S_N_OBS)

    a.ldr_w(3, 19, 24)
    a.cmp_imm(3, 2); a.b_cond("lo", "exit_4")
    a.movz(0, MAX_QUARTERS); a.cmp_reg(3, 0); a.b_cond("hi", "exit_4")
    a.str_x(3, 29, S_N_QUARTERS)

    a.ldr_w(4, 19, 28)
    a.cmp_imm(4, MAX_DK_LAG); a.b_cond("hi", "exit_4")
    a.str_x(4, 29, S_DK_LAG)

    a.ldr_x(5, 19, 32)
    a.cbz(5, "exit_4")
    a.mov_imm64(0, MAX_MC); a.cmp_reg(5, 0); a.b_cond("hi", "exit_4")
    a.str_x(5, 29, S_N_MC)

    a.ldr_x(6, 19, 40)
    a.str_x(6, 29, S_MC_SEED)

    a.ldr_x(0, 19, 48)
    a.cbnz(0, "exit_4")

    a.lsl_imm(0, 1, 3); a.str_x(0, 29, S_N_BANKS_BYTES)
    a.lsl_imm(0, 2, 3); a.str_x(0, 29, S_N_OBS_BYTES)
    a.lsl_imm(0, 5, 3); a.str_x(0, 29, S_N_MC_BYTES)

    a.add_imm(7, 19, 128 + 960)
    a.str_x(7, 29, S_BANK_PTR)
    a.lsl_imm(8, 1, 6)
    a.add_reg(9, 7, 8)
    a.str_x(9, 29, S_PANEL_PTR)

    a.movz(0, 80)
    a.mul(10, 2, 0)
    a.add_imm(11, 8, 128 + 960)
    a.add_reg(11, 11, 10)
    a.ldr_x(12, 29, S_IN_SIZE)
    a.cmp_reg(11, 12)
    a.b_cond("ne", "exit_4")

    # =========================================================================
    # PASS 1: STRICT INPUT FINITENESS CHECK (0x7FF -> exit 5)
    # =========================================================================
    a.add_imm(0, 19, 56); a.movz(1, 4); _emit_check_finite_span(a, 0, 1)
    a.add_imm(0, 19, 128); a.movz(1, 120); _emit_check_finite_span(a, 0, 1)
    a.ldr_x(0, 29, S_BANK_PTR); a.ldr_x(1, 29, S_N_BANKS); a.movz(2, 6); a.mul(1, 1, 2)
    _emit_check_finite_span(a, 0, 1)
    a.ldr_x(0, 29, S_PANEL_PTR); a.ldr_x(1, 29, S_N_OBS); a.movz(2, 9); a.mul(1, 1, 2)
    _emit_check_finite_span(a, 0, 1)

    # =========================================================================
    # PASS 2: STRICT DOMAIN VALIDATION & UINT64-SAFE PARTITION CHECK (exit 6)
    # =========================================================================
    a.ldr_const(10, "ZERO")
    a.ldr_const(11, "ONE")
    a.ldr_const(12, "DOM_0P5")
    a.ldr_const(13, "DOM_12")

    a.ldr_d(0, 19, 56)
    a.fcmp_d(0, 10); a.b_cond("lt", "exit_6")
    a.fcmp_d(0, 12); a.b_cond("gt", "exit_6")
    a.str_d(0, 29, S_TAX_RATE)
    a.fsub_d(1, 11, 0)
    a.str_d(1, 29, S_ONE_MINUS_TAX)

    a.ldr_d(0, 19, 64)
    a.fcmp_d(0, 10); a.b_cond("lt", "exit_6")
    a.fcmp_d(0, 13); a.b_cond("gt", "exit_6")
    a.str_d(0, 29, S_RESERVE_K)

    a.ldr_d(0, 19, 72)
    a.fcmp_d(0, 10); a.b_cond("le", "exit_6")
    a.fcmp_d(0, 12); a.b_cond("ge", "exit_6")
    a.str_d(0, 29, S_THRESH_MIN)

    a.ldr_d(0, 19, 80)
    a.fcmp_d(0, 10); a.b_cond("le", "exit_6")
    a.fcmp_d(0, 12); a.b_cond("ge", "exit_6")
    a.str_d(0, 29, S_THRESH_BUF)

    a.ldr_const(14, "DOM_0P99")
    a.add_imm(0, 19, 128 + 720)
    for k in range(N_MACRO):
        a.ldr_d(1, 0, k * 8)
        a.fcmp_d(1, 10); a.b_cond("lt", "exit_6")
        a.fcmp_d(1, 14); a.b_cond("gt", "exit_6")

    a.ldr_x(1, 29, S_N_BANKS_BYTES)
    a.ldr_x(2, 29, S_BANK_PTR)
    a.add_reg(3, 2, 1)
    a.add_reg(4, 3, 1)
    a.add_reg(5, 4, 1)
    a.add_reg(6, 5, 1)
    a.add_reg(7, 6, 1)
    a.add_reg(8, 7, 1)
    a.add_reg(9, 8, 1)
    a.ldr_const(15, "DOM_NEG_0P1")
    a.ldr_const(16, "DOM_NEG_0P2")
    a.ldr_const(17, "DOM_0P2")
    a.ldr_const(18, "ZERO")

    a.movz(10, 0)                    # cursor = 0
    a.ldr_x(11, 29, S_N_OBS)
    a.movz(12, 0)                    # b_off = 0
    a.label("dom_bank_loop")
    a.ldr_d_reg(0, 2, 12); a.fcmp_d(0, 10); a.b_cond("le", "exit_6")
    a.ldr_d_reg(0, 3, 12); a.fcmp_d(0, 10); a.b_cond("le", "exit_6")
    a.ldr_d_reg(0, 4, 12); a.fcmp_d(0, 10); a.b_cond("le", "exit_6")
    a.fadd_d(18, 18, 0)
    a.ldr_d_reg(0, 5, 12)
    a.fcmp_d(0, 10); a.b_cond("le", "exit_6")
    a.fcmp_d(0, 11); a.b_cond("ge", "exit_6")
    a.ldr_d_reg(0, 6, 12)
    a.fcmp_d(0, 15); a.b_cond("lt", "exit_6")
    a.fcmp_d(0, 12); a.b_cond("gt", "exit_6")
    a.ldr_d_reg(0, 7, 12)
    a.fcmp_d(0, 16); a.b_cond("lt", "exit_6")
    a.fcmp_d(0, 17); a.b_cond("gt", "exit_6")
    # uint64 wraparound-free partition check: count >= 2 && count <= n_obs - cursor
    a.ldr_x_reg(13, 8, 12)
    a.cmp_reg(13, 10); a.b_cond("ne", "exit_6")
    a.ldr_x_reg(14, 9, 12)
    a.cmp_imm(14, 2); a.b_cond("lo", "exit_6")
    a.sub_reg(15, 11, 10)            # rem = n_obs - cursor (cannot underflow!)
    a.cmp_reg(14, 15); a.b_cond("hi", "exit_6")
    a.add_reg(10, 10, 14)
    a.add_imm(12, 12, 8)
    a.cmp_reg(12, 1)
    a.b_cond("lo", "dom_bank_loop")
    a.cmp_reg(10, 11); a.b_cond("ne", "exit_6")

    # Ensure total_rwa is finite and > 0
    _emit_check_finite_dreg(a, 18)
    a.fcmp_d_zero(18); a.b_cond("le", "exit_5")
    a.str_d(18, 29, S_TOTAL_RWA)

    a.ldr_x(0, 29, S_PANEL_PTR)
    a.ldr_x(1, 29, S_N_OBS_BYTES)
    a.movz(2, 9); a.mul(2, 1, 2); a.add_reg(3, 0, 2)
    a.ldr_x(4, 29, S_N_QUARTERS)
    a.movz(5, 0)
    a.label("dom_tid_loop")
    a.ldr_x_reg(6, 3, 5)
    a.cmp_reg(6, 4); a.b_cond("hs", "exit_6")
    a.add_imm(5, 5, 8)
    a.cmp_reg(5, 1)
    a.b_cond("lo", "dom_tid_loop")

    # =========================================================================
    # STAGE OUTPUT (TOCTOU-FREE ALIAS CHECK, NO FTRUNCATE YET) & ANON SCRATCH
    # =========================================================================
    # out_size = 128 + 496 + 144 * n_banks + 40 * n_mc
    a.ldr_x(1, 29, S_N_BANKS); a.movz(2, 144); a.mul(1, 1, 2)
    a.ldr_x(3, 29, S_N_MC);    a.movz(4, 40);  a.mul(3, 3, 4)
    a.add_reg(0, 1, 3)
    a.add_imm(0, 0, 128 + 496)
    _emit_stage_output_no_truncate(a, 0)

    # Scratch layout (all 16-byte aligned):
    #   H_time:      n_quarters * 48
    #   inv_rwa:     align16(n_banks * 8)
    #   cap0:        align16(n_banks * 8)
    #   means:       n_banks * 64
    #   bank_hot:    n_banks * 80
    #   mc_acc_hot:  n_banks * 32
    #   mc_bm_buf:   3456 bytes (4 * 108 * 8)
    a.ldr_x(1, 29, S_N_QUARTERS); a.movz(2, 48); a.mul(1, 1, 2)  # ht_bytes
    a.ldr_x(3, 29, S_N_BANKS_BYTES)
    a.add_imm(4, 3, 15); a.mov_imm64(6, 0xFFFFFFFFFFFFFFF0); a.and_reg(4, 4, 6)  # nb_aligned16
    a.ldr_x(7, 29, S_N_BANKS)
    a.movz(8, 176)                   # 64 + 80 + 32 = 176 B/bank
    a.mul(7, 7, 8)
    a.add_reg(5, 1, 4)               # + inv_rwa
    a.add_reg(5, 5, 4)               # + cap0
    a.add_reg(5, 5, 7)               # + means + bank_hot + mc_acc_hot
    a.add_imm(5, 5, 3456)            # + mc_bm_buf
    a.add_imm(5, 5, 4095)
    a.mov_imm64(6, 0xFFFFFFFFFFFFF000)
    a.and_reg(5, 5, 6)
    a.str_x(5, 29, S_SCRATCH_SIZE)

    a.movz(0, 0)
    a.mov_reg(1, 5)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, 0xFFFFFFFFFFFFFFFF)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cs", "exit_7")
    a.str_x(0, 29, S_SCRATCH_PTR)

    # Compute scratch sub-pointers
    a.ldr_x(1, 29, S_N_QUARTERS); a.movz(2, 48); a.mul(1, 1, 2)
    a.add_reg(2, 0, 1); a.str_x(2, 29, S_INV_RWA_PTR)
    a.ldr_x(3, 29, S_N_BANKS_BYTES)
    a.add_imm(4, 3, 15); a.mov_imm64(6, 0xFFFFFFFFFFFFFFF0); a.and_reg(4, 4, 6)
    a.add_reg(2, 2, 4); a.str_x(2, 29, S_CAP0_PTR)
    a.add_reg(2, 2, 4); a.str_x(2, 29, S_MEANS_PTR)
    a.ldr_x(7, 29, S_N_BANKS)
    a.lsl_imm(8, 7, 6); a.add_reg(2, 2, 8); a.str_x(2, 29, S_BANK_HOT_PTR)
    a.movz(8, 80); a.mul(8, 7, 8); a.add_reg(2, 2, 8); a.str_x(2, 29, S_MC_ACC_HOT_PTR)
    a.lsl_imm(8, 7, 5); a.add_reg(2, 2, 8); a.str_x(2, 29, S_MC_BM_PTR)

    # Cache STBO output section pointers (128B header + 496B summary = 624B)
    a.add_imm(0, 20, 128 + 496)
    a.str_x(0, 29, S_ALPHA_NCO_PTR)
    a.add_reg(0, 0, 3); a.str_x(0, 29, S_ALPHA_PPNR_PTR)
    a.movz(1, 12); a.mul(1, 3, 1)
    a.add_reg(0, 0, 3)               # base_cum_nco
    a.add_reg(0, 0, 1)               # mc_b_mean
    a.str_x(0, 29, S_MC_B_MEAN_PTR)
    a.add_reg(0, 0, 3); a.str_x(0, 29, S_MC_B_WORST_PTR)
    a.add_reg(0, 0, 3); a.str_x(0, 29, S_MC_B_B45_PTR)
    a.add_reg(0, 0, 3); a.str_x(0, 29, S_MC_B_B70_PTR)
    a.add_reg(0, 0, 3); a.str_x(0, 29, S_MC_SYS_MIN_PTR)
    a.ldr_x(4, 29, S_N_MC_BYTES)
    a.add_reg(0, 0, 4); a.str_x(0, 29, S_MC_SYS_NCO_PTR)
    a.add_reg(0, 0, 4); a.str_x(0, 29, S_MC_SYS_PPNR_PTR)
    a.add_reg(0, 0, 4); a.str_x(0, 29, S_MC_B45_SHARE_PTR)
    a.add_reg(0, 0, 4); a.str_x(0, 29, S_MC_B70_SHARE_PTR)

    # =========================================================================
    # TIMED COMPUTE PIPELINE START (IDENTICAL BOUNDARY TO BOTH C BASELINES!)
    # =========================================================================
    a.isb()
    a.mrs_cntvct(0)
    a.str_x(0, 29, S_T_START)

    # Precompute inv_total_rwa, inv_n_banks, inv_rwa[b], cap0[b] inside timer!
    a.ldr_const(1, "ONE")
    a.ldr_d(0, 29, S_TOTAL_RWA); a.fdiv_d(0, 1, 0); a.str_d(0, 29, S_INV_TOTAL_RWA)
    a.ldr_x(0, 29, S_N_BANKS); a.ucvtf_d_x(0, 0); a.fdiv_d(0, 1, 0); a.str_d(0, 29, S_INV_N_BANKS)

    a.ldr_x(1, 29, S_N_BANKS_BYTES)
    a.ldr_x(2, 29, S_BANK_PTR)
    a.add_reg(2, 2, 1); a.add_reg(2, 2, 1)  # rwa
    a.add_reg(3, 2, 1)                      # cet1_0
    a.ldr_x(4, 29, S_INV_RWA_PTR)
    a.ldr_x(5, 29, S_CAP0_PTR)
    a.movz(6, 0)
    a.label("precomp_bank_loop")
    a.ldr_d_reg(0, 2, 6); a.fdiv_d(2, 1, 0); a.str_d_reg(2, 4, 6)
    a.ldr_d_reg(3, 3, 6); a.fmul_d(3, 3, 0); a.str_d_reg(3, 5, 6)
    a.add_imm(6, 6, 8)
    a.cmp_reg(6, 1)
    a.b_cond("lo", "precomp_bank_loop")

    # --- STAGE 1: NCO & PPNR Panel FE Regressions ---
    a.ldr_x(0, 29, S_PANEL_PTR)
    a.ldr_x(1, 29, S_N_OBS_BYTES)
    a.str_x(0, 29, S_CUR_Y_PTR)
    a.add_reg(2, 0, 1); a.str_x(2, 29, S_CUR_YLAG_PTR)
    a.add_imm(3, 20, 128);      a.str_x(3, 29, S_CUR_THETA_PTR)
    a.add_imm(3, 20, 128 + 48); a.str_x(3, 29, S_CUR_SEBANK_PTR)
    a.add_imm(3, 20, 128 + 96); a.str_x(3, 29, S_CUR_SEDK_PTR)
    a.ldr_x(3, 29, S_ALPHA_NCO_PTR); a.str_x(3, 29, S_CUR_ALPHA_PTR)
    a.bl("estimate_panel_fe")
    a.cbz(0, "exit_6")
    a.str_d(0, 29, S_NCO_R2)

    a.ldr_x(0, 29, S_PANEL_PTR)
    a.ldr_x(1, 29, S_N_OBS_BYTES)
    a.add_reg(0, 0, 1); a.add_reg(0, 0, 1)
    a.str_x(0, 29, S_CUR_Y_PTR)
    a.add_reg(2, 0, 1); a.str_x(2, 29, S_CUR_YLAG_PTR)
    a.add_imm(3, 20, 128 + 144); a.str_x(3, 29, S_CUR_THETA_PTR)
    a.add_imm(3, 20, 128 + 192); a.str_x(3, 29, S_CUR_SEBANK_PTR)
    a.add_imm(3, 20, 128 + 240); a.str_x(3, 29, S_CUR_SEDK_PTR)
    a.ldr_x(3, 29, S_ALPHA_PPNR_PTR); a.str_x(3, 29, S_CUR_ALPHA_PTR)
    a.bl("estimate_panel_fe")
    a.cbz(0, "exit_6")
    a.str_d(0, 29, S_PPNR_R2)

    a.isb()
    a.mrs_cntvct(0)
    a.str_x(0, 29, S_T_S1)

    # --- STAGE 2: Official DFAST 2026 Baseline & Severely Adverse ---
    a.add_imm(0, 19, 128)            # base_macro
    a.ldr_x(1, 29, S_ALPHA_PPNR_PTR)
    a.ldr_x(2, 29, S_N_BANKS_BYTES)
    a.add_reg(1, 1, 2)               # base_cum_nco
    a.add_imm(2, 20, 128 + 352)      # base_sys_cet1_path[9]
    a.bl("run_9q_det")
    a.str_d(0, 29, S_BASE_SYS_MIN)
    a.str_d(1, 20, 128 + 288)        # base_sys_cum_nco
    a.str_d(2, 20, 128 + 296)        # base_sys_cum_ppnr
    a.ldr_d(5, 29, S_DET_WAVG_MIN); a.str_d(5, 20, 128 + 304)
    a.ldr_d(5, 29, S_DET_SYS_END);  a.str_d(5, 20, 128 + 312)

    a.add_imm(0, 19, 128 + 360)      # sev_macro
    a.ldr_x(1, 29, S_ALPHA_PPNR_PTR)
    a.ldr_x(2, 29, S_N_BANKS_BYTES)
    a.movz(3, 7); a.mul(3, 2, 3); a.add_reg(1, 1, 3)  # sev_cum_nco
    a.add_imm(2, 20, 128 + 424)      # sev_sys_cet1_path[9]
    a.bl("run_9q_det")
    a.str_d(0, 29, S_SEV_SYS_MIN)
    a.str_d(1, 20, 128 + 320)        # sev_sys_cum_nco
    a.str_d(2, 20, 128 + 328)        # sev_sys_cum_ppnr
    a.ldr_d(5, 29, S_DET_WAVG_MIN); a.str_d(5, 20, 128 + 336)
    a.ldr_d(5, 29, S_DET_SYS_END);  a.str_d(5, 20, 128 + 344)
    a.str_d(3, 29, S_SEV_B45)
    a.str_d(4, 29, S_SEV_B70)

    a.isb()
    a.mrs_cntvct(0)
    a.str_x(0, 29, S_T_S2)

    # --- STAGE 3: 4-Scenario-Wide Monte Carlo Macro Stress Fan ---
    a.bl("run_mc_fan")

    a.isb()
    a.mrs_cntvct(0)
    a.str_x(0, 29, S_T_END)

    # =========================================================================
    # POST-COMPUTE 0x7FF FINITENESS GUARD ON EVERY OUTPUT SCALAR & ARRAY!
    # (BEFORE ftruncate / write — pre-existing output file untouched on exit 5!)
    # =========================================================================
    for slot in (S_NCO_R2, S_PPNR_R2, S_BASE_SYS_MIN, S_SEV_SYS_MIN, S_SEV_B45, S_SEV_B70):
        a.ldr_d(0, 29, slot)
        _emit_check_finite_dreg(a, 0)
    a.add_imm(0, 20, 128)
    a.ldr_x(1, 29, S_OUT_SIZE)
    a.sub_imm(1, 1, 128)
    a.lsr_imm(1, 1, 3)               # (out_size - 128) / 8 doubles
    _emit_check_finite_span(a, 0, 1)

    # =========================================================================
    # WRITE 128-BYTE STBO HEADER, DEFERRED FTRUNCATE, WRITE & CLEANUP
    # =========================================================================
    a.mov_imm64(0, MAGIC_OUT); a.str_w(0, 20, 0)
    a.movz(0, VERSION); a.str_w(0, 20, 4)
    a.ldr_x(0, 29, S_N_BANKS); a.str_x(0, 20, 8)
    a.ldr_x(0, 29, S_N_OBS); a.str_x(0, 20, 16)
    a.ldr_x(0, 29, S_N_MC); a.str_x(0, 20, 24)

    a.ldr_x(1, 29, S_T_START)
    a.ldr_x(2, 29, S_T_S1)
    a.ldr_x(3, 29, S_T_S2)
    a.ldr_x(4, 29, S_T_END)
    a.sub_reg(0, 4, 1); a.str_x(0, 20, 32)
    a.mrs_cntfrq(0); a.str_x(0, 20, 40)
    a.sub_reg(0, 2, 1); a.str_x(0, 20, 48)
    a.sub_reg(0, 3, 2); a.str_x(0, 20, 56)
    a.sub_reg(0, 4, 3); a.str_x(0, 20, 64)

    a.ldr_d(0, 29, S_NCO_R2); a.str_d(0, 20, 72)
    a.ldr_d(0, 29, S_PPNR_R2); a.str_d(0, 20, 80)
    a.ldr_d(0, 29, S_BASE_SYS_MIN); a.str_d(0, 20, 88)
    a.ldr_d(0, 29, S_SEV_SYS_MIN); a.str_d(0, 20, 96)
    a.ldr_d(0, 29, S_SEV_B45); a.str_d(0, 20, 104)
    a.ldr_d(0, 29, S_SEV_B70); a.str_d(0, 20, 112)
    a.str_x(XZR, 20, 120)

    # Deferred ftruncate + write_exact to out_fd
    a.ldr_x(0, 29, S_OUT_FD)
    a.ldr_x(1, 29, S_OUT_SIZE)
    a.movz(16, SYS_FTRUNCATE)
    a.svc()
    a.b_cond("cs", "exit_7")

    a.ldr_x(0, 29, S_OUT_FD)
    a.mov_reg(1, 20)
    a.ldr_x(2, 29, S_OUT_SIZE)
    a.bl("write_exact")
    a.cbz(0, "exit_7")

    a.ldr_x(0, 29, S_SCRATCH_PTR); a.ldr_x(1, 29, S_SCRATCH_SIZE); a.movz(16, SYS_MUNMAP); a.svc()
    a.mov_reg(0, 20); a.ldr_x(1, 29, S_OUT_SIZE); a.movz(16, SYS_MUNMAP); a.svc()
    a.ldr_x(0, 29, S_OUT_FD); a.movz(16, SYS_CLOSE); a.svc()
    a.mov_reg(0, 19); a.ldr_x(1, 29, S_IN_SIZE); a.movz(16, SYS_MUNMAP); a.svc()
    a.ldr_x(0, 29, S_IN_FD); a.movz(16, SYS_CLOSE); a.svc()
    a.movz(0, 0); a.movz(16, SYS_EXIT); a.svc()

    # =========================================================================
    # STBM MATH-PROBE MODE (subnormal-exact vec_log + range-guarded vec_sincos)
    # =========================================================================
    a.label("handle_math_probe")
    a.ldr_x(21, 19, 8)
    a.cbz(21, "exit_4")
    a.mov_imm64(0, MAX_PROBE)
    a.cmp_reg(21, 0); a.b_cond("hi", "exit_4")
    a.lsl_imm(1, 21, 4)
    a.add_imm(2, 1, 64)
    a.ldr_x(3, 29, S_IN_SIZE)
    a.cmp_reg(2, 3); a.b_cond("ne", "exit_4")

    a.add_imm(0, 19, 64)
    a.lsl_imm(1, 21, 1)
    _emit_check_finite_span(a, 0, 1)

    # Domain check: u_in[i] > 0 AND |x_in[i]| <= 2^19 (exact Cody-Waite range)
    a.lsl_imm(11, 21, 3)
    a.add_imm(4, 19, 64)
    a.add_reg(5, 4, 11)
    a.ldr_const(10, "TRIG_MAX_ABS")
    a.movz(9, 0)
    a.label("probe_dom")
    a.ldr_d_reg(0, 4, 9)
    a.fcmp_d_zero(0)
    a.b_cond("le", "exit_6")
    a.ldr_d_reg(1, 5, 9)
    a.fabs_d(1, 1)
    a.fcmp_d(1, 10)
    a.b_cond("gt", "exit_6")
    a.add_imm(9, 9, 8)
    a.cmp_reg(9, 11)
    a.b_cond("lo", "probe_dom")

    a.movz(0, 24); a.mul(0, 21, 0); a.add_imm(0, 0, 64)
    _emit_stage_output_no_truncate(a, 0)

    a.lsl_imm(11, 21, 3)
    a.add_imm(4, 19, 64)
    a.add_reg(5, 4, 11)
    a.add_imm(8, 20, 64)
    a.add_reg(9, 8, 11)
    a.add_reg(10, 9, 11)

    a.isb()
    a.mrs_cntvct(26)
    a.mov_imm64(0, 0xFFFFFFFFFFFFFFF0)
    a.and_reg(13, 11, 0)
    a.movz(14, 0)
    a.cbz(13, "probe_odd")
    a.label("probe_pair")
    a.ldr_q_reg(0, 4, 14); a.bl("vec_log"); a.str_q_reg(0, 8, 14)
    a.ldr_q_reg(0, 5, 14); a.bl("vec_sincos"); a.str_q_reg(0, 9, 14); a.str_q_reg(1, 10, 14)
    a.add_imm(14, 14, 16)
    a.cmp_reg(14, 13)
    a.b_cond("lo", "probe_pair")

    a.label("probe_odd")
    a.tbz(21, 0, "probe_done")
    a.ldr_d_reg(0, 4, 14); a.dup_2d_elem0(0, 0); a.bl("vec_log"); a.str_d_reg(0, 8, 14)
    a.ldr_d_reg(0, 5, 14); a.dup_2d_elem0(0, 0); a.bl("vec_sincos")
    a.str_d_reg(0, 9, 14); a.str_d_reg(1, 10, 14)

    a.label("probe_done")
    a.isb()
    a.mrs_cntvct(27)

    # Post-compute 0x7FF output guard on all 3*n probe outputs
    a.add_imm(0, 20, 64)
    a.movz(2, 3); a.mul(1, 21, 2)
    _emit_check_finite_span(a, 0, 1)

    a.mov_imm64(0, MAGIC_PROBE); a.str_w(0, 20, 0)
    a.movz(0, VERSION); a.str_w(0, 20, 4)
    a.str_x(21, 20, 8)
    a.sub_reg(0, 27, 26); a.str_x(0, 20, 16)
    a.mrs_cntfrq(0); a.str_x(0, 20, 24)
    a.str_x(XZR, 20, 32); a.str_x(XZR, 20, 40)
    a.str_x(XZR, 20, 48); a.str_x(XZR, 20, 56)

    a.ldr_x(0, 29, S_OUT_FD); a.ldr_x(1, 29, S_OUT_SIZE); a.movz(16, SYS_FTRUNCATE); a.svc()
    a.b_cond("cs", "exit_7")
    a.ldr_x(0, 29, S_OUT_FD); a.mov_reg(1, 20); a.ldr_x(2, 29, S_OUT_SIZE); a.bl("write_exact")
    a.cbz(0, "exit_7")

    a.mov_reg(0, 20); a.ldr_x(1, 29, S_OUT_SIZE); a.movz(16, SYS_MUNMAP); a.svc()
    a.ldr_x(0, 29, S_OUT_FD); a.movz(16, SYS_CLOSE); a.svc()
    a.mov_reg(0, 19); a.ldr_x(1, 29, S_IN_SIZE); a.movz(16, SYS_MUNMAP); a.svc()
    a.ldr_x(0, 29, S_IN_FD); a.movz(16, SYS_CLOSE); a.svc()
    a.movz(0, 0); a.movz(16, SYS_EXIT); a.svc()

    # Deterministic Exit Stubs (1..7)
    for code in range(1, 8):
        a.label(f"exit_{code}")
        a.movz(0, code)
        a.movz(16, SYS_EXIT)
        a.svc()


def build_macho(code_bytes: bytes, const_bytes: bytes, text_off: int, const_off: int) -> bytes:
    """Wrap raw ARM64 machine code + const pool in a strict Apple Silicon Mach-O."""
    page = 0x4000
    text_seg_size = ((const_off + len(const_bytes) + page - 1) // page) * page
    assert text_seg_size <= 0xC000, f"__TEXT too large: {text_seg_size}"

    strtab = b"\x00_main\x00\x00\x00"
    symtab = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0x100000000 + text_off)
    symoff = text_seg_size
    stroff = symoff + len(symtab)
    le_size = len(symtab) + len(strtab)

    seg_pz = struct.pack(
        "<II16sQQQQIIII", 0x19, 72, b"__PAGEZERO", 0, 0x100000000, 0, 0, 0, 0, 0, 0
    )
    sect_text = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text", b"__TEXT", 0x100000000 + text_off, len(code_bytes),
        text_off, 2, 0, 0, 0x80000400, 0, 0, 0,
    )
    sect_const = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__const", b"__TEXT", 0x100000000 + const_off, len(const_bytes),
        const_off, 4, 0, 0, 0, 0, 0, 0,
    )
    seg_text = (
        struct.pack(
            "<II16sQQQQIIII",
            0x19, 72 + 160, b"__TEXT", 0x100000000, text_seg_size, 0, text_seg_size, 5, 5, 2, 0,
        )
        + sect_text
        + sect_const
    )
    seg_le = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72, b"__LINKEDIT", 0x100000000 + text_seg_size, page, text_seg_size, le_size, 1, 1, 0, 0,
    )

    def lc_pad8(raw: bytes) -> bytes:
        rem = len(raw) % 8
        return raw + (b"\x00" * (8 - rem) if rem else b"")

    dylinker = lc_pad8(struct.pack("<III", 0x0E, 0, 12) + b"/usr/lib/dyld\x00")
    dylinker = struct.pack("<III", 0x0E, len(dylinker), 12) + dylinker[12:]

    # macOS dyld requires LC_LOAD_DYLIB for libSystem.B.dylib; zero symbols are imported (nm -u empty).
    dylib = lc_pad8(
        struct.pack("<IIIIII", 0x0C, 0, 24, 2, 0x05280000, 0x00010000)
        + b"/usr/lib/libSystem.B.dylib\x00"
    )
    dylib = struct.pack("<IIIIII", 0x0C, len(dylib), 24, 2, 0x05280000, 0x00010000) + dylib[24:]

    lc_main = struct.pack("<IIQQ", 0x80000028, 24, text_off, 0)
    lc_build = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)
    lc_symtab = struct.pack("<IIIIII", 0x02, 24, symoff, 1, stroff, len(strtab))
    lc_dysymtab = struct.pack("<20I", 0x0B, 80, 0, 0, 0, 1, 1, 0, *([0] * 12))

    cmds = seg_pz + seg_text + seg_le + dylinker + dylib + lc_main + lc_build + lc_symtab + lc_dysymtab
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 9, len(cmds), 0x00200085, 0)
    assert len(hdr) + len(cmds) <= text_off

    buf = bytearray(text_seg_size + le_size)
    buf[: len(hdr)] = hdr
    buf[len(hdr) : len(hdr) + len(cmds)] = cmds
    buf[text_off : text_off + len(code_bytes)] = code_bytes
    buf[const_off : const_off + len(const_bytes)] = const_bytes
    buf[symoff : symoff + len(symtab)] = symtab
    buf[stroff : stroff + len(strtab)] = strtab
    return bytes(buf)


def compile_binary(out_path: Path = OUT_BIN) -> Path:
    asm = AArch64Asm()
    register_constants(asm)
    emit_program(asm)
    emit_io_helpers(asm)
    emit_estimate_panel_fe(asm)
    emit_cholesky_solve_inv6(asm)
    emit_sandwich_se6(asm)
    emit_run_9q_det(asm)
    emit_run_mc_fan(asm)
    emit_vec_log(asm)
    emit_vec_sincos(asm)

    text_off = 0x400
    raw_code_len = len(asm.insns) * 4
    const_rel = (raw_code_len + 15) & ~15
    code_bytes = asm.resolve(extra_labels={"CONST_POOL": const_rel})
    const_bytes = asm.const_bytes()

    macho = build_macho(code_bytes, const_bytes, text_off, text_off + const_rel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(macho)
    os.chmod(out_path, 0o755)
    subprocess.run(["codesign", "-s", "-", "-f", str(out_path)], check=True, capture_output=True)

    size = out_path.stat().st_size
    print(
        f"Compiled {out_path}: {size:,} bytes "
        f"(code={len(code_bytes):,} B, {len(asm.insns)} insns, const={len(const_bytes):,} B)"
    )
    if size > 65_536:
        raise RuntimeError(f"Binary size {size} exceeds 65,536 B limit!")
    return out_path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_BIN
    compile_binary(out)
