#!/usr/bin/env bash
# End-to-end hardened verification suite for deluair/stressbank-silicon.
# Zero external workspace dependencies; runs 100% locally on Apple Silicon.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
    PY="python3"
fi

echo "=== [Gate 1/6] Immutable Primary Data Manifest (Read-Only Verify, Exact 16-File Set) ==="
"$PY" scripts/fetch_data.py --verify

echo "=== [Gate 2/6] Compile & Audit dist/stressbank_arm64 (Size, nm -u, codesign, operand-aware otool) ==="
"$PY" compiler/emit_stressbank.py
BIN="dist/stressbank_arm64"
SIZE="$(stat -f%z "$BIN")"
if [ "$SIZE" -gt 65536 ]; then
    echo "FAIL: $BIN is $SIZE bytes (> 65,536 B limit)" >&2
    exit 1
fi
echo "PASS: binary size = $SIZE bytes (<= 65,536 B)"

NM_OUT="$(nm -u "$BIN")"
if [ -n "$NM_OUT" ]; then
    echo "FAIL: non-empty nm -u output: $NM_OUT" >&2
    exit 1
fi
echo "PASS: nm -u empty (rc=0, zero imported libc/libm symbols)"

codesign -vvv "$BIN"
echo "PASS: codesign -vvv valid"

otool -tvj "$BIN" | "$PY" -c '
import re, sys

lines = [l for l in sys.stdin.read().splitlines() if "\t" in l]
fp64_ops = {"fadd", "fsub", "fmul", "fdiv", "fmla", "fmls", "fsqrt", "fmax", "fmin", "frintn", "fcmgt", "faddp"}
neon_2d_total = 0
neon_2d_fp64_arith = 0
neon_16b = 0
bad_x18, bad_udf, bad_sp, bad_zr = [], [], [], []

for l in lines:
    parts = l.split("\t")
    op = parts[2].strip().lower() if len(parts) > 2 else ""
    ops = parts[3].strip().lower() if len(parts) > 3 else ""
    base_op = op.split(".")[0]

    if ".2d" in l:
        neon_2d_total += 1
        if base_op in fp64_ops:
            neon_2d_fp64_arith += 1
    if ".16b" in l:
        neon_16b += 1
    if re.search(r"\b[xw]18\b", l):
        bad_x18.append(l)
    if ".long" in l or op == "udf":
        bad_udf.append(l)

    # Operand-aware SP audit: only stack adjust (add/sub sp, sp, #...), frame capture (mov x29, sp),
    # or memory base operand [sp...] on ldr/str/stp/ldp.
    if re.search(r"\bsp\b", ops):
        ok_sp = False
        if op in ("sub", "add") and re.fullmatch(r"sp,\s*sp,\s*#0x[0-9a-f]+", ops):
            ok_sp = True
        elif op == "mov" and re.fullmatch(r"x29,\s*sp", ops):
            ok_sp = True
        elif op == "add" and re.fullmatch(r"x29,\s*sp,\s*#0x0", ops):
            ok_sp = True
        elif op in ("ldr", "str", "stp", "ldp"):
            # sp must appear ONLY inside [...] memory operand, never as a transfer register
            before_bracket = ops.split("[", 1)[0]
            inside_bracket = ops.split("[", 1)[1] if "[" in ops else ""
            if not re.search(r"\bsp\b", before_bracket) and re.search(r"\bsp\b", inside_bracket):
                ok_sp = True
        if not ok_sp:
            bad_sp.append(l)

    # Operand-aware XZR/WZR audit: never memory base, never arithmetic/data destination;
    # only allowed as zero-store source (str xzr/wzr, [...]).
    if re.search(r"\b[xw]zr\b", ops):
        ok_zr = False
        if op == "str" and re.match(r"^[xw]zr,\s*\[", ops) and not re.search(r"\[[xw]zr", ops):
            ok_zr = True
        if not ok_zr:
            bad_zr.append(l)

if bad_x18:
    raise SystemExit(f"FAIL: x18 misuse found: {bad_x18[:3]}")
if bad_udf:
    raise SystemExit(f"FAIL: invalid/udf instructions found: {bad_udf[:3]}")
if bad_sp:
    raise SystemExit(f"FAIL: unexpected sp operand usage: {bad_sp[:3]}")
if bad_zr:
    raise SystemExit(f"FAIL: unexpected xzr/wzr operand usage: {bad_zr[:3]}")
if neon_2d_fp64_arith < 150:
    raise SystemExit(f"FAIL: insufficient NEON .2d FP64 arithmetic opcodes ({neon_2d_fp64_arith})")
print(
    f"PASS: operand-aware otool audit clean ({len(lines)} insns | "
    f"{neon_2d_fp64_arith} NEON .2d FP64 arith | {neon_2d_total} total .2d | "
    f"{neon_16b} NEON .16b | 0 x18/sp/zr/udf issues)"
)
'

echo "=== [Gate 3/6] Compile Matched Fair C Baselines (-Wall -Wextra -Werror) ==="
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    baselines/c/stressbank_c.c -lm -o baselines/c/stressbank_c
clang -O3 -mcpu=native -Wall -Wextra -Werror \
    baselines/c/stressbank_c_simd.c -lm -o baselines/c/stressbank_c_simd
echo "PASS: baselines/c/stressbank_c and baselines/c/stressbank_c_simd compiled cleanly"

echo "=== [Gate 4/6] Exhaustive Hardened Test Suite (pytest, all 3 binaries) ==="
"$PY" -m pytest -v tests/test_stressbank.py

echo "=== [Gate 5/6] Benchmark SHA-256 Pinning, Fair-C Parity & Chart Asset Existence ==="
"$PY" -c '
import hashlib, json
from pathlib import Path

root = Path(".")
bj = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
actual_sha = hashlib.sha256((root / "dist" / "stressbank_arm64").read_bytes()).hexdigest()
bench_sha = bj["binaries"]["stressbank_arm64"]["sha256"]
if actual_sha != bench_sha:
    raise SystemExit(f"FAIL: benchmark_results.json SHA {bench_sha[:12]} != dist/stressbank_arm64 SHA {actual_sha[:12]}")
wl_b = bj["workloads"]["workload_b_stress_fan_25k_mc"]
p_abs = float(wl_b["parity_max_abs_mc_sys_cet1_vs_neon_c"])
if p_abs >= 1e-12:
    raise SystemExit(f"FAIL: benchmark_results.json Fair-C parity too large ({p_abs:.3e})")
for asset in ("assets/stressbank_benchmark.png", "assets/header.jpg"):
    p = root / asset
    if not p.is_file() or p.stat().st_size < 10_000:
        raise SystemExit(f"FAIL: missing or invalid asset {asset}")
arm_ms = wl_b["engines"]["stressbank_arm64"]["median_ms"]
c_ms = wl_b["engines"]["stressbank_c_simd"]["median_ms"]
ratio = wl_b["speedups"]["arm64_vs_stressbank_c_simd"]
print(
    f"PASS: benchmark SHA pinned ({actual_sha[:16]}...), "
    f"Fair-C 25k-MC receipt verified (arm64={arm_ms:.3f} ms, fair_c={c_ms:.3f} ms, "
    f"ratio={ratio:.3f}x, parity={p_abs:.1e}), and chart assets present"
)
'

echo "=== [Gate 6/6] Repo Policy & Public Hygiene Audit (Zero Self-Exemption) ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows must not exist" >&2
    exit 1
fi
"$PY" -c '
import re
from pathlib import Path

root = Path(".")
# Constructed dynamically so this script can scan EVERY tracked text file including itself!
forbidden = [
    re.compile("/Us" + "ers/"),
    re.compile("/ho" + "me/"),
    re.compile(r"\$HOME/dot" + "files"),
    re.compile("~/dot" + "files"),
    re.compile(r"[A-Za-z0-9._%+-]+@gm" + r"ail\.com", re.I),
    re.compile("gh" + "p_[A-Za-z0-9]{20,}"),
    re.compile("AK" + "IA[0-9A-Z]{16}"),
    re.compile("-----BEGIN [A-Z ]*PRI" + "VATE KEY-----"),
]
exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".csv"}
scanned = 0
for p in root.rglob("*"):
    if not p.is_file() or ".git" in p.parts or ".venv" in p.parts or p.suffix not in exts:
        continue
    scanned += 1
    txt = p.read_text(encoding="utf-8", errors="ignore")
    for pat in forbidden:
        m = pat.search(txt)
        if m:
            raise SystemExit(f"FAIL: forbidden hygiene pattern {pat.pattern!r} matched in {p}: {m.group(0)!r}")
print(f"PASS: zero .github/workflows, zero private paths/emails/secrets across all {scanned} files (including verify.sh)")
'

echo "=========================================="
echo "ALL 6 HARDENED GATES PASSED 100%!"
echo "=========================================="
