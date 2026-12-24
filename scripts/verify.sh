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

echo "=== [Gate 1/6] Immutable Primary Data Manifest (Read-Only Verify) ==="
"$PY" scripts/fetch_data.py --verify

echo "=== [Gate 2/6] Compile & Audit dist/stressbank_arm64 (Size, nm -u, codesign, otool) ==="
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
echo "PASS: nm -u empty (rc=0, zero libc/libm imports)"

codesign -vvv "$BIN"
echo "PASS: codesign -vvv valid"

otool -tvj "$BIN" | "$PY" -c '
import re, sys
lines = [l for l in sys.stdin.read().splitlines() if "\t" in l]
neon_2d = [l for l in lines if ".2d" in l]
neon_16b = [l for l in lines if ".16b" in l]
bad_x18 = [l for l in lines if re.search(r"\b[xw]18\b", l)]
bad_udf = [l for l in lines if ".long" in l or "\tudf" in l]
bad_sp = []
for l in lines:
    if re.search(r"\bsp\b", l):
        op = l.split("\t")[2].strip() if len(l.split("\t")) > 2 else ""
        if op not in ("sub", "add", "ldr", "str", "stp", "ldp", "mov"):
            bad_sp.append(l)
bad_zr = [l for l in lines if re.search(r"\[[xw]zr", l)]
if bad_x18:
    raise SystemExit(f"FAIL: x18 misuse found: {bad_x18[:3]}")
if bad_udf:
    raise SystemExit(f"FAIL: invalid/udf instructions found: {bad_udf[:3]}")
if bad_sp:
    raise SystemExit(f"FAIL: unexpected sp usage: {bad_sp[:3]}")
if bad_zr:
    raise SystemExit(f"FAIL: xzr/wzr used as memory base: {bad_zr[:3]}")
if len(neon_2d) < 150:
    raise SystemExit(f"FAIL: insufficient NEON .2d opcodes ({len(neon_2d)})")
print(f"PASS: otool audit clean ({len(lines)} insns | {len(neon_2d)} NEON .2d | {len(neon_16b)} NEON .16b | 0 x18/sp/zr/udf issues)")
'

echo "=== [Gate 3/6] Compile Matched C Baselines (-Wall -Wextra -Werror) ==="
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    baselines/c/stressbank_c.c -lm -o baselines/c/stressbank_c
clang -O3 -mcpu=native -Wall -Wextra -Werror \
    baselines/c/stressbank_c_simd.c -lm -o baselines/c/stressbank_c_simd
echo "PASS: baselines/c/stressbank_c and baselines/c/stressbank_c_simd compiled cleanly"

echo "=== [Gate 4/6] Exhaustive Exit-Code, Aliasing, Finiteness, statsmodels & Parity Tests ==="
"$PY" tests/test_stressbank.py

echo "=== [Gate 5/6] Benchmark SHA-256 Pinning & Chart Asset Existence ==="
"$PY" -c '
import hashlib, json
from pathlib import Path

root = Path(".")
bj = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
actual_sha = hashlib.sha256((root / "dist" / "stressbank_arm64").read_bytes()).hexdigest()
bench_sha = bj["binaries"]["stressbank_arm64"]["sha256"]
if actual_sha != bench_sha:
    raise SystemExit(f"FAIL: benchmark_results.json SHA {bench_sha[:12]} != dist/stressbank_arm64 SHA {actual_sha[:12]}")
for asset in ("assets/stressbank_benchmark.png", "assets/header.jpg"):
    p = root / asset
    if not p.is_file() or p.stat().st_size < 10_000:
        raise SystemExit(f"FAIL: missing or invalid asset {asset}")
print(f"PASS: benchmark SHA pinned ({actual_sha[:16]}...) and chart assets present")
'

echo "=== [Gate 6/6] Repo Policy & Public Hygiene Audit ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows must not exist" >&2
    exit 1
fi
"$PY" -c '
import re
from pathlib import Path

root = Path(".")
forbidden = [
    re.compile(r"/Users/"),
    re.compile(r"\$HOME/dotfiles"),
    re.compile(r"~/dotfiles"),
    re.compile(r"\b(dulalm5|dulalm4|macmini|agentbox|agentbox2|agentbox3)\b", re.I),
    re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com", re.I),
]
exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml"}
for p in root.rglob("*"):
    if not p.is_file() or ".git" in p.parts or ".venv" in p.parts or p.suffix not in exts:
        continue
    if p.name == "verify.sh":
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    for pat in forbidden:
        m = pat.search(txt)
        if m:
            raise SystemExit(f"FAIL: forbidden hygiene pattern {pat.pattern!r} matched in {p}: {m.group(0)!r}")
print("PASS: zero .github/workflows, zero private paths/emails/machine names")
'

echo "=========================================="
echo "ALL 6 HARDENED GATES PASSED 100%!"
echo "=========================================="
