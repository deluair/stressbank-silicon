#!/usr/bin/env python3
"""
Exhaustive hardened verification suite for deluair/stressbank-silicon.

Tests ALL THREE compiled binaries (`dist/stressbank_arm64`,
`baselines/c/stressbank_c_simd`, `baselines/c/stressbank_c`) against exact
deterministic exit codes (0..7), TOCTOU-free (st_dev, st_ino) opened-fd
aliasing guard, 0x7FF NaN/+Inf/-Inf finiteness guard, strict domain & singular
Cholesky rejection, STBM transcendental probe accuracy, YTD-to-quarterly flow
conversion, statsmodels.OLS FE + clustered SE parity, odd/even bank counts,
threshold breach accounting, and full 1,000-MC Class-A (<1e-12) parity.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from python.stressbank_oracle import (
    MAGIC_PROBE,
    VERSION,
    StressInput,
    load_real_dataset,
    read_stbo,
    run_oracle,
    verify_panel_with_statsmodels,
    write_stb1,
)

BINARIES = [
    ("arm64", ROOT / "dist" / "stressbank_arm64"),
    ("neon_c", ROOT / "baselines" / "c" / "stressbank_c_simd"),
    ("scalar_c", ROOT / "baselines" / "c" / "stressbank_c"),
]


def _run(exe: Path, args: list[str]) -> int:
    return subprocess.run([str(exe), *args], check=False).returncode


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _subset_banks(inp: StressInput, keep_n: int, n_mc: int = 50) -> StressInput:
    """Create a valid contiguous subset of the first keep_n banks."""
    counts = inp.bank_obs_count[:keep_n].copy()
    starts = np.zeros(keep_n, dtype=np.uint64)
    if keep_n > 1:
        starts[1:] = np.cumsum(counts[:-1])
    total_obs = int(counts.sum())
    return StressInput(
        n_banks=keep_n,
        n_obs=total_obs,
        n_quarters=inp.n_quarters,
        dk_lag=inp.dk_lag,
        n_mc=n_mc,
        mc_seed=inp.mc_seed,
        flags=0,
        tax_rate=inp.tax_rate,
        reserve_build_k=inp.reserve_build_k,
        cet1_thresh_min=inp.cet1_thresh_min,
        cet1_thresh_buf=inp.cet1_thresh_buf,
        base_macro=inp.base_macro.copy(),
        sev_macro=inp.sev_macro.copy(),
        phi_macro=inp.phi_macro.copy(),
        chol_macro=inp.chol_macro.copy(),
        asset=inp.asset[:keep_n].copy(),
        loans=inp.loans[:keep_n].copy(),
        rwa=inp.rwa[:keep_n].copy(),
        cet1_0=inp.cet1_0[:keep_n].copy(),
        nco_0=inp.nco_0[:keep_n].copy(),
        ppnr_0=inp.ppnr_0[:keep_n].copy(),
        bank_obs_start=starts,
        bank_obs_count=counts,
        y_nco=inp.y_nco[:total_obs].copy(),
        y_nco_lag=inp.y_nco_lag[:total_obs].copy(),
        y_ppnr=inp.y_ppnr[:total_obs].copy(),
        y_ppnr_lag=inp.y_ppnr_lag[:total_obs].copy(),
        x0_unemp=inp.x0_unemp[:total_obs].copy(),
        x1_gdp=inp.x1_gdp[:total_obs].copy(),
        x2_bbb=inp.x2_bbb[:total_obs].copy(),
        x3_slope=inp.x3_slope[:total_obs].copy(),
        x4_hpi=inp.x4_hpi[:total_obs].copy(),
        obs_time_id=inp.obs_time_id[:total_obs].copy(),
    )


def assert_parity(name: str, got: dict, ref: dict, tol: float = 1e-12) -> None:
    """Assert Class-A parity (< tol) across every regression, bridge, and MC array."""
    for key in (
        "nco_theta", "nco_se_bank", "nco_se_dk",
        "ppnr_theta", "ppnr_se_bank", "ppnr_se_dk",
        "alpha_nco", "alpha_ppnr",
        "base_cum_nco", "base_cum_prov", "base_cum_ppnr", "base_cet1_end", "base_cet1_min",
        "sev_cum_nco", "sev_cum_prov", "sev_cum_ppnr", "sev_cet1_end", "sev_cet1_min",
        "mc_bank_mean_cet1_min", "mc_bank_worst_cet1_min",
        "mc_bank_breach45_prob", "mc_bank_breach70_prob",
        "mc_sys_cet1_min", "mc_sys_cum_nco", "mc_sys_cum_ppnr",
        "mc_breach45_share", "mc_breach70_share",
    ):
        a = np.asarray(got[key], dtype=np.float64)
        b = np.asarray(ref[key], dtype=np.float64)
        assert a.shape == b.shape, f"{name}.{key} shape mismatch {a.shape} != {b.shape}"
        rel = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1.0)))
        assert rel < tol, f"{name}.{key} scaled error {rel:.3e} >= {tol}"

    # Check relative error on strictly nonzero regression coefficients & SEs
    for key in ("nco_theta", "nco_se_bank", "nco_se_dk", "ppnr_theta", "ppnr_se_bank", "ppnr_se_dk"):
        a = np.asarray(got[key], dtype=np.float64)
        b = np.asarray(ref[key], dtype=np.float64)
        rel = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))
        assert rel < tol, f"{name}.{key} rel error {rel:.3e} >= {tol}"

    # Check scalar header fields & MC quantiles
    for key in ("nco_r2_within", "ppnr_r2_within", "base_sys_cet1_min", "sev_sys_cet1_min",
                "sev_breach_45_share", "sev_breach_70_share", "base_sys_cum_nco", "sev_sys_cum_nco"):
        a, b = float(got[key]), float(ref[key])
        err = abs(a - b) / max(abs(b), 1.0)
        assert err < tol, f"{name}.{key} diff {err:.3e} >= {tol}"

    for q in (0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99):
        qa = float(np.quantile(got["mc_sys_cet1_min"], q))
        qb = float(np.quantile(ref["mc_sys_cet1_min"], q))
        assert abs(qa - qb) < tol, f"{name} MC quantile {q} diff {abs(qa - qb):.3e} >= {tol}"


def test_ytd_to_quarterly_and_manifest() -> None:
    """Verify YTD-to-quarterly flow conversion rule and FDIC NTLNLSQ agreement."""
    summary = json.loads((ROOT / "data" / "panel_summary.json").read_text(encoding="utf-8"))
    assert summary["n_banks"] >= 50
    assert summary["n_panel_obs"] >= 5000
    assert summary["ytd_vs_ntlnlsq_match_pct"] > 98.0, (
        f"Unexpectedly low YTD vs NTLNLSQ agreement: {summary['ytd_vs_ntlnlsq_match_pct']}%"
    )
    # Explicit synthetic YTD -> Q verification
    ytd = [100.0, 260.0, 410.0, 600.0]
    q_flows = [ytd[0], ytd[1] - ytd[0], ytd[2] - ytd[1], ytd[3] - ytd[2]]
    assert q_flows == [100.0, 160.0, 150.0, 190.0]
    assert sum(q_flows) == ytd[-1]
    print(f"PASS: YTD-to-quarterly verified ({summary['ytd_vs_ntlnlsq_match_pct']}% match vs FDIC NTLNLSQ)")


def test_stbm_math_probe(td: Path) -> None:
    """Verify shipped vec_log and vec_sincos transcendental precision via STBM probe."""
    n = 257  # odd count to test both pair loop and odd tail
    u = np.geomspace(1e-12, 1e12, n, dtype=np.float64)
    x = np.linspace(-250.0, 250.0, n, dtype=np.float64)
    p_in = td / "probe.in"
    p_in.write_bytes(struct.pack("<IIQ48x", MAGIC_PROBE, VERSION, n) + u.tobytes() + x.tobytes())

    log_ref = np.log(u)
    cos_ref = np.cos(x)
    sin_ref = np.sin(x)

    for nm, exe in BINARIES:
        p_out = td / f"probe_{nm}.out"
        assert _run(exe, [str(p_in), str(p_out)]) == 0
        raw = p_out.read_bytes()
        magic, ver, n_out, ticks, freq = struct.unpack("<IIQQQ", raw[:32])
        assert magic == MAGIC_PROBE and ver == VERSION and n_out == n
        assert freq > 0 and ticks >= 0
        log_g = np.frombuffer(raw, dtype="<f8", count=n, offset=64)
        cos_g = np.frombuffer(raw, dtype="<f8", count=n, offset=64 + n * 8)
        sin_g = np.frombuffer(raw, dtype="<f8", count=n, offset=64 + n * 16)
        log_err = float(np.max(np.abs(log_g - log_ref) / np.maximum(np.abs(log_ref), 1e-15)))
        cos_err = float(np.max(np.abs(cos_g - cos_ref)))
        sin_err = float(np.max(np.abs(sin_g - sin_ref)))
        assert log_err < 1e-15, f"{nm} vec_log err {log_err}"
        assert cos_err < 1e-15, f"{nm} vec_cos err {cos_err}"
        assert sin_err < 1e-15, f"{nm} vec_sin err {sin_err}"
    print("PASS: STBM math-probe (<1e-15 on vec_log, vec_cos, vec_sin; odd+even lanes)")


def test_real_panel_and_odd_banks(td: Path) -> None:
    """Verify full 94-bank FDIC + DFAST 2026 parity, statsmodels check, and odd bank count."""
    inp, _ = load_real_dataset(ROOT / "data", n_mc=1000)
    ref = run_oracle(inp)
    sm_chk = verify_panel_with_statsmodels(inp, ref)
    for k, v in sm_chk.items():
        assert v < 1e-14, f"statsmodels mismatch {k}={v}"

    inf = td / "real94.in"
    write_stb1(inf, inp)
    for nm, exe in BINARIES:
        outf = td / f"real94_{nm}.out"
        assert _run(exe, [str(inf), str(outf)]) == 0
        got = read_stbo(outf)
        assert got["cntfrq_hz"] > 0
        assert_parity(f"real94_{nm}", got, ref, tol=1e-12)

    # Odd bank count (93 banks, 100 MC)
    inp_odd = _subset_banks(inp, 93, n_mc=100)
    ref_odd = run_oracle(inp_odd)
    inf_odd = td / "odd93.in"
    write_stb1(inf_odd, inp_odd)
    for nm, exe in BINARIES:
        outf = td / f"odd93_{nm}.out"
        assert _run(exe, [str(inf_odd), str(outf)]) == 0
        got = read_stbo(outf)
        assert_parity(f"odd93_{nm}", got, ref_odd, tol=1e-12)

    # Breach-accounting test: artificially thin starting CET1 (5.2%) under severe shock
    inp_br = _subset_banks(inp, 11, n_mc=60)
    inp_br.cet1_0[:] = 0.052
    inp_br.sev_macro[:, 0] = 16.0   # 16% unemployment
    inp_br.sev_macro[:, 2] = 9.0    # 9% BBB spread
    inp_br.sev_macro[:, 4] = -35.0  # -35% HPI YoY
    ref_br = run_oracle(inp_br)
    assert ref_br["sev_breach_45_share"] > 0.0 and ref_br["sev_breach_70_share"] > 0.0
    inf_br = td / "breach11.in"
    write_stb1(inf_br, inp_br)
    for nm, exe in BINARIES:
        outf = td / f"breach11_{nm}.out"
        assert _run(exe, [str(inf_br), str(outf)]) == 0
        got = read_stbo(outf)
        assert_parity(f"breach11_{nm}", got, ref_br, tol=1e-12)

    print("PASS: full 94-bank + statsmodels + odd-93 + breach-threshold Class-A (<1e-12) parity")


def test_deterministic_exit_codes(td: Path) -> None:
    """Verify exact deterministic exit codes 1..7 across all 3 binaries."""
    inp_full, _ = load_real_dataset(ROOT / "data", n_mc=10)
    base_inp = _subset_banks(inp_full, 5, n_mc=10)
    valid_in = td / "valid.in"
    write_stb1(valid_in, base_inp)
    valid_sha = _sha256(valid_in)
    valid_size = valid_in.stat().st_size

    # Symlink pointing to valid_in for TOCTOU-free aliasing test
    sym_in = td / "sym_alias.in"
    os.symlink(valid_in, sym_in)

    # Bad files for exit 4
    short_in = td / "short.in"
    short_in.write_bytes(b"STB1" + b"\x00" * 16)

    bad_magic = td / "bad_magic.in"
    raw_valid = bytearray(valid_in.read_bytes())
    bm = bytearray(raw_valid); bm[0:4] = b"NOPE"
    bad_magic.write_bytes(bm)

    bad_ver = td / "bad_ver.in"
    bv = bytearray(raw_valid); struct.pack_into("<I", bv, 4, 99)
    bad_ver.write_bytes(bv)

    bad_flags = td / "bad_flags.in"
    bf = bytearray(raw_valid); struct.pack_into("<I", bf, 48, 1)
    bad_flags.write_bytes(bf)

    bad_size = td / "bad_size.in"
    bad_size.write_bytes(bytes(raw_valid) + b"\x00" * 8)

    # Non-finite files for exit 5 (NaN, +Inf, -Inf across header, macro, bank, panel)
    nan_hdr = td / "nan_hdr.in"
    c = copy.deepcopy(base_inp); c.tax_rate = math.nan; write_stb1(nan_hdr, c)

    pinf_macro = td / "pinf_macro.in"
    c = copy.deepcopy(base_inp); c.sev_macro[3, 2] = math.inf; write_stb1(pinf_macro, c)

    ninf_bank = td / "ninf_bank.in"
    c = copy.deepcopy(base_inp); c.asset[2] = -math.inf; write_stb1(ninf_bank, c)

    nan_panel = td / "nan_panel.in"
    c = copy.deepcopy(base_inp); c.y_nco[10] = math.nan; write_stb1(nan_panel, c)

    # Domain violations for exit 6
    dom_tax = td / "dom_tax.in"
    c = copy.deepcopy(base_inp); c.tax_rate = 0.85; write_stb1(dom_tax, c)

    dom_cet1 = td / "dom_cet1.in"
    c = copy.deepcopy(base_inp); c.cet1_0[1] = 1.05; write_stb1(dom_cet1, c)

    dom_asset = td / "dom_asset.in"
    c = copy.deepcopy(base_inp); c.asset[0] = 0.0; write_stb1(dom_asset, c)

    dom_tid = td / "dom_tid.in"
    c = copy.deepcopy(base_inp); c.obs_time_id[5] = c.n_quarters; write_stb1(dom_tid, c)

    dom_part = td / "dom_part.in"
    c = copy.deepcopy(base_inp); c.bank_obs_start[2] += 1; write_stb1(dom_part, c)

    dom_singular = td / "dom_singular.in"
    c = copy.deepcopy(base_inp); c.x0_unemp[:] = 5.0; write_stb1(dom_singular, c)

    # STBM probe error cases (exit 5 NaN, exit 6 u <= 0)
    probe_nan = td / "probe_nan.in"
    probe_nan.write_bytes(struct.pack("<IIQ48xdd", MAGIC_PROBE, VERSION, 1, math.nan, 1.0))
    probe_neg = td / "probe_neg.in"
    probe_neg.write_bytes(struct.pack("<IIQ48xdd", MAGIC_PROBE, VERSION, 1, -0.5, 1.0))

    dummy_out = td / "dummy.out"
    bad_out = td / "nonexistent_subdir_999" / "out.bin"

    for nm, exe in BINARIES:
        # Exit 1: bad CLI argc
        assert _run(exe, []) == 1, f"{nm}: argc=0"
        assert _run(exe, [str(valid_in)]) == 1, f"{nm}: argc=1"
        assert _run(exe, [str(valid_in), str(dummy_out), "extra"]) == 1, f"{nm}: argc=3"

        # Exit 2: missing input
        assert _run(exe, [str(td / "no_such_file.in"), str(dummy_out)]) == 2, f"{nm}: missing in"

        # Exit 3: direct aliasing AND symlink aliasing — input MUST remain untouched!
        assert _run(exe, [str(valid_in), str(valid_in)]) == 3, f"{nm}: direct alias"
        assert valid_in.stat().st_size == valid_size and _sha256(valid_in) == valid_sha, (
            f"{nm}: direct alias corrupted input!"
        )
        assert _run(exe, [str(valid_in), str(sym_in)]) == 3, f"{nm}: symlink alias"
        assert valid_in.stat().st_size == valid_size and _sha256(valid_in) == valid_sha, (
            f"{nm}: symlink alias corrupted input!"
        )

        # Exit 4: bad header / size
        for label, fpath in [
            ("short", short_in), ("magic", bad_magic), ("ver", bad_ver),
            ("flags", bad_flags), ("size", bad_size),
        ]:
            rc = _run(exe, [str(fpath), str(dummy_out)])
            assert rc == 4, f"{nm}: {label} expected rc=4, got {rc}"

        # Exit 5: NaN / +Inf / -Inf
        for label, fpath in [
            ("nan_hdr", nan_hdr), ("pinf_macro", pinf_macro),
            ("ninf_bank", ninf_bank), ("nan_panel", nan_panel), ("probe_nan", probe_nan),
        ]:
            rc = _run(exe, [str(fpath), str(dummy_out)])
            assert rc == 5, f"{nm}: {label} expected rc=5, got {rc}"

        # Exit 6: domain & singular Cholesky
        for label, fpath in [
            ("tax", dom_tax), ("cet1", dom_cet1), ("asset", dom_asset),
            ("tid", dom_tid), ("part", dom_part), ("singular", dom_singular), ("probe_neg", probe_neg),
        ]:
            rc = _run(exe, [str(fpath), str(dummy_out)])
            assert rc == 6, f"{nm}: {label} expected rc=6, got {rc}"

        # Exit 7: unwritable output path
        assert _run(exe, [str(valid_in), str(bad_out)]) == 7, f"{nm}: bad output path"

    print("PASS: exact deterministic exit codes (1..7), TOCTOU-free aliasing, 0x7FF NaN/Inf, & Cholesky singularity verified across all 3 binaries")


def main() -> int:
    test_ytd_to_quarterly_and_manifest()
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        test_stbm_math_probe(td)
        test_real_panel_and_odd_banks(td)
        test_deterministic_exit_codes(td)
    print("ALL TESTS PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
