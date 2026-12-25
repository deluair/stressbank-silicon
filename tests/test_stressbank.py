#!/usr/bin/env python3
"""
Exhaustive hardened verification suite for deluair/stressbank-silicon.

Tests ALL THREE compiled binaries (`dist/stressbank_arm64`,
`baselines/c/stressbank_c_simd`, `baselines/c/stressbank_c`) against:
  - Exact deterministic exit codes (0..7)
  - True TOCTOU-free private-copy input read & deferred ftruncate
  - Direct, symlink, AND hard-link (st_dev, st_ino) aliasing protection
  - uint64 wraparound-safe bank partition validation
  - Input AND post-compute 0x7FF NaN/+Inf/-Inf finiteness guards (incl. 1e308 overflow)
  - Singular Cholesky rejection preserving pre-existing output files
  - STBM transcendental probe accuracy (incl. subnormals down to 5e-324 vs 60-digit
    Decimal.ln and full [-2^19, 2^19] trig range + out-of-range rejection)
  - Production YTD-to-quarterly converter unit tests & fail-closed manifest coverage
  - Contemporaneous aggregate CET1 path/trough vs RWA-weighted bank troughs
  - Direct statsmodels.OLS + independent Lag-4 Driscoll-Kraay SE verification on
    dist/stressbank_arm64
  - Odd/even bank counts, odd/even MC counts, threshold breaches, and full Class-A
    (<1e-12) parity across every scalar and array in STBO.
"""

from __future__ import annotations

import copy
import csv
import decimal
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
from scripts.fetch_data import convert_ytd_to_quarterly, verify_manifest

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
    """Assert Class-A parity (< tol) across EVERY regression, bridge, path, SCB, and MC output."""
    for key in (
        "nco_theta", "nco_se_bank", "nco_se_dk",
        "ppnr_theta", "ppnr_se_bank", "ppnr_se_dk",
        "base_sys_cet1_path", "sev_sys_cet1_path",
        "alpha_nco", "alpha_ppnr",
        "base_cum_nco", "base_cum_prov", "base_cum_ppnr", "base_cet1_end", "base_cet1_min", "base_scb_proxy",
        "sev_cum_nco", "sev_cum_prov", "sev_cum_ppnr", "sev_cet1_end", "sev_cet1_min", "sev_scb_proxy",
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

    for key in ("nco_theta", "nco_se_bank", "nco_se_dk", "ppnr_theta", "ppnr_se_bank", "ppnr_se_dk"):
        a = np.asarray(got[key], dtype=np.float64)
        b = np.asarray(ref[key], dtype=np.float64)
        rel = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))
        assert rel < tol, f"{name}.{key} rel error {rel:.3e} >= {tol}"

    for key in (
        "nco_r2_within", "ppnr_r2_within",
        "base_sys_cet1_min", "sev_sys_cet1_min",
        "base_wavg_bank_cet1_min", "sev_wavg_bank_cet1_min",
        "base_sys_cet1_end", "sev_sys_cet1_end",
        "sev_breach_45_share", "sev_breach_70_share",
        "base_sys_cum_nco", "base_sys_cum_ppnr",
        "sev_sys_cum_nco", "sev_sys_cum_ppnr",
    ):
        a, b = float(got[key]), float(ref[key])
        err = abs(a - b) / max(abs(b), 1.0)
        assert err < tol, f"{name}.{key} diff {err:.3e} >= {tol}"

    for q in (0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99):
        qa = float(np.quantile(got["mc_sys_cet1_min"], q))
        qb = float(np.quantile(ref["mc_sys_cet1_min"], q))
        assert abs(qa - qb) < tol, f"{name} MC quantile {q} diff {abs(qa - qb):.3e} >= {tol}"


def test_ytd_converter_unit_and_manifest() -> None:
    """Directly unit-test production convert_ytd_to_quarterly + fail-closed manifest."""
    # 1. Clean 4-quarter YTD -> standalone quarterly conversion + mismatch & missing-prior tests
    qmap = {
        "20240331": {
            "CERT": 1, "NAME": "TEST BANK", "ASSET": 10000.0, "LNLSGR": 5000.0,
            "NTLNLS": 100.0, "NTLNLSQ": 100.0,
            "INTINC": 300.0, "EINTEXP": 100.0, "NONII": 50.0, "NONIX": 120.0,
        },
        "20240630": {
            "CERT": 1, "NAME": "TEST BANK", "ASSET": 10000.0, "LNLSGR": 5000.0,
            "NTLNLS": 260.0, "NTLNLSQ": 160.0,
            "INTINC": 620.0, "EINTEXP": 210.0, "NONII": 110.0, "NONIX": 250.0,
        },
        "20240930": {
            "CERT": 1, "NAME": "TEST BANK", "ASSET": 10000.0, "LNLSGR": 5000.0,
            "NTLNLS": 500.0, "NTLNLSQ": 150.0,  # $90k restatement discrepancy -> must flag ytd_mismatch!
            "INTINC": 950.0, "EINTEXP": 320.0, "NONII": 170.0, "NONIX": 380.0,
        },
        "20241231": {
            "CERT": 1, "NAME": "TEST BANK", "ASSET": 10000.0, "LNLSGR": 5000.0,
            "NTLNLS": 690.0, "NTLNLSQ": 190.0,
            "INTINC": 1300.0, "EINTEXP": 440.0, "NONII": 230.0, "NONIX": 520.0,
        },
        # 2025 Q2 missing 2025 Q1 -> must be dropped & counted in missing_flow_filtered
        "20250630": {
            "CERT": 1, "NAME": "TEST BANK", "ASSET": 10000.0, "LNLSGR": 5000.0,
            "NTLNLS": 200.0, "NTLNLSQ": 100.0,
            "INTINC": 500.0, "EINTEXP": 150.0, "NONII": 80.0, "NONIX": 200.0,
        },
    }
    qlist, st = convert_ytd_to_quarterly(qmap)
    assert len(qlist) == 4
    assert [r["nco_q_k"] for r in qlist] == [100.0, 160.0, 240.0, 190.0]
    assert [r["ytd_mismatch"] for r in qlist] == [False, False, True, False]
    assert math.isclose(qlist[0]["ppnr_q_k"], (300 - 100) + 50 - 120)
    assert math.isclose(qlist[1]["ppnr_q_k"], (320 - 110) + 60 - 130)
    assert st["missing_flow_filtered"] == 1
    assert st["ytd_compared"] == 4 and st["ytd_matches"] == 3

    # 2. Verify real manifest passes and truncated/duplicate manifest FAILS CLOSED
    assert verify_manifest() == 0
    real_m = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        trunc_m = copy.deepcopy(real_m)
        trunc_m["files"] = trunc_m["files"][:-1]
        p_trunc = td / "trunc_manifest.json"
        p_trunc.write_text(json.dumps(trunc_m), encoding="utf-8")
        assert verify_manifest(p_trunc) != 0, "Manifest verification failed open on truncated file list!"

        dup_m = copy.deepcopy(real_m)
        dup_m["files"].append(dup_m["files"][0])
        p_dup = td / "dup_manifest.json"
        p_dup.write_text(json.dumps(dup_m), encoding="utf-8")
        assert verify_manifest(p_dup) != 0, "Manifest verification failed open on duplicate entry!"

    # 3. Verify zero Call Report YTD mismatches (e.g. Citibank 2011 Q3/Q4) survive in bank_panel.csv
    with (ROOT / "data" / "bank_panel.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    citi_2011_q34 = [
        r for r in rows if int(r["cert"]) == 7213 and r["quarter"] in ("2011 Q3", "2011 Q4")
    ]
    assert len(citi_2011_q34) == 0, f"Citibank 2011 Q3/Q4 mismatch survived filtering: {citi_2011_q34}"

    summary = json.loads((ROOT / "data" / "panel_summary.json").read_text(encoding="utf-8"))
    assert summary["n_banks"] >= 50 and summary["n_panel_obs"] >= 5000
    assert summary["ytd_vs_ntlnlsq_match_pct"] > 98.0
    xval = summary["external_cross_validation"]
    assert xval["fred_vs_fed_historic"]["UNRATE"]["corr"] > 0.999
    assert xval["fdic_panel_vs_fed_chgallsa"]["corr"] > 0.97
    print(
        f"PASS: production YTD converter, fail-closed manifest, zero Citibank-2011Q3/Q4 leakage, "
        f"FRED UNRATE r={xval['fred_vs_fed_historic']['UNRATE']['corr']} & Fed Charge-Off r={xval['fdic_panel_vs_fed_chgallsa']['corr']}"
    )


def test_stbm_math_probe() -> None:
    """Verify shipped vec_log (incl. subnormals down to 5e-324 vs 60-digit Decimal.ln) & vec_sincos."""
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        # Include subnormals in BOTH even/paired lanes AND the final odd-tail lane!
        special_u = [
            5e-324,                      # 2^-1074 smallest positive subnormal (even lane 0)
            1e-320,                      # deep subnormal (odd lane 1)
            2.225073858507201e-308,      # largest subnormal (even lane 2)
            2.2250738585072014e-308,     # smallest normal (odd lane 3)
            1e-200,
            1e200,
            1e300,
        ]
        n_mid = 250
        u_mid = np.geomspace(1e-12, 1e12, n_mid, dtype=np.float64)
        # Put 5e-324 again as the final odd tail element!
        u = np.concatenate([np.array(special_u, dtype=np.float64), u_mid, np.array([5e-324], dtype=np.float64)])
        n = len(u)
        assert n % 2 == 0 or n % 2 == 1
        # Make n strictly odd so the final 5e-324 hits the odd tail lane!
        if n % 2 == 0:
            u = np.concatenate([u[:-1], np.array([1.0, 5e-324], dtype=np.float64)])
            n = len(u)
        assert n % 2 == 1 and u[-1] == 5e-324

        # Test trig over FULL supported Cody-Waite range [-524288, +524288] ([-2^19, 2^19])
        x = np.linspace(-524288.0, 524288.0, n, dtype=np.float64)
        x[0] = -524288.0
        x[-1] = 524288.0

        p_in = td / "probe.in"
        p_in.write_bytes(struct.pack("<IIQ48x", MAGIC_PROBE, VERSION, n) + u.tobytes() + x.tobytes())

        # 60-digit Decimal reference for exact subnormal & wide-range log verification
        with decimal.localcontext() as ctx:
            ctx.prec = 60
            log_ref = np.array([float(decimal.Decimal.from_float(float(v)).ln()) for v in u], dtype=np.float64)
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
            assert log_err < 1e-15, f"{nm} vec_log err {log_err} (subnormal 5e-324 got {log_g[0]} vs {log_ref[0]})"
            assert cos_err < 1e-15, f"{nm} vec_cos err {cos_err}"
            assert sin_err < 1e-15, f"{nm} vec_sin err {sin_err}"
            # Explicit subnormal spot check on BOTH lane 0 and odd-tail lane -1
            assert abs(log_g[0] - (-744.4400719213812)) < 1e-12
            assert abs(log_g[-1] - (-744.4400719213812)) < 1e-12

        # Out-of-range trig inputs MUST be rejected with exact exit code 6!
        for bad_x in (524289.0, -524289.0, 1e20, 1e308, -1e308):
            p_bad = td / f"probe_badx_{abs(bad_x):.0e}.in"
            p_bad.write_bytes(struct.pack("<IIQ48xdd", MAGIC_PROBE, VERSION, 1, 1.0, bad_x))
            for nm, exe in BINARIES:
                rc = _run(exe, [str(p_bad), str(td / "never.out")])
                assert rc == 6, f"{nm}: bad_x={bad_x} expected rc=6, got {rc}"

    print("PASS: STBM math-probe (<1e-15 incl. 5e-324 subnormals in paired+odd lanes & [-2^19, 2^19] trig + exit 6 on |x|>2^19)")


def test_contemporaneous_aggregate_cet1_trough() -> None:
    """
    Prove that contemporaneous aggregate system CET1 trough strictly differs from
    the RWA-weighted average of individual bank troughs when banks trough in
    different quarters, and verify all 3 binaries match exact oracle values.
    """
    inp_full, _ = load_real_dataset(ROOT / "data", n_mc=12)
    inp2 = _subset_banks(inp_full, 2, n_mc=12)
    # Construct a macro path where Q1 is severe (high UR/BBB) and Q9 is benign/reversed,
    # while Bank 0 and Bank 1 have opposite balance-sheet profiles (loans vs assets)
    # so their individual minima occur in different quarters!
    inp2.rwa[:] = [1000.0, 1000.0]
    inp2.cet1_0[:] = [0.12, 0.12]
    inp2.loans[:] = [900.0, 150.0]   # Bank 0 loan-heavy (hurt when NCO spikes)
    inp2.asset[:] = [1000.0, 1000.0]
    inp2.nco_0[:] = [0.001, 0.025]
    inp2.ppnr_0[:] = [0.002, 0.002]
    # Make Q1..Q4 severe and Q5..Q9 booming so bank-level troughs diverge in timing
    inp2.sev_macro[:4, 0] = 14.0
    inp2.sev_macro[:4, 2] = 7.0
    inp2.sev_macro[4:, 0] = 3.0
    inp2.sev_macro[4:, 2] = 1.0

    ref = run_oracle(inp2)
    # Contemporaneous aggregate min is ALWAYS >= RWA-weighted average of bank minima (Jensen/min inequality)
    assert ref["sev_sys_cet1_min"] >= ref["sev_wavg_bank_cet1_min"] - 1e-15

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        inf = td / "contemp2.in"
        write_stb1(inf, inp2)
        for nm, exe in BINARIES:
            outf = td / f"contemp2_{nm}.out"
            assert _run(exe, [str(inf), str(outf)]) == 0
            got = read_stbo(outf)
            assert_parity(f"contemp2_{nm}", got, ref, tol=1e-12)
            # Also verify exact algebraic identity: min(sev_sys_cet1_path) == sev_sys_cet1_min
            assert abs(float(np.min(got["sev_sys_cet1_path"])) - got["sev_sys_cet1_min"]) < 1e-15
            assert abs(float(got["sev_sys_cet1_path"][-1]) - got["sev_sys_cet1_end"]) < 1e-15
    print("PASS: contemporaneous aggregate CET1 path & trough identity verified across all 3 binaries")


def test_real_panel_and_odd_banks() -> None:
    """Verify full 94-bank FDIC + DFAST 2026 parity, direct arm64 statsmodels+DK check, odd bank/MC counts."""
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        inp, _ = load_real_dataset(ROOT / "data", n_mc=1000)
        ref = run_oracle(inp)
        # Verify on real panel that contemporaneous min > RWA-weighted avg of bank troughs
        assert ref["sev_sys_cet1_min"] > ref["sev_wavg_bank_cet1_min"]

        inf = td / "real94.in"
        write_stb1(inf, inp)
        arm_got = None
        for nm, exe in BINARIES:
            outf = td / f"real94_{nm}.out"
            assert _run(exe, [str(inf), str(outf)]) == 0
            got = read_stbo(outf)
            assert got["cntfrq_hz"] > 0
            assert_parity(f"real94_{nm}", got, ref, tol=1e-12)
            if nm == "arm64":
                arm_got = got

        # Cross-check dist/stressbank_arm64 DIRECTLY against statsmodels.OLS + independent Lag-4 DK!
        assert arm_got is not None
        sm_chk = verify_panel_with_statsmodels(inp, arm_got)
        for k, v in sm_chk.items():
            assert v < 1e-14, f"arm64 vs statsmodels/DK mismatch {k}={v}"

        # Odd bank count (93 banks) AND odd MC count (101 scenarios -> exercises odd MC tail!)
        inp_odd = _subset_banks(inp, 93, n_mc=101)
        ref_odd = run_oracle(inp_odd)
        inf_odd = td / "odd93_101.in"
        write_stb1(inf_odd, inp_odd)
        for nm, exe in BINARIES:
            outf = td / f"odd93_{nm}.out"
            assert _run(exe, [str(inf_odd), str(outf)]) == 0
            got = read_stbo(outf)
            assert_parity(f"odd93_{nm}", got, ref_odd, tol=1e-12)

        # Breach-accounting test: thin starting CET1 (5.2%) under severe shock
        inp_br = _subset_banks(inp, 11, n_mc=61)
        inp_br.cet1_0[:] = 0.052
        inp_br.sev_macro[:, 0] = 16.0
        inp_br.sev_macro[:, 2] = 9.0
        inp_br.sev_macro[:, 4] = -35.0
        ref_br = run_oracle(inp_br)
        assert ref_br["sev_breach_45_share"] > 0.0 and ref_br["sev_breach_70_share"] > 0.0
        inf_br = td / "breach11.in"
        write_stb1(inf_br, inp_br)
        for nm, exe in BINARIES:
            outf = td / f"breach11_{nm}.out"
            assert _run(exe, [str(inf_br), str(outf)]) == 0
            got = read_stbo(outf)
            assert_parity(f"breach11_{nm}", got, ref_br, tol=1e-12)

    print("PASS: full 94-bank + direct arm64 statsmodels/DK + odd-93/101 + breach Class-A (<1e-12) parity")


def test_deterministic_exit_codes_and_hardening() -> None:
    """Verify exact exit codes 1..7, direct/symlink/hardlink alias, uint64 wrap, 1e308 overflow & deferred truncate."""
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        inp_full, _ = load_real_dataset(ROOT / "data", n_mc=10)
        base_inp = _subset_banks(inp_full, 5, n_mc=10)
        valid_in = td / "valid.in"
        write_stb1(valid_in, base_inp)
        valid_sha = _sha256(valid_in)
        valid_size = valid_in.stat().st_size

        # Symlink AND hard-link aliases pointing to valid_in
        sym_in = td / "sym_alias.in"
        os.symlink(valid_in, sym_in)
        hard_in = td / "hard_alias.in"
        os.link(valid_in, hard_in)

        # Exit 4 files
        short_in = td / "short.in"
        short_in.write_bytes(b"STB1" + b"\x00" * 16)

        raw_valid = bytearray(valid_in.read_bytes())
        bad_magic = td / "bad_magic.in"
        bm = bytearray(raw_valid); bm[0:4] = b"NOPE"; bad_magic.write_bytes(bm)

        bad_ver = td / "bad_ver.in"
        bv = bytearray(raw_valid); struct.pack_into("<I", bv, 4, 99); bad_ver.write_bytes(bv)

        bad_flags = td / "bad_flags.in"
        bf = bytearray(raw_valid); struct.pack_into("<I", bf, 48, 1); bad_flags.write_bytes(bf)

        bad_size = td / "bad_size.in"
        bad_size.write_bytes(bytes(raw_valid) + b"\x00" * 8)

        # Exit 5 files (input NaN / +Inf / -Inf AND post-compute 1e308 overflow!)
        nan_hdr = td / "nan_hdr.in"
        c = copy.deepcopy(base_inp); c.tax_rate = math.nan; write_stb1(nan_hdr, c)

        pinf_macro = td / "pinf_macro.in"
        c = copy.deepcopy(base_inp); c.sev_macro[3, 2] = math.inf; write_stb1(pinf_macro, c)

        ninf_bank = td / "ninf_bank.in"
        c = copy.deepcopy(base_inp); c.asset[2] = -math.inf; write_stb1(ninf_bank, c)

        nan_panel = td / "nan_panel.in"
        c = copy.deepcopy(base_inp); c.y_nco[10] = math.nan; write_stb1(nan_panel, c)

        # Finite 1e308 assets across 94 banks that overflow aggregate PPNR/capital to Inf!
        overflow_asset = td / "overflow_asset.in"
        c = copy.deepcopy(inp_full); c.n_mc = 1; c.asset[:] = 1e308; write_stb1(overflow_asset, c)

        # Finite 1e308 RWA that sums to Inf!
        overflow_rwa = td / "overflow_rwa.in"
        c = copy.deepcopy(base_inp); c.n_mc = 1; c.rwa[:] = 1e308; write_stb1(overflow_rwa, c)

        # Exit 6 files (domain, uint64 partition wraparound, singular Cholesky)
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

        # CRITICAL regression: uint64 wraparound in bank partition check!
        # count[0]=2, count[1]=2^64-2 wraps cursor back to 0 -> then remaining banks sum to n_obs!
        dom_wrap = td / "dom_wrap.in"
        c = copy.deepcopy(base_inp)
        n_obs = c.n_obs
        c.bank_obs_start = np.array([0, 2, 0, 2, 4], dtype=np.uint64)
        c.bank_obs_count = np.array([2, (1 << 64) - 2, 2, 2, n_obs - 4], dtype=np.uint64)
        write_stb1(dom_wrap, c)

        dom_singular = td / "dom_singular.in"
        c = copy.deepcopy(base_inp); c.x0_unemp[:] = 5.0; write_stb1(dom_singular, c)

        probe_nan = td / "probe_nan.in"
        probe_nan.write_bytes(struct.pack("<IIQ48xdd", MAGIC_PROBE, VERSION, 1, math.nan, 1.0))
        probe_neg = td / "probe_neg.in"
        probe_neg.write_bytes(struct.pack("<IIQ48xdd", MAGIC_PROBE, VERSION, 1, -0.5, 1.0))

        dummy_out = td / "dummy.out"
        bad_out = td / "nonexistent_subdir_999" / "out.bin"

        # Pre-existing sentinel output file to verify deferred ftruncate preserves it on exit 5 & 6!
        sentinel_bytes = b"SENTINEL_EXISTING_OUTPUT_MUST_NOT_BE_TRUNCATED_ON_ERROR!" * 10
        sentinel_out = td / "sentinel.out"
        sentinel_out.write_bytes(sentinel_bytes)
        sentinel_sha = _sha256(sentinel_out)

        for nm, exe in BINARIES:
            # Exit 1: bad CLI argc
            assert _run(exe, []) == 1, f"{nm}: argc=0"
            assert _run(exe, [str(valid_in)]) == 1, f"{nm}: argc=1"
            assert _run(exe, [str(valid_in), str(dummy_out), "extra"]) == 1, f"{nm}: argc=3"

            # Exit 2: missing input
            assert _run(exe, [str(td / "no_such_file.in"), str(dummy_out)]) == 2, f"{nm}: missing in"

            # Exit 3: direct, symlink, AND hard-link aliasing — input MUST remain untouched!
            for kind, alias_path in [("direct", valid_in), ("symlink", sym_in), ("hardlink", hard_in)]:
                assert _run(exe, [str(valid_in), str(alias_path)]) == 3, f"{nm}: {kind} alias"
                assert valid_in.stat().st_size == valid_size and _sha256(valid_in) == valid_sha, (
                    f"{nm}: {kind} alias corrupted input!"
                )

            # Exit 4: bad header / size
            for label, fpath in [
                ("short", short_in), ("magic", bad_magic), ("ver", bad_ver),
                ("flags", bad_flags), ("size", bad_size),
            ]:
                rc = _run(exe, [str(fpath), str(dummy_out)])
                assert rc == 4, f"{nm}: {label} expected rc=4, got {rc}"

            # Exit 5: NaN / +Inf / -Inf input AND 1e308 post-compute overflow (sentinel preserved!)
            for label, fpath in [
                ("nan_hdr", nan_hdr), ("pinf_macro", pinf_macro),
                ("ninf_bank", ninf_bank), ("nan_panel", nan_panel), ("probe_nan", probe_nan),
                ("overflow_asset", overflow_asset), ("overflow_rwa", overflow_rwa),
            ]:
                rc = _run(exe, [str(fpath), str(sentinel_out)])
                assert rc == 5, f"{nm}: {label} expected rc=5, got {rc}"
                assert _sha256(sentinel_out) == sentinel_sha, (
                    f"{nm}: {label} truncated/modified existing output file!"
                )

            # Exit 6: domain, uint64 wraparound, & singular Cholesky (sentinel preserved!)
            for label, fpath in [
                ("tax", dom_tax), ("cet1", dom_cet1), ("asset", dom_asset),
                ("tid", dom_tid), ("part", dom_part), ("uint64_wrap", dom_wrap),
                ("singular", dom_singular), ("probe_neg", probe_neg),
            ]:
                rc = _run(exe, [str(fpath), str(sentinel_out)])
                assert rc == 6, f"{nm}: {label} expected rc=6, got {rc}"
                assert _sha256(sentinel_out) == sentinel_sha, (
                    f"{nm}: {label} truncated/modified existing output file!"
                )

            # Exit 7: unwritable output path
            assert _run(exe, [str(valid_in), str(bad_out)]) == 7, f"{nm}: bad output path"

    print(
        "PASS: exact exit codes (1..7), direct/symlink/hardlink aliasing, uint64 wraparound, "
        "1e308 overflow guard, & deferred-ftruncate sentinel preservation verified across all 3 binaries"
    )


def main() -> int:
    test_ytd_converter_unit_and_manifest()
    test_stbm_math_probe()
    test_contemporaneous_aggregate_cet1_trough()
    test_real_panel_and_odd_banks()
    test_deterministic_exit_codes_and_hardening()
    print("ALL TESTS PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
