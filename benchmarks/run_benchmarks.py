#!/usr/bin/env python3
"""
Interleaved multi-rep benchmark harness & empirical DFAST 2026 stress-test
receipt generator for deluair/stressbank-silicon.

Writes all verified measurements (binary SHA-256s, byte sizes, live CNTFRQ_EL0
per binary, overflow-safe ns conversion, operand-aware otool instruction/NEON
FP64 arithmetic audits, STBM subnormal+wide-range transcendental accuracy,
Workload A 1,000-MC real-panel timings, Workload B 25,000-MC 21.15M bank-quarter
stress-fan timings across 7 full interleaved rounds for ALL 4 engines, direct
arm64 vs statsmodels.OLS + independent Lag-4 Driscoll-Kraay SE verification,
contemporaneous aggregate CET1 paths & troughs alongside RWA-weighted bank
troughs, real 1,000-MC quarterly credit-loss paths, and published Fed DFAST
2026 reference figures) to `data/benchmark_results.json`.
"""

from __future__ import annotations

import csv
import decimal
import hashlib
import json
import platform
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from python.stressbank_oracle import (
    MAGIC_PROBE,
    VERSION,
    _run_9q_bridge,
    generate_mc_macro_paths,
    load_real_dataset,
    read_stbo,
    run_oracle,
    verify_panel_with_statsmodels,
    write_stb1,
)

OUT_JSON = ROOT / "data" / "benchmark_results.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ticks_to_ns_safe(ticks: int, freq_hz: int) -> int:
    """Overflow-safe integer tick-to-nanosecond conversion."""
    secs = ticks // freq_hz
    rem = ticks % freq_hz
    return secs * 1_000_000_000 + (rem * 1_000_000_000) // freq_hz


def get_cpu_brand() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()


def inspect_binary_opcodes(binary: Path) -> dict:
    txt = subprocess.check_output(["otool", "-tvj", str(binary)], text=True)
    lines = [line for line in txt.splitlines() if "\t" in line]
    fp64_ops = {"fadd", "fsub", "fmul", "fdiv", "fmla", "fmls", "fsqrt", "fmax", "fmin", "frintn", "fcmgt", "faddp"}
    neon_2d_total = 0
    neon_2d_fp64_arith = 0
    neon_16b = 0
    x18_hits = 0
    udf_hits = 0
    for line in lines:
        parts = line.split("\t")
        op = parts[2].strip().lower() if len(parts) > 2 else ""
        base_op = op.split(".")[0]
        if ".2d" in line:
            neon_2d_total += 1
            if base_op in fp64_ops:
                neon_2d_fp64_arith += 1
        if ".16b" in line:
            neon_16b += 1
        if re.search(r"\b[xw]18\b", line):
            x18_hits += 1
        if ".long" in line or op == "udf":
            udf_hits += 1
    return {
        "total_insns": len(lines),
        "neon_2d_fp64_arith_insns": neon_2d_fp64_arith,
        "neon_2d_insns": neon_2d_total,
        "neon_16b_insns": neon_16b,
        "x18_hits": x18_hits,
        "bad_or_udf_insns": udf_hits,
    }


def run_binary_once(exe: Path, in_path: Path, out_path: Path) -> tuple[int, int, int, dict]:
    r = subprocess.run([str(exe), str(in_path), str(out_path)], check=False)
    if r.returncode != 0:
        raise RuntimeError(f"{exe} failed with exit code {r.returncode}")
    out = read_stbo(out_path)
    ticks = int(out["compute_ticks"])
    freq = int(out["cntfrq_hz"])
    ns = ticks_to_ns_safe(ticks, freq)
    return ns, ticks, freq, out


def audit_stbm_probe(work_dir: Path) -> dict:
    special_u = np.array(
        [5e-324, 1e-320, 2.225073858507201e-308, 2.2250738585072014e-308, 1e-200, 1e200, 1e300],
        dtype=np.float64,
    )
    u = np.concatenate([special_u, np.geomspace(1e-12, 1e12, 993, dtype=np.float64), np.array([5e-324])])
    n = len(u)  # 1001 (odd -> exercises both paired and odd-tail lanes on 5e-324!)
    x = np.linspace(-524288.0, 524288.0, n, dtype=np.float64)
    p_in = work_dir / "stbm_audit.in"
    p_out = work_dir / "stbm_audit.out"
    p_in.write_bytes(struct.pack("<IIQ48x", MAGIC_PROBE, VERSION, n) + u.tobytes() + x.tobytes())
    r = subprocess.run([str(ROOT / "dist" / "stressbank_arm64"), str(p_in), str(p_out)], check=False)
    assert r.returncode == 0
    raw = p_out.read_bytes()
    log_g = np.frombuffer(raw, dtype="<f8", count=n, offset=64)
    cos_g = np.frombuffer(raw, dtype="<f8", count=n, offset=64 + n * 8)
    sin_g = np.frombuffer(raw, dtype="<f8", count=n, offset=64 + n * 16)
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        log_ref = np.array([float(decimal.Decimal.from_float(float(v)).ln()) for v in u], dtype=np.float64)
    cos_ref, sin_ref = np.cos(x), np.sin(x)
    return {
        "n_points": n,
        "u_range": "5e-324 (subnormal) to 1e300",
        "x_range": "[-524288, +524288] ([-2^19, +2^19])",
        "vec_log_max_rel_err": float(np.max(np.abs(log_g - log_ref) / np.maximum(np.abs(log_ref), 1e-15))),
        "vec_log_subnormal_5e324": float(log_g[0]),
        "vec_cos_max_abs_err": float(np.max(np.abs(cos_g - cos_ref))),
        "vec_sin_max_abs_err": float(np.max(np.abs(sin_g - sin_ref))),
    }


def benchmark_workload(
    in_path: Path,
    inp,
    reps: int,
    include_python: bool,
    work_dir: Path,
) -> dict:
    bins = [
        ("stressbank_arm64", ROOT / "dist" / "stressbank_arm64"),
        ("stressbank_c_simd", ROOT / "baselines" / "c" / "stressbank_c_simd"),
        ("stressbank_c", ROOT / "baselines" / "c" / "stressbank_c"),
    ]
    samples_ns: dict[str, list[int]] = {name: [] for name, _ in bins}
    stage_ns: dict[str, dict[str, list[int]]] = {
        name: {"stage1": [], "stage2": [], "stage3": []} for name, _ in bins
    }
    freqs: dict[str, int] = {}
    last_out: dict[str, dict] = {}
    if include_python:
        samples_ns["python_numpy"] = []

    # Warmup pass
    for name, exe in bins:
        _, _, fq, _ = run_binary_once(exe, in_path, work_dir / f"warm_{name}.out")
        freqs[name] = fq
    if include_python:
        run_oracle(inp)

    order = [name for name, _ in bins] + (["python_numpy"] if include_python else [])
    bin_map = dict(bins)
    for rep in range(reps):
        rot = order[rep % len(order) :] + order[: rep % len(order)]
        for name in rot:
            if name == "python_numpy":
                t0 = time.perf_counter_ns()
                ref = run_oracle(inp)
                t1 = time.perf_counter_ns()
                samples_ns[name].append(t1 - t0)
                last_out[name] = ref
            else:
                ns, _, fq, out = run_binary_once(bin_map[name], in_path, work_dir / f"{name}.out")
                samples_ns[name].append(ns)
                stage_ns[name]["stage1"].append(ticks_to_ns_safe(int(out["stage1_ticks"]), fq))
                stage_ns[name]["stage2"].append(ticks_to_ns_safe(int(out["stage2_ticks"]), fq))
                stage_ns[name]["stage3"].append(ticks_to_ns_safe(int(out["stage3_ticks"]), fq))
                freqs[name] = fq
                last_out[name] = out

    total_bq_evals = int(inp.n_banks) * (2 + int(inp.n_mc)) * 9

    arm = last_out["stressbank_arm64"]
    simd = last_out["stressbank_c_simd"]
    scal = last_out["stressbank_c"]
    diff_simd = np.abs(arm["mc_sys_cet1_min"] - simd["mc_sys_cet1_min"])
    parity_vs_simd = float(np.max(diff_simd))
    parity_rel_vs_simd = float(np.max(diff_simd / np.maximum(np.abs(arm["mc_sys_cet1_min"]), 1e-15)))
    parity_vs_scal = float(np.max(np.abs(arm["mc_sys_cet1_min"] - scal["mc_sys_cet1_min"])))

    engines = {}
    for name, ns_list in samples_ns.items():
        med_ns = int(statistics.median(ns_list))
        med_ms = med_ns / 1e6
        m_bq_s = (total_bq_evals / (med_ns / 1e9)) / 1e6
        entry = {
            "reps": len(ns_list),
            "median_ns": med_ns,
            "min_ns": min(ns_list),
            "max_ns": max(ns_list),
            "median_ms": round(med_ms, 3),
            "m_bank_quarters_per_sec": round(m_bq_s, 3),
        }
        if name in freqs:
            entry["cntfrq_hz"] = freqs[name]
            entry["stage1_median_ms"] = round(statistics.median(stage_ns[name]["stage1"]) / 1e6, 3)
            entry["stage2_median_ms"] = round(statistics.median(stage_ns[name]["stage2"]) / 1e6, 3)
            entry["stage3_median_ms"] = round(statistics.median(stage_ns[name]["stage3"]) / 1e6, 3)
        engines[name] = entry

    arm_med = engines["stressbank_arm64"]["median_ns"]
    speedups = {
        f"arm64_vs_{k}": round(v["median_ns"] / arm_med, 3)
        for k, v in engines.items()
        if k != "stressbank_arm64"
    }

    return {
        "n_banks": int(inp.n_banks),
        "n_obs": int(inp.n_obs),
        "n_mc": int(inp.n_mc),
        "total_bank_quarter_projections": total_bq_evals,
        "parity_max_abs_mc_sys_cet1_vs_neon_c": parity_vs_simd,
        "parity_max_rel_mc_sys_cet1_vs_neon_c": parity_rel_vs_simd,
        "parity_max_abs_mc_sys_cet1_vs_scalar_c": parity_vs_scal,
        "engines": engines,
        "speedups": speedups,
        "_arm_out": arm,
    }


def load_published_dfast_2026_summary() -> dict:
    """Extract aggregate & individual-BHC published DFAST 2026 figures directly from pinned Fed CSV."""
    path = ROOT / "data" / "raw" / "public_results_DFAST_2026.csv"
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if "2026" in r["exercise_name"]:
                rows.append(r)
    agg = next(r for r in rows if "participating" in r["disclosure_legal_name"].lower())
    bhcs = [r for r in rows if "participating" not in r["disclosure_legal_name"].lower()]
    mins = sorted([(float(r["common_equity_tier1_min_rat"]), r["disclosure_legal_name"].strip()) for r in bhcs])
    b45 = sum(1 for v, _ in mins if v < 4.5)
    b70 = sum(1 for v, _ in mins if v < 7.0)
    return {
        "exercise_name": agg["exercise_name"].strip(),
        "scenario": agg["scenario_name"].strip(),
        "entity_group": agg["disclosure_legal_name"].strip(),
        "n_bhcs": len(bhcs),
        "cet1_start_pct": float(agg["common_equity_tier1_actual_rat"]),
        "cet1_min_pct": float(agg["common_equity_tier1_min_rat"]),
        "cet1_decline_pp": round(
            float(agg["common_equity_tier1_actual_rat"]) - float(agg["common_equity_tier1_min_rat"]), 2
        ),
        "loan_losses_bn": float(agg["loss_total_loan_amt"]),
        "loan_loss_rate_pct": float(agg["loss_total_loan_rate"]),
        "ppnr_bn": float(agg["revenue_preprovision_net_amt"]),
        "breach_45_count": b45,
        "breach_45_share_pct": round(100.0 * b45 / len(bhcs), 3),
        "breach_70_count": b70,
        "breach_70_share_pct": round(100.0 * b70 / len(bhcs), 3),
        "lowest_bhc_name": mins[0][1],
        "lowest_bhc_cet1_min_pct": mins[0][0],
    }


def compute_real_mc_quarterly_paths(inp, arm_1k: dict) -> dict:
    """
    Compute the real 1,000-MC quarterly cumulative system NCO paths ($B, q=0..9)
    directly from the exact SplitMix64 + Cholesky MC macro paths and arm64
    satellite estimates so charts & banner use 100% real empirical trajectories.
    """
    mc_paths = generate_mc_macro_paths(
        inp.n_mc, inp.mc_seed, inp.base_macro, inp.phi_macro, inp.chol_macro
    )
    q_nco = np.zeros((inp.n_mc, 10), dtype=np.float64)
    for m in range(inp.n_mc):
        res_m = _run_9q_bridge(
            mc_paths[m],
            arm_1k["nco_theta"], arm_1k["ppnr_theta"],
            arm_1k["alpha_nco"], arm_1k["alpha_ppnr"],
            inp.asset, inp.loans, inp.rwa, inp.cet1_0, inp.nco_0, inp.ppnr_0,
            inp.tax_rate, inp.reserve_build_k, inp.cet1_thresh_min, inp.cet1_thresh_buf,
        )
        q_nco[m, 1:] = res_m["sys_cum_nco_path"] / 1e6
    # Verify Q9 endpoint matches arm_1k["mc_sys_cum_nco"] to machine precision!
    max_diff = float(np.max(np.abs(q_nco[:, 9] - arm_1k["mc_sys_cum_nco"] / 1e6)))
    assert max_diff < 1e-9, f"MC quarterly NCO path mismatch: {max_diff}"

    # Deterministic stride-selected real sample trajectories (24 real paths)
    sample_idx = np.linspace(0, inp.n_mc - 1, 24, dtype=int)
    return {
        "p05_bn": [round(float(v), 2) for v in np.quantile(q_nco, 0.05, axis=0)],
        "p25_bn": [round(float(v), 2) for v in np.quantile(q_nco, 0.25, axis=0)],
        "p50_bn": [round(float(v), 2) for v in np.quantile(q_nco, 0.50, axis=0)],
        "p75_bn": [round(float(v), 2) for v in np.quantile(q_nco, 0.75, axis=0)],
        "p95_bn": [round(float(v), 2) for v in np.quantile(q_nco, 0.95, axis=0)],
        "sample_paths_bn": [[round(float(v), 2) for v in q_nco[i]] for i in sample_idx],
    }


def main() -> int:
    arm_bin = ROOT / "dist" / "stressbank_arm64"
    simd_bin = ROOT / "baselines" / "c" / "stressbank_c_simd"
    scal_bin = ROOT / "baselines" / "c" / "stressbank_c"

    inp_1k, snaps = load_real_dataset(ROOT / "data", n_mc=1000)
    inp_25k, _ = load_real_dataset(ROOT / "data", n_mc=25_000)

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        in_1k = td / "real_1k.in"
        in_25k = td / "real_25k.in"
        write_stb1(in_1k, inp_1k)
        write_stb1(in_25k, inp_25k)

        stbm_audit = audit_stbm_probe(td)
        print("Running Workload A (94 banks, 1,000 MC scenarios, 7 interleaved rounds across all 4 engines)...")
        wl_a = benchmark_workload(in_1k, inp_1k, reps=7, include_python=True, work_dir=td)
        arm_1k = wl_a.pop("_arm_out")

        print("Running Workload B (94 banks, 25,000 MC scenarios = 21.15M B-Q, 7 interleaved rounds across ALL 4 engines)...")
        wl_b = benchmark_workload(in_25k, inp_25k, reps=7, include_python=True, work_dir=td)
        wl_b.pop("_arm_out")

    # Direct statsmodels.OLS + independent Lag-4 DK cross-check against dist/stressbank_arm64!
    ref_1k = run_oracle(inp_1k)
    sm_chk_arm64 = verify_panel_with_statsmodels(inp_1k, arm_1k)
    oracle_max_diff_theta = float(
        max(
            np.max(np.abs(arm_1k["nco_theta"] - ref_1k["nco_theta"])),
            np.max(np.abs(arm_1k["ppnr_theta"] - ref_1k["ppnr_theta"])),
        )
    )
    oracle_max_diff_mc = float(np.max(np.abs(arm_1k["mc_sys_cet1_min"] - ref_1k["mc_sys_cet1_min"])))

    panel_summary = json.loads((ROOT / "data" / "panel_summary.json").read_text(encoding="utf-8"))
    reg_names = ["y_lag1", "unemp_rate", "real_gdp_growth", "bbb_spread", "yield_slope", "hpi_yoy"]

    def bank_row(i: int) -> dict:
        return {
            "cert": int(snaps[i]["cert"]),
            "name": snaps[i]["name"],
            "assets_bn": round(float(inp_1k.asset[i]) / 1e6, 2),
            "loans_bn": round(float(inp_1k.loans[i]) / 1e6, 2),
            "rwa_bn": round(float(inp_1k.rwa[i]) / 1e6, 2),
            "cet1_start_pct": round(float(inp_1k.cet1_0[i]) * 100.0, 2),
            "base_cet1_min_pct": round(float(arm_1k["base_cet1_min"][i]) * 100.0, 2),
            "sev_cet1_min_pct": round(float(arm_1k["sev_cet1_min"][i]) * 100.0, 2),
            "sev_cet1_end_pct": round(float(arm_1k["sev_cet1_end"][i]) * 100.0, 2),
            "sev_scb_proxy_pp": round(float(arm_1k["sev_scb_proxy"][i]) * 100.0, 2),
            "sev_9q_nco_bn": round(float(arm_1k["sev_cum_nco"][i]) / 1e6, 2),
            "sev_9q_nco_rate_pct": round(float(arm_1k["sev_cum_nco"][i] / inp_1k.loans[i]) * 100.0, 2),
            "sev_9q_ppnr_bn": round(float(arm_1k["sev_cum_ppnr"][i]) / 1e6, 2),
            "mc_mean_cet1_min_pct": round(float(arm_1k["mc_bank_mean_cet1_min"][i]) * 100.0, 2),
            "mc_worst_cet1_min_pct": round(float(arm_1k["mc_bank_worst_cet1_min"][i]) * 100.0, 2),
        }

    top_by_assets = [bank_row(i) for i in range(8)]
    order_scb = np.argsort(-arm_1k["sev_scb_proxy"])
    top_by_stress = [bank_row(int(i)) for i in order_scb[:10]]

    mc_nco_bn = arm_1k["mc_sys_cum_nco"] / 1e6
    mc_cet1_pct = arm_1k["mc_sys_cet1_min"] * 100.0
    mc_quantiles = {
        "sys_cet1_min_pct": {
            f"p{int(q*100):02d}": round(float(np.quantile(mc_cet1_pct, q)), 4)
            for q in (0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99)
        },
        "sys_9q_nco_bn": {
            f"p{int(q*100):02d}": round(float(np.quantile(mc_nco_bn, q)), 2)
            for q in (0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99)
        },
        "mc_sys_9q_nco_bn_samples": [round(float(v), 2) for v in mc_nco_bn],
        "mc_sys_cet1_min_pct_samples": [round(float(v), 4) for v in mc_cet1_pct],
        "quarterly_cum_nco_bn": compute_real_mc_quarterly_paths(inp_1k, arm_1k),
    }

    start_cet1_pct = float(panel_summary["rwa_weighted_2025q4_cet1_pct"])
    base_min_pct = float(arm_1k["base_sys_cet1_min"]) * 100.0
    sev_min_pct = float(arm_1k["sev_sys_cet1_min"]) * 100.0
    sev_wavg_pct = float(arm_1k["sev_wavg_bank_cet1_min"]) * 100.0
    base_wavg_pct = float(arm_1k["base_wavg_bank_cet1_min"]) * 100.0

    payload = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": {
            "cpu": get_cpu_brand(),
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.mac_ver()[0]}",
        },
        "binaries": {
            "stressbank_arm64": {
                "path": "dist/stressbank_arm64",
                "bytes": arm_bin.stat().st_size,
                "sha256": sha256_file(arm_bin),
                "cntfrq_hz": wl_a["engines"]["stressbank_arm64"]["cntfrq_hz"],
                "opcodes": inspect_binary_opcodes(arm_bin),
            },
            "stressbank_c_simd": {
                "path": "baselines/c/stressbank_c_simd",
                "bytes": simd_bin.stat().st_size,
                "sha256": sha256_file(simd_bin),
                "cntfrq_hz": wl_a["engines"]["stressbank_c_simd"]["cntfrq_hz"],
            },
            "stressbank_c": {
                "path": "baselines/c/stressbank_c",
                "bytes": scal_bin.stat().st_size,
                "sha256": sha256_file(scal_bin),
                "cntfrq_hz": wl_a["engines"]["stressbank_c"]["cntfrq_hz"],
            },
        },
        "accuracy_audit": {
            "stbm_probe": stbm_audit,
            "arm64_vs_statsmodels_ols_and_dk4": sm_chk_arm64,
            "arm64_vs_oracle_max_abs_theta": oracle_max_diff_theta,
            "arm64_vs_oracle_max_abs_mc_sys_cet1_min": oracle_max_diff_mc,
        },
        "workloads": {
            "workload_a_real_1k_mc": wl_a,
            "workload_b_stress_fan_25k_mc": wl_b,
        },
        "empirical_results": {
            "panel_summary": panel_summary,
            "satellite_models": {
                "nco_within_r2": round(float(arm_1k["nco_r2_within"]), 6),
                "ppnr_within_r2": round(float(arm_1k["ppnr_r2_within"]), 6),
                "nco_coefficients": [
                    {
                        "term": reg_names[k],
                        "coef": float(arm_1k["nco_theta"][k]),
                        "se_bank": float(arm_1k["nco_se_bank"][k]),
                        "se_dk4": float(arm_1k["nco_se_dk"][k]),
                        "dk4_to_bank_se_ratio": round(
                            float(arm_1k["nco_se_dk"][k] / arm_1k["nco_se_bank"][k]), 3
                        ),
                        "t_bank": round(float(arm_1k["nco_theta"][k] / arm_1k["nco_se_bank"][k]), 2),
                        "t_dk4": round(float(arm_1k["nco_theta"][k] / arm_1k["nco_se_dk"][k]), 2),
                    }
                    for k in range(6)
                ],
                "ppnr_coefficients": [
                    {
                        "term": reg_names[k],
                        "coef": float(arm_1k["ppnr_theta"][k]),
                        "se_bank": float(arm_1k["ppnr_se_bank"][k]),
                        "se_dk4": float(arm_1k["ppnr_se_dk"][k]),
                        "dk4_to_bank_se_ratio": round(
                            float(arm_1k["ppnr_se_dk"][k] / arm_1k["ppnr_se_bank"][k]), 3
                        ),
                        "t_bank": round(float(arm_1k["ppnr_theta"][k] / arm_1k["ppnr_se_bank"][k]), 2),
                        "t_dk4": round(float(arm_1k["ppnr_theta"][k] / arm_1k["ppnr_se_dk"][k]), 2),
                    }
                    for k in range(6)
                ],
            },
            "dfast_2026_projection": {
                "tax_rate": inp_1k.tax_rate,
                "reserve_build_k": inp_1k.reserve_build_k,
                "starting_sys_cet1_pct": start_cet1_pct,
                "baseline_sys_cet1_min_pct": round(base_min_pct, 4),
                "baseline_sys_cet1_end_pct": round(float(arm_1k["base_sys_cet1_end"]) * 100.0, 4),
                "baseline_wavg_bank_cet1_min_pct": round(base_wavg_pct, 4),
                "baseline_sys_cet1_path_pct": [
                    round(start_cet1_pct, 4),
                    *[round(float(v) * 100.0, 4) for v in arm_1k["base_sys_cet1_path"]],
                ],
                "baseline_sys_cum_nco_path_bn": [
                    0.0,
                    *[round(float(v) / 1e6, 2) for v in ref_1k["base_sys_cum_nco_path"]],
                ],
                "baseline_sys_9q_nco_bn": round(float(arm_1k["base_sys_cum_nco"]) / 1e6, 2),
                "baseline_sys_9q_nco_rate_pct": round(
                    float(arm_1k["base_sys_cum_nco"] / inp_1k.loans.sum()) * 100.0, 2
                ),
                "baseline_sys_9q_ppnr_bn": round(float(arm_1k["base_sys_cum_ppnr"]) / 1e6, 2),
                "sev_adv_sys_cet1_min_pct": round(sev_min_pct, 4),
                "sev_adv_sys_decline_including_inception_bps": round(
                    max(0.0, start_cet1_pct - sev_min_pct) * 100.0, 1
                ),
                "sev_adv_sys_cet1_end_pct": round(float(arm_1k["sev_sys_cet1_end"]) * 100.0, 4),
                "sev_adv_wavg_bank_cet1_min_pct": round(sev_wavg_pct, 4),
                "sev_adv_wavg_bank_decline_bps": round((start_cet1_pct - sev_wavg_pct) * 100.0, 1),
                "sev_adv_sys_cet1_path_pct": [
                    round(start_cet1_pct, 4),
                    *[round(float(v) * 100.0, 4) for v in arm_1k["sev_sys_cet1_path"]],
                ],
                "sev_adv_sys_cum_nco_path_bn": [
                    0.0,
                    *[round(float(v) / 1e6, 2) for v in ref_1k["sev_sys_cum_nco_path"]],
                ],
                "sev_adv_sys_9q_nco_bn": round(float(arm_1k["sev_sys_cum_nco"]) / 1e6, 2),
                "sev_adv_sys_9q_nco_rate_pct": round(
                    float(arm_1k["sev_sys_cum_nco"] / inp_1k.loans.sum()) * 100.0, 2
                ),
                "sev_adv_sys_9q_ppnr_bn": round(float(arm_1k["sev_sys_cum_ppnr"]) / 1e6, 2),
                "sev_adv_loss_surge_ratio": round(
                    float(arm_1k["sev_sys_cum_nco"] / arm_1k["base_sys_cum_nco"]), 2
                ),
                "sev_adv_banks_with_drawdown": int(np.sum(arm_1k["sev_scb_proxy"] > 0.0)),
                "sev_adv_max_bank_scb_pp": round(float(np.max(arm_1k["sev_scb_proxy"])) * 100.0, 2),
                "sev_adv_breach_45_share_pct": round(float(arm_1k["sev_breach_45_share"]) * 100.0, 2),
                "sev_adv_breach_70_share_pct": round(float(arm_1k["sev_breach_70_share"]) * 100.0, 2),
            },
            "published_fed_dfast_2026_reference": load_published_dfast_2026_summary(),
            "top_banks_by_assets": top_by_assets,
            "top_banks_by_stress": top_by_stress,
            "mc_1000_fan": mc_quantiles,
        },
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_JSON}")
    print(
        f"Workload A (1k MC):  arm64={wl_a['engines']['stressbank_arm64']['median_ms']:.3f} ms | "
        f"neon_c={wl_a['engines']['stressbank_c_simd']['median_ms']:.3f} ms ({wl_a['speedups']['arm64_vs_stressbank_c_simd']}x) | "
        f"scalar_c={wl_a['engines']['stressbank_c']['median_ms']:.3f} ms ({wl_a['speedups']['arm64_vs_stressbank_c']}x) | "
        f"python={wl_a['engines']['python_numpy']['median_ms']:.3f} ms ({wl_a['speedups']['arm64_vs_python_numpy']}x)"
    )
    print(
        f"Workload B (25k MC): arm64={wl_b['engines']['stressbank_arm64']['median_ms']:.3f} ms | "
        f"neon_c={wl_b['engines']['stressbank_c_simd']['median_ms']:.3f} ms ({wl_b['speedups']['arm64_vs_stressbank_c_simd']}x) | "
        f"scalar_c={wl_b['engines']['stressbank_c']['median_ms']:.3f} ms ({wl_b['speedups']['arm64_vs_stressbank_c']}x) | "
        f"python={wl_b['engines']['python_numpy']['median_ms']:.3f} ms ({wl_b['speedups']['arm64_vs_python_numpy']}x)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
