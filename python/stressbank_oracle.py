#!/usr/bin/env python3
"""
Independent Python (NumPy + statsmodels) Reference Oracle & Binary I/O
for deluair/stressbank-silicon.

Implements:
  1. Exact STB1 / STBO / STBM binary serialization & parsing.
  2. Bank-Fixed-Effects Panel Satellite Estimator (NCO_rate & PPNR_rate)
     with within-bank demeaning, Cholesky normal equations, Bank-Clustered
     robust SEs (cross-checked directly against statsmodels.api.OLS), and
     Driscoll-Kraay (1998) Lag-L cross-sectionally & serially robust SEs.
  3. Dynamic 9-Quarter Supervisory Scenario Projection & Capital Bridge
     (2026 Final DFAST Baseline & Severely Adverse).
  4. Deterministic SplitMix64 + Box-Muller + Cholesky M-Scenario Monte Carlo
     Macro Stress Fan.

REGULATORY BOUNDARY:
  This is an independent public-data research stress-testing engine using
  FDIC Call Reports and public Federal Reserve DFAST 2026 macro scenarios.
  It does NOT replicate the Federal Reserve's confidential FR Y-14 loan-level
  models or supervisory DFAST outcomes.
"""

from __future__ import annotations

import csv
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC_IN = 0x31425453     # "STB1"
MAGIC_OUT = 0x4F425453    # "STBO"
MAGIC_PROBE = 0x4D425453  # "STBM"
VERSION = 1

HDR_IN_FMT = "<IIQQIIQQIIdddd5Q"
HDR_OUT_FMT = "<IIQQQQQQQQddddddQ"
assert struct.calcsize(HDR_IN_FMT) == 128
assert struct.calcsize(HDR_OUT_FMT) == 128

N_MACRO = 5
P_REG = 6  # [y_lag1, unemp, gdp, bbb_spread, yield_slope, hpi_yoy]
HORIZON_Q = 9

# Deterministic MC macro safety floors (prevent negative unemployment / spreads)
MC_UNEMP_FLOOR = 2.0
MC_BBB_FLOOR = 0.2


@dataclass
class StressInput:
    n_banks: int
    n_obs: int
    n_quarters: int
    dk_lag: int
    n_mc: int
    mc_seed: int
    flags: int
    tax_rate: float
    reserve_build_k: float
    cet1_thresh_min: float
    cet1_thresh_buf: float
    base_macro: np.ndarray        # (9, 5) float64
    sev_macro: np.ndarray         # (9, 5) float64
    phi_macro: np.ndarray         # (5,) float64
    chol_macro: np.ndarray        # (5, 5) float64
    asset: np.ndarray             # (n_banks,) float64
    loans: np.ndarray             # (n_banks,) float64
    rwa: np.ndarray               # (n_banks,) float64
    cet1_0: np.ndarray            # (n_banks,) float64
    nco_0: np.ndarray             # (n_banks,) float64
    ppnr_0: np.ndarray            # (n_banks,) float64
    bank_obs_start: np.ndarray    # (n_banks,) uint64
    bank_obs_count: np.ndarray    # (n_banks,) uint64
    y_nco: np.ndarray             # (n_obs,) float64
    y_nco_lag: np.ndarray         # (n_obs,) float64
    y_ppnr: np.ndarray            # (n_obs,) float64
    y_ppnr_lag: np.ndarray        # (n_obs,) float64
    x0_unemp: np.ndarray          # (n_obs,) float64
    x1_gdp: np.ndarray            # (n_obs,) float64
    x2_bbb: np.ndarray            # (n_obs,) float64
    x3_slope: np.ndarray          # (n_obs,) float64
    x4_hpi: np.ndarray            # (n_obs,) float64
    obs_time_id: np.ndarray       # (n_obs,) uint64


def load_real_dataset(
    data_dir: Path,
    n_mc: int = 1000,
    mc_seed: int = 20260204,
    dk_lag: int = 4,
    tax_rate: float = 0.21,
    reserve_build_k: float = 4.0,
    cet1_thresh_min: float = 0.045,
    cet1_thresh_buf: float = 0.070,
) -> tuple[StressInput, list[dict]]:
    """Load pinned FDIC 2006Q2-2025Q4 panel + Fed DFAST 2026 scenarios into StressInput."""
    with (data_dir / "bank_snapshot_2025q4.csv").open("r", encoding="utf-8", newline="") as f:
        snap_rows = list(csv.DictReader(f))
    with (data_dir / "bank_panel.csv").open("r", encoding="utf-8", newline="") as f:
        panel_rows = list(csv.DictReader(f))
    with (data_dir / "macro_scenarios_2026.csv").open("r", encoding="utf-8", newline="") as f:
        scen_rows = list(csv.DictReader(f))
    var_params = json.loads((data_dir / "macro_var_params.json").read_text(encoding="utf-8"))

    n_banks = len(snap_rows)
    n_obs = len(panel_rows)

    cols = ["unemp_rate", "real_gdp_growth", "bbb_spread", "yield_slope", "hpi_yoy"]
    base_rows = [r for r in scen_rows if r["scenario"] == "baseline"]
    sev_rows = [r for r in scen_rows if r["scenario"] == "severely_adverse"]
    assert len(base_rows) == 9 and len(sev_rows) == 9

    base_macro = np.array([[float(r[c]) for c in cols] for r in base_rows], dtype=np.float64)
    sev_macro = np.array([[float(r[c]) for c in cols] for r in sev_rows], dtype=np.float64)
    phi_macro = np.array(var_params["phi_ar1"], dtype=np.float64)
    chol_macro = np.array(var_params["chol_lower_rowmajor"], dtype=np.float64).reshape(5, 5)

    asset = np.array([float(r["asset_k"]) for r in snap_rows], dtype=np.float64)
    loans = np.array([float(r["loans_k"]) for r in snap_rows], dtype=np.float64)
    rwa = np.array([float(r["rwa_k"]) for r in snap_rows], dtype=np.float64)
    cet1_0 = np.array([float(r["cet1_ratio"]) for r in snap_rows], dtype=np.float64)
    nco_0 = np.array([float(r["nco_rate_0"]) for r in snap_rows], dtype=np.float64)
    ppnr_0 = np.array([float(r["ppnr_rate_0"]) for r in snap_rows], dtype=np.float64)

    bank_obs_count = np.array([int(r["n_obs"]) for r in snap_rows], dtype=np.uint64)
    bank_obs_start = np.zeros(n_banks, dtype=np.uint64)
    if n_banks > 1:
        bank_obs_start[1:] = np.cumsum(bank_obs_count[:-1])
    assert int(bank_obs_count.sum()) == n_obs

    y_nco = np.array([float(r["nco_rate"]) for r in panel_rows], dtype=np.float64)
    y_nco_lag = np.array([float(r["nco_lag1"]) for r in panel_rows], dtype=np.float64)
    y_ppnr = np.array([float(r["ppnr_rate"]) for r in panel_rows], dtype=np.float64)
    y_ppnr_lag = np.array([float(r["ppnr_lag1"]) for r in panel_rows], dtype=np.float64)
    x0_unemp = np.array([float(r["unemp_rate"]) for r in panel_rows], dtype=np.float64)
    x1_gdp = np.array([float(r["real_gdp_growth"]) for r in panel_rows], dtype=np.float64)
    x2_bbb = np.array([float(r["bbb_spread"]) for r in panel_rows], dtype=np.float64)
    x3_slope = np.array([float(r["yield_slope"]) for r in panel_rows], dtype=np.float64)
    x4_hpi = np.array([float(r["hpi_yoy"]) for r in panel_rows], dtype=np.float64)
    obs_time_id = np.array([int(r["time_id"]) for r in panel_rows], dtype=np.uint64)
    n_quarters = int(obs_time_id.max()) + 1

    inp = StressInput(
        n_banks=n_banks,
        n_obs=n_obs,
        n_quarters=n_quarters,
        dk_lag=dk_lag,
        n_mc=n_mc,
        mc_seed=mc_seed,
        flags=0,
        tax_rate=tax_rate,
        reserve_build_k=reserve_build_k,
        cet1_thresh_min=cet1_thresh_min,
        cet1_thresh_buf=cet1_thresh_buf,
        base_macro=base_macro,
        sev_macro=sev_macro,
        phi_macro=phi_macro,
        chol_macro=chol_macro,
        asset=asset,
        loans=loans,
        rwa=rwa,
        cet1_0=cet1_0,
        nco_0=nco_0,
        ppnr_0=ppnr_0,
        bank_obs_start=bank_obs_start,
        bank_obs_count=bank_obs_count,
        y_nco=y_nco,
        y_nco_lag=y_nco_lag,
        y_ppnr=y_ppnr,
        y_ppnr_lag=y_ppnr_lag,
        x0_unemp=x0_unemp,
        x1_gdp=x1_gdp,
        x2_bbb=x2_bbb,
        x3_slope=x3_slope,
        x4_hpi=x4_hpi,
        obs_time_id=obs_time_id,
    )
    return inp, snap_rows


def write_stb1(path: Path, inp: StressInput) -> None:
    hdr = struct.pack(
        HDR_IN_FMT,
        MAGIC_IN,
        VERSION,
        inp.n_banks,
        inp.n_obs,
        inp.n_quarters,
        inp.dk_lag,
        inp.n_mc,
        inp.mc_seed,
        inp.flags,
        0,
        inp.tax_rate,
        inp.reserve_build_k,
        inp.cet1_thresh_min,
        inp.cet1_thresh_buf,
        0,
        0,
        0,
        0,
        0,
    )
    chunks = [
        hdr,
        np.ascontiguousarray(inp.base_macro, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.sev_macro, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.phi_macro, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.chol_macro, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.asset, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.loans, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.rwa, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.cet1_0, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.nco_0, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.ppnr_0, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.bank_obs_start, dtype="<u8").tobytes(),
        np.ascontiguousarray(inp.bank_obs_count, dtype="<u8").tobytes(),
        np.ascontiguousarray(inp.y_nco, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.y_nco_lag, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.y_ppnr, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.y_ppnr_lag, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.x0_unemp, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.x1_gdp, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.x2_bbb, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.x3_slope, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.x4_hpi, dtype="<f8").tobytes(),
        np.ascontiguousarray(inp.obs_time_id, dtype="<u8").tobytes(),
    ]
    raw = b"".join(chunks)
    expected = 128 + 960 + inp.n_banks * 64 + inp.n_obs * 80
    assert len(raw) == expected, f"Expected {expected}, got {len(raw)}"
    path.write_bytes(raw)


def read_stbo(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 128:
        raise ValueError(f"Output file too short: {len(raw)}")
    fields = struct.unpack(HDR_OUT_FMT, raw[:128])
    magic, version, n_banks, n_obs, n_mc = fields[:5]
    if magic != MAGIC_OUT or version != VERSION:
        raise ValueError(f"Unexpected output magic={hex(magic)} version={version}")
    expected = 128 + 496 + 144 * n_banks + 40 * n_mc
    if len(raw) != expected:
        raise ValueError(f"Output size mismatch: expected {expected}, got {len(raw)}")

    off = 128

    def take_f64(count: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).copy()
        off += count * 8
        return arr

    nco_theta = take_f64(6)
    nco_se_bank = take_f64(6)
    nco_se_dk = take_f64(6)
    ppnr_theta = take_f64(6)
    ppnr_se_bank = take_f64(6)
    ppnr_se_dk = take_f64(6)
    base_sys_summary = take_f64(4)
    sev_sys_summary = take_f64(4)
    base_sys_cet1_path = take_f64(HORIZON_Q)
    sev_sys_cet1_path = take_f64(HORIZON_Q)

    alpha_nco = take_f64(n_banks)
    alpha_ppnr = take_f64(n_banks)
    base_cum_nco = take_f64(n_banks)
    base_cum_prov = take_f64(n_banks)
    base_cum_ppnr = take_f64(n_banks)
    base_cet1_end = take_f64(n_banks)
    base_cet1_min = take_f64(n_banks)
    base_scb_proxy = take_f64(n_banks)
    sev_cum_nco = take_f64(n_banks)
    sev_cum_prov = take_f64(n_banks)
    sev_cum_ppnr = take_f64(n_banks)
    sev_cet1_end = take_f64(n_banks)
    sev_cet1_min = take_f64(n_banks)
    sev_scb_proxy = take_f64(n_banks)
    mc_bank_mean_cet1_min = take_f64(n_banks)
    mc_bank_worst_cet1_min = take_f64(n_banks)
    mc_bank_breach45_prob = take_f64(n_banks)
    mc_bank_breach70_prob = take_f64(n_banks)

    mc_sys_cet1_min = take_f64(n_mc)
    mc_sys_cum_nco = take_f64(n_mc)
    mc_sys_cum_ppnr = take_f64(n_mc)
    mc_breach45_share = take_f64(n_mc)
    mc_breach70_share = take_f64(n_mc)
    assert off == len(raw)

    return {
        "n_banks": n_banks,
        "n_obs": n_obs,
        "n_mc": n_mc,
        "compute_ticks": fields[5],
        "cntfrq_hz": fields[6],
        "stage1_ticks": fields[7],
        "stage2_ticks": fields[8],
        "stage3_ticks": fields[9],
        "nco_r2_within": fields[10],
        "ppnr_r2_within": fields[11],
        "base_sys_cet1_min": fields[12],
        "sev_sys_cet1_min": fields[13],
        "sev_breach_45_share": fields[14],
        "sev_breach_70_share": fields[15],
        "nco_theta": nco_theta,
        "nco_se_bank": nco_se_bank,
        "nco_se_dk": nco_se_dk,
        "ppnr_theta": ppnr_theta,
        "ppnr_se_bank": ppnr_se_bank,
        "ppnr_se_dk": ppnr_se_dk,
        "base_sys_cum_nco": float(base_sys_summary[0]),
        "base_sys_cum_ppnr": float(base_sys_summary[1]),
        "base_wavg_bank_cet1_min": float(base_sys_summary[2]),
        "base_sys_cet1_end": float(base_sys_summary[3]),
        "sev_sys_cum_nco": float(sev_sys_summary[0]),
        "sev_sys_cum_ppnr": float(sev_sys_summary[1]),
        "sev_wavg_bank_cet1_min": float(sev_sys_summary[2]),
        "sev_sys_cet1_end": float(sev_sys_summary[3]),
        "base_sys_cet1_path": base_sys_cet1_path,
        "sev_sys_cet1_path": sev_sys_cet1_path,
        "alpha_nco": alpha_nco,
        "alpha_ppnr": alpha_ppnr,
        "base_cum_nco": base_cum_nco,
        "base_cum_prov": base_cum_prov,
        "base_cum_ppnr": base_cum_ppnr,
        "base_cet1_end": base_cet1_end,
        "base_cet1_min": base_cet1_min,
        "base_scb_proxy": base_scb_proxy,
        "sev_cum_nco": sev_cum_nco,
        "sev_cum_prov": sev_cum_prov,
        "sev_cum_ppnr": sev_cum_ppnr,
        "sev_cet1_end": sev_cet1_end,
        "sev_cet1_min": sev_cet1_min,
        "sev_scb_proxy": sev_scb_proxy,
        "mc_bank_mean_cet1_min": mc_bank_mean_cet1_min,
        "mc_bank_worst_cet1_min": mc_bank_worst_cet1_min,
        "mc_bank_breach45_prob": mc_bank_breach45_prob,
        "mc_bank_breach70_prob": mc_bank_breach70_prob,
        "mc_sys_cet1_min": mc_sys_cet1_min,
        "mc_sys_cum_nco": mc_sys_cum_nco,
        "mc_sys_cum_ppnr": mc_sys_cum_ppnr,
        "mc_breach45_share": mc_breach45_share,
        "mc_breach70_share": mc_breach70_share,
    }


def _estimate_panel_fe(
    y: np.ndarray,
    Z: np.ndarray,
    bank_obs_start: np.ndarray,
    bank_obs_count: np.ndarray,
    obs_time_id: np.ndarray,
    n_quarters: int,
    dk_lag: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Within-bank FE OLS + Bank-Clustered SE + Driscoll-Kraay Lag-L SE."""
    n_banks = len(bank_obs_start)
    n_obs = len(y)
    y_tilde = np.empty_like(y)
    Z_tilde = np.empty_like(Z)
    y_bar = np.empty(n_banks, dtype=np.float64)
    Z_bar = np.empty((n_banks, P_REG), dtype=np.float64)

    for i in range(n_banks):
        s = int(bank_obs_start[i])
        c = int(bank_obs_count[i])
        e = s + c
        yb = float(np.mean(y[s:e]))
        zb = np.mean(Z[s:e], axis=0)
        y_bar[i] = yb
        Z_bar[i] = zb
        y_tilde[s:e] = y[s:e] - yb
        Z_tilde[s:e] = Z[s:e] - zb

    G = Z_tilde.T @ Z_tilde
    g = Z_tilde.T @ y_tilde
    L = np.zeros((P_REG, P_REG), dtype=np.float64)
    for i in range(P_REG):
        for j in range(i + 1):
            s = float(G[i, j] - np.dot(L[i, :j], L[j, :j]))
            if i == j:
                piv_tol = max(1e-30, float(G[i, i]) * 1e-12)
                if not (s > piv_tol):
                    raise np.linalg.LinAlgError("Singular or non-PD normal matrix")
                L[i, j] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    w = np.linalg.solve(L, g)
    theta = np.linalg.solve(L.T, w)
    L_inv = np.linalg.solve(L, np.eye(P_REG, dtype=np.float64))
    G_inv = L_inv.T @ L_inv

    alpha = y_bar - Z_bar @ theta
    resid = y_tilde - Z_tilde @ theta
    tss = float(np.dot(y_tilde, y_tilde))
    rss = float(np.dot(resid, resid))
    r2_within = 1.0 - rss / tss if tss > 0.0 else 0.0

    # Bank-clustered meat
    M_bank = np.zeros((P_REG, P_REG), dtype=np.float64)
    H_time = np.zeros((n_quarters, P_REG), dtype=np.float64)
    scores = Z_tilde * resid[:, None]
    for i in range(n_banks):
        s = int(bank_obs_start[i])
        c = int(bank_obs_count[i])
        si = np.sum(scores[s : s + c], axis=0)
        M_bank += np.outer(si, si)
    np.add.at(H_time, obs_time_id, scores)

    dof = float(n_obs - n_banks - P_REG)
    c_bank = (n_banks / (n_banks - 1.0)) * ((n_obs - 1.0) / dof)
    V_bank = c_bank * (G_inv @ M_bank @ G_inv)
    se_bank = np.sqrt(np.maximum(np.diag(V_bank), 0.0))

    # Driscoll-Kraay Lag-L Bartlett kernel meat
    M_dk = H_time.T @ H_time
    for lag in range(1, dk_lag + 1):
        if lag >= n_quarters:
            break
        wt = 1.0 - lag / (dk_lag + 1.0)
        cross = H_time[lag:].T @ H_time[:-lag]
        M_dk += wt * (cross + cross.T)
    c_dk = n_obs / dof
    V_dk = c_dk * (G_inv @ M_dk @ G_inv)
    se_dk = np.sqrt(np.maximum(np.diag(V_dk), 0.0))

    return theta, se_bank, se_dk, alpha, r2_within


def verify_panel_with_statsmodels(inp: StressInput, target_res: dict) -> dict:
    """
    Independent cross-check of within-FE theta, bank-clustered SEs (via
    statsmodels.OLS), and Driscoll-Kraay Lag-L SEs (independent Bartlett
    time-score sandwich) directly against any result dict (oracle or binary).
    """
    import statsmodels.api as sm

    n_banks = inp.n_banks
    n_obs = inp.n_obs
    bank_ids = np.empty(n_obs, dtype=np.int64)
    for i in range(n_banks):
        s = int(inp.bank_obs_start[i])
        c = int(inp.bank_obs_count[i])
        bank_ids[s : s + c] = i

    dummies = np.zeros((n_obs, n_banks), dtype=np.float64)
    dummies[np.arange(n_obs), bank_ids] = 1.0

    X_macro = np.column_stack(
        [inp.x0_unemp, inp.x1_gdp, inp.x2_bbb, inp.x3_slope, inp.x4_hpi]
    )
    out = {}
    for eq, y, y_lag, th_ref, se_ref, dk_ref in [
        ("nco", inp.y_nco, inp.y_nco_lag, target_res["nco_theta"], target_res["nco_se_bank"], target_res["nco_se_dk"]),
        ("ppnr", inp.y_ppnr, inp.y_ppnr_lag, target_res["ppnr_theta"], target_res["ppnr_se_bank"], target_res["ppnr_se_dk"]),
    ]:
        X_full = np.column_stack([y_lag, X_macro, dummies])
        fit = sm.OLS(y, X_full).fit(
            cov_type="cluster",
            cov_kwds={"groups": bank_ids, "use_correction": True, "df_correction": True},
        )
        sm_theta = np.asarray(fit.params[:6], dtype=np.float64)
        sm_se = np.asarray(fit.bse[:6], dtype=np.float64)
        out[f"{eq}_theta_max_abs_diff"] = float(np.max(np.abs(sm_theta - th_ref)))
        out[f"{eq}_se_bank_max_abs_diff"] = float(np.max(np.abs(sm_se - se_ref)))

        # Independent Driscoll-Kraay Lag-L check using statsmodels OLS residuals & FWL projection
        # Demean X_reg by projecting out bank dummies via OLS residualization
        X_reg = X_full[:, :6]
        resid = np.asarray(fit.resid, dtype=np.float64)
        Z_fwl = X_reg - dummies @ np.linalg.lstsq(dummies, X_reg, rcond=None)[0]
        XtX_inv = np.linalg.inv(Z_fwl.T @ Z_fwl)
        H_t = np.zeros((inp.n_quarters, 6), dtype=np.float64)
        for t in range(inp.n_quarters):
            mask = inp.obs_time_id == t
            if np.any(mask):
                H_t[t] = Z_fwl[mask].T @ resid[mask]
        S = H_t.T @ H_t
        for lag in range(1, inp.dk_lag + 1):
            if lag >= inp.n_quarters:
                break
            w = 1.0 - lag / (inp.dk_lag + 1.0)
            gamma = H_t[lag:].T @ H_t[:-lag]
            S = S + w * (gamma + gamma.T)
        V_dk = (n_obs / float(n_obs - n_banks - 6)) * (XtX_inv @ S @ XtX_inv)
        indep_se_dk = np.sqrt(np.maximum(np.diag(V_dk), 0.0))
        out[f"{eq}_se_dk_max_abs_diff"] = float(np.max(np.abs(indep_se_dk - dk_ref)))
    return out


def _run_9q_bridge(
    macro_path: np.ndarray,
    nco_theta: np.ndarray,
    ppnr_theta: np.ndarray,
    alpha_nco: np.ndarray,
    alpha_ppnr: np.ndarray,
    asset: np.ndarray,
    loans: np.ndarray,
    rwa: np.ndarray,
    cet1_0: np.ndarray,
    nco_0: np.ndarray,
    ppnr_0: np.ndarray,
    tax_rate: float,
    reserve_build_k: float,
    thresh_min: float,
    thresh_buf: float,
) -> dict:
    """Exact 9-quarter AR(1) satellite recursion + capital bridge across all banks."""
    rho_nco = float(nco_theta[0])
    beta_nco = nco_theta[1:]
    rho_ppnr = float(ppnr_theta[0])
    beta_ppnr = ppnr_theta[1:]

    m_nco = macro_path @ beta_nco    # (9,)
    m_ppnr = macro_path @ beta_ppnr  # (9,)

    r_nco = nco_0.copy()
    r_ppnr = ppnr_0.copy()
    cap = cet1_0 * rwa
    cet1_min = cet1_0.copy()
    cum_nco = np.zeros_like(asset)
    cum_prov = np.zeros_like(asset)
    cum_ppnr = np.zeros_like(asset)
    inv_rwa = 1.0 / rwa
    one_minus_tax = 1.0 - tax_rate
    sys_cap_path = np.empty(HORIZON_Q, dtype=np.float64)
    sys_cum_nco_path = np.empty(HORIZON_Q, dtype=np.float64)

    for q in range(HORIZON_Q):
        r_nco_next = np.maximum(0.0, alpha_nco + rho_nco * r_nco + m_nco[q])
        r_ppnr_next = alpha_ppnr + rho_ppnr * r_ppnr + m_ppnr[q]

        nco_q = r_nco_next * loans
        d_nco = np.maximum(0.0, r_nco_next - r_nco)
        prov_q = nco_q + reserve_build_k * d_nco * loans
        ppnr_q = r_ppnr_next * asset

        pretax = ppnr_q - prov_q
        net_inc = np.where(pretax > 0.0, one_minus_tax * pretax, pretax)

        cap = cap + net_inc
        cet1_q = cap * inv_rwa
        cet1_min = np.minimum(cet1_min, cet1_q)

        cum_nco += nco_q
        cum_prov += prov_q
        cum_ppnr += ppnr_q
        sys_cap_path[q] = float(np.sum(cap))
        sys_cum_nco_path[q] = float(np.sum(cum_nco))
        r_nco = r_nco_next
        r_ppnr = r_ppnr_next

    cet1_end = cap * inv_rwa
    scb_proxy = np.maximum(0.0, cet1_0 - cet1_min)
    total_rwa = float(np.sum(rwa))
    sys_cet1_path = sys_cap_path / total_rwa
    sys_cet1_min = float(np.min(sys_cet1_path))
    sys_cet1_end = float(sys_cet1_path[-1])
    wavg_bank_cet1_min = float(np.sum(cet1_min * rwa) / total_rwa)
    breach_45 = float(np.mean(cet1_min < thresh_min))
    breach_70 = float(np.mean(cet1_min < thresh_buf))

    return {
        "cum_nco": cum_nco,
        "cum_prov": cum_prov,
        "cum_ppnr": cum_ppnr,
        "cet1_end": cet1_end,
        "cet1_min": cet1_min,
        "scb_proxy": scb_proxy,
        "sys_cet1_path": sys_cet1_path,
        "sys_cum_nco_path": sys_cum_nco_path,
        "sys_cet1_min": sys_cet1_min,
        "sys_cet1_end": sys_cet1_end,
        "wavg_bank_cet1_min": wavg_bank_cet1_min,
        "sys_cum_nco": float(np.sum(cum_nco)),
        "sys_cum_ppnr": float(np.sum(cum_ppnr)),
        "breach_45_share": breach_45,
        "breach_70_share": breach_70,
    }


def _splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def _u01_from_u64(z: int) -> float:
    return ((z >> 11) + 0.5) * (2.0 ** -53)


def generate_mc_macro_paths(
    n_mc: int,
    seed: int,
    base_macro: np.ndarray,
    phi_macro: np.ndarray,
    chol_macro: np.ndarray,
) -> np.ndarray:
    """
    Deterministic SplitMix64 + Box-Muller + AR(1) Cholesky correlated macro paths.
    Shape: (n_mc, 9, 5). Bit-for-bit identical algorithm to ARM64 & C kernels.
    """
    paths = np.empty((n_mc, HORIZON_Q, N_MACRO), dtype=np.float64)
    state = int(seed) & 0xFFFFFFFFFFFFFFFF
    two_pi = 2.0 * math.pi
    z_vec = np.empty(6, dtype=np.float64)

    for m in range(n_mc):
        eta = np.zeros(N_MACRO, dtype=np.float64)
        for q in range(HORIZON_Q):
            # 3 Box-Muller pairs -> 6 standard normals (use first 5)
            for p in range(3):
                state, r1 = _splitmix64_next(state)
                state, r2 = _splitmix64_next(state)
                u1 = _u01_from_u64(r1)
                u2 = _u01_from_u64(r2)
                rad = math.sqrt(-2.0 * math.log(u1))
                ang = two_pi * u2
                z_vec[2 * p] = rad * math.cos(ang)
                z_vec[2 * p + 1] = rad * math.sin(ang)

            shock = chol_macro @ z_vec[:5]
            eta = phi_macro * eta + shock
            x_q = base_macro[q] + eta
            x_q[0] = max(x_q[0], MC_UNEMP_FLOOR)
            x_q[2] = max(x_q[2], MC_BBB_FLOOR)
            paths[m, q] = x_q
    return paths


def run_oracle(inp: StressInput) -> dict:
    """Run full 3-stage stress-testing pipeline in Python/NumPy."""
    X_macro = np.column_stack(
        [inp.x0_unemp, inp.x1_gdp, inp.x2_bbb, inp.x3_slope, inp.x4_hpi]
    )
    Z_nco = np.column_stack([inp.y_nco_lag, X_macro])
    Z_ppnr = np.column_stack([inp.y_ppnr_lag, X_macro])

    nco_theta, nco_se_bank, nco_se_dk, alpha_nco, nco_r2 = _estimate_panel_fe(
        inp.y_nco, Z_nco, inp.bank_obs_start, inp.bank_obs_count, inp.obs_time_id, inp.n_quarters, inp.dk_lag
    )
    ppnr_theta, ppnr_se_bank, ppnr_se_dk, alpha_ppnr, ppnr_r2 = _estimate_panel_fe(
        inp.y_ppnr, Z_ppnr, inp.bank_obs_start, inp.bank_obs_count, inp.obs_time_id, inp.n_quarters, inp.dk_lag
    )

    base = _run_9q_bridge(
        inp.base_macro,
        nco_theta, ppnr_theta, alpha_nco, alpha_ppnr,
        inp.asset, inp.loans, inp.rwa, inp.cet1_0, inp.nco_0, inp.ppnr_0,
        inp.tax_rate, inp.reserve_build_k, inp.cet1_thresh_min, inp.cet1_thresh_buf,
    )
    sev = _run_9q_bridge(
        inp.sev_macro,
        nco_theta, ppnr_theta, alpha_nco, alpha_ppnr,
        inp.asset, inp.loans, inp.rwa, inp.cet1_0, inp.nco_0, inp.ppnr_0,
        inp.tax_rate, inp.reserve_build_k, inp.cet1_thresh_min, inp.cet1_thresh_buf,
    )

    # Stage 3: Monte Carlo macro stress fan
    mc_paths = generate_mc_macro_paths(
        inp.n_mc, inp.mc_seed, inp.base_macro, inp.phi_macro, inp.chol_macro
    )
    mc_sys_cet1_min = np.empty(inp.n_mc, dtype=np.float64)
    mc_sys_cum_nco = np.empty(inp.n_mc, dtype=np.float64)
    mc_sys_cum_ppnr = np.empty(inp.n_mc, dtype=np.float64)
    mc_breach45_share = np.empty(inp.n_mc, dtype=np.float64)
    mc_breach70_share = np.empty(inp.n_mc, dtype=np.float64)

    bank_sum_min = np.zeros(inp.n_banks, dtype=np.float64)
    bank_worst_min = np.full(inp.n_banks, 1e30, dtype=np.float64)
    bank_cnt_45 = np.zeros(inp.n_banks, dtype=np.float64)
    bank_cnt_70 = np.zeros(inp.n_banks, dtype=np.float64)

    for m in range(inp.n_mc):
        res_m = _run_9q_bridge(
            mc_paths[m],
            nco_theta, ppnr_theta, alpha_nco, alpha_ppnr,
            inp.asset, inp.loans, inp.rwa, inp.cet1_0, inp.nco_0, inp.ppnr_0,
            inp.tax_rate, inp.reserve_build_k, inp.cet1_thresh_min, inp.cet1_thresh_buf,
        )
        mc_sys_cet1_min[m] = res_m["sys_cet1_min"]
        mc_sys_cum_nco[m] = res_m["sys_cum_nco"]
        mc_sys_cum_ppnr[m] = res_m["sys_cum_ppnr"]
        mc_breach45_share[m] = res_m["breach_45_share"]
        mc_breach70_share[m] = res_m["breach_70_share"]

        cmin = res_m["cet1_min"]
        bank_sum_min += cmin
        bank_worst_min = np.minimum(bank_worst_min, cmin)
        bank_cnt_45 += (cmin < inp.cet1_thresh_min).astype(np.float64)
        bank_cnt_70 += (cmin < inp.cet1_thresh_buf).astype(np.float64)

    inv_mc = 1.0 / float(inp.n_mc)
    return {
        "n_banks": inp.n_banks,
        "n_obs": inp.n_obs,
        "n_mc": inp.n_mc,
        "nco_r2_within": nco_r2,
        "ppnr_r2_within": ppnr_r2,
        "base_sys_cet1_min": base["sys_cet1_min"],
        "sev_sys_cet1_min": sev["sys_cet1_min"],
        "sev_breach_45_share": sev["breach_45_share"],
        "sev_breach_70_share": sev["breach_70_share"],
        "nco_theta": nco_theta,
        "nco_se_bank": nco_se_bank,
        "nco_se_dk": nco_se_dk,
        "ppnr_theta": ppnr_theta,
        "ppnr_se_bank": ppnr_se_bank,
        "ppnr_se_dk": ppnr_se_dk,
        "base_sys_cum_nco": base["sys_cum_nco"],
        "base_sys_cum_ppnr": base["sys_cum_ppnr"],
        "base_wavg_bank_cet1_min": base["wavg_bank_cet1_min"],
        "base_sys_cet1_end": base["sys_cet1_end"],
        "sev_sys_cum_nco": sev["sys_cum_nco"],
        "sev_sys_cum_ppnr": sev["sys_cum_ppnr"],
        "sev_wavg_bank_cet1_min": sev["wavg_bank_cet1_min"],
        "sev_sys_cet1_end": sev["sys_cet1_end"],
        "base_sys_cet1_path": base["sys_cet1_path"],
        "sev_sys_cet1_path": sev["sys_cet1_path"],
        "base_sys_cum_nco_path": base["sys_cum_nco_path"],
        "sev_sys_cum_nco_path": sev["sys_cum_nco_path"],
        "alpha_nco": alpha_nco,
        "alpha_ppnr": alpha_ppnr,
        "base_cum_nco": base["cum_nco"],
        "base_cum_prov": base["cum_prov"],
        "base_cum_ppnr": base["cum_ppnr"],
        "base_cet1_end": base["cet1_end"],
        "base_cet1_min": base["cet1_min"],
        "base_scb_proxy": base["scb_proxy"],
        "sev_cum_nco": sev["cum_nco"],
        "sev_cum_prov": sev["cum_prov"],
        "sev_cum_ppnr": sev["cum_ppnr"],
        "sev_cet1_end": sev["cet1_end"],
        "sev_cet1_min": sev["cet1_min"],
        "sev_scb_proxy": sev["scb_proxy"],
        "mc_bank_mean_cet1_min": bank_sum_min * inv_mc,
        "mc_bank_worst_cet1_min": bank_worst_min,
        "mc_bank_breach45_prob": bank_cnt_45 * inv_mc,
        "mc_bank_breach70_prob": bank_cnt_70 * inv_mc,
        "mc_sys_cet1_min": mc_sys_cet1_min,
        "mc_sys_cum_nco": mc_sys_cum_nco,
        "mc_sys_cum_ppnr": mc_sys_cum_ppnr,
        "mc_breach45_share": mc_breach45_share,
        "mc_breach70_share": mc_breach70_share,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    inp, snaps = load_real_dataset(root / "data", n_mc=1000)
    res = run_oracle(inp)
    sm_chk = verify_panel_with_statsmodels(inp, res)

    names = ["y_lag1", "unemp_rate", "real_gdp", "bbb_spread", "yield_slope", "hpi_yoy"]
    print(f"Panel: {inp.n_banks} banks, {inp.n_obs} obs, {inp.n_quarters} quarters")
    print(f"statsmodels verification: {sm_chk}")
    print(f"\nNCO Satellite (within R^2 = {res['nco_r2_within']:.4f}):")
    for k, nm in enumerate(names):
        print(
            f"  {nm:12s}: beta={res['nco_theta'][k]:+.6e} "
            f"(SE_bank={res['nco_se_bank'][k]:.3e}, SE_DK={res['nco_se_dk'][k]:.3e})"
        )
    print(f"\nPPNR Satellite (within R^2 = {res['ppnr_r2_within']:.4f}):")
    for k, nm in enumerate(names):
        print(
            f"  {nm:12s}: beta={res['ppnr_theta'][k]:+.6e} "
            f"(SE_bank={res['ppnr_se_bank'][k]:.3e}, SE_DK={res['ppnr_se_dk'][k]:.3e})"
        )
    print(
        f"\nDFAST 2026 Baseline:  Sys Min CET1 = {res['base_sys_cet1_min']*100:.2f}%, "
        f"9Q NCO = ${res['base_sys_cum_nco']/1e6:.1f}B, 9Q PPNR = ${res['base_sys_cum_ppnr']/1e6:.1f}B"
    )
    print(
        f"DFAST 2026 Sev.Adv.:  Sys Min CET1 = {res['sev_sys_cet1_min']*100:.2f}%, "
        f"9Q NCO = ${res['sev_sys_cum_nco']/1e6:.1f}B, 9Q PPNR = ${res['sev_sys_cum_ppnr']/1e6:.1f}B, "
        f"Breach <4.5% = {res['sev_breach_45_share']*100:.2f}%, Breach <7.0% = {res['sev_breach_70_share']*100:.2f}%"
    )
    q_mc = np.quantile(res["mc_sys_cet1_min"] * 100.0, [0.01, 0.05, 0.10, 0.50, 0.90])
    print(
        f"1,000-MC Fan Sys Min CET1 (%): p01={q_mc[0]:.2f}, p05={q_mc[1]:.2f}, "
        f"p10={q_mc[2]:.2f}, p50={q_mc[3]:.2f}, p90={q_mc[4]:.2f}"
    )
    print("\nTop 8 US Commercial Banks (DFAST 2026 Severely Adverse):")
    for i in range(8):
        print(
            f"  {snaps[i]['name'][:28]:28s} | Start={inp.cet1_0[i]*100:5.2f}% | "
            f"SevMin={res['sev_cet1_min'][i]*100:5.2f}% | "
            f"SCB={res['sev_scb_proxy'][i]*100:5.2f}% | "
            f"9Q_NCO=${res['sev_cum_nco'][i]/1e6:5.1f}B | 9Q_PPNR=${res['sev_cum_ppnr'][i]/1e6:5.1f}B"
        )
