#!/usr/bin/env python3
"""
Fetch, process, and cryptographically verify primary public banking & macro
data for deluair/stressbank-silicon.

Default mode (`--verify` or no flags): STRICT READ-ONLY verification against
`data/manifest.json`. Fails closed (exit != 0) if the manifest is missing,
empty, malformed, or any raw/derived file hash or byte size does not match.

Primary Sources (100% public, zero mock data):
  1. Federal Reserve Board — 2026 Final Supervisory Stress Test Scenarios
     - 2026_Final_Historic_Domestic.csv (1976 Q1 - 2025 Q4)
     - 2026_Final_Supervisory_Baseline_Domestic.csv (2026 Q1 - 2029 Q1)
     - 2026_Final_Supervisory_Severely_Adverse_Domestic.csv (2026 Q1 - 2029 Q1)
     - public_results_DFAST_2026.csv (2013 - 2026 published DFAST BHC outcomes)
  2. Federal Reserve Board — Charge-Off & Delinquency Rates (chgallsa.htm)
  3. FDIC BankFind Financial API (https://api.fdic.gov/banks/financials)
     - Quarterly Call Report panel (2006 Q1 - 2025 Q4) for largest US banks
  4. FRED (Federal Reserve Bank of St. Louis) — Independent macro verification
     - UNRATE, GDPC1, DGS10, DGS3MO, BAMLC0A4CBBB

CRITICAL CALL REPORT CONVENTION:
  FDIC income-statement variables (INTINC, EINTEXP, NONII, NONIX, NTLNLS) are
  reported as Year-To-Date (YTD) cumulative flows (ELNATR is fetched in raw
  records for archival provenance only). This script explicitly converts YTD
  to standalone quarterly flows:
    Q1 = YTD_Q1
    Q2 = YTD_Q2 - YTD_Q1
    Q3 = YTD_Q3 - YTD_Q2
    Q4 = YTD_Q4 - YTD_Q3
  requiring consecutive same-year prior-quarter observations for Q2-Q4,
  cross-checks YTD-differenced NTLNLS against FDIC's quarterly NTLNLSQ field,
  and excludes both YTD-mismatch (> $2k) and >50% balance-sheet M&A jump
  quarters from entering either current observations or next-quarter lags.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import urllib.parse
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

FED_URLS = {
    "2026_Final_Historic_Domestic.csv": (
        "https://www.federalreserve.gov/supervisionreg/files/2026_Final_Historic_Domestic.csv"
    ),
    "2026_Final_Supervisory_Baseline_Domestic.csv": (
        "https://www.federalreserve.gov/supervisionreg/files/2026_Final_Supervisory_Baseline_Domestic.csv"
    ),
    "2026_Final_Supervisory_Severely_Adverse_Domestic.csv": (
        "https://www.federalreserve.gov/supervisionreg/files/2026_Final_Supervisory_Severely_Adverse_Domestic.csv"
    ),
    "public_results_DFAST_2026.csv": (
        "https://www.federalreserve.gov/supervisionreg/files/public_results_DFAST_2026.csv"
    ),
    "fed_chgallsa.htm": "https://www.federalreserve.gov/releases/chargeoff/chgallsa.htm",
}

FRED_SERIES = ["UNRATE", "GDPC1", "DGS10", "DGS3MO", "BAMLC0A4CBBB"]

FDIC_API_BASE = "https://api.fdic.gov/banks/financials"
FDIC_FIELDS = (
    "CERT,NAME,REPDTE,ASSET,LNLSGR,NTLNLS,NTLNLSQ,"
    "INTINC,EINTEXP,NONII,NONIX,EQTOT,RBCT1J,RWAJ,IDT1CER,ELNATR,NETINC"
)

QUARTER_ENDS = ("0331", "0630", "0930", "1231")
YTD_FLOW_FIELDS = ("NTLNLS", "INTINC", "EINTEXP", "NONII", "NONIX")
PREV_REPDTE_SAME_YR = {
    "0630": "0331",
    "0930": "0630",
    "1231": "0930",
}

EXPECTED_RAW_FILES = {
    *(f"data/raw/{fname}" for fname in FED_URLS),
    *(f"data/raw/fred_{sid}.csv" for sid in FRED_SERIES),
    "data/raw/fdic_top100_panel_2006_2025.json",
}
EXPECTED_DERIVED_FILES = {
    "data/bank_panel.csv",
    "data/bank_snapshot_2025q4.csv",
    "data/macro_scenarios_2026.csv",
    "data/macro_var_params.json",
    "data/panel_summary.json",
}
EXPECTED_ALL_FILES = EXPECTED_RAW_FILES | EXPECTED_DERIVED_FILES


def default_raw_sources() -> dict[str, str]:
    """Canonical executable source URLs for all 11 pinned raw primary files."""
    sources = {f"data/raw/{fname}": url for fname, url in FED_URLS.items()}
    for sid in FRED_SERIES:
        sources[f"data/raw/fred_{sid}.csv"] = (
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2000-01-01"
        )
    sources["data/raw/fdic_top100_panel_2006_2025.json"] = (
        f"{FDIC_API_BASE}?filters=REPDTE:20251231&sort_by=ASSET&sort_order=DESC&limit=100"
    )
    return sources


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    proc = subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            str(retries),
            "--retry-delay",
            "1",
            "--max-time",
            str(timeout),
            url,
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"curl GET failed (rc={proc.returncode}) for {url}: {err}")
    return proc.stdout


def repdte_to_quarter(repdte: str) -> str:
    yr = repdte[:4]
    md = repdte[4:]
    qmap = {"0331": "Q1", "0630": "Q2", "0930": "Q3", "1231": "Q4"}
    return f"{yr} {qmap[md]}"


def quarter_to_idx(qstr: str) -> int:
    yr_s, q_s = qstr.split()
    return int(yr_s) * 4 + (int(q_s[1]) - 1)


def parse_float(val: object) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def download_all() -> dict[str, str]:
    """Download all primary raw data files and return {rel_path: source_url}."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    sources: dict[str, str] = {}

    # 1. Federal Reserve DFAST 2026 & Charge-Off Release
    for fname, url in FED_URLS.items():
        dst = RAW_DIR / fname
        raw = http_get(url)
        if len(raw) < 200:
            raise RuntimeError(f"Unexpectedly small download from {url}: {len(raw)} bytes")
        dst.write_bytes(raw)
        sources[f"data/raw/{fname}"] = url
        print(f"Downloaded {dst.name}: {len(raw):,} bytes")

    # 2. FRED historical series (since 2000-01-01 for compact fast verification)
    for sid in FRED_SERIES:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2000-01-01"
        dst = RAW_DIR / f"fred_{sid}.csv"
        raw = http_get(url)
        if not raw.startswith(b"observation_date,"):
            raise RuntimeError(f"Invalid FRED CSV response for {sid}")
        dst.write_bytes(raw)
        sources[f"data/raw/fred_{sid}.csv"] = url
        print(f"Downloaded {dst.name}: {len(raw):,} bytes")

    # 3. FDIC BankFind API: select top 100 US banks by 2025 Q4 assets
    top_url = (
        f"{FDIC_API_BASE}?filters=REPDTE:20251231"
        f"&sort_by=ASSET&sort_order=DESC&limit=100"
        f"&fields={urllib.parse.quote(FDIC_FIELDS)}"
    )
    top_payload = json.loads(http_get(top_url))
    top_rows = [item["data"] for item in top_payload.get("data", [])]
    if len(top_rows) < 50:
        raise RuntimeError(f"FDIC top-bank query returned only {len(top_rows)} rows")

    certs = [int(r["CERT"]) for r in top_rows if r.get("CERT") is not None]
    print(f"Selected top {len(certs)} US banks by 2025 Q4 total assets from FDIC BankFind API")

    # Fetch quarterly history 2006 Q1 - 2025 Q4 in batches of 20 certs
    all_records: list[dict] = []
    batch_size = 20
    for start in range(0, len(certs), batch_size):
        batch = certs[start : start + batch_size]
        cert_expr = " OR ".join(f"CERT:{c}" for c in batch)
        flt = f"({cert_expr}) AND REPDTE:[20060101 TO 20251231]"
        offset = 0
        while True:
            qs = urllib.parse.urlencode(
                {
                    "filters": flt,
                    "fields": FDIC_FIELDS,
                    "sort_by": "REPDTE",
                    "sort_order": "ASC",
                    "limit": "10000",
                    "offset": str(offset),
                }
            )
            url = f"{FDIC_API_BASE}?{qs}"
            payload = json.loads(http_get(url, timeout=60))
            rows = [item["data"] for item in payload.get("data", [])]
            all_records.extend(rows)
            total = int(payload.get("meta", {}).get("total", len(rows)))
            offset += len(rows)
            if offset >= total or not rows:
                break
        print(f"  FDIC batch {start + 1}..{start + len(batch)}: cumulative {len(all_records):,} rows")

    # Deterministic sort by (CERT, REPDTE) for reproducible JSON hashing
    all_records.sort(key=lambda r: (int(r["CERT"]), str(r["REPDTE"])))
    fdic_dst = RAW_DIR / "fdic_top100_panel_2006_2025.json"
    fdic_dst.write_text(
        json.dumps(
            {
                "source": FDIC_API_BASE,
                "period": "2006Q1-2025Q4",
                "n_certs_queried": len(certs),
                "n_records": len(all_records),
                "records": all_records,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    sources["data/raw/fdic_top100_panel_2006_2025.json"] = (
        f"{FDIC_API_BASE}?filters=REPDTE:20251231&sort_by=ASSET&sort_order=DESC&limit=100"
    )
    print(f"Saved {fdic_dst.name}: {len(all_records):,} bank-quarter records")
    return sources


def build_macro_tables() -> tuple[dict[str, dict[str, float]], list[dict], dict]:
    """
    Parse Fed 2026 Historic, Baseline, and Severely Adverse domestic CSVs.
    Construct the 5 macro regressors:
      x1 = unemp_rate        (Unemployment rate, %)
      x2 = real_gdp_growth   (Real GDP growth, annualized %)
      x3 = bbb_spread        (BBB corporate yield - 10Y Treasury yield, %)
      x4 = yield_slope       (10Y Treasury yield - 3M Treasury rate, %)
      x5 = hpi_yoy           (4-quarter House Price Index growth, %)
    """

    def load_fed_csv(path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    hist_rows = load_fed_csv(RAW_DIR / "2026_Final_Historic_Domestic.csv")
    base_rows = load_fed_csv(RAW_DIR / "2026_Final_Supervisory_Baseline_Domestic.csv")
    sev_rows = load_fed_csv(RAW_DIR / "2026_Final_Supervisory_Severely_Adverse_Domestic.csv")

    hpi_by_q: dict[str, float] = {}
    hist_raw: dict[str, dict[str, float]] = {}
    for r in hist_rows:
        q = r["Date"].strip()
        hpi = parse_float(r.get("House Price Index (Level)"))
        if hpi is not None:
            hpi_by_q[q] = hpi
        ur = parse_float(r.get("Unemployment rate"))
        gdp = parse_float(r.get("Real GDP growth"))
        t3m = parse_float(r.get("3-month Treasury rate"))
        t10 = parse_float(r.get("10-year Treasury yield"))
        bbb = parse_float(r.get("BBB corporate yield"))
        cre = parse_float(r.get("Commercial Real Estate Price Index (Level)"))
        if None not in (ur, gdp, t3m, t10, bbb, hpi):
            hist_raw[q] = {
                "unemp_rate": ur,
                "real_gdp_growth": gdp,
                "t3m": t3m,
                "t10": t10,
                "bbb_yield": bbb,
                "bbb_spread": bbb - t10,
                "yield_slope": t10 - t3m,
                "hpi": hpi,
                "cre": cre if cre is not None else 0.0,
            }

    def prev_4q(qstr: str) -> str:
        yr_s, q_s = qstr.split()
        return f"{int(yr_s) - 1} {q_s}"

    hist_macro: dict[str, dict[str, float]] = {}
    for q, d in hist_raw.items():
        p4 = prev_4q(q)
        if p4 in hpi_by_q and hpi_by_q[p4] > 0:
            rec = dict(d)
            rec["hpi_yoy"] = 100.0 * (d["hpi"] / hpi_by_q[p4] - 1.0)
            hist_macro[q] = rec

    # Build 9-quarter Baseline & Severely Adverse scenario paths (2026 Q1 - 2028 Q1)
    scen_out: list[dict] = []
    for scen_key, rows in [("baseline", base_rows[:9]), ("severely_adverse", sev_rows[:9])]:
        hpi_chain = dict(hpi_by_q)
        for q_idx, r in enumerate(rows, start=1):
            q = r["Date"].strip()
            ur = float(r["Unemployment rate"])
            gdp = float(r["Real GDP growth"])
            t3m = float(r["3-month Treasury rate"])
            t10 = float(r["10-year Treasury yield"])
            bbb = float(r["BBB corporate yield"])
            hpi = float(r["House Price Index (Level)"])
            cre = float(r["Commercial Real Estate Price Index (Level)"])
            hpi_chain[q] = hpi
            p4 = prev_4q(q)
            hpi_yoy = 100.0 * (hpi / hpi_chain[p4] - 1.0)
            scen_out.append(
                {
                    "scenario": scen_key,
                    "horizon_q": q_idx,
                    "quarter": q,
                    "unemp_rate": round(ur, 6),
                    "real_gdp_growth": round(gdp, 6),
                    "bbb_spread": round(bbb - t10, 6),
                    "yield_slope": round(t10 - t3m, 6),
                    "hpi_yoy": round(hpi_yoy, 6),
                    "t3m": round(t3m, 6),
                    "t10": round(t10, 6),
                    "bbb_yield": round(bbb, 6),
                    "hpi_level": round(hpi, 6),
                    "cre_level": round(cre, 6),
                }
            )

    # Estimate historical AR(1) shock persistence + 5x5 Cholesky covariance on 2006 Q1 - 2025 Q4
    import numpy as np

    qs_hist = sorted(
        [q for q in hist_macro if 2006 <= int(q.split()[0]) <= 2025],
        key=quarter_to_idx,
    )
    cols = ["unemp_rate", "real_gdp_growth", "bbb_spread", "yield_slope", "hpi_yoy"]
    X = np.array([[hist_macro[q][c] for c in cols] for q in qs_hist], dtype=np.float64)
    # Fit factor-by-factor AR(1): x_t = c + phi * x_{t-1} + u_t, compute Cov(u_t) & Cholesky
    X_lag = X[:-1]
    X_cur = X[1:]
    phi = np.zeros(5, dtype=np.float64)
    resid = np.zeros_like(X_cur)
    for k in range(5):
        A = np.column_stack([np.ones(len(X_lag)), X_lag[:, k]])
        coef, *_ = np.linalg.lstsq(A, X_cur[:, k], rcond=None)
        phi[k] = float(np.clip(coef[1], 0.0, 0.95))
        resid[:, k] = X_cur[:, k] - (coef[0] + phi[k] * X_lag[:, k])
    cov = np.cov(resid, rowvar=False, ddof=2)
    L_chol = np.linalg.cholesky(cov)

    var_params = {
        "sample_start": qs_hist[0],
        "sample_end": qs_hist[-1],
        "n_quarters": len(qs_hist),
        "factors": cols,
        "phi_ar1": [round(float(v), 10) for v in phi],
        "resid_std": [round(float(math.sqrt(cov[i, i])), 10) for i in range(5)],
        "chol_lower_rowmajor": [round(float(v), 10) for v in L_chol.reshape(-1)],
    }

    return hist_macro, scen_out, var_params


def convert_ytd_to_quarterly(
    qmap: dict[str, dict],
) -> tuple[list[dict], dict[str, float | int]]:
    """
    Convert one bank's FDIC Call Report YTD cumulative flow records into
    standalone quarterly records and flag any YTD-vs-NTLNLSQ discrepancies
    (> $2k) or missing prior-quarter flows.
    """
    qlist: list[dict] = []
    ytd_compared = 0
    ytd_matches = 0
    ytd_max_abs_diff = 0.0
    missing_flow_filtered = 0

    for repdte in sorted(qmap.keys()):
        rec = qmap[repdte]
        yr, md = repdte[:4], repdte[4:]
        if md not in QUARTER_ENDS:
            continue
        asset = parse_float(rec.get("ASSET"))
        loans = parse_float(rec.get("LNLSGR"))
        if asset is None or loans is None or asset <= 0 or loans <= 0:
            missing_flow_filtered += 1
            continue

        if md == "0331":
            flows = {k: parse_float(rec.get(k)) for k in YTD_FLOW_FIELDS}
        else:
            prev_key = yr + PREV_REPDTE_SAME_YR[md]
            prev_rec = qmap.get(prev_key)
            if prev_rec is None:
                missing_flow_filtered += 1
                continue
            flows = {}
            for k in YTD_FLOW_FIELDS:
                v_cur = parse_float(rec.get(k))
                v_prev = parse_float(prev_rec.get(k))
                flows[k] = (v_cur - v_prev) if (v_cur is not None and v_prev is not None) else None

        if any(v is None for v in flows.values()):
            missing_flow_filtered += 1
            continue

        ntlnlsq = parse_float(rec.get("NTLNLSQ"))
        ytd_mismatch = False
        if ntlnlsq is not None:
            ytd_compared += 1
            diff = abs(flows["NTLNLS"] - ntlnlsq)
            if diff <= 2.0:  # $2k rounding tolerance in Call Report thousands
                ytd_matches += 1
            else:
                ytd_mismatch = True
            ytd_max_abs_diff = max(ytd_max_abs_diff, diff)

        nco_rate = flows["NTLNLS"] / loans
        ppnr_q = (flows["INTINC"] - flows["EINTEXP"]) + flows["NONII"] - flows["NONIX"]
        ppnr_rate = ppnr_q / asset

        qstr = repdte_to_quarter(repdte)
        qlist.append(
            {
                "cert": int(rec["CERT"]),
                "name": str(rec.get("NAME", "")).strip(),
                "repdte": repdte,
                "quarter": qstr,
                "q_idx": quarter_to_idx(qstr),
                "asset_k": asset,
                "loans_k": loans,
                "rwa_k": parse_float(rec.get("RWAJ")),
                "cet1_pct": parse_float(rec.get("IDT1CER")),
                "tier1_k": parse_float(rec.get("RBCT1J")),
                "nco_q_k": flows["NTLNLS"],
                "ppnr_q_k": ppnr_q,
                "nco_rate": nco_rate,
                "ppnr_rate": ppnr_rate,
                "ytd_mismatch": ytd_mismatch,
            }
        )

    stats = {
        "ytd_compared": ytd_compared,
        "ytd_matches": ytd_matches,
        "ytd_max_abs_diff": ytd_max_abs_diff,
        "missing_flow_filtered": missing_flow_filtered,
    }
    return qlist, stats


def cross_validate_external_series(
    hist_macro: dict[str, dict[str, float]],
    panel_rows: list[dict],
) -> dict:
    """
    Substantively cross-validate pinned FRED macro series against Fed 2026
    Historic Domestic macro data and cross-validate our FDIC panel's
    loan-weighted annualized NCO rate against the Federal Reserve's published
    Commercial Bank Charge-Off Release (fed_chgallsa.htm).
    """
    import numpy as np

    def load_fred_quarterly(path: Path) -> dict[str, float]:
        by_q: dict[str, list[float]] = defaultdict(list)
        with path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                dt = r["observation_date"].strip()
                vals = list(r.values())
                v_str = vals[1].strip() if len(vals) > 1 else ""
                if not v_str or v_str == ".":
                    continue
                yr, mo = int(dt[:4]), int(dt[5:7])
                q = (mo - 1) // 3 + 1
                by_q[f"{yr} Q{q}"].append(float(v_str))
        return {q: sum(vs) / len(vs) for q, vs in by_q.items() if vs}

    fred_checks: dict[str, dict] = {}
    for sid, hkey in [
        ("UNRATE", "unemp_rate"),
        ("DGS10", "t10"),
        ("DGS3MO", "t3m"),
    ]:
        fq = load_fred_quarterly(RAW_DIR / f"fred_{sid}.csv")
        qs = sorted(q for q in hist_macro if q in fq and 2006 <= int(q[:4]) <= 2025)
        a = np.array([hist_macro[q][hkey] for q in qs], dtype=np.float64)
        b = np.array([fq[q] for q in qs], dtype=np.float64)
        fred_checks[sid] = {
            "n_quarters": len(qs),
            "corr": round(float(np.corrcoef(a, b)[0, 1]), 6),
            "mean_abs_diff_pp": round(float(np.mean(np.abs(a - b))), 4),
            "max_abs_diff_pp": round(float(np.max(np.abs(a - b))), 4),
        }

    # GDPC1 annualized quarterly growth vs Fed Real GDP growth
    gq = load_fred_quarterly(RAW_DIR / "fred_GDPC1.csv")
    g_keys = sorted(gq.keys(), key=quarter_to_idx)
    g_growth = {
        g_keys[i]: 100.0 * ((gq[g_keys[i]] / gq[g_keys[i - 1]]) ** 4 - 1.0)
        for i in range(1, len(g_keys))
    }
    qs = sorted(q for q in hist_macro if q in g_growth and 2006 <= int(q[:4]) <= 2025)
    a = np.array([hist_macro[q]["real_gdp_growth"] for q in qs], dtype=np.float64)
    b = np.array([g_growth[q] for q in qs], dtype=np.float64)
    fred_checks["GDPC1_growth"] = {
        "n_quarters": len(qs),
        "corr": round(float(np.corrcoef(a, b)[0, 1]), 6),
        "mean_abs_diff_pp": round(float(np.mean(np.abs(a - b))), 4),
    }

    # BAMLC0A4CBBB (ICE BofA BBB OAS) vs Fed BBB-10Y spread over overlapping quarters
    bq = load_fred_quarterly(RAW_DIR / "fred_BAMLC0A4CBBB.csv")
    qs = sorted(q for q in hist_macro if q in bq and 2006 <= int(q[:4]) <= 2025)
    a = np.array([hist_macro[q]["bbb_spread"] for q in qs], dtype=np.float64)
    b = np.array([bq[q] for q in qs], dtype=np.float64)
    fred_checks["BAMLC0A4CBBB_vs_bbb_spread"] = {
        "n_quarters": len(qs),
        "corr": round(float(np.corrcoef(a, b)[0, 1]), 6),
        "mean_fed_spread_pct": round(float(np.mean(a)), 4),
        "mean_fred_oas_pct": round(float(np.mean(b)), 4),
    }

    # Federal Reserve Charge-Off Release (fed_chgallsa.htm) vs FDIC panel aggregate NCO
    htm = (RAW_DIR / "fed_chgallsa.htm").read_text(encoding="latin-1")
    fed_chg: dict[str, float] = {}
    for yr, qnum, val in re.findall(
        r"<th[^>]*>(\d{4}):([1-4])</th>.*?headers=\"\s*TOTAL[^\"]*\"[^>]*>\s*([-0-9.]+)",
        htm,
        re.DOTALL,
    ):
        fed_chg[f"{yr} Q{qnum}"] = float(val)

    panel_num: dict[str, float] = defaultdict(float)
    panel_den: dict[str, float] = defaultdict(float)
    for r in panel_rows:
        q = r["quarter"]
        loans = float(r["loans_k"])
        panel_num[q] += float(r["nco_rate"]) * loans
        panel_den[q] += loans

    qs_chg = sorted(q for q in panel_den if q in fed_chg)
    panel_ann_nco = np.array([400.0 * panel_num[q] / panel_den[q] for q in qs_chg], dtype=np.float64)
    fed_ann_nco = np.array([fed_chg[q] for q in qs_chg], dtype=np.float64)
    fed_chargeoff_check = {
        "n_quarters": len(qs_chg),
        "corr": round(float(np.corrcoef(panel_ann_nco, fed_ann_nco)[0, 1]), 6),
        "mean_panel_ann_nco_pct": round(float(np.mean(panel_ann_nco)), 4),
        "mean_fed_chgallsa_pct": round(float(np.mean(fed_ann_nco)), 4),
        "mean_abs_diff_pp": round(float(np.mean(np.abs(panel_ann_nco - fed_ann_nco))), 4),
    }

    return {
        "fred_vs_fed_historic": fred_checks,
        "fdic_panel_vs_fed_chgallsa": fed_chargeoff_check,
    }


def build_bank_panel(hist_macro: dict[str, dict[str, float]]) -> dict:
    """
    Convert FDIC YTD flows to standalone quarterly flows, cross-validate against
    NTLNLSQ, filter YTD mismatches (> $2k), M&A structural breaks (> 50% q/q
    in current OR lag quarter), extreme rate outliers, and low-loan (<10%) rows,
    and emit clean panel + 2025 Q4 snapshot.
    """
    raw_obj = json.loads((RAW_DIR / "fdic_top100_panel_2006_2025.json").read_text(encoding="utf-8"))
    records = raw_obj["records"]

    # Organize by cert -> repdte
    by_cert: dict[int, dict[str, dict]] = {}
    for rec in records:
        cert = int(rec["CERT"])
        repdte = str(rec["REPDTE"])
        by_cert.setdefault(cert, {})[repdte] = rec

    ytd_matches = 0
    ytd_compared = 0
    ytd_max_abs_diff = 0.0
    ytd_mismatch_filtered = 0
    ma_filtered = 0
    ma_lag_filtered = 0
    low_loan_share_filtered = 0
    missing_flow_filtered = 0

    quarterly_by_cert: dict[int, list[dict]] = {}
    for cert, qmap in sorted(by_cert.items()):
        qlist, st = convert_ytd_to_quarterly(qmap)
        ytd_compared += int(st["ytd_compared"])
        ytd_matches += int(st["ytd_matches"])
        ytd_max_abs_diff = max(ytd_max_abs_diff, float(st["ytd_max_abs_diff"]))
        missing_flow_filtered += int(st["missing_flow_filtered"])
        quarterly_by_cert[cert] = qlist

    # Build lagged panel rows, excluding YTD mismatches (> $2k) and M&A jumps
    # (> 50% q/q) from BOTH current observations and lagged predictors.
    candidate_panel: dict[int, list[dict]] = {}
    snapshots: dict[int, dict] = {}

    for cert, qlist in sorted(quarterly_by_cert.items()):
        qlist.sort(key=lambda r: r["q_idx"])
        # Pre-flag quarters that themselves experienced a >50% balance-sheet jump
        ma_jump_flags = [False] * len(qlist)
        for idx in range(1, len(qlist)):
            cur = qlist[idx]
            prv = qlist[idx - 1]
            if cur["q_idx"] == prv["q_idx"] + 1:
                asset_chg = abs(cur["asset_k"] / prv["asset_k"] - 1.0)
                loan_chg = abs(cur["loans_k"] / prv["loans_k"] - 1.0)
                if asset_chg > 0.50 or loan_chg > 0.50:
                    ma_jump_flags[idx] = True

        valid_rows: list[dict] = []
        for idx in range(1, len(qlist)):
            cur = qlist[idx]
            prv = qlist[idx - 1]
            if cur["q_idx"] != prv["q_idx"] + 1:
                continue
            if cur["quarter"] not in hist_macro:
                continue
            # Exclude YTD-vs-NTLNLSQ discrepancies (> $2k) in current OR lag quarter
            if cur["ytd_mismatch"] or prv["ytd_mismatch"]:
                ytd_mismatch_filtered += 1
                continue
            # Exclude M&A structural breaks (>50% q/q jump) in current OR lag quarter
            if ma_jump_flags[idx]:
                ma_filtered += 1
                continue
            if ma_jump_flags[idx - 1]:
                ma_lag_filtered += 1
                continue
            # Filter Call Report restatement outliers (quarterly NCO > 10% or < -2%, |PPNR| > 5%)
            if not (-0.02 <= cur["nco_rate"] <= 0.10 and -0.02 <= prv["nco_rate"] <= 0.10):
                ma_filtered += 1
                continue
            if not (-0.05 <= cur["ppnr_rate"] <= 0.05 and -0.05 <= prv["ppnr_rate"] <= 0.05):
                ma_filtered += 1
                continue
            # Require meaningful commercial lending book (loans/assets >= 10%) in current & lag
            if cur["loans_k"] / cur["asset_k"] < 0.10 or prv["loans_k"] / prv["asset_k"] < 0.10:
                low_loan_share_filtered += 1
                continue

            m = hist_macro[cur["quarter"]]
            valid_rows.append(
                {
                    "cert": cert,
                    "name": cur["name"],
                    "quarter": cur["quarter"],
                    "q_idx": cur["q_idx"],
                    "nco_rate": cur["nco_rate"],
                    "nco_lag1": prv["nco_rate"],
                    "ppnr_rate": cur["ppnr_rate"],
                    "ppnr_lag1": prv["ppnr_rate"],
                    "unemp_rate": m["unemp_rate"],
                    "real_gdp_growth": m["real_gdp_growth"],
                    "bbb_spread": m["bbb_spread"],
                    "yield_slope": m["yield_slope"],
                    "hpi_yoy": m["hpi_yoy"],
                    "asset_k": cur["asset_k"],
                    "loans_k": cur["loans_k"],
                }
            )

        # Check 2025 Q4 snapshot eligibility
        snap_indices = [i for i, r in enumerate(qlist) if r["repdte"] == "20251231"]
        if (
            len(valid_rows) >= 20
            and snap_indices
            and qlist[snap_indices[0]]["rwa_k"] is not None
            and qlist[snap_indices[0]]["rwa_k"] > 0
            and qlist[snap_indices[0]]["cet1_pct"] is not None
            and 4.0 <= qlist[snap_indices[0]]["cet1_pct"] <= 40.0
            and qlist[snap_indices[0]]["loans_k"] / qlist[snap_indices[0]]["asset_k"] >= 0.10
        ):
            snap_idx = snap_indices[0]
            snap = dict(qlist[snap_idx])
            snap["ma_jump"] = ma_jump_flags[snap_idx]
            candidate_panel[cert] = valid_rows
            snapshots[cert] = snap

    # Sort selected banks descending by 2025 Q4 total assets (largest US banks first)
    selected_certs = sorted(
        snapshots.keys(),
        key=lambda c: (-snapshots[c]["asset_k"], c),
    )

    # Assign contiguous bank_id (0..N_b-1) and time_id (0..N_t-1)
    all_quarters = sorted(
        {r["quarter"] for c in selected_certs for r in candidate_panel[c]},
        key=quarter_to_idx,
    )
    q_to_tid = {q: idx for idx, q in enumerate(all_quarters)}

    panel_rows: list[dict] = []
    snapshot_rows: list[dict] = []
    for bank_id, cert in enumerate(selected_certs):
        snap = snapshots[cert]
        rows = candidate_panel[cert]
        for r in rows:
            panel_rows.append(
                {
                    "bank_id": bank_id,
                    "time_id": q_to_tid[r["quarter"]],
                    "cert": cert,
                    "name": snap["name"],
                    "quarter": r["quarter"],
                    "nco_rate": f"{r['nco_rate']:.10f}",
                    "nco_lag1": f"{r['nco_lag1']:.10f}",
                    "ppnr_rate": f"{r['ppnr_rate']:.10f}",
                    "ppnr_lag1": f"{r['ppnr_lag1']:.10f}",
                    "unemp_rate": f"{r['unemp_rate']:.6f}",
                    "real_gdp_growth": f"{r['real_gdp_growth']:.6f}",
                    "bbb_spread": f"{r['bbb_spread']:.6f}",
                    "yield_slope": f"{r['yield_slope']:.6f}",
                    "hpi_yoy": f"{r['hpi_yoy']:.6f}",
                    "asset_k": f"{r['asset_k']:.2f}",
                    "loans_k": f"{r['loans_k']:.2f}",
                }
            )
        # Use 2025 Q4 NCO/PPNR rate unless 2025 Q4 had M&A jump, YTD mismatch, or outlier
        last_valid = rows[-1]
        clean_snap = not snap["ytd_mismatch"] and not snap["ma_jump"]
        nco_0 = (
            max(0.0, snap["nco_rate"])
            if (clean_snap and -0.02 <= snap["nco_rate"] <= 0.10)
            else max(0.0, last_valid["nco_rate"])
        )
        ppnr_0 = (
            snap["ppnr_rate"]
            if (clean_snap and -0.05 <= snap["ppnr_rate"] <= 0.05)
            else last_valid["ppnr_rate"]
        )
        cet1_dec = snap["cet1_pct"] / 100.0
        snapshot_rows.append(
            {
                "bank_id": bank_id,
                "cert": cert,
                "name": snap["name"],
                "repdte": snap["repdte"],
                "n_obs": len(rows),
                "asset_k": f"{snap['asset_k']:.2f}",
                "loans_k": f"{snap['loans_k']:.2f}",
                "rwa_k": f"{snap['rwa_k']:.2f}",
                "cet1_ratio": f"{cet1_dec:.8f}",
                "cet1_capital_k": f"{cet1_dec * snap['rwa_k']:.2f}",
                "nco_rate_0": f"{nco_0:.10f}",
                "ppnr_rate_0": f"{ppnr_0:.10f}",
            }
        )

    # Write bank_panel.csv
    panel_csv = DATA_DIR / "bank_panel.csv"
    with panel_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(panel_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(panel_rows)

    # Write bank_snapshot_2025q4.csv
    snap_csv = DATA_DIR / "bank_snapshot_2025q4.csv"
    with snap_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(snapshot_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(snapshot_rows)

    ext_xval = cross_validate_external_series(hist_macro, panel_rows)

    summary = {
        "n_banks": len(selected_certs),
        "n_quarters": len(all_quarters),
        "n_panel_obs": len(panel_rows),
        "panel_start_quarter": all_quarters[0],
        "panel_end_quarter": all_quarters[-1],
        "total_2025q4_assets_bn": round(sum(snapshots[c]["asset_k"] for c in selected_certs) / 1e6, 2),
        "total_2025q4_loans_bn": round(sum(snapshots[c]["loans_k"] for c in selected_certs) / 1e6, 2),
        "total_2025q4_rwa_bn": round(sum(snapshots[c]["rwa_k"] for c in selected_certs) / 1e6, 2),
        "rwa_weighted_2025q4_cet1_pct": round(
            sum(snapshots[c]["cet1_pct"] * snapshots[c]["rwa_k"] for c in selected_certs)
            / sum(snapshots[c]["rwa_k"] for c in selected_certs),
            4,
        ),
        "ytd_vs_ntlnlsq_compared": ytd_compared,
        "ytd_vs_ntlnlsq_exact_within_2k": ytd_matches,
        "ytd_vs_ntlnlsq_match_pct": round(100.0 * ytd_matches / max(ytd_compared, 1), 3),
        "ytd_mismatch_obs_filtered": ytd_mismatch_filtered,
        "ma_and_outlier_obs_filtered": ma_filtered,
        "ma_lag_obs_filtered": ma_lag_filtered,
        "low_loan_share_obs_filtered": low_loan_share_filtered,
        "missing_flow_obs_filtered": missing_flow_filtered,
        "external_cross_validation": ext_xval,
    }
    return summary


def build_derived_and_manifest(sources: dict[str, str]) -> None:
    hist_macro, scen_out, var_params = build_macro_tables()

    scen_csv = DATA_DIR / "macro_scenarios_2026.csv"
    with scen_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scen_out[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(scen_out)

    var_json = DATA_DIR / "macro_var_params.json"
    var_json.write_text(json.dumps(var_params, indent=2) + "\n", encoding="utf-8")

    panel_summary = build_bank_panel(hist_macro)
    summary_json = DATA_DIR / "panel_summary.json"
    summary_json.write_text(json.dumps(panel_summary, indent=2) + "\n", encoding="utf-8")

    derived_files = [
        "data/bank_panel.csv",
        "data/bank_snapshot_2025q4.csv",
        "data/macro_scenarios_2026.csv",
        "data/macro_var_params.json",
        "data/panel_summary.json",
    ]

    entries = []
    for rel in sorted(sources.keys()):
        p = ROOT / rel
        entries.append(
            {
                "path": rel,
                "kind": "raw_primary",
                "source_url": sources[rel],
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )
    for rel in derived_files:
        p = ROOT / rel
        entries.append(
            {
                "path": rel,
                "kind": "derived_deterministic",
                "source_url": "derived via scripts/fetch_data.py",
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": (
            "Immutable SHA-256 manifest for deluair/stressbank-silicon primary public "
            "data (Federal Reserve 2026 Final DFAST Scenarios, FDIC BankFind Call Report "
            "quarterly panel 2006Q1-2025Q4, Federal Reserve Charge-Off Release, and FRED)."
        ),
        "panel_summary": panel_summary,
        "files": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {MANIFEST_PATH} pinning {len(entries)} files.")
    print(json.dumps(panel_summary, indent=2))


def verify_manifest(manifest_path: Path = MANIFEST_PATH) -> int:
    """
    Strict read-only SHA-256 verification. Fails closed on missing/malformed
    manifest, incomplete or duplicate file coverage, or any byte/hash mismatch.
    """
    if not manifest_path.exists():
        print(f"FAIL: missing manifest {manifest_path}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: malformed manifest {manifest_path}: {exc}", file=sys.stderr)
        return 1

    files = manifest.get("files")
    if not isinstance(files, list) or len(files) == 0:
        print("FAIL: manifest 'files' list is missing or empty", file=sys.stderr)
        return 1

    seen_paths: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            print("FAIL: malformed manifest entry", file=sys.stderr)
            return 1
        rel = entry.get("path")
        exp_sha = entry.get("sha256")
        exp_bytes = entry.get("bytes")
        if not rel or not exp_sha or not isinstance(exp_bytes, int):
            print(f"FAIL: incomplete manifest entry: {entry}", file=sys.stderr)
            return 1
        if rel in seen_paths:
            print(f"FAIL: duplicate manifest entry: {rel}", file=sys.stderr)
            return 1
        seen_paths.add(rel)
        p = ROOT / rel
        if not p.is_file():
            print(f"FAIL: missing pinned file {rel}", file=sys.stderr)
            return 1
        got_bytes = p.stat().st_size
        if got_bytes != exp_bytes:
            print(f"FAIL: byte size mismatch for {rel}: expected {exp_bytes}, got {got_bytes}", file=sys.stderr)
            return 1
        got_sha = sha256_file(p)
        if got_sha != exp_sha:
            print(f"FAIL: SHA-256 mismatch for {rel}: expected {exp_sha}, got {got_sha}", file=sys.stderr)
            return 1

    if seen_paths != EXPECTED_ALL_FILES:
        missing = sorted(EXPECTED_ALL_FILES - seen_paths)
        extra = sorted(seen_paths - EXPECTED_ALL_FILES)
        print(f"FAIL: manifest coverage mismatch (missing={missing}, extra={extra})", file=sys.stderr)
        return 1

    # Verify external cross-validation metrics recorded in panel_summary.json
    ps = json.loads((DATA_DIR / "panel_summary.json").read_text(encoding="utf-8"))
    xval = ps.get("external_cross_validation", {})
    fred = xval.get("fred_vs_fed_historic", {})
    chg = xval.get("fdic_panel_vs_fed_chgallsa", {})
    if (
        fred.get("UNRATE", {}).get("corr", 0.0) < 0.999
        or fred.get("DGS3MO", {}).get("corr", 0.0) < 0.999
        or fred.get("DGS10", {}).get("corr", 0.0) < 0.99
        or fred.get("GDPC1_growth", {}).get("corr", 0.0) < 0.99
        or chg.get("corr", 0.0) < 0.95
    ):
        print(f"FAIL: external FRED/Fed Charge-Off cross-validation out of range: {xval}", file=sys.stderr)
        return 1

    print(
        f"PASS: manifest verified ({len(files)}/16 exact pinned primary + derived files, "
        f"all SHA-256 match; FRED UNRATE r={fred['UNRATE']['corr']}, "
        f"Fed Charge-Off r={chg['corr']})"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch or verify stressbank-silicon primary data.")
    ap.add_argument("--download", action="store_true", help="Download raw primary data and rebuild derived tables & manifest.")
    ap.add_argument("--rebuild-derived", action="store_true", help="Deterministically rebuild derived tables & manifest from existing raw files.")
    ap.add_argument("--verify", action="store_true", help="Strict read-only verification against data/manifest.json (default).")
    args = ap.parse_args()

    if args.download:
        sources = download_all()
        build_derived_and_manifest(sources)
        return verify_manifest()
    if args.rebuild_derived:
        build_derived_and_manifest(default_raw_sources())
        return verify_manifest()
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
