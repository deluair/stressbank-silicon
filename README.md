<p align="center">
  <img src="assets/header.jpg" alt="stressbank-silicon: Raw Apple Silicon ARM64+NEON Macro Bank Stress-Testing Engine" width="100%">
</p>

# stressbank-silicon

**Standalone Apple Silicon ARM64+NEON Mach-O engine for public-data macro bank stress testing: bank fixed-effects satellite panel regressions (`NCO_rate`, `PPNR_rate`) with Bank-Clustered and Driscoll-Kraay robust standard errors, dynamic 9-quarter Federal Reserve 2026 DFAST scenario projections, contemporaneous aggregate capital bridges, and correlated Monte Carlo macro stress fans.**

A standalone Python-to-ARM64 compiler ([`compiler/emit_stressbank.py`](compiler/emit_stressbank.py)) emits a **16,768-byte** single-page Apple Silicon Mach-O executable ([`dist/stressbank_arm64`](dist/stressbank_arm64)) with **zero imported libc/libm symbols** (`nm -u` empty, `rc=0`; macOS `dyld` requires an `LC_LOAD_DYLIB` entry for `/usr/lib/libSystem.B.dylib` for a launchable Mach-O, while zero external symbols are imported or called), **628 NEON `.2d` FP64 arithmetic opcodes** (`781` total `.2d` ops, `175` `.16b` ops), custom IEEE-754 transcendental kernels (`vec_log` `< 2.1e-16` max rel err including subnormals down to `5e-324`; `vec_cos`/`vec_sin` `< 6.7e-16` max abs err over `[-2^19, +2^19]`), and direct Darwin `svc #0x80` syscalls.

> **Critical Regulatory Boundary:** `stressbank-silicon` is an **independent public-data research stress-testing engine** estimated on public FDIC Call Report filings (`2006 Q2–2025 Q4`) and official public Federal Reserve 2026 DFAST macro scenarios. It does **NOT** replicate the Federal Reserve's confidential FR Y-14 loan-level models, Global Market Shock (GMS) trading/counterparty modules, or supervisory DFAST outcomes.

---

## Benchmarks & Empirical 2026 DFAST Findings

<p align="center">
  <img src="assets/stressbank_benchmark.png" alt="stressbank-silicon 25,000-MC Stress Fan Benchmarks and 2026 DFAST Severely Adverse Projections" width="100%">
</p>

### 1. Interleaved Fair Performance Benchmarks (Apple M5 Max, Single Core)

All three compiled binaries execute the **exact same algorithm, memory layout, and strict IEEE-754 arithmetic** (`clang -O3 -mcpu=native`, **NO `-ffast-math`**) with zero baseline handicaps: identical Structure-of-Arrays I/O (`STB1` → `STBO`), identical private-copy TOCTOU-free input reads and deferred `ftruncate`, identical `0x7FF` input + post-compute output finiteness guards, identical precomputed `1/RWA`, `cap0`, `1/total_rwa`, and `1/n_banks` inside the exact same `CNTVCT_EL0` timer boundaries, identical Stage 1 saved bank means + 12-register symmetric upper-triangle `G[6×6]` accumulation, and identical Stage 3 L1-packed 80B/bank `BankHot` + 32B/bank `McAccHot`, 2-scenario zero-waste 54-pair 2-way Estrin `vec_log`/`vec_sincos` Box-Muller, 2-wide NEON 5×5 Cholesky AR(1), factored `prov_rate` + deferred `inv_rwa`/`loans`/`asset` 9Q bridge, and register-pinned `syscap[0..8]` in `stressbank_c_simd`. All four engines (including Python) are measured live on Apple M5 Max as the **median of 7 interleaved rounds** after warmup (source: [`data/benchmark_results.json`](data/benchmark_results.json)):

#### Workload A: Real 94-Bank FDIC Panel + 1,000-MC Stress Fan (`6,919` panel obs + `847,692` bank-quarter projections)

| Engine | Implementation | Binary Size | Live `CNTFRQ_EL0` | Median Compute (ms) | Throughput (M B-Q/s) | Fair-C / ARM64 Ratio |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`dist/stressbank_arm64`** | **Raw Python-emitted AArch64+NEON (0 imported symbols)** | **16,768 B** | **24,000,000 Hz** | **0.817 ms** | **1,037.62 M/s** | **1.000× (baseline)** |
| `baselines/c/stressbank_c_simd` | Fair NEON-C (`clang -O3 -mcpu=native`, strict IEEE-754) | 50,720 B | 1,000,000,000 Hz | **0.788 ms** | **1,075.24 M/s** | **0.965× (`1.04×` faster in C)** |
| `baselines/c/stressbank_c` | Fair Scalar-C (`clang -O3 -fno-tree-vectorize -fno-slp-vectorize`) | 50,816 B | 1,000,000,000 Hz | 1.984 ms | 427.29 M/s | **2.428× (`arm64` faster)** |
| `python/stressbank_oracle.py` | Independent NumPy Reference Oracle | — | `perf_counter_ns` | 102.355 ms | 8.28 M/s | **125.288× (`arm64` faster)** |

#### Workload B: Large-Scale Stress Fan (`94` banks × `25,000` MC scenarios = `21,151,692` bank-quarter projections, 7 interleaved rounds each)

| Engine | Median Compute (ms) | Stage 1 FE+SE (ms) | Stage 3 MC Fan (ms) | Throughput (M B-Q/s) | Fair-C / ARM64 Ratio | MC CET1 Parity (`max_abs` / `max_rel`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dist/stressbank_arm64`** | **18.889 ms** | **0.059 ms** | **18.829 ms** | **1,119.80 M/s** | **1.000×** | — |
| `baselines/c/stressbank_c_simd` | **18.527 ms** | **0.049 ms** | **18.474 ms** | **1,141.65 M/s** | **0.981× (`1.02×` faster in C)** | **`0.0` / `0.0`** (exact 0-ULP; all STBO `< 1.50e-14` rel) |
| `baselines/c/stressbank_c` | 47.408 ms | 0.100 ms | 47.304 ms | 446.17 M/s | **2.510× (`arm64` faster)** | `5.55e-17` |
| `python/stressbank_oracle.py` | 2,506.213 ms | — | — | 8.44 M/s | **132.683× (`arm64` faster)** | `1.67e-16` |

> **Fair-C Scientific Integrity Audit Note (Why the Ratio Moved from `1.15×` → `0.981×`):** An earlier version of `baselines/c/stressbank_c_simd.c` had six algorithmic/layout handicaps relative to `dist/stressbank_arm64`: (1) serial 1-way Horner instead of 2-way Estrin in `vec_log`/`vec_sincos`; (2) a 1-scenario MC loop wasting half a NEON lane on Pair 2 every quarter (36 vs 27 Box-Muller calls per 2 scenarios) with scalar Cholesky AR(1); (3) 13 non-`restrict` SoA bank/accumulator streams instead of L1-packed 80B/bank `BankHot` + 32B/bank `McAccHot`; (4) unfactored per-quarter `cap * inv_rwa` and 4-op `prov_q` instead of factored `prov_rate` + `vfmsq_f64` + deferred `inv_rwa`/`loans`/`asset`; (5) NEON register spills on `syscap[0..8]` vs register-pinned 2-scenario `syscap[0..8]`; and (6) Stage 1 Pass 1B recomputing bank means and accumulating all 36 `G` entries instead of saved means + 12-register symmetric upper-triangle accumulation. Removing those six handicaps under strict IEEE-754 `-O3 -mcpu=native` (no `-ffast-math`) yields exact `0.0` MC CET1 parity with `dist/stressbank_arm64` and flips the live M5 Max ratio from `1.15×` to **`0.981×`** (`0.965×` on 1k MC) — virtual parity with a slight ~2% edge to Clang/LLVM scheduling.

> **Apple Silicon Timer Accounting (`CNTFRQ_EL0`):** Binaries linked with macOS 15+ SDK (`clang`) read ARMv8.6 Enhanced Counter `1,000,000,000 Hz` ticks from `CNTVCT_EL0`, whereas macOS 14 SDK Mach-Os (`dist/stressbank_arm64`) read `24,000,000 Hz`. Every binary writes its own live `CNTFRQ_EL0` into the `STBO` header, and benchmark conversion uses overflow-safe integer arithmetic `(ticks // f) * 1e9 + ((ticks % f) * 1e9) // f`.

---

### 2. Primary-Source Panel, YTD Conversion & External Cross-Validation

All 16 raw and derived files are cryptographically pinned via SHA-256 in [`data/manifest.json`](data/manifest.json) (enforcing exact 16-file set coverage, zero duplicates, zero mock data):
- **FDIC BankFind Financial API (`2006 Q1–2025 Q4`):** Quarterly Call Reports for the **94 largest US commercial banks** with valid 2025 Q4 balance sheets and `>= 20` clean panel quarters (`$20.68T` assets, `$10.35T` gross loans, `$12.88T` RWA, `13.88%` RWA-weighted starting CET1; **`6,919`** clean bank-quarter observations across `79` consecutive quarters `2006 Q2–2025 Q4`).
- **Strict YTD-to-Quarterly Flow Conversion & M&A/Restatement Filtering:** FDIC Call Report income-statement items (`INTINC`, `EINTEXP`, `NONII`, `NONIX`, `NTLNLS`; `ELNATR` is retained in raw archival records only) are reported as **Year-to-Date (YTD) cumulative flows**. `convert_ytd_to_quarterly` in [`scripts/fetch_data.py`](scripts/fetch_data.py) converts YTD flows to standalone quarters (`Q1 = YTD1`, `Q2 = YTD2 - YTD1`, `Q3 = YTD3 - YTD2`, `Q4 = YTD4 - YTD3`, requiring consecutive same-year prior-quarter observations) and cross-checks YTD-differenced `NTLNLS` against FDIC's quarterly `NTLNLSQ` field (`98.683%` exact match within `$2k` across `7,668` bank-quarters). Observations are strictly filtered for both current and lagged cleanliness: **`302`** missing-flow records, **`197`** YTD-vs-`NTLNLSQ` mismatch (`> $2k`) current/lag pairs (eliminating merger-restatement artifacts such as Citibank 2011 Q3/Q4), **`131`** current M&A balance-sheet jump (`> 50% q/q`) or rate-outlier records, **`63`** lag quarters originating from `> 50%` balance-sheet jumps, and **`159`** low-loan-share (`< 10%` loans/assets) records are excluded.
- **Federal Reserve 2026 Final DFAST Scenarios & Substantive External Cross-Validation:** Official `2026_Final_Historic_Domestic.csv`, `2026_Final_Supervisory_Baseline_Domestic.csv`, `2026_Final_Supervisory_Severely_Adverse_Domestic.csv` (peak Severely Adverse unemployment `10.0%`, trough Real GDP `-5.4%`, peak BBB–10Y spread `5.7%`, trough 4Q HPI growth `-18.6%`), and `public_results_DFAST_2026.csv`. Every pinned external series is substantively cross-checked in [`scripts/fetch_data.py`](scripts/fetch_data.py) and `panel_summary.json`:
  - **FRED vs Fed Historic (`2006 Q1–2025 Q4`, `n=80`):** `UNRATE` `r = 0.9999` (`MAD = 0.025 pp`), `DGS3MO` `r = 0.9998` (`MAD = 0.066 pp`), `GDPC1` annualized QoQ growth `r = 0.9994` (`MAD = 0.093 pp`), `DGS10` `r = 0.9967` (`MAD = 0.082 pp`), and `BAMLC0A4CBBB` ICE BofA BBB OAS vs Fed BBB–10Y spread (`2023 Q4–2025 Q4`, `n=9`) `r = 0.9391` (`mean 1.13% vs 1.24%`).
  - **FDIC 94-Bank Panel vs Fed Commercial Bank Charge-Off Release (`fed_chgallsa.htm`, `2006 Q2–2025 Q4`, `n=79`):** Loan-weighted annualized panel NCO rate correlates **`r = 0.9761`** with the Federal Reserve's official `TOTAL` all-commercial-banks charge-off rate (`mean 0.81% vs 0.84%`, `MAD = 0.10 pp`).

---

### 3. Satellite Panel Regression Estimates (`dist/stressbank_arm64` Verified Directly vs `statsmodels.OLS` + Independent DK-4 to `< 4e-15`)

Estimated via within-bank fixed effects on all `94` banks (`6,919` clean obs, `2006 Q2–2025 Q4`). Both **Bank-Clustered** and **Driscoll-Kraay (1998) Lag-4** standard errors are computed directly inside `dist/stressbank_arm64` and verified directly against `statsmodels.OLS` (`nco_theta` max diff `3.77e-15`, `ppnr_theta` `6.11e-16`, `nco_se_bank` `7.36e-16`, `ppnr_se_bank` `4.02e-16`) and an independent FWL Bartlett-kernel Lag-4 DK implementation (`nco_se_dk` `1.65e-15`, `ppnr_se_dk` `6.52e-16`):

| Regressor (Quarterly Rate Equation) | `NCO_rate` Coef | `NCO` SE (Bank) | `NCO` SE (DK-4) | `NCO` DK/Bank | `PPNR_rate` Coef | `PPNR` SE (Bank) | `PPNR` SE (DK-4) | `PPNR` DK/Bank |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lagged Dependent (`y_{i,t-1}`) | `+0.509671` | `0.080119` (`t=6.36`) | `0.071650` (`t=7.11`) | `0.89×` | `+0.439438` | `0.080965` (`t=5.43`) | `0.080193` (`t=5.48`) | `0.99×` |
| Unemployment Rate (`%`) | `+1.045e-4` | `3.064e-5` (`t=3.41`) | `5.856e-5` (`t=1.78`) | `1.91×` | `-2.371e-6` | `1.805e-5` (`t=-0.13`) | `2.540e-5` (`t=-0.09`) | `1.41×` |
| Real GDP Growth (ann. `%`) | `+3.797e-6` | `4.060e-6` (`t=0.94`) | `8.411e-6` (`t=0.45`) | `2.07×` | `+3.205e-6` | `5.158e-6` (`t=0.62`) | `3.597e-6` (`t=0.89`) | `0.70×` |
| BBB–10Y Corporate Spread (`%`) | `+1.209e-4` | `3.983e-5` (`t=3.04`) | `7.078e-5` (`t=1.71`) | `1.78×` | `-2.000e-4` | `7.524e-5` (`t=-2.66`) | `8.058e-5` (`t=-2.48`) | `1.07×` |
| 10Y–3M Treasury Slope (`%`) | `+4.814e-5` | `2.435e-5` (`t=1.98`) | `7.968e-5` (`t=0.60`) | `3.27×` | `+5.330e-5` | `3.015e-5` (`t=1.77`) | `4.101e-5` (`t=1.30`) | `1.36×` |
| 4-Quarter HPI Growth (`%`) | `-4.049e-5` | `6.843e-6` (`t=-5.92`) | `1.264e-5` (`t=-3.20`) | `1.85×` | `-1.910e-5` | `8.445e-6` (`t=-2.26`) | `8.446e-6` (`t=-2.26`) | `1.00×` |
| **Within-$R^2$** | **`0.4179`** | — | — | — | **`0.1858`** | — | — | — |

Bank-clustered SEs assume cross-bank independence; **Driscoll-Kraay Lag-4 SEs** account for common quarterly macro shocks and serial correlation up to lag 4. On `NCO_rate`, DK-4 SEs are **`1.78×–3.27×`** wider than bank-clustered SEs across all five aggregate macro regressors, whereas on `PPNR_rate` they range from **`0.70×`** (`real_gdp_growth`, where negative lag autocovariance offsets contemporaneous clustering) and **`1.00×`** (`hpi_yoy`) up to **`1.41×`** (`unemp_rate`).

---

### 4. Dynamic 9-Quarter Capital Bridge & Side-by-Side Comparison with Fed DFAST 2026

Under the 9-quarter (`2026 Q1–2028 Q1`) capital bridge (`τ = 21%` asymmetric tax shield on positive pre-tax income, `λ_res = 4.0` quarters of forward CECL reserve build on rising `NCO_rate`, constant 2025 Q4 RWA/loans/assets, zero common-dividend payout):

| Metric (9-Quarter Horizon: 2026 Q1–2028 Q1) | `stressbank-silicon` Baseline (94 Call Report Banks) | `stressbank-silicon` Sev. Adverse (94 Call Report Banks) | Published Fed DFAST 2026 Sev. Adverse (32 BHCs, Reference Only) |
| :--- | ---: | ---: | ---: |
| Starting RWA-Weighted CET1 (`2025 Q4`, `q=0`) | `13.88%` (`13.8784%`) | `13.88%` (`13.8784%`) | `12.80%` |
| **Contemporaneous Aggregate Min Projected CET1 (`min_{q=1..9} ΣCap / ΣRWA`)** | **`14.35%`** (`0.0 bps` decline) | **`14.06%`** (`0.0 bps` decline incl. inception) | `11.20%` (`-160.0 bps`) |
| Contemporaneous Aggregate Ending CET1 (`2028 Q1`, `q=9`) | `18.16%` | `15.07%` | — |
| RWA-Weighted Avg of Individual Bank Troughs (`Σ RWA_i · min_q CET1_i / Σ RWA`) | `13.88%` | `13.65%` (`-22.4 bps` vs start) | — |
| 9-Quarter Cumulative Credit Losses (`NCO`) | `$153.53B` (`1.48%` of loans) | **`$402.55B`** (`3.89%` of loans, **`2.62×`** Base) | `$624.90B` (`6.90%` of loans) |
| 9-Quarter Cumulative PPNR | `$864.30B` | **`$742.60B`** (`-$121.70B` vs Base) | `$719.00B` |
| Share of Banks Breaching `4.5%` / `7.0%` CET1 | `0.00%` / `0.00%` | `0.00%` / `0.00%` (`57 / 94` draw down) | `0.00%` (`0/32`) / **`3.125%`** (`1/32`: First Citizens at `6.7%`) |

- **Contemporaneous Aggregate Path (`2025 Q4 → 2028 Q1`) vs Bank-Level Stress:** Because large money-center banks retain positive after-tax PPNR even in Q1 of the Severely Adverse scenario, the **contemporaneous aggregate CET1 path** rises monotonically from `13.88%` (`q=0`) → **`14.06%`** (`q=1` projected minimum) → `15.07%` (`q=9`), yielding **`0.0 bps`** aggregate drawdown including inception. By contrast, `57` of `94` individual banks experience positive capital drawdowns across different quarters, producing an RWA-weighted average of individual bank troughs of **`13.65%`** (`-22.4 bps`).
- **1,000-Scenario Correlated Monte Carlo Fan (around 2026 Baseline via clipped `[0, 0.95]` 2006–2025 AR(1) Cholesky shocks):** 9-quarter system credit losses span **`$105.56B`** (`p05`) → **`$157.04B`** (`p50`) → **`$214.75B`** (`p95`) → **`$238.06B`** (`p99`), placing the public Severely Adverse projection (`$402.55B`) well above the Gaussian MC `p99` tail; contemporaneous aggregate projected min CET1 spans **`14.23%`** (`p01`) → **`14.35%`** (`p50`) → **`14.41%`** (`p99`).
- **Top 8 Most-Stressed Commercial Banks under 2026 Severely Adverse (strictly sorted by SCB proxy, zero omissions):** Flagstar Bank NA (`12.83% → 8.27%`, SCB proxy `4.57 pp`), SoFi Bank NA (`16.44% → 13.12%`, `3.32 pp`), United Community Bank (`12.34% → 9.16%`, `3.17 pp`), TriState Capital Bank (`17.94% → 14.85%`, `3.09 pp`), First Horizon Bank (`10.98% → 8.87%`, `2.11 pp`), EverBank NA (`12.37% → 10.36%`, `2.01 pp`), Banc of California (`13.15% → 11.42%`, `1.74 pp`), and Santander Bank NA (`20.74% → 19.01%`, `1.73 pp`).

---

## Architecture, Math Probe & Hardened Binary Guarantees

- **Binary Footprint:** `16,768 B` (`14,348 B` machine code across `3,587` AArch64 insns + `928 B` 16-byte splatted `__const` pool; SHA-256 `d033a642fd1decb432e1fa31558e691bc1ca7869dba25a75ccb76fba3708d8d1`).
- **Zero Imported Symbols (`nm -u` empty, `rc=0`):** Mach-O declares macOS `dyld`-required `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib`, imports zero symbols, passes `codesign -vvv`, and passes operand-aware `otool -tvj` audit (`628` NEON `.2d` FP64 arithmetic ops, `781` total `.2d` ops, `175` `.16b` ops, `0` `x18` touches, `0` invalid/UDF insns, `0` unintended `sp`/`xzr`/`wzr` operands).
- **Shipped Zero-Libm Math Accuracy (`STBM` Probe, 1,001 points spanning subnormals `5e-324` to `1e300` and `x ∈ [-524288, +524288]`):**
  - `vec_log(u)`: branchless `2^54` subnormal normalization + IEEE-754 bit extraction + 2-way Estrin degree-19 odd poly → **`2.07e-16`** max rel error vs 60-digit `Decimal.ln()` (`vec_log(5e-324) = -744.4400719213812`).
  - `vec_cos(x)` & `vec_sin(x)`: 3-part Cody-Waite `π/2` reduction + 2-way Estrin degree-15/16 Taylor + branchless quadrant sign XOR → **`6.70e-16`** / **`6.66e-16`** max abs error over `[-2^19, +2^19]`; `|x| > 2^19` rejected with exact exit code `6`.
- **Deterministic Exit Codes (tested identically on all 3 binaries):**
  - `0`: Success
  - `1`: Bad CLI arguments (`argc != 3`)
  - `2`: Input file `open` / `fstat64` / private-copy `read` error
  - `3`: Input == output aliasing detected via `(st_dev, st_ino)` on the **opened `out_fd`** (opened `O_RDWR | O_CREAT`, **NO `O_TRUNC`**) **before** any `ftruncate` — tested on direct, symlink, and hard-link aliases; input stays 100% intact
  - `4`: Invalid header, unknown magic/version/flags, bad bounds, or overflow-checked file size mismatch
  - `5`: Non-finite IEEE-754 double (`NaN`, `+Inf`, `-Inf` caught via exponent mask `0x7FF`) in **either** input **or** post-compute output (before `ftruncate`/write, leaving any pre-existing output file untouched)
  - `6`: Domain violation (`tax_rate`, `reserve_build_k`, CET1 thresholds, `phi_macro`, balance-sheet positivity, uint64 wraparound-safe bank partition check, `obs_time_id`, `|x| > 2^19` in `STBM`, or singular/non-PD scaled-pivot Cholesky matrix — pre-existing output file untouched)
  - `7`: Output file `open` / `fstat64` / `ftruncate` / `write` or anonymous staging/scratch `mmap` error

---

## Quick Start & Local Verification

```bash
# Run all 6 hardened gates (exact 16-file manifest SHA-256 verify, compile &
# operand-aware otool audit, fair C baselines, pytest suite across all 3
# binaries, benchmark SHA pinning, and zero-exemption public hygiene audit):
bash scripts/verify.sh

# Re-run 7-rep interleaved 1,000-MC & 25,000-MC benchmarks and regenerate charts:
.venv/bin/python benchmarks/run_benchmarks.py
.venv/bin/python scripts/make_charts.py

# Verify immutable primary data manifest (read-only default; fails closed):
.venv/bin/python scripts/fetch_data.py --verify
```

---

## Scope, Limitations & Honest Trade-Offs

1. **Public-Data Satellite Model vs Confidential Fed DFAST 2026:** The Federal Reserve's supervisory DFAST models use confidential loan-level FR Y-14Q/M schedules segmented by product (credit cards, CRE, C&I, mortgages, auto), a Bank Holding Company (BHC) Global Market Shock (GMS) and largest-counterparty default module on trading books, AOCI/RWA projection rules, and consolidated BHC scope (32 BHCs including non-bank subsidiaries), while specifying **zero common-stock dividends** (per the Federal Reserve's Fall 2026 Aggregation Models Description, p. 47). Our homogeneous-slope commercial-bank Call Report panel omits loan-level product mix, GMS, and AOCI; we do **not** claim to decompose the gap between our `$402.55B` (`3.89%`) public proxy loss and the Fed's `$624.90B` (`6.90%`) supervisory BHC loss.
2. **Survivorship Bias:** Selecting the top 100 US commercial banks by 2025 Q4 assets excludes institutions that failed, were resolved by the FDIC, or were acquired during `2006–2025` (including 2008–2010 GFC failures and 2023 regional failures), which biases estimated crisis credit-loss sensitivities downward.
3. **Large-Bank Capital Rises & Perverse PPNR HPI Sign:** Under our homogeneous-slope public satellite model with zero dividends, high-PPNR mega-banks actually *increase* CET1 under Severely Adverse (JPMorgan Chase `15.29% → 17.02%`, Bank of America `12.47% → 14.07%`, Wells Fargo `12.81% → 14.47%`), driving the `0.0 bps` contemporaneous aggregate CET1 drawdown. In addition, the reduced-form `PPNR_rate` coefficient on `hpi_yoy` is negative (`-1.91e-5`, `t = -2.26`), meaning falling house prices mechanically lift predicted PPNR in this specification (likely reflecting 2008–2012 mortgage refinancing/margin dynamics or omitted balance-sheet controls).
4. **MC AR(1) Persistence Clipping & Model-Dependent Fan:** Historical macro AR(1) persistence parameters `phi_ar1` are clipped to `[0, 0.95]` (`real_gdp_growth` hits the `0.0` floor; `yield_slope` and `hpi_yoy` hit the `0.95` cap). Because aggregate PPNR exceeds provisions across Gaussian baseline perturbations, the aggregate CET1 fan is narrow (`14.23%–14.41%`) and any tail comparison against Severely Adverse is conditional on this Gaussian AR(1) specification.
5. **Nickell Dynamic-Panel Bias & Constant Balance Sheet:** Within-bank FE OLS on `y_{i,t} = α_i + ρ y_{i,t-1} + X_t' β + ε_{i,t}` incurs finite-$T$ Nickell (1981) downward bias of $O(1/T)$ on $\hat{\rho}$ (`T ≈ 74` quarters here). The capital bridge also holds loans, assets, and RWA fixed at 2025 Q4 levels and models CECL provisioning via a stylized 4-quarter reserve-build rule (`PROV_q = NCO_q + 4 · max(0, ΔNCO_rate) · LOANS`).
6. **Platform & Single-Core Trade-Offs:** Against truly algorithm-matched strict IEEE-754 `clang -O3 -mcpu=native` NEON-C (`baselines/c/stressbank_c_simd.c`), `dist/stressbank_arm64` runs at virtual parity (**`0.981×`** on 25k MC: `18.889 ms` vs `18.527 ms`; Stage 1 `0.059 ms` vs `0.049 ms`, Stage 3 `18.829 ms` vs `18.474 ms`) while keeping a `3×` smaller zero-import Mach-O footprint (`16.8 KB` vs `50.7 KB`) and beating scalar `-O3` C by **`2.51×`** and NumPy by **`132.7×`**. Because `dist/stressbank_arm64` is single-threaded and Apple Silicon macOS (`arm64` Darwin ABI) only, matched C/Rust + NEON intrinsics is strictly preferable whenever multi-core MC parallelization, Linux/`x86_64` portability, or compiler sanitizers are needed.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (stressbank-silicon):** **Parity / Slight LLVM Edge (`0.981×` vs matched Fair NEON-C / LLVM on M5 Max) — Rust / C with explicit NEON intrinsics wins on engineering pragmatism.** Once the six hidden baseline handicaps in `stressbank_c_simd.c` were removed under strict IEEE-754 `-O3 -mcpu=native`, Clang/LLVM slightly edges out raw hand-emitted ARM64 (`18.527 ms` / `1.14B B-Q/s` vs `18.889 ms` / `1.12B B-Q/s`, exact `0.0` MC CET1 parity, `132.7×` vs NumPy). Raw ARM64+NEON remains valuable as a `16,768 B` zero-import standalone binary and microarchitecture proof-of-concept, while Rust/C + NEON intrinsics matches (and edges by ~`2%`) single-core throughput with compile-time safety, `x86_64`/Linux portability, and trivial multi-threading.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched Fair NEON-C / LLVM (`-O3 -mcpu=native`, strict FP) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`DFAST 2026 9Q Capital Bridge + 25k MC Stress Fan, M5 Max`) | `18.889 ms` (`1.000×`, `1.12B B-Q/s`) | **`18.527 ms`** (**`0.981×`**, `1.14B B-Q/s`) | `47.408 ms` (`2.510×`) | `2,506.21 ms` (`132.7×` vs Python NumPy) |
| **Binary Footprint & Imports** | **`16,768 B`**, `628` `.2d` FP64 arith ops (`781` `.2d`, `175` `.16b`), **`0` libc/libm imports** | `50,720 B` (`clang`/LLVM; same backend as `rustc`) | `50,816 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## License

MIT License — see [LICENSE](LICENSE).
