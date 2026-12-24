<p align="center">
  <img src="assets/header.jpg" alt="stressbank-silicon: Raw Apple Silicon ARM64+NEON Macro Bank Stress-Testing Engine" width="100%">
</p>

# stressbank-silicon

**Zero-dependency raw Apple Silicon ARM64+NEON Mach-O engine for public-data macro bank stress testing: bank fixed-effects satellite panel regressions (`NCO_rate`, `PPNR_rate`) with Bank-Clustered and Driscoll-Kraay robust standard errors, dynamic 9-quarter Federal Reserve 2026 DFAST scenario projections, capital bridges, and correlated Monte Carlo macro stress fans.**

A standalone Python-to-ARM64 compiler ([`compiler/emit_stressbank.py`](compiler/emit_stressbank.py)) emits a **16,768-byte** Apple Silicon Mach-O executable ([`dist/stressbank_arm64`](dist/stressbank_arm64)) with **zero libc/libm imports** (`nm -u` empty, `rc=0`), **1,104 genuine NEON `.2d` FP64 SIMD opcodes**, custom zero-libm IEEE-754 transcendental kernels (`vec_log` `< 2.6e-16` max rel err, `vec_cos`/`vec_sin` `1.11e-16` max abs err), and direct Darwin `svc #0x80` syscalls.

> **Critical Regulatory Boundary:** `stressbank-silicon` is an **independent public-data research stress-testing engine** estimated on public FDIC Call Report filings (`2006 Q2–2025 Q4`) and official public Federal Reserve 2026 DFAST macro scenarios. It does **NOT** replicate the Federal Reserve's confidential FR Y-14 loan-level models, Global Market Shock (GMS) trading/counterparty modules, or supervisory DFAST outcomes.

---

## Benchmarks & Empirical 2026 DFAST Findings

<p align="center">
  <img src="assets/stressbank_benchmark.png" alt="stressbank-silicon 25,000-MC Stress Fan Benchmarks and 2026 DFAST Severely Adverse Projections" width="100%">
</p>

### 1. Interleaved Performance Benchmarks (Apple M5, Single Core)

All compiled binaries execute the exact same algorithm, binary Structure-of-Arrays I/O format (`STB1` -> `STBO`), input validation, TOCTOU-free aliasing guard, and hardware timer boundaries (`CNTVCT_EL0` / live `CNTFRQ_EL0`, overflow-safe integer nanosecond conversion), measured as the **median of 7 interleaved rounds** after warmup (source: [`data/benchmark_results.json`](data/benchmark_results.json)):

#### Workload A: Real 94-Bank FDIC Panel + 1,000-MC Stress Fan (`7,152` panel obs + `847,692` bank-quarter projections)

| Engine | Implementation | Binary Size | Live `CNTFRQ_EL0` | Median Compute (ms) | Throughput (M B-Q/s) | Speedup (`arm64` vs) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`dist/stressbank_arm64`** | **Raw Python-emitted AArch64+NEON (0 libc/libm)** | **16,768 B** | **24,000,000 Hz** | **0.918 ms** | **923.66 M/s** | **1.00× (baseline)** |
| `baselines/c/stressbank_c_simd` | Matched NEON-C (`clang -O3 -mcpu=native`) | 50,656 B | 1,000,000,000 Hz | 1.059 ms | 800.63 M/s | **1.15× faster** |
| `baselines/c/stressbank_c` | Matched Scalar-C (`clang -O3 -fno-tree-vectorize -fno-slp-vectorize`) | 50,656 B | 1,000,000,000 Hz | 1.863 ms | 455.11 M/s | **2.03× faster** |
| `python/stressbank_oracle.py` | Independent NumPy / SciPy Reference Oracle | — | `perf_counter_ns` | 85.090 ms | 9.96 M/s | **92.72× faster** |

#### Workload B: Large-Scale Stress Fan (`94` banks × `25,000` MC scenarios = `21,151,692` bank-quarter projections)

| Engine | Median Compute (ms) | Stage 1 FE+SE (ms) | Stage 3 MC Fan (ms) | Throughput (M B-Q/s) | Speedup (`arm64` vs) | Max Abs MC CET1 Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`dist/stressbank_arm64`** | **21.848 ms** | 0.131 ms | **21.715 ms** | **968.13 M/s** | **1.00×** | — |
| `baselines/c/stressbank_c_simd` | 27.789 ms | 0.069 ms | 27.719 ms | 761.16 M/s | **1.27× faster** | `2.78e-17` |
| `baselines/c/stressbank_c` | 49.178 ms | 0.090 ms | 49.085 ms | 430.11 M/s | **2.25× faster** | `2.22e-16` |
| `python/stressbank_oracle.py` | 2,474.112 ms | — | — | 8.55 M/s | **113.24× faster** | `1.11e-16` |

> **Apple Silicon Timer Accounting (`CNTFRQ_EL0`):** Binaries linked with macOS 15+ SDK (`clang`) read ARMv8.6 Enhanced Counter `1,000,000,000 Hz` ticks from `CNTVCT_EL0`, whereas macOS 14 SDK Mach-Os (`dist/stressbank_arm64`) read `24,000,000 Hz`. Every binary writes its own live `CNTFRQ_EL0` into the `STBO` header, and benchmark conversion uses overflow-safe integer arithmetic `(ticks // f) * 1e9 + ((ticks % f) * 1e9) // f`.

---

### 2. Primary-Source Panel & YTD-to-Quarterly Call Report Conversion

All raw and derived inputs are cryptographically pinned via SHA-256 in [`data/manifest.json`](data/manifest.json) (16 pinned files, zero mock data):
- **FDIC BankFind Financial API (`2006 Q1–2025 Q4`):** Quarterly Call Reports for the **94 largest US commercial banks** with valid 2025 Q4 balance sheets and `>= 20` clean panel quarters (`$20.68T` assets, `$10.35T` gross loans, `$12.88T` RWA, `13.88%` RWA-weighted starting CET1; `7,152` clean bank-quarter observations across `79` consecutive quarters `2006 Q2–2025 Q4`).
- **Explicit YTD-to-Quarterly Flow Conversion:** FDIC Call Report income-statement items (`INTINC`, `EINTEXP`, `NONII`, `NONIX`, `NTLNLS`, `ELNATR`) are reported as **Year-to-Date (YTD) cumulative flows**. [`scripts/fetch_data.py`](scripts/fetch_data.py) explicitly converts YTD flows to standalone quarters (`Q1 = YTD1`, `Q2 = YTD2 - YTD1`, `Q3 = YTD3 - YTD2`, `Q4 = YTD4 - YTD3`, requiring consecutive same-year prior-quarter observations), cross-checking YTD-differenced `NTLNLS` against FDIC's `NTLNLSQ` field (**`98.683%`** exact match within `$2k` rounding across `7,668` bank-quarters; `164` M&A/restatement jump observations with `|ΔASSET| > 50%` or extreme outliers filtered out).
- **Federal Reserve 2026 Final Supervisory Stress Test Scenarios:** Official `2026_Final_Historic_Domestic.csv`, `2026_Final_Supervisory_Baseline_Domestic.csv`, and `2026_Final_Supervisory_Severely_Adverse_Domestic.csv` (9-quarter window `2026 Q1–2028 Q1`, peak Severely Adverse unemployment `10.0%`, trough Real GDP `-5.4%`, peak BBB–10Y spread `5.7%`, trough 4Q HPI growth `-18.6%`), plus `public_results_DFAST_2026.csv`, Federal Reserve Charge-Off Release (`chgallsa.htm`), and FRED verification series (`UNRATE`, `GDPC1`, `DGS10`, `DGS3MO`, `BAMLC0A4CBBB`).

---

### 3. Satellite Panel Regression Estimates (`dist/stressbank_arm64` = `statsmodels.OLS` to `< 3e-15`)

Estimated via within-bank fixed effects on all `94` banks (`7,152` obs, `2006 Q2–2025 Q4`). Both **Bank-Clustered** and **Driscoll-Kraay (1998) Lag-4** cross-sectionally and serially robust standard errors are computed directly inside `dist/stressbank_arm64`:

| Regressor (Quarterly Rate Equation) | `NCO_rate` Coef | `NCO` SE (Bank) | `NCO` SE (DK-4) | `PPNR_rate` Coef | `PPNR` SE (Bank) | `PPNR` SE (DK-4) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lagged Dependent Variable (`y_{i,t-1}`) | `+0.504087` | `0.073619` (`t=6.85`) | `0.065856` (`t=7.65`) | `+0.393319` | `0.073755` (`t=5.33`) | `0.068969` (`t=5.70`) |
| Unemployment Rate (`%`) | `+1.048e-4` | `2.989e-5` (`t=3.51`) | `5.827e-5` (`t=1.80`) | `-8.543e-6` | `1.887e-5` (`t=-0.45`) | `2.745e-5` (`t=-0.31`) |
| Real GDP Growth (ann. `%`) | `+3.215e-6` | `3.946e-6` (`t=0.81`) | `8.001e-6` (`t=0.40`) | `+3.917e-6` | `4.962e-6` (`t=0.79`) | `3.655e-6` (`t=1.07`) |
| BBB–10Y Corporate Spread (`%`) | `+1.226e-4` | `3.672e-5` (`t=3.34`) | `7.012e-5` (`t=1.75`) | `-1.796e-4` | `7.512e-5` (`t=-2.39`) | `7.231e-5` (`t=-2.48`) |
| 10Y–3M Treasury Slope (`%`) | `+5.056e-5` | `2.345e-5` (`t=2.16`) | `7.866e-5` (`t=0.64`) | `+5.015e-5` | `3.315e-5` (`t=1.51`) | `4.532e-5` (`t=1.11`) |
| 4-Quarter HPI Growth (`%`) | `-4.114e-5` | `6.430e-6` (`t=-6.40`) | `1.206e-5` (`t=-3.41`) | `-1.941e-5` | `8.771e-6` (`t=-2.21`) | `8.458e-6` (`t=-2.29`) |
| **Within-$R^2$** | **`0.4241`** | — | — | **`0.1749`** | — | — |

Notice how **Driscoll-Kraay Lag-4 SEs** are `1.8×–3.3×` wider than bank-clustered SEs on aggregate macro regressors (`unemp_rate`, `bbb_spread`, `yield_slope`, `hpi_yoy`), properly reflecting cross-sectional dependence when all 94 banks experience the same quarterly macro shock.

---

### 4. Dynamic 9-Quarter Capital Bridge & Side-by-Side Comparison with Fed DFAST 2026

Under the 9-quarter (`2026 Q1–2028 Q1`) capital bridge (`τ = 21%` asymmetric tax shield on positive pre-tax income, `λ_res = 4.0` quarters of forward CECL reserve build on rising `NCO_rate`, constant RWA/loans, zero dividend payout):

| Metric (9-Quarter Horizon: 2026 Q1–2028 Q1) | `stressbank-silicon` Baseline (94 Call Report Banks) | `stressbank-silicon` Sev. Adverse (94 Call Report Banks) | Published Fed DFAST 2026 Sev. Adverse (32 BHCs, Reference Only) |
| :--- | ---: | ---: | ---: |
| Starting RWA-Weighted CET1 Ratio | `13.88%` | `13.88%` | `12.80%` |
| Minimum Stressed CET1 Trough | `13.88%` | **`13.67%`** (`-21.3 bps`) | `11.20%` (`-160.0 bps`) |
| 9-Quarter Cumulative Credit Losses (`NCO`) | `$157.94B` (`1.53%` of loans) | **`$408.50B`** (`3.95%` of loans, **`2.59×`** Base) | `$624.90B` (`6.90%` of loans) |
| 9-Quarter Cumulative PPNR | `$870.50B` | **`$769.66B`** (`-$100.84B` vs Base) | `$719.00B` |
| Share of Banks Breaching `4.5%` / `7.0%` CET1 | `0.00%` / `0.00%` | `0.00%` / `0.00%` (`57 / 94` experience drawdown) | `0.00%` (all 32 stay above `4.5%`) |

- **1,000-Scenario Correlated Monte Carlo Fan (around 2026 Baseline via historical 2006–2025 AR(1) Cholesky shocks):** 9-quarter system credit losses span **`$109.69B`** (p05) → **`$161.55B`** (p50) → **`$219.56B`** (p95) → **`$243.04B`** (p99), confirming that the official Federal Reserve Severely Adverse scenario (`$408.50B`) sits far into the extreme tail beyond a `99th`-percentile Gaussian macro shock.
- **Most-Stressed Commercial Banks under 2026 Severely Adverse (Public Satellite Model):** Flagstar Bank NA (`12.83% → 8.80%`, SCB proxy `4.04 pp`), SoFi Bank NA (`16.44% → 13.08%`, `3.35 pp`), TriState Capital Bank (`17.94% → 14.99%`, `2.95 pp`), United Community Bank (`12.34% → 9.43%`, `2.90 pp`), First Horizon Bank (`10.98% → 8.96%`, `2.02 pp`), EverBank NA (`12.37% → 10.41%`, `1.97 pp`), Citizens Bank NA (`12.27% → 10.82%`, `1.45 pp`), and BMO Bank NA (`14.74% → 13.62%`, `1.11 pp`).

---

## Architecture, Math Probe & Hardened Binary Guarantees

- **Binary Footprint:** `16,768 B` (`14,152 B` machine code across `3,538` AArch64 insns + `880 B` 16-byte splatted `__const` pool; SHA-256 `ff0e5ab511a932a243e3e3079e2752f4454966b055551eab14d2e01293640c72`).
- **Zero External Symbol Imports:** `nm -u dist/stressbank_arm64` exits `0` with empty output; valid ad-hoc `codesign -vvv`; `otool -tvj` verified `1,104` NEON `.2d` + `221` NEON `.16b` ops, `0` `x18` touches, `0` invalid/UDF instructions, `0` unintended `sp`/`xzr` misuse.
- **Shipped Zero-Libm Math Accuracy (`STBM` Probe, 1,001 dense points over `u ∈ [10⁻¹², 10¹²]`, `x ∈ [-250, 250]`):**
  - `vec_log(u)`: IEEE-754 bit extraction + degree-19 odd Horner (`fmla.2d`) → **`2.51e-16`** max relative error.
  - `vec_cos(x)` & `vec_sin(x)`: 3-part Cody-Waite `π/2` reduction + degree-15/16 Taylor + branchless quadrant sign XOR → **`1.11e-16`** max absolute error.
  - End-to-end vs independent `statsmodels.OLS` + NumPy oracle: **`2.78e-15`** max abs diff on satellite coefficients, **`1.11e-16`** max abs diff on 1,000-scenario MC system CET1 troughs.
- **Deterministic Exit Codes (tested identically on all 3 binaries):**
  - `0`: Success
  - `1`: Bad CLI arguments (`argc != 3`)
  - `2`: Input file `open` / `fstat64` / `mmap` error
  - `3`: Input == output aliasing detected via `(st_dev, st_ino)` on the **opened `out_fd`** (opened with `O_RDWR | O_CREAT`, **NO `O_TRUNC`**) **before** `ftruncate` — completely eliminates TOCTOU races and leaves direct & symlinked inputs 100% intact
  - `4`: Invalid header, unknown magic/version/flags, bad bounds, or overflow-checked file size mismatch
  - `5`: Non-finite input (`NaN`, `+Inf`, `-Inf` rejected via IEEE-754 exponent mask `0x7FF`)
  - `6`: Domain violation (`tax_rate`, `reserve_build_k`, CET1 thresholds, `phi_macro`, balance-sheet positivity, non-contiguous bank partitions, `obs_time_id`, or singular/non-PD Cholesky matrix)
  - `7`: Output file `open` / `fstat64` / `ftruncate` / `mmap` or anonymous scratch `mmap` error

---

## Quick Start & Local Verification

```bash
# Run all 6 hardened gates (manifest SHA-256 verify, compile & otool audit,
# matched C baselines, exhaustive exit-code/aliasing/statsmodels/parity tests,
# benchmark SHA pinning, and public hygiene audit):
bash scripts/verify.sh

# Re-run interleaved 1,000-MC & 25,000-MC benchmarks and regenerate charts:
.venv/bin/python benchmarks/run_benchmarks.py
.venv/bin/python scripts/make_charts.py

# Verify immutable primary data manifest (read-only default; fails closed):
.venv/bin/python scripts/fetch_data.py --verify
```

---

## Scope, Limitations & Where We Lose

1. **Independent Public-Data Model vs Confidential Fed FR Y-14 Models:** Federal Reserve supervisory DFAST uses confidential loan-level FR Y-14Q/M schedules segmented across C&I, CRE, credit cards, mortgages, and auto loans, plus a Bank Holding Company (BHC) Global Market Shock (GMS) on trading/counterparty books and explicit common-dividend outflows. By contrast, `stressbank-silicon` estimates a homogeneous-slope commercial-bank subsidiary panel from public FDIC Call Reports with zero GMS trading shock and zero dividend payout. That structural difference explains why our public model projects `$408.5B` (`3.95%` loss rate) and a `-21.3 bps` aggregate CET1 dip vs the Federal Reserve's published 2026 DFAST aggregate of `$624.9B` (`6.9%` loss rate) and `-160 bps` BHC CET1 dip (`12.8% → 11.2%`).
2. **Nickell Dynamic-Panel Bias:** Estimating a bank fixed-effects AR(1) model (`y_{i,t} = α_i + ρ y_{i,t-1} + X_t' β + ε_{i,t}`) via within-group OLS incurs finite-$T$ Nickell (1981) downward bias of $O(1/T)$ on $\hat{\rho}$. With `T ≈ 76` quarters per bank in our 2006–2025 panel, the bias is small (~`-0.02` on `ρ`), but short-panel subsets (`T < 20`) should use Arellano-Bond GMM or bias-corrected LSDVC rather than raw within-FE.
3. **YTD-to-Quarterly Conversion & M&A Restatements:** Although our YTD-to-quarterly differencing reconciles `98.683%` of bank-quarters against FDIC's `NTLNLSQ` within `$2k`, mid-year bank mergers and push-down accounting restate YTD cumulative totals without restating prior quarters. We exclude `164` bank-quarters with `> 50%` quarterly asset/loan jumps or extreme rate outliers rather than attempting merger-adjusted pro-forma balance-sheet reconstruction.
4. **Constant Balance-Sheet & Zero-Dividend Capital Bridge:** The 9-quarter capital bridge holds each bank's loans, total assets, and RWA fixed at 2025 Q4 levels, retains 100% of positive after-tax earnings, and models CECL provisioning through a tractable 4-quarter reserve-build rule (`PROV_q = NCO_q + 4 · max(0, ΔNCO_rate) · LOANS`). It does not model RWA migration, AOCI unrealized securities losses (opt-out vs Category I–II inclusion), or planned capital distributions.
5. **Where Raw ARM64+NEON Loses to Alternatives:**
   - **Stage 1 Panel Regression (`0.131 ms` vs `0.069 ms` in NEON-C):** In Stage 1 (7,152 observations), `clang -O3` NEON-C is `1.9×` faster than `dist/stressbank_arm64` because LLVM keeps the symmetric lower triangle of the `6×6` normal matrix in scalar/vector registers across the observation loop, whereas our raw emitter reloads/stores all 6 rows of `G` per observation to stay compact (`16.7 KB`). `dist/stressbank_arm64` wins decisively overall (`1.15×` on 1,000-MC; `1.27×` on 25,000-MC) because its register-pinned, division-free, fully unrolled 9-quarter NEON `.2d` MC engine dominates Stage 3 (`21.72 ms` vs `27.72 ms`).
   - **Multi-Core Scaling & Portability:** `dist/stressbank_arm64` is single-threaded and macOS Apple Silicon (`arm64` Darwin ABI) only. A multi-threaded C/Rust implementation parallelized across all P-cores scales linearly with core count on `100,000+` MC fans, and [`baselines/c/stressbank_c.c`](baselines/c/stressbank_c.c) (guarded with `#if defined(__aarch64__)`) is far preferable whenever cross-platform Linux/x86-64 portability and compiler sanitizer tooling are required.

---

## License

MIT License — see [LICENSE](LICENSE).
