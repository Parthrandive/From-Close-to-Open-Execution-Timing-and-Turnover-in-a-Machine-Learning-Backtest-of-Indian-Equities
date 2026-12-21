# Official Numbers Appendix & Audit Trail Reconciliation
**Project:** From Close to Open: Execution Timing and Turnover in a Machine Learning Backtest of Indian Equities  
**Author:** Parth Randive  
**Date:** December 9, 2026  
**Research snapshot:** (`v1.5.3-research`, Primary Ledger $N = 93$ + Trial 94 Lag Diagnostic)  
**Primary JSON Ledgers:**
- `data/reports/universe/referee_audit_recalculation_20261209.json` *(Unified v1.5.3 PIT+2026 STT+SLB Recalculation)*
- `data/reports/universe/nse_fno_daily_eligibility_2024_2026.json` *(Daily NSE F&O BhavCopy Schedule)*
- `data/reports/universe/canonical_clean_pipeline_and_attribution_report.json` *(Prior Frozen v1.5.0 Baseline)*
- `data/reports/universe/official_numbers_appendix.json`
- `data/reports/universe/trial88_89_clean_calendar_sensitivity_report.json`

**Authoritative CSV Tables:**
- `docs/research/tables/table_canonical_clean_22folds.csv` *(Primary Canonical Clean Trial 90)*
- `docs/research/tables/table_fold_schedule_34folds.csv` *(Legacy Defective 34-Fold Forensic Schedule)*
- `docs/research/tables/table_universe_screening_13disqualified.csv`
- `docs/research/tables/table_execution_latency_gauntlet.csv`
- `docs/research/tables/table_clean_calendar_sensitivity_trials.csv`

---

## 1. Constituent Universe & Objective Screening Funnel

Out of 200 initial candidate NSE equities evaluated in `data/reports/universe/nifty_universe_eligibility_audit.json` (exported in `docs/research/tables/table_universe_screening_13disqualified.csv`), **13 candidates failed objective screening** ($3 + 0 + 0 + 2 + 8 + 0 = 13$), leaving **187 active equities** (178 futures-symbol matches + 9 unmatched symbols at the final snapshot). Early legacy folds averaged $\sim 177$ stocks due to staggered 2024–2025 listings (`LTF.NS` through `ENRIN.NS`).

---

## 2. Full 187-Series Forensic Audit & Canonical Clean Pipeline (`Trial 90`)

Auditing **all 187 raw OHLCV series and `daily_gbdt_feature_panel.parquet` (132,473 rows, 982 union dates)** across weekday histograms, UTC timestamp offsets, duplicate dates, holiday/outage sessions, zero-volume days, and corporate-action discontinuities identified:

1. **Timestamp Offset Defect (1/187 Symbols):** `IREDA.NS` stored 685 daily bars at `18:30:00 UTC` (`00:00:00 IST` next calendar day), producing 136 phantom Sunday entries, zero Fridays, 26 shifted single-stock NSE holiday entries (`n = 1`), and 1-day cross-sectional Mon–Thu shift. The other 186 equities carried standard intraday NSE UTC timestamps (`03:45–09:45 UTC`), with zero UTC offset anomalies.
2. **Duplicate Dates:** **0** duplicate `(symbol, timestamp)` rows in the legacy panel and **0** duplicate IST trading dates after normalization.
3. **Zero-Volume & Outage/Holiday Sessions (70 Zero-Volume Rows):** 58 zero-volume flat bars occurred on `2026-02-02` (an ingestion outage missing 125 of 187 feeds, leaving only 4 active non-zero-volume stocks); 6 occurred on special Budget Saturday `2025-02-01` (`n=11` stocks); 6 were isolated `IREDA.NS` zero-volume flat bars (`2024-01-14`, `2025-03-17`, `2026-01-14`, `2026-04-30`, `2026-05-27`, `2026-06-25`). Filtering strictly to Mon–Fri regular sessions with $n \ge 100$ active `volume > 0` stocks leaves **723 canonical clean NSE trading days** (`2023-09-21` to `2026-09-01`, `132,116` panel rows).
4. **Corporate Action Discontinuities & Independent Exchange Cross-Check:**
   - Independent cross-check across all 187 symbols against NSE India's corporate-actions API (`corporates-corporateActions`, May 1, 2023 to September 5, 2026: `1,080` matched events across `179` distributing issuers + `8` zero-CA issuers, spanning `74` non-ordinary-dividend events) confirmed **all splits and small bonuses** (`1:4` `CONCOR.NS`, `1:4` `PFC.NS`, `1:2` `TRENT.NS`/`HINDPETRO.NS`/`OIL.NS`/`MOTHERSON.NS`) were accurately backward-adjusted in source OHLCV bars.
   - `BAJFINANCE.NS` (`2025-06-16`): NSE records confirm simultaneous two-for-one face-value split (`Rs 2 -> Re 1`) + `4:1` bonus issue (`10:1` combined multiplier); raw parquet `Stock Splits` logged only `2.0`, leaving a **5x residual bonus divisor cliff** (`-79.88%` C2C / `-79.36%` O2O). Divided pre-`2025-06-16` OHLC by `5.0`.
   - Major demergers neutralized causally without future price lookahead (`r_clean(t_ex) = 0`, training gap excluded via `is_demerger_gap`): `SIEMENS.NS` (`2025-04-07`, 1:1 `ENRIN.NS` demerger, `-42.35%` C2C / `-53.20%` O2O) and `VEDL.NS` (`2026-04-30`, conglomerate SPOS demerger, `-64.76%` C2C / `-61.24%` O2O).
   - Two minor `< 16%` unadjusted spin-off ex-dates surfaced by NSE records (`ITC.NS` `2025-01-06` ITC Hotels `-7.94%` C2C / `-7.06%` O2O; `HINDUNILVR.NS` `2025-12-05` Kwality Wall's `-5.00%` C2C / `-0.74%` O2O) remain disclosed untouched under the frozen `N=93` dataset.

---

## 3. Canonical Clean Headline (`Trial 90`) Results (Unified `v1.5.3` Audit-Corrected Baseline)

Evaluated on the exact **723 clean Mon–Fri NSE sessions** across **22 exact walk-forward folds** (252 active NSE training days / 21 active test days = **462 active test days**, **461 joint OOS portfolio days** from `2024-10-04` to `2026-08-19`) via underlying cash-equity prices under point-in-time NSE F&O eligibility (131 to 178 literal futures-symbol matches; 132 to 178 after two documented ticker changes), Finance Act 2026 futures sell STT (`2.00 -> 5.00 bps` from `2026-04-01`), SEBI `0.02 bps` RT, and `35 bps/mo` cash SLB short-borrow carry (`0.17%`/yr), alongside legacy fixed-cost comparisons (`8.50 / 27.50 bps`, zero SLB):

The October 4, 2024 opening count increases from 131 literal matches to 132 when GMRINFRA is linked to GMRAIRPORT. ZOMATO also traded futures before its rename to ETERNAL. Neither stock met the portfolio momentum requirement during the affected dates. Replaying both corrections reproduced the 461 stored daily return pairs. See `data/reports/universe/trial90_historical_ticker_sensitivity.json`.

### A. Predictive Rank IC & Standalone GBDT Prediction-Averaging Fragility (`Trial 90`)
- **Fold-Level GBDT Rank IC (`N = 22` folds, $df = 21$):** **22 of 22 positive (100%)**, Mean $= \mathbf{+0.0372}$, $\text{SE} = 0.0052$, $t = \mathbf{7.22}$ (`7.194` on Nov 11 `v1.5.0`). Daily HAC ($N = 462$): $L=5$ $t = 7.70$ (`7.671` `v1.5.0`), $L=21$ $t = 7.29$.
- **Fold-Level Orthogonal Residual IC (vs. 12M Momentum):** **22 of 22 positive (100%)**, Mean $= \mathbf{+0.0394}$, $\text{SE} = 0.0052$, $t = \mathbf{7.58}$ (`7.559` `v1.5.0`). Daily HAC $L=5$ $t = 8.15$ (`8.113` `v1.5.0`), $L=21$ $t = 7.60$.
- **Open-to-Open Target Rank IC (`462d`):** Mean $= \mathbf{+0.0170}$ ($L=5$ HAC $t = \mathbf{+3.82}$, **17/22 positive folds**; residual IC `+0.0183`, $t = +4.10$).
- **Atomic Gross Return Legs (`461d`):** Overnight Gap 1 (`+12.45%` ARR, `1.59%` Vol, **Gross SR `+7.81`**, `t_IC = +12.87`, `74.4%` of C2C), Intraday Leg (`+4.40%` ARR, `3.82%` Vol, **Gross SR `+1.15`**, `t_IC = +3.36`), Overnight Gap 2 (`+4.62%` ARR, `1.56%` Vol, **Gross SR `+2.97`**, `t_IC = +2.28`).
- **Standalone GBDT Trading (`v1.5.0` static `8.50/27.50 bps` C2C):** Discrete 100-tree Net SR `+0.7270` vs. 5-checkpoint `+1.1994` (`0.47` Sharpe swing); daily dynamic `-0.6994` (`69.10%/day` turnover).

### B. Canonical Clean Component Ablation (`Trial 90`, `461` OOS Days, PIT+2026 STT+SLB vs. Legacy)
| Variant (`12%/25%` unless noted) | C2C Gross / Net SR (`PIT+SLB`) | O2O Gross / **Net SR (`PIT+SLB`)** | **O2O Net SR (`Legacy Fixed`)** | Daily Turn. | C2C / O2O Net ARR (`PIT+SLB`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Base Book (12M Mom., buffered)* | +0.8729 / +0.6616 | +0.9530 / **+0.7573** | +0.8031 | 2.91% | +2.87% / +3.53% |
| 2. Tilt Book (GBDT Res., buffered) | +3.6397 / -0.5854 | +1.3794 / **-2.8043** | -2.1354 | 59.50% | -2.30% / -11.15% |
| 3. Unbuffered Daily ERC (`12%/12%`) | +4.2515 / +0.5514 | +2.1574 / **-1.3790** | -0.8503 | 57.56% | +2.38% / -6.24% |
| **4. Full Canonical Trial 90 (`ERC + 12%/25%`)** | **+4.0689 / +1.2385** | **+2.1257 / -0.6446** | **-0.2310** (`v1.5.0`: -0.2170) | **41.89%** | **+5.07% / -2.70%** |

*\*Diagnostic Base Book (`+0.7573` PIT+SLB, `SE = 0.7408`) relies on in-sample `12%/25%` bands and fails DSR (`N=1`: `0.8467 < 0.95`; `N=82 PCA`: `0.0108`; `N=93`: `0.0092`; $\sigma=0.65$: `0.1279`).*

### C. Latency, Standalone Intraday & Bootstrap Gauntlet (`Trial 90 Primary` vs. `Legacy Trial 83`)
| Execution Path (`PIT+2026 STT+SLB`) | Canonical Clean `Trial 90` (461d) G / Net SR (ARR, MDD) | Legacy Defective `Trial 83` (458d) G / Net SR (ARR, MDD) |
| :--- | :---: | :---: |
| **1. Contemporaneous Close ($C_t \to C_{t+1}$)** | +4.0689 / **+1.2385** (+5.07%, -6.09%) | +4.2020 / **+1.4575** (+6.05%, -5.02%) |
| **2. Next-Day Open-to-Open ($O_{t+1} \to O_{t+2}$)** | +2.1257 / **-0.6446** (-2.70%, -10.10%) | +3.0952 / **+0.3665** (+1.53%, -5.59%) |
| **2a. O2O (+2 bps RT open spread)** | +2.1257 / **-1.1479** (-4.82%, -13.02%) | +3.0952 / **-0.1345** (-0.56%, -6.55%) |
| **2b. O2O (+3 bps RT open spread)** | +2.1257 / **-1.3997** (-5.87%, -14.45%) | +3.0952 / **-0.3850** (-1.60%, -7.08%) |
| **2c. O2O (+5 bps RT open spread)** | +2.1257 / **-1.9033** (-7.98%, -17.27%) | +3.0952 / **-0.8859** (-3.69%, -9.79%) |
| **3a. Intraday component (decomposition only, allocated inter-day fees)** | +1.1524 / **-1.8993** (-7.24%, -15.44%) | +2.1845 / **-0.8485** (-3.18%, -8.65%) |
| **3b. Standalone Intraday O2C (PIT 100% Daily RT)** | +1.1524 / **-3.8748** (-14.83%, -25.95%) | +2.1845 / **-2.9278** (-11.00%, -20.31%) |
| **3c. Standalone Intraday O2C (flat 2.50 bps cash-STT sensitivity)** | +1.1524 / **-0.4960** (-1.90%, -7.56%) | +2.1845 / **+0.5042** (+1.89%, -5.88%) |
| **4. One-Day Lagged Close ($C_{t+1} \to C_{t+2}$)** | +1.4355 / **-1.4016** (-5.75%, -11.97%) | +1.6021 / **-1.1541** (-4.76%, -11.09%) |

- **Paired Circular Block Bootstrap (`10,000` resamples, 10-session blocks):** `C2C -> O2O` Net Sharpe drop is **`+1.8831`** (`95%` CI `[+1.2830, +2.5583]`, 0 of 10,000 resampled differences were nonpositive) under `PIT+2026 STT+SLB`, `+1.8925` (`[+1.2927, +2.5674]`) under current legacy fixed, and `+1.8969` (`[+1.2966, +2.5723]`) on frozen `v1.5.0`. O2O Net Sharpe CI is `[-2.5453, +1.2252]` (`PIT+SLB`) / `[-2.0941, +1.6594]` (`v1.5.0`).

---

## 4. Winner's-Curse Regression & Specification Sensitivity (`Trials 88–94` vs. `Trial 83`, Unified `N = 93 / 82 PCA`)

| Trial / Specification | Days | Mean Fold IC (Pos) | C2C Gross / Net SR (`PIT+SLB`) | **O2O Gross / Net SR (`PIT+SLB`)** | O2O Net SR (`Legacy Fixed`) | O2O DSR (`N=82 PCA / sig=0.65`, `PIT+SLB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trial 90 (Canonical Clean Headline)** | 461 | +0.0372 (22/22) | +4.0689 / +1.2385 | **+2.1257 / -0.6446** | -0.2310 | 0.0000 / 0.0012 |
| **Trial 92 (Clean Cal., 201d Train)** | 461 | +0.0381 (22/22) | +3.5258 / +0.8411 | **+2.0678 / -0.5548** | -0.1775 | 0.0000 / 0.0019 |
| **Trial 93 (Clean Cal., +10d Shifted Folds)** | 441 | +0.0332 (19/21) | +3.1099 / +0.2554 | **+1.5090 / -1.2188** | -0.8301 | 0.0000 / 0.0001 |
| **Trial 91 (Orig. Cal. Retrained, No IREDA)** | 452 | +0.0348 (23/26) | +3.4785 / +0.5469 | **+1.8765 / -0.9433** | -0.5425 | 0.0000 / 0.0003 |
| Trial 88 (Interim Clean 724d, No IREDA) | 461 | +0.0345 (22/22) | +3.4273 / +0.5396 | +1.7293 / **-1.0932** | -0.6861 | 0.0000 / 0.0001 |
| Trial 89 (Interim Clean 724d, IREDA Fixed) | 461 | +0.0377 (22/22) | +3.1672 / +0.4181 | +1.7662 / **-0.9220** | -0.5354 | 0.0000 / 0.0003 |
| Trial 83 Post-Hoc Drop IREDA (Unretrained) | 458 | +0.0327 (orig) | +4.1292 / +1.4062 | +2.9241 / +0.2352 | +0.6132 | 0.0014 / 0.0330 |
| Trial 83 (Legacy Defective Reference) | 458 | +0.0327 (26/30) | +4.2020 / +1.4575 | +3.0952 / +0.3665 | +0.7525 | 0.0024 / 0.0482 |
| Trial 94 (Post-Freeze Lag Diagnostic) | 461 | +0.0256 (21/22) | +2.5900 / +0.1949 | +2.1834 / -0.2075 | +0.1616 | 0.0002 / 0.0074 |

**Interpretation (Winner's-Curse & SE Warning):**
- All six retrained specifications produced negative next-open point estimates (−1.2188 to −0.5548 with the dated cost schedule). They share observations and parameters. Their marginal Sharpe standard errors do not quantify uncertainty in differences between specifications.

---

## 5. Deflated Sharpe Ratio (DSR) Housekeeping (`N = 1, 82, 83, 93, 94`)

- **Trial 90 O2O `PIT+SLB` ($\widehat{\text{SR}} = -0.6446, \text{SE} = 0.7417$):** $N=1$ `0.1924` | `82` PCA `0.0000` | `93` raw `0.0000` | `94` raw `0.0000` | $\sigma=0.65$ (`N=82`) `0.0012`.
- **Trial 90 C2C `PIT+SLB` ($\widehat{\text{SR}} = +1.2385, \text{SE} = 0.7429$):** $N=1$ `0.9523` | `82` PCA `0.0501` | `93` raw `0.0441` | `94` raw `0.0436` | $\sigma=0.65$ (`N=82`) `0.3137`.
- **Standalone O2C `PIT Full` ($\widehat{\text{SR}} = -3.8748, \text{SE} = 0.7579$):** `0.0000` across all columns. **Flat 2.50 bps cash-STT sensitivity** ($\widehat{\text{SR}} = -0.4960, \text{SE} = 0.7405$): $N=1$ `0.2515` | `82/93` `0.0000` | $\sigma=0.65$ `0.0023`.
- **Base 12M Mom O2O `PIT+SLB` ($\widehat{\text{SR}} = +0.7573, \text{SE} = 0.7408$):** $N=1$ `0.8467` | `82` PCA `0.0108` | `93` raw `0.0092` | $\sigma=0.65$ (`N=82`) `0.1279`.
- **Legacy Trial 83 O2O `PIT+SLB` ($\widehat{\text{SR}} = +0.3665, \text{SE} = 0.7414$):** Fails before deflation ($N=1$ `0.6895`; `82` PCA `0.0024`; `93` raw `0.0020`; $\sigma=0.65$ `0.0482`). (Under legacy fixed `+0.7525`: $N=1$ `0.8453`, `82` PCA `0.0105`, `93` raw `0.0090`, $\sigma=0.65$ `0.1264`.)

---

## 6. Post-Primary Changelog (`Trials 84–94`)
- `Trial 84 (2026-10-08)`: Shadow/replay GBDT consensus A/B charter (`PREREG-TIER2-GBDT-CONSENSUS-AB`, best prior DSR `0.1081`; 0% capital).
- `Trial 85 (2026-10-16)`: Causal-target retrain (`571d`, LambdaRank & MSE); failed causal Rank IC gate (`-0.0027`, `+0.0015`).
- `Trial 86 (2026-10-16)`: Cost-aware buffered optimizer (`453d`, `16.91%/d`); Net SR `+0.5207` 1x, `+0.1730` at 1.5x stressed costs, failed DSR (`0.0025` quantile at `N=86`).
- `Trial 87 (2026-10-17)`: Point-in-time Nifty-200 12M momentum (`2012–2026`, `173` mo); Net SR `+0.2034` 1x (`-49.76%` MDD), quarantined.
- `Trials 88–89 (2026-11-11)`: Interim Mon–Fri clean-calendar runs (`724d`); IC `+0.0345/+0.0377`, PIT+SLB O2O `-1.0932/-0.9220` (legacy `-0.6861/-0.5354`).
- `Trial 90 (2026-11-11)`: Canonical clean headline (`723d`, 22 exact folds); IC `+0.0372`, PIT+SLB C2C `+1.2385` / O2O `-0.6446` (legacy `+1.6616` / `-0.2310`; `v1.5.0` `+1.6799` / `-0.2170`).
- `Trials 91–93 (2026-11-11)`: Specification perturbations (`817d` no-IREDA; `201d` train; `+10d` shift); PIT+SLB O2O `-1.2188` to `-0.5548` (legacy `-0.8301` to `-0.1775`). Frozen at `N=93`.
- `Trial 94 (2026-12-04)`: Post-freeze 1-day lag ablation on same-day VWAP, `vfp_*`, and intraday/range-volatility features; Gap-1 IC `+0.0174` (`-75%`), O2O IC `+0.0205`, PIT+SLB O2O Net SR `-0.2075` (legacy `+0.1616`).

## Post-review checks (December 12, 2026)

The frozen selection ledger contains 93 primary trials. Trial 94 and the following retrospective comparisons use overlapping data. The paired intervals condition on the comparison being evaluated.

- Original specification plus six retrains: close-minus-open net Sharpe difference of 1.0910 to 1.8831. The six retrains alone span 1.3401 to 1.8831. The separate post-freeze joint feature lag gives 0.4024.
- Single-feature reversal using negative `vfp_zscore`: 71.68% daily one-sided turnover and −4.4952 next-open net Sharpe on 461 dates. Combined portfolio minus reversal is +3.8506, paired 95% interval [1.9359, 5.9300]. Reproduce with `scripts/recalculate_referee_audit.py --close-location-only` using the original Trial 90 cache.
- Official cash prices: 86,174 exact EQ ticker/date matches among 86,289 panel observations on 464 dates. Substituting matched NSE open/close ratios while retaining the vendor continuity-adjusted close path gives −0.7295 next-open net Sharpe. The timing difference is 1.9681, paired 95% interval [1.3870, 2.6423]. Reproduce with `scripts/check_paper_cash_prices.py PANEL ARCHIVE_DIR OUTPUT --oos OOS_T90`. Download each dated NSE full cash BhavCopy CSV to the archive directory using the URL pattern in the results JSON.

Results are recorded in `data/reports/universe/trial90_close_location_comparison.json` and `data/reports/universe/trial90_cash_price_comparison.json`.
