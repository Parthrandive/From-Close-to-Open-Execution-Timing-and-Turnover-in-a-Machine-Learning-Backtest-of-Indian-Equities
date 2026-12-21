#!/usr/bin/env python3
"""
Canonical Clean-Calendar Pipeline (Trial 90) & Pre-Specified Attribution Family (Trials 91-93).

Implements full 187-series data hygiene remediations uncovered in the constituent audit:
1. Converts all raw OHLCV timestamps to Asia/Kolkata trading dates (remediating IREDA.NS 18:30 UTC shift).
2. Restricts calendar to regular Mon-Fri full-breadth NSE market sessions (n >= 100 active volume > 0
   stocks), eliminating weekend sessions, 26 shifted holiday artifacts, 2024-11-01 partial Muhurat,
   2026-02-02 outage (125 missing / 58 zero-volume), and 6 IREDA zero-volume flat bars.
3. Repairs BAJFINANCE.NS 2025-06-16 unadjusted 4:1 bonus issue (5:1 pre-ex divisor, alongside 2:1 split).
4. Causally neutralizes non-tradable spin-off ex-date jumps (SIEMENS.NS 2025-04-07; VEDL.NS 2026-04-30)
   via forward causal continuity price index (zero lookahead) + masking ex-date transition labels/returns.

Runs ONCE with locked hyperparameters and chassis weights (W_MOM=0.4658, W_RES=0.5342, Buy 12%, Hold 25%):
- Trial 90: Canonical Clean Pipeline (252 trading-day train / 21 test, 22 folds), full standalone GBDT
            (model.predict vs 5-checkpoint uncertainty averaging), component ablations, latency/spread
            gauntlet, equity curve series, and DSR grids.
- Trial 91: Original 982-date union calendar retrained WITHOUT IREDA.NS (817 union dates, 26 folds).
- Trial 92: Canonical Clean calendar with 201 trading-day training window (identical OOS test dates).
- Trial 93: Canonical Clean calendar with shifted fold boundaries (+10 trading days offset, 21 folds).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.technical.features import engineer_features
from src.agents.technical.models.gbdt_ranker import LightGBMLambdaRankIC
from src.agents.universe.sector_neutral import (
    construct_sector_neutral_weights,
    demean_target_by_sector,
    load_universe_sector_mapping,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("canonical_clean_pipeline")

ANNUALIZATION_DAILY = np.sqrt(252.0)
FNO_SINGLE_LEG = 0.000425   # 4.25 bps / leg (8.50 bps RT)
CASH_SINGLE_LEG = 0.001375  # 13.75 bps / leg (27.50 bps RT)

NON_FNO_SYMBOLS: Set[str] = {
    "ATGL.NS", "COROMANDEL.NS", "ENRIN.NS", "EXIDEIND.NS", "IRCTC.NS",
    "M&MFIN.NS", "MRF.NS", "TATACOMM.NS", "TATAINVEST.NS",
}

W_MOM = 0.4658
W_RES = 0.5342
P_BUY = 0.12
P_HOLD = 0.25

DEMERGER_EX_DATES: Dict[str, pd.Timestamp] = {
    "SIEMENS.NS": pd.Timestamp("2025-04-07", tz="UTC"),
    "VEDL.NS": pd.Timestamp("2026-04-30", tz="UTC"),
}


def nw_hac(series: np.ndarray, max_lags: int = 5) -> Tuple[float, float, float, float]:
    """Computes Newey-West HAC mean, SE, t-statistic, and two-sided p-value."""
    s = np.asarray(series, dtype=float)
    n = len(s)
    if n < 3:
        return 0.0, 0.0, 0.0, 1.0
    m = float(np.mean(s))
    d = s - m
    g0 = float(np.sum(d ** 2) / n)
    gs = sum(
        2.0 * (1.0 - lag / (max_lags + 1.0)) * float(np.sum(d[lag:] * d[:-lag]) / n)
        for lag in range(1, min(max_lags + 1, n))
    )
    se = float(np.sqrt(max(1e-14, (g0 + gs) / n)))
    t = m / se
    p = float(2.0 * (1.0 - stats.t.cdf(abs(t), df=n - 1)))
    return m, se, float(t), p


def compute_dsr_grid(
    obs_sr: float,
    n_obs: int,
    skew: float,
    kurt: float,
    ledger_specs: Optional[List[Tuple[str, int, str, float]]] = None,
) -> Dict[str, Any]:
    """Evaluates Bailey & Lopez de Prado (2014) DSR across standard and post-audit trial counts."""
    euler = 0.5772156649015329
    sr_d = obs_sr / ANNUALIZATION_DAILY
    num = 1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d ** 2)
    se_d = float(np.sqrt(max(1e-14, num / max(1, n_obs - 1))))
    se_a = float(se_d * ANNUALIZATION_DAILY)

    if ledger_specs is None:
        ledger_specs = [
            ("isolated_n1", 1, "quantile", 1.0),
            ("raw_evt_n83", 83, "evt", 1.0),
            ("raw_quantile_n83", 83, "quantile", 1.0),
            ("pca_adjusted_n72", 72, "quantile", 1.0),
            ("deduplicated_n69", 69, "quantile", 1.0),
            ("empirical_n72_sigma065", 72, "quantile", 0.65),
            ("post_audit_raw_n89", 89, "quantile", 1.0),
            ("post_audit_pca_n78", 78, "quantile", 1.0),
            ("final_family_raw_n93", 93, "quantile", 1.0),
            ("final_family_pca_n82", 82, "quantile", 1.0),
            ("final_family_sigma065_n82", 82, "quantile", 0.65),
        ]

    rows: Dict[str, Any] = {
        "observed_sr": round(float(obs_sr), 4),
        "n_observations": int(n_obs),
        "skewness": round(float(skew), 4),
        "kurtosis_pearson": round(float(kurt), 4),
        "bldp_se_annual": round(se_a, 4),
    }
    for key, N, formula, sigma in ledger_specs:
        if N <= 1:
            hurdle = 0.0
        elif formula == "evt":
            hurdle = sigma * (
                (1.0 - euler / np.log(N)) * np.sqrt(2.0 * np.log(N))
                + euler / np.sqrt(2.0 * np.log(N))
            )
        else:
            hurdle = sigma * (
                (1.0 - euler) * stats.norm.ppf(1.0 - 1.0 / N)
                + euler * stats.norm.ppf(1.0 - 1.0 / (N * np.e))
            )
        z = (obs_sr - hurdle) / se_a
        rows[key] = {
            "n_trials": N,
            "sigma": sigma,
            "hurdle": round(float(hurdle), 4),
            "z_stat": round(float(z), 4),
            "dsr_p_val": round(float(stats.norm.cdf(z)), 4),
        }
    return rows


def build_audited_canonical_panel(sector_map: Dict[str, str], syms: List[str]) -> Tuple[pd.DataFrame, List[pd.Timestamp], Dict[str, Any]]:
    """
    Constructs clean daily panel across all 187 audited symbols:
    - Converts raw UTC timestamps to IST trading dates
    - Drops zero-volume daily bars and non-Mon-Fri / partial sessions (<100 stocks)
    - Adjusts BAJFINANCE.NS 4:1 bonus (5x pre-2025-06-16)
    - Causally stitches SIEMENS.NS & VEDL.NS spin-off ex-dates into a continuity price index
    """
    raw_daily_list = []
    audit_counts = {
        "symbols_loaded": 0,
        "ireda_shifted_bars": 0,
        "dropped_zero_vol_bars": 0,
        "duplicate_ist_dates_collapsed": 0,
        "demerger_ex_bars_neutralized": 0,
    }

    for sym in syms:
        files = sorted((PROJECT_ROOT / "data/silver/ohlcv" / sym).rglob("*.parquet"))
        df = pd.concat(
            [pd.read_parquet(f, columns=["timestamp", "open", "high", "low", "close", "volume"]) for f in files],
            ignore_index=True,
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])

        if sym == "IREDA.NS":
            audit_counts["ireda_shifted_bars"] = int((df["timestamp"].dt.strftime("%H:%M:%S") == "18:30:00").sum())

        df["ist_date"] = (
            df["timestamp"].dt.tz_convert("Asia/Kolkata").dt.normalize().dt.tz_localize(None).dt.tz_localize("UTC")
        )
        df = df[df["ist_date"].dt.dayofweek < 5]

        daily = df.groupby("ist_date", as_index=False).agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"),
            close=("close", "last"), volume=("volume", "sum"),
        ).rename(columns={"ist_date": "timestamp"}).sort_values("timestamp").reset_index(drop=True)

        n_zv = int((daily["volume"] <= 0).sum())
        audit_counts["dropped_zero_vol_bars"] += n_zv
        daily = daily[daily["volume"] > 0].reset_index(drop=True)

        if sym == "BAJFINANCE.NS":
            mask = daily["timestamp"] < pd.Timestamp("2025-06-16", tz="UTC")
            for c in ["open", "high", "low", "close"]:
                daily.loc[mask, c] = daily.loc[mask, c] / 5.0
            daily.loc[mask, "volume"] = daily.loc[mask, "volume"] * 5.0

        daily["symbol"] = sym
        raw_daily_list.append(daily)
        audit_counts["symbols_loaded"] += 1

    all_daily = pd.concat(raw_daily_list, ignore_index=True)
    dc = all_daily.groupby("timestamp")["symbol"].count()
    clean_dates = sorted(dc[dc >= 100].index)
    all_daily = all_daily[all_daily["timestamp"].isin(clean_dates)].sort_values(["symbol", "timestamp"]).reset_index(drop=True)

    feat_frames = []
    for sym, grp in all_daily.groupby("symbol", sort=False):
        g = grp.sort_values("timestamp").reset_index(drop=True).copy()
        if len(g) < 100:
            continue

        # Causal total-return continuity price series (neutralizes pre-announced spin-off jumps strictly from ex-date forward)
        ex_dt = DEMERGER_EX_DATES.get(sym)
        raw_c = g["close"].values.astype(float)
        raw_o = g["open"].values.astype(float)
        raw_h = g["high"].values.astype(float)
        raw_l = g["low"].values.astype(float)

        c_clean = raw_c.copy()
        ex_idx: Optional[int] = None
        if ex_dt is not None:
            hits = np.where(g["timestamp"].values >= np.datetime64(ex_dt.tz_localize(None)))[0]
            if len(hits) > 0 and hits[0] > 0:
                ex_idx = int(hits[0])
                # Build continuity-adjusted series ONLY backward in indicator arrays strictly for t >= ex_idx,
                # or equivalently scale future prices forward by cumulative jump factor so history stays causal!
                ratio = raw_c[ex_idx - 1] / raw_c[ex_idx]
                c_clean[ex_idx:] = raw_c[ex_idx:] * ratio
                g_feat_in = g.copy()
                for col in ["open", "high", "low", "close"]:
                    arr = g_feat_in[col].values.astype(float)
                    arr[ex_idx:] = arr[ex_idx:] * ratio
                    g_feat_in[col] = arr
                audit_counts["demerger_ex_bars_neutralized"] += 1
            else:
                g_feat_in = g
        else:
            g_feat_in = g

        feat_df = engineer_features(g_feat_in, include_daily_features=False)
        # Restore exact raw open/close on g for physical fill accounting while keeping causal continuity features/momentum
        feat_df["open"] = raw_o
        feat_df["high"] = raw_h
        feat_df["low"] = raw_l
        feat_df["close"] = raw_c
        feat_df["cont_close"] = c_clean
        feat_df["symbol"] = sym
        feat_df["industry"] = sector_map.get(sym, "General")
        feat_df["forward_return"] = (pd.Series(c_clean).shift(-1) / pd.Series(c_clean)) - 1.0
        feat_df["mom_12m"] = (pd.Series(c_clean).shift(1) / pd.Series(c_clean).shift(253)) - 1.0

        # Also track raw continuity-adjusted next O2O, O2C, Lag1 returns (neutralizing the spin-off ex-gap only!)
        o_cont = g_feat_in["open"].values.astype(float)
        feat_df["ret_o2o"] = (pd.Series(o_cont).shift(-2) / pd.Series(o_cont).shift(-1)) - 1.0
        feat_df["ret_o2c"] = (pd.Series(c_clean).shift(-1) / pd.Series(o_cont).shift(-1)) - 1.0
        feat_df["ret_lag"] = (pd.Series(c_clean).shift(-2) / pd.Series(c_clean).shift(-1)) - 1.0

        feat_df["is_demerger_gap"] = False
        if ex_idx is not None:
            # Exclude ex_date overnight transition bar from GBDT training target while keeping neutral 0.0 continuity in eval
            feat_df.loc[ex_idx - 1, "is_demerger_gap"] = True
            feat_df.loc[ex_idx - 1, "forward_return"] = 0.0
            feat_df.loc[ex_idx - 1, "ret_lag"] = 0.0
            if ex_idx >= 2:
                feat_df.loc[ex_idx - 2, "ret_o2o"] = 0.0
            feat_df.loc[ex_idx - 1, "ret_o2o"] = 0.0

        feat_frames.append(feat_df)

    panel = pd.concat(feat_frames, ignore_index=True)
    panel = panel.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    panel["demeaned_forward_return"] = demean_target_by_sector(
        panel, target_col="forward_return", sector_col="industry", timestamp_col="timestamp"
    )

    audit_counts["clean_dates_count"] = len(clean_dates)
    audit_counts["clean_date_start"] = str(clean_dates[0].date())
    audit_counts["clean_date_end"] = str(clean_dates[-1].date())
    audit_counts["panel_rows"] = len(panel)
    logger.info("Audited Canonical Panel built: %s", audit_counts)
    return panel, clean_dates, audit_counts


def simulate_chassis_paths(
    oos_df: pd.DataFrame,
    ret_map: Dict[Tuple[pd.Timestamp, str], Dict[str, float]],
    label: str,
    mode: str = "full_erc",
    p_buy: float = P_BUY,
    p_hold: float = P_HOLD,
    n_trials_raw: int = 90,
    n_trials_pca: int = 79,
    n_trials_dedup: int = 76,
    keep_series: bool = False,
) -> Dict[str, Any]:
    """
    Unified Engine-Chassis simulator across C2C, O2O (+ spread sensitivity), O2C, and 1d-Lag Close.
    mode in {'full_erc', 'base_mom', 'tilt_res', 'unbuffered_erc'}
    """
    daily_records = []
    for t, grp in oos_df.groupby("timestamp"):
        valid = grp.dropna(subset=["score", "mom_12m", "forward_return", "demeaned_forward_return"]).copy()
        if len(valid) < 20:
            continue
        s, m = valid["score"].values, valid["mom_12m"].values
        slope, intercept, _, _, _ = stats.linregress(m, s)
        valid["gbdt_res"] = s - (slope * m + intercept)
        valid["z_mom"] = (m - np.mean(m)) / (np.std(m) + 1e-12)
        valid["z_res"] = (valid["gbdt_res"] - np.mean(valid["gbdt_res"])) / (np.std(valid["gbdt_res"]) + 1e-12)

        if mode == "base_mom":
            valid["composite_score"] = valid["z_mom"]
        elif mode == "tilt_res":
            valid["composite_score"] = valid["z_res"]
        else:
            valid["composite_score"] = W_MOM * valid["z_mom"] + W_RES * valid["z_res"]

        valid["rank_pct"] = valid.groupby("industry")["composite_score"].transform(
            lambda x: pd.Series(0.5, index=x.index) if len(x) <= 1 else (x.rank(method="average") - 1.0) / (len(x) - 1.0)
        )
        daily_records.append(valid)

    clean = pd.concat(daily_records, ignore_index=True)
    dates = sorted(clean["timestamp"].unique())

    prev_pos: Dict[str, float] = {}
    rows = []
    comp_ics = []

    eff_buy = p_buy
    eff_hold = p_buy if mode == "unbuffered_erc" else p_hold

    for t in dates:
        grp = clean[clean["timestamp"] == t]
        ic_c, _ = stats.spearmanr(grp["composite_score"], grp["demeaned_forward_return"])
        if not np.isnan(ic_c):
            comp_ics.append(ic_c)

        cur_pos: Dict[str, float] = {}
        for _, r in grp.iterrows():
            sym, pct = r["symbol"], r["rank_pct"]
            ow = prev_pos.get(sym, 0.0)
            is_l = (pct >= 1.0 - eff_buy) or ((pct >= 1.0 - eff_hold) and ow > 0.0)
            is_s = (pct <= eff_buy) or ((pct <= eff_hold) and ow < 0.0)
            cur_pos[sym] = 1.0 if (is_l and not is_s) else (-1.0 if (is_s and not is_l) else 0.0)

        nl = max(1, sum(1 for v in cur_pos.values() if v > 0))
        ns = max(1, sum(1 for v in cur_pos.values() if v < 0))
        tw = {s: (0.5 / nl if cur_pos.get(s, 0) > 0 else (-0.5 / ns if cur_pos.get(s, 0) < 0 else 0.0)) for s in grp["symbol"]}
        all_s = set(tw) | set(prev_pos)

        dw_tot, fric = 0.0, 0.0
        for s in all_s:
            dw = abs(tw.get(s, 0.0) - prev_pos.get(s, 0.0))
            dw_tot += dw
            fric += dw * (CASH_SINGLE_LEG if s in NON_FNO_SYMBOLS else FNO_SINGLE_LEG)
        prev_pos = tw

        rets_y = dict(zip(grp["symbol"], grp["forward_return"]))
        g_c2c = sum(tw.get(s, 0.0) * rets_y.get(s, 0.0) for s in all_s)
        g_o2o = sum(tw.get(s, 0.0) * (ret_map.get((t, s), {}).get("ret_o2o", 0.0) if pd.notna(ret_map.get((t, s), {}).get("ret_o2o", np.nan)) else 0.0) for s in all_s)
        g_o2c = sum(tw.get(s, 0.0) * (ret_map.get((t, s), {}).get("ret_o2c", 0.0) if pd.notna(ret_map.get((t, s), {}).get("ret_o2c", np.nan)) else 0.0) for s in all_s)
        g_lag = sum(tw.get(s, 0.0) * (ret_map.get((t, s), {}).get("ret_lag", 0.0) if pd.notna(ret_map.get((t, s), {}).get("ret_lag", np.nan)) else 0.0) for s in all_s)

        # Equal-weight benchmark on same date
        eq_bench = float(grp["forward_return"].mean())

        rows.append({
            "timestamp": t,
            "date_str": str(pd.Timestamp(t).date()),
            "turn": dw_tot * 0.5,
            "fric": fric,
            "g_c2c": g_c2c,
            "g_o2o": g_o2o,
            "g_o2c": g_o2c,
            "g_lag": g_lag,
            "eq_bench": eq_bench,
        })

    df = pd.DataFrame(rows)

    def summarize(g_arr: np.ndarray, extra_rt_bps: float = 0.0) -> Dict[str, Any]:
        extra_f = df["turn"].values * (extra_rt_bps * 1e-4)
        n_arr = g_arr - df["fric"].values - extra_f
        g_mean = float(np.mean(g_arr))
        n_mean = float(np.mean(n_arr))
        n_std = float(np.std(n_arr, ddof=1))
        g_std = float(np.std(g_arr, ddof=1))
        gsr = float(g_mean / (g_std + 1e-12) * ANNUALIZATION_DAILY)
        nsr = float(n_mean / (n_std + 1e-12) * ANNUALIZATION_DAILY)
        cum = np.cumprod(1.0 + n_arr)
        mdd = float(np.min((cum - np.maximum.accumulate(cum)) / np.maximum.accumulate(cum)) * 100.0)
        return {
            "n_days": len(df),
            "gross_sharpe": round(gsr, 4),
            "net_sharpe": round(nsr, 4),
            "gross_arr_pct": round(g_mean * 252.0 * 100.0, 2),
            "net_arr_pct": round(n_mean * 252.0 * 100.0, 2),
            "ann_vol_pct": round(n_std * ANNUALIZATION_DAILY * 100.0, 2),
            "max_drawdown_pct": round(mdd, 2),
            "daily_turnover_pct": round(float(df["turn"].mean() * 100.0), 2),
            "annual_fee_drag_pct": round(float((g_mean - n_mean) * 252.0 * 100.0), 2),
            "skewness": round(float(stats.skew(n_arr)), 4),
            "kurtosis": round(float(stats.kurtosis(n_arr, fisher=False)), 4),
        }

    c2c_s = summarize(df["g_c2c"].values)
    o2o_s = summarize(df["g_o2o"].values)
    o2o_p2 = summarize(df["g_o2o"].values, 2.0)
    o2o_p3 = summarize(df["g_o2o"].values, 3.0)
    o2o_p5 = summarize(df["g_o2o"].values, 5.0)
    o2c_s = summarize(df["g_o2c"].values)
    lag_s = summarize(df["g_lag"].values)

    comp_ic_m, _, comp_ic_t, _ = nw_hac(np.array(comp_ics), 5)

    specs = [
        ("isolated_n1", 1, "quantile", 1.0),
        ("raw_evt_n83", 83, "evt", 1.0),
        ("raw_quantile_n83", 83, "quantile", 1.0),
        ("pca_adjusted_n72", 72, "quantile", 1.0),
        ("deduplicated_n69", 69, "quantile", 1.0),
        ("empirical_n72_sigma065", 72, "quantile", 0.65),
        ("post_audit_n89", 89, "quantile", 1.0),
        (f"actual_raw_n{n_trials_raw}", n_trials_raw, "quantile", 1.0),
        (f"actual_pca_n{n_trials_pca}", n_trials_pca, "quantile", 1.0),
        (f"actual_dedup_n{n_trials_dedup}", n_trials_dedup, "quantile", 1.0),
        (f"actual_sigma065_n{n_trials_pca}", n_trials_pca, "quantile", 0.65),
        ("final_family_raw_n93", 93, "quantile", 1.0),
        ("final_family_pca_n82", 82, "quantile", 1.0),
        ("final_family_sigma065_n82", 82, "quantile", 0.65),
    ]

    out: Dict[str, Any] = {
        "label": label,
        "start_date": str(dates[0].date()),
        "end_date": str(dates[-1].date()),
        "n_days": len(df),
        "composite_rank_ic": round(comp_ic_m, 4),
        "composite_rank_ic_t": round(comp_ic_t, 3),
        "regimes": {
            "contemporaneous_close": c2c_s,
            "next_open_to_open": o2o_s,
            "next_open_to_open_plus2bps_rt": o2o_p2,
            "next_open_to_open_plus3bps_rt": o2o_p3,
            "next_open_to_open_plus5bps_rt": o2o_p5,
            "next_open_to_close": o2c_s,
            "lag_1d_close": lag_s,
        },
        "dsr_c2c": compute_dsr_grid(c2c_s["net_sharpe"], len(df), c2c_s["skewness"], c2c_s["kurtosis"], specs),
        "dsr_o2o": compute_dsr_grid(o2o_s["net_sharpe"], len(df), o2o_s["skewness"], o2o_s["kurtosis"], specs),
    }

    if keep_series:
        out["daily_series"] = {
            "dates": df["date_str"].tolist(),
            "net_c2c": (df["g_c2c"].values - df["fric"].values).round(8).tolist(),
            "net_o2o": (df["g_o2o"].values - df["fric"].values).round(8).tolist(),
            "eq_bench": df["eq_bench"].round(8).tolist(),
        }

    logger.info("[%s | %s] N=%d (%s..%s) | C2C NetSR=%.4f | O2O NetSR=%.4f (Lag1=%.4f)",
                label, mode, len(df), dates[0].date(), dates[-1].date(),
                c2c_s["net_sharpe"], o2o_s["net_sharpe"], lag_s["net_sharpe"])
    return out


def run_walkforward_gbdt_custom(
    panel_df: pd.DataFrame,
    fold_windows: List[Tuple[List[pd.Timestamp], List[pd.Timestamp]]],
    label: str,
    eval_standalone_trading: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Trains LightGBMLambdaRankIC on specified (train_dates, test_dates) fold pairs."""
    non_feature_cols = {
        "timestamp", "symbol", "industry", "open", "high", "low", "close", "volume",
        "cont_close", "forward_return", "demeaned_forward_return", "mom_12m",
        "ret_o2o", "ret_o2c", "ret_lag", "is_demerger_gap", "Dividends", "Stock Splits",
        "exchange", "availability_timestamp", "_row_order",
    }
    feature_cols = [c for c in panel_df.columns if c not in non_feature_cols and np.issubdtype(panel_df[c].dtype, np.number)]
    records = []
    fold_ic_rows = []
    daily_ic_all = []
    daily_res_ic_all = []

    # Standalone GBDT discrete-fold & daily-dynamic trackers (for Trial 90 Trial-81-style reconciliation)
    disc_ret_pred, disc_ret_unc = [], []
    disc_turn_pred, disc_turn_unc = [], []
    dyn_ret_pred = []
    dyn_turn_pred = []
    prev_disc_w_p: Dict[str, float] = {}
    prev_disc_w_u: Dict[str, float] = {}
    prev_dyn_w_p: Dict[str, float] = {}

    for k, (tr_dates, te_dates) in enumerate(fold_windows):
        gap_col = panel_df["is_demerger_gap"] if "is_demerger_gap" in panel_df.columns else pd.Series(False, index=panel_df.index)
        tr_mask = panel_df["timestamp"].isin(tr_dates) & panel_df["demeaned_forward_return"].notna() & (~gap_col)
        te_mask = panel_df["timestamp"].isin(te_dates) & panel_df["demeaned_forward_return"].notna()

        df_tr = panel_df[tr_mask].copy()
        df_te = panel_df[te_mask].copy()
        if df_tr.empty or df_te.empty:
            continue

        for c in feature_cols:
            med = df_tr[c].median()
            df_tr[c] = df_tr[c].fillna(med)
            df_te[c] = df_te[c].fillna(med)

        df_tr = df_tr.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
        df_te = df_te.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
        tr_groups = df_tr.groupby("timestamp", sort=True).size().tolist()

        model = LightGBMLambdaRankIC(
            n_estimators=100, learning_rate=0.03, num_leaves=8, max_depth=3,
            min_child_samples=50, feature_fraction=0.7, sigma=1.0, random_state=42 + k,
        )
        model.fit(df_tr[feature_cols], df_tr["demeaned_forward_return"], groups=tr_groups)
        df_te["score"] = model.predict(df_te[feature_cols])
        df_te["fold"] = k + 1

        if eval_standalone_trading:
            unc_scores, _ = model.predict_with_uncertainty(df_te[feature_cols], n_slices=5)
            df_te["score_unc"] = unc_scores

        d_ics, d_res_ics = [], []
        active_dates = sorted([t for t, g in df_te.groupby("timestamp") if len(g) >= 20])
        for t in active_dates:
            grp = df_te[df_te["timestamp"] == t]
            ic, _ = stats.spearmanr(grp["score"], grp["demeaned_forward_return"])
            if not np.isnan(ic):
                d_ics.append(ic)
                daily_ic_all.append(ic)
            vr = grp.dropna(subset=["mom_12m"])
            if len(vr) >= 20:
                sl, icp, _, _, _ = stats.linregress(vr["mom_12m"].values, vr["score"].values)
                ric, _ = stats.spearmanr(vr["score"].values - (sl * vr["mom_12m"].values + icp), vr["demeaned_forward_return"].values)
                if not np.isnan(ric):
                    d_res_ics.append(ric)
                    daily_res_ic_all.append(ric)

        if eval_standalone_trading and len(active_dates) > 0:
            # Discrete-fold rebalancing (quintiles top/bottom 20% at fold day 1) for both 100-tree & 5-checkpoint unc
            for sc_col, prev_map, r_list, t_list in [
                ("score", prev_disc_w_p, disc_ret_pred, disc_turn_pred),
                ("score_unc", prev_disc_w_u, disc_ret_unc, disc_turn_unc),
            ]:
                d0 = df_te[df_te["timestamp"] == active_dates[0]].copy()
                d0["w"] = construct_sector_neutral_weights(d0, score_col=sc_col, sector_col="industry", timestamp_col="timestamp", top_pct=0.20, bottom_pct=0.20)
                w_hold = dict(zip(d0["symbol"], d0["w"]))
                all_s = set(w_hold) | set(prev_map)
                dw_tot = sum(abs(w_hold.get(s, 0.0) - prev_map.get(s, 0.0)) for s in all_s)
                f_cost = sum(abs(w_hold.get(s, 0.0) - prev_map.get(s, 0.0)) * (CASH_SINGLE_LEG if s in NON_FNO_SYMBOLS else FNO_SINGLE_LEG) for s in all_s)
                prev_map.clear()
                prev_map.update(w_hold)
                t_list.append(dw_tot * 0.5)
                for idx_t, t in enumerate(active_dates):
                    g_t = df_te[df_te["timestamp"] == t]
                    rm = dict(zip(g_t["symbol"], g_t["forward_return"]))
                    g_r = sum(w_hold.get(s, 0.0) * rm.get(s, 0.0) for s in w_hold)
                    r_list.append(g_r - (f_cost if idx_t == 0 else 0.0))

            # Daily dynamic rebalancing (100-tree predict())
            df_te["dyn_w"] = construct_sector_neutral_weights(df_te, score_col="score", sector_col="industry", timestamp_col="timestamp", top_pct=0.20, bottom_pct=0.20)
            for t in active_dates:
                g_t = df_te[df_te["timestamp"] == t]
                w_cur = dict(zip(g_t["symbol"], g_t["dyn_w"]))
                all_s = set(w_cur) | set(prev_dyn_w_p)
                dw_tot = sum(abs(w_cur.get(s, 0.0) - prev_dyn_w_p.get(s, 0.0)) for s in all_s)
                f_cost = sum(abs(w_cur.get(s, 0.0) - prev_dyn_w_p.get(s, 0.0)) * (CASH_SINGLE_LEG if s in NON_FNO_SYMBOLS else FNO_SINGLE_LEG) for s in all_s)
                prev_dyn_w_p.clear()
                prev_dyn_w_p.update(w_cur)
                rm = dict(zip(g_t["symbol"], g_t["forward_return"]))
                g_r = sum(w_cur.get(s, 0.0) * rm.get(s, 0.0) for s in w_cur)
                dyn_ret_pred.append(g_r - f_cost)
                dyn_turn_pred.append(dw_tot * 0.5)

        fold_ic_rows.append({
            "fold": k + 1,
            "train_start": str(tr_dates[0].date()),
            "train_end": str(tr_dates[-1].date()),
            "n_train_dates": len(tr_dates),
            "test_start": str(te_dates[0].date()),
            "test_end": str(te_dates[-1].date()),
            "n_test_active_days": len(active_dates),
            "mean_rank_ic": float(np.mean(d_ics)) if d_ics else 0.0,
            "n_res_days": len(d_res_ics),
            "mean_res_ic": float(np.mean(d_res_ics)) if d_res_ics else np.nan,
        })
        keep_cols = ["timestamp", "symbol", "industry", "score", "mom_12m", "forward_return", "demeaned_forward_return", "fold"]
        records.append(df_te[keep_cols])

    oos_df = pd.concat(records, ignore_index=True)

    f_arr = np.array([r["mean_rank_ic"] for r in fold_ic_rows])
    f_se = float(np.std(f_arr, ddof=1) / np.sqrt(len(f_arr)))
    f_t = float(np.mean(f_arr) / f_se)
    f_p = float(2.0 * (1.0 - stats.t.cdf(abs(f_t), df=len(f_arr) - 1)))

    res_arr = np.array([r["mean_res_ic"] for r in fold_ic_rows if pd.notna(r["mean_res_ic"])])
    r_se = float(np.std(res_arr, ddof=1) / np.sqrt(len(res_arr)))
    r_t = float(np.mean(res_arr) / r_se)
    r_p = float(2.0 * (1.0 - stats.t.cdf(abs(r_t), df=len(res_arr) - 1)))

    hac_ic_m, hac_ic_se5, hac_ic_t5, hac_ic_p5 = nw_hac(np.array(daily_ic_all), 5)
    _, hac_ic_se21, hac_ic_t21, hac_ic_p21 = nw_hac(np.array(daily_ic_all), 21)
    hac_r_m, _, hac_r_t5, hac_r_p5 = nw_hac(np.array(daily_res_ic_all), 5)
    _, _, hac_r_t21, hac_r_p21 = nw_hac(np.array(daily_res_ic_all), 21)

    ic_stats: Dict[str, Any] = {
        "n_folds": len(fold_ic_rows),
        "total_oos_active_days": len(daily_ic_all),
        "positive_ic_folds": f"{int(np.sum(f_arr > 0))}/{len(f_arr)}",
        "fold_mean_ic": round(float(np.mean(f_arr)), 6),
        "fold_se": round(f_se, 6),
        "fold_t": round(f_t, 4),
        "fold_p": float(f_p),
        "daily_hac_ic_mean": round(hac_ic_m, 4),
        "daily_hac_l5_se": round(hac_ic_se5, 5),
        "daily_hac_l5_t": round(hac_ic_t5, 3),
        "daily_hac_l5_p": float(hac_ic_p5),
        "daily_hac_l21_t": round(hac_ic_t21, 3),
        "daily_hac_l21_p": float(hac_ic_p21),
        "positive_res_folds": f"{int(np.sum(res_arr > 0))}/{len(res_arr)}",
        "fold_mean_res_ic": round(float(np.mean(res_arr)), 6),
        "fold_res_se": round(r_se, 6),
        "fold_res_t": round(r_t, 4),
        "fold_res_p": float(r_p),
        "daily_hac_res_mean": round(hac_r_m, 4),
        "daily_hac_res_l5_t": round(hac_r_t5, 3),
        "daily_hac_res_l21_t": round(hac_r_t21, 3),
    }

    if eval_standalone_trading:
        def sr_stat(arr: List[float], turns: List[float]) -> Dict[str, Any]:
            a = np.asarray(arr, dtype=float)
            m = float(np.mean(a))
            s = float(np.std(a, ddof=1))
            sr = float(m / (s + 1e-12) * ANNUALIZATION_DAILY)
            return {
                "n_days": len(a),
                "net_sharpe": round(sr, 4),
                "net_arr_pct": round(m * 252.0 * 100.0, 2),
                "ann_vol_pct": round(s * ANNUALIZATION_DAILY * 100.0, 2),
                "avg_rebal_turnover_pct": round(float(np.mean(turns) * 100.0), 2),
            }
        ic_stats["standalone_gbdt_trading"] = {
            "discrete_fold_100tree_predict": sr_stat(disc_ret_pred, disc_turn_pred),
            "discrete_fold_5ckpt_uncertainty": sr_stat(disc_ret_unc, disc_turn_unc),
            "daily_dynamic_100tree_predict": sr_stat(dyn_ret_pred, dyn_turn_pred),
        }

    logger.info("[%s] Folds=%d, ActiveDays=%d | FoldMeanIC=%+.4f (t=%.3f, pos=%s) | ResIC=%+.4f (pos=%s)",
                label, ic_stats["n_folds"], ic_stats["total_oos_active_days"],
                ic_stats["fold_mean_ic"], ic_stats["fold_t"], ic_stats["positive_ic_folds"],
                ic_stats["fold_mean_res_ic"], ic_stats["positive_res_folds"])
    return oos_df, {"ic_stats": ic_stats, "fold_rows": fold_ic_rows}


def make_ret_map(panel_df: pd.DataFrame) -> Dict[Tuple[pd.Timestamp, str], Dict[str, float]]:
    return panel_df.set_index(["timestamp", "symbol"])[["ret_o2o", "ret_o2c", "ret_lag"]].to_dict("index")


def main() -> None:
    audit_path = PROJECT_ROOT / "data/reports/universe/nifty_universe_eligibility_audit.json"
    sector_map = load_universe_sector_mapping(audit_path)
    with open(audit_path, "r", encoding="utf-8") as f:
        syms = [s["symbol"] for s in json.load(f)["surviving_universe"]]

    # 1. Build audited canonical clean panel (all 187 series remediated)
    panel_clean, clean_dates, audit_counts = build_audited_canonical_panel(sector_map, syms)
    ret_map_clean = make_ret_map(panel_clean)

    # -----------------------------------------------------------------------
    # TRIAL 90: Canonical Clean Pipeline (252 train / 21 test across 723 clean Mon-Fri NSE dates)
    # -----------------------------------------------------------------------
    logger.info("=== TRIAL 90: CANONICAL CLEAN PIPELINE (252 TRAIN / 21 TEST, AUDITED) ===")
    n_folds_90 = (len(clean_dates) - 252) // 21
    windows_90 = [
        (clean_dates[k * 21 : k * 21 + 252], clean_dates[k * 21 + 252 : (k + 1) * 21 + 252])
        for k in range(n_folds_90)
    ]
    oos_90, ic_90 = run_walkforward_gbdt_custom(panel_clean, windows_90, "Trial90_CanonicalClean", eval_standalone_trading=True)
    ec_90_full = simulate_chassis_paths(oos_90, ret_map_clean, "Trial90_Full_ERC", mode="full_erc", n_trials_raw=90, n_trials_pca=79, n_trials_dedup=76, keep_series=True)
    ec_90_base_s = simulate_chassis_paths(oos_90, ret_map_clean, "Trial90_Base_Mom", mode="base_mom", n_trials_raw=90, n_trials_pca=79, n_trials_dedup=76, keep_series=True)
    ec_90_tilt_s = simulate_chassis_paths(oos_90, ret_map_clean, "Trial90_Tilt_GBDT", mode="tilt_res", n_trials_raw=90, n_trials_pca=79, n_trials_dedup=76, keep_series=True)
    ec_90_base = {k: v for k, v in ec_90_base_s.items() if k != "daily_series"}
    ec_90_tilt = {k: v for k, v in ec_90_tilt_s.items() if k != "daily_series"}
    ec_90_unbuf = simulate_chassis_paths(oos_90, ret_map_clean, "Trial90_Unbuffered_12_12", mode="unbuffered_erc", n_trials_raw=90, n_trials_pca=79, n_trials_dedup=76)

    # -----------------------------------------------------------------------
    # TRIAL 91: Original Calendar Panel Union Retrained WITHOUT IREDA.NS (Attribution Arm 1)
    # -----------------------------------------------------------------------
    logger.info("=== TRIAL 91: ORIGINAL CALENDAR RETRAINED WITHOUT IREDA.NS ===")
    panel_orig = pd.read_parquet(PROJECT_ROOT / "data/silver/cache/daily_gbdt_feature_panel.parquet")
    panel_orig["timestamp"] = pd.to_datetime(panel_orig["timestamp"], utc=True)
    panel_91 = panel_orig[panel_orig["symbol"] != "IREDA.NS"].sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    # Use legacy return lookup aligned on clean Mon-Fri dates (just like original run)
    dc_91 = panel_91.groupby("timestamp")["symbol"].count()
    eq_dates_91 = sorted(dc_91[dc_91 >= 50].index)
    p91_eq = panel_91[panel_91["timestamp"].isin(eq_dates_91)].sort_values(["symbol", "timestamp"]).copy()
    p91_eq["o1"] = p91_eq.groupby("symbol")["open"].shift(-1)
    p91_eq["c1"] = p91_eq.groupby("symbol")["close"].shift(-1)
    p91_eq["o2"] = p91_eq.groupby("symbol")["open"].shift(-2)
    p91_eq["c2"] = p91_eq.groupby("symbol")["close"].shift(-2)
    p91_eq["ret_o2o"] = p91_eq["o2"] / p91_eq["o1"] - 1.0
    p91_eq["ret_o2c"] = p91_eq["c1"] / p91_eq["o1"] - 1.0
    p91_eq["ret_lag"] = p91_eq["c2"] / p91_eq["c1"] - 1.0
    ret_map_91 = make_ret_map(p91_eq)

    dates_91 = sorted(panel_91["timestamp"].unique())
    n_folds_91 = (len(dates_91) - 252) // 21
    windows_91 = [
        (dates_91[k * 21 : k * 21 + 252], dates_91[k * 21 + 252 : (k + 1) * 21 + 252])
        for k in range(n_folds_91)
    ]
    oos_91, ic_91 = run_walkforward_gbdt_custom(panel_91, windows_91, "Trial91_OrigCal_NoIREDA")
    ec_91 = simulate_chassis_paths(oos_91, ret_map_91, "Trial91_OrigCal_NoIREDA", mode="full_erc", n_trials_raw=91, n_trials_pca=80, n_trials_dedup=77)

    # -----------------------------------------------------------------------
    # TRIAL 92: Canonical Clean Calendar with 201-Day Train Window (Attribution Arm 2)
    # -----------------------------------------------------------------------
    logger.info("=== TRIAL 92: CANONICAL CLEAN CALENDAR WITH 201-DAY TRAIN ===")
    windows_92 = [
        (clean_dates[k * 21 + 252 - 201 : k * 21 + 252], clean_dates[k * 21 + 252 : (k + 1) * 21 + 252])
        for k in range(n_folds_90)
    ]
    oos_92, ic_92 = run_walkforward_gbdt_custom(panel_clean, windows_92, "Trial92_CleanCal_201Train")
    ec_92 = simulate_chassis_paths(oos_92, ret_map_clean, "Trial92_CleanCal_201Train", mode="full_erc", n_trials_raw=92, n_trials_pca=81, n_trials_dedup=78)

    # -----------------------------------------------------------------------
    # TRIAL 93: Canonical Clean Calendar with Shifted Fold Offsets (+10 trading days, Attribution Arm 3)
    # -----------------------------------------------------------------------
    logger.info("=== TRIAL 93: CANONICAL CLEAN CALENDAR WITH +10D SHIFTED FOLD OFFSETS ===")
    offset = 10
    n_folds_93 = (len(clean_dates) - 252 - offset) // 21
    windows_93 = [
        (clean_dates[offset + k * 21 : offset + k * 21 + 252], clean_dates[offset + k * 21 + 252 : offset + (k + 1) * 21 + 252])
        for k in range(n_folds_93)
    ]
    oos_93, ic_93 = run_walkforward_gbdt_custom(panel_clean, windows_93, "Trial93_CleanCal_Shifted10d")
    ec_93 = simulate_chassis_paths(oos_93, ret_map_clean, "Trial93_CleanCal_Shifted10d", mode="full_erc", n_trials_raw=93, n_trials_pca=82, n_trials_dedup=79)

    # -----------------------------------------------------------------------
    # Original Defective Reference (Trial 83 Unified + Baseline DSR at N=83, N=89, N=93)
    # -----------------------------------------------------------------------
    oos_orig = pd.read_parquet(PROJECT_ROOT / "data/silver/cache/oos_predictions_34folds.parquet")
    oos_orig["timestamp"] = pd.to_datetime(oos_orig["timestamp"], utc=True)
    dc_no_ir = panel_orig[panel_orig["symbol"] != "IREDA.NS"].groupby("timestamp")["symbol"].count()
    eq_dates_orig = sorted(dc_no_ir[dc_no_ir >= 50].index)
    p_orig_eq = panel_orig[panel_orig["timestamp"].isin(eq_dates_orig)].sort_values(["symbol", "timestamp"]).copy()
    p_orig_eq["o1"] = p_orig_eq.groupby("symbol")["open"].shift(-1)
    p_orig_eq["c1"] = p_orig_eq.groupby("symbol")["close"].shift(-1)
    p_orig_eq["o2"] = p_orig_eq.groupby("symbol")["open"].shift(-2)
    p_orig_eq["c2"] = p_orig_eq.groupby("symbol")["close"].shift(-2)
    p_orig_eq["ret_o2o"] = p_orig_eq["o2"] / p_orig_eq["o1"] - 1.0
    p_orig_eq["ret_o2c"] = p_orig_eq["c1"] / p_orig_eq["o1"] - 1.0
    p_orig_eq["ret_lag"] = p_orig_eq["c2"] / p_orig_eq["c1"] - 1.0
    ret_map_orig = make_ret_map(p_orig_eq)
    ec_orig = simulate_chassis_paths(oos_orig, ret_map_orig, "Trial83_Defective_458d", mode="full_erc", n_trials_raw=83, n_trials_pca=72, n_trials_dedup=69, keep_series=True)

    # Merge existing Trials 88-89 summary for completeness
    t88_89_path = PROJECT_ROOT / "data/reports/universe/trial88_89_clean_calendar_sensitivity_report.json"
    t88_89 = json.load(open(t88_89_path)) if t88_89_path.exists() else {}

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_hygiene_summary": audit_counts,
        "trial_90_canonical_clean": {
            **ic_90,
            "full_erc": {k: v for k, v in ec_90_full.items() if k != "daily_series"},
            "ablation": {
                "base_book": ec_90_base,
                "tilt_book": ec_90_tilt,
                "unbuffered_12_12": ec_90_unbuf,
                "full_trial_90": {k: v for k, v in ec_90_full.items() if k != "daily_series"},
            },
        },
        "trial_91_orig_cal_retrained_no_ireda": {**ic_91, "engine_chassis": ec_91},
        "trial_92_clean_cal_201_train": {**ic_92, "engine_chassis": ec_92},
        "trial_93_clean_cal_shifted_10d": {**ic_93, "engine_chassis": ec_93},
        "trial_83_defective_reference": {k: v for k, v in ec_orig.items() if k != "daily_series"},
        "equity_series_for_fig2": {
            "trial_90_canonical_clean": ec_90_full["daily_series"],
            "trial_90_base_mom": ec_90_base_s["daily_series"],
            "trial_90_tilt_gbdt": ec_90_tilt_s["daily_series"],
            "trial_83_defective": ec_orig["daily_series"],
        },
    }

    out_path = PROJECT_ROOT / "data/reports/universe/canonical_clean_pipeline_and_attribution_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved Canonical Clean Pipeline & Attribution report to %s", out_path)


if __name__ == "__main__":
    main()
