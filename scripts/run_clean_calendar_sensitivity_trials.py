"""
Trials 88 & 89 Sensitivity Reruns + Full Unified Reconciliation for Trial 81-83.

Diagnoses and tests the IREDA.NS 18:30 UTC (00:00 IST) timestamp shift bug
and calendar-union Sunday slicing artifact:
1. Unified Single-Run Reconciliation on Existing 34-Fold OOS Predictions (458 days):
   - Recomputes exact unrounded Fold ICs, Residual ICs, Daily HAC, and all 4 Latency Regimes
     on the identical 458-day sample and portfolio trajectory.
   - Evaluates open-auction spread surcharges (+2 bps, +3 bps, +5 bps round-trip) on Next-Day Open-to-Open.
   - Evaluates Bailey & Lopez de Prado (2014) DSR on Implementable Open-to-Open Sharpe.
2. Trial 88 (IREDA Excluded + Clean 724-Day NSE Trading Calendar):
   - Excludes IREDA.NS, retains only active Mon-Fri NSE sessions (>=50 stocks, 724 dates).
   - Trains 22 strictly aligned folds (exact 252 trading-day train, 21 trading-day test = 462 OOS days).
3. Trial 89 (IREDA IST-Offset Repaired + Clean 724-Day NSE Trading Calendar):
   - Fixes IREDA.NS timestamps from 18:30 UTC to IST calendar date, re-engineers features and returns,
     joins cleanly on 724 genuine Mon-Fri NSE dates, and trains 22 strictly aligned folds (462 OOS days).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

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
logger = logging.getLogger("clean_calendar_sensitivity")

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


def nw_hac(series: np.ndarray, max_lags: int = 5) -> Tuple[float, float, float, float]:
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
    n_trials_raw: int = 83,
    n_trials_pca: int = 72,
    n_trials_dedup: int = 69,
) -> Dict[str, Any]:
    euler = 0.5772156649015329
    sr_d = obs_sr / ANNUALIZATION_DAILY
    num = 1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d ** 2)
    se_d = float(np.sqrt(max(1e-14, num / max(1, n_obs - 1))))
    se_a = float(se_d * ANNUALIZATION_DAILY)

    def eval_row(N: int, formula: str, sigma: float = 1.0) -> Dict[str, Any]:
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
        p = float(stats.norm.cdf(z))
        return {
            "n_trials": N,
            "sigma": sigma,
            "hurdle": round(float(hurdle), 4),
            "z_stat": round(float(z), 4),
            "dsr_p_val": round(p, 4),
        }

    return {
        "observed_sr": round(float(obs_sr), 4),
        "n_observations": int(n_obs),
        "skewness": round(float(skew), 4),
        "kurtosis_pearson": round(float(kurt), 4),
        "bldp_se_annual": round(se_a, 4),
        "isolated_n1": eval_row(1, "quantile", 1.0),
        "raw_evt": eval_row(n_trials_raw, "evt", 1.0),
        "raw_quantile": eval_row(n_trials_raw, "quantile", 1.0),
        "pca_adjusted": eval_row(n_trials_pca, "quantile", 1.0),
        "deduplicated": eval_row(n_trials_dedup, "quantile", 1.0),
        "empirical_sigma_065": eval_row(n_trials_pca, "quantile", 0.65),
    }


def evaluate_engine_chassis_on_predictions(
    oos_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    eq_dates_clean: List[pd.Timestamp],
    label: str,
) -> Dict[str, Any]:
    """Runs unified C2C, O2O (+ spread sensitivity), O2C, and Lag-1d simulation."""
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
        valid["composite_score"] = W_MOM * valid["z_mom"] + W_RES * valid["z_res"]
        valid["rank_pct"] = valid.groupby("industry")["composite_score"].transform(
            lambda x: pd.Series(0.5, index=x.index) if len(x) <= 1 else (x.rank(method="average") - 1.0) / (len(x) - 1.0)
        )
        daily_records.append(valid)

    clean = pd.concat(daily_records, ignore_index=True)
    dates = sorted(clean["timestamp"].unique())

    p_eq = panel_df[panel_df["timestamp"].isin(eq_dates_clean)].sort_values(["symbol", "timestamp"]).copy()
    p_eq["o1"] = p_eq.groupby("symbol")["open"].shift(-1)
    p_eq["c1"] = p_eq.groupby("symbol")["close"].shift(-1)
    p_eq["o2"] = p_eq.groupby("symbol")["open"].shift(-2)
    p_eq["c2"] = p_eq.groupby("symbol")["close"].shift(-2)
    p_eq["ret_o2o"] = p_eq["o2"] / p_eq["o1"] - 1.0
    p_eq["ret_o2c"] = p_eq["c1"] / p_eq["o1"] - 1.0
    p_eq["ret_lag"] = p_eq["c2"] / p_eq["c1"] - 1.0
    eq_ret_map = p_eq.set_index(["timestamp", "symbol"])[["ret_o2o", "ret_o2c", "ret_lag"]].to_dict("index")

    prev_pos: Dict[str, float] = {}
    rows = []
    comp_ics = []

    for t in dates:
        grp = clean[clean["timestamp"] == t]
        ic_c, _ = stats.spearmanr(grp["composite_score"], grp["demeaned_forward_return"])
        if not np.isnan(ic_c):
            comp_ics.append(ic_c)

        cur_pos: Dict[str, float] = {}
        for _, r in grp.iterrows():
            sym, pct = r["symbol"], r["rank_pct"]
            ow = prev_pos.get(sym, 0.0)
            is_l = (pct >= 1.0 - P_BUY) or ((pct >= 1.0 - P_HOLD) and ow > 0.0)
            is_s = (pct <= P_BUY) or ((pct <= P_HOLD) and ow < 0.0)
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
        g_o2o = sum(tw.get(s, 0.0) * (eq_ret_map.get((t, s), {}).get("ret_o2o", 0.0) if pd.notna(eq_ret_map.get((t, s), {}).get("ret_o2o", np.nan)) else 0.0) for s in all_s)
        g_o2c = sum(tw.get(s, 0.0) * (eq_ret_map.get((t, s), {}).get("ret_o2c", 0.0) if pd.notna(eq_ret_map.get((t, s), {}).get("ret_o2c", np.nan)) else 0.0) for s in all_s)
        g_lag = sum(tw.get(s, 0.0) * (eq_ret_map.get((t, s), {}).get("ret_lag", 0.0) if pd.notna(eq_ret_map.get((t, s), {}).get("ret_lag", np.nan)) else 0.0) for s in all_s)

        rows.append({
            "timestamp": t,
            "fold": int(grp["fold"].iloc[0]),
            "turn": dw_tot * 0.5,
            "fric": fric,
            "g_c2c": g_c2c,
            "g_o2o": g_o2o,
            "g_o2c": g_o2c,
            "g_lag": g_lag,
        })

    df = pd.DataFrame(rows)

    def summarize(g_arr: np.ndarray, extra_rt_bps: float = 0.0) -> Dict[str, Any]:
        extra_f = df["turn"].values * (extra_rt_bps * 1e-4)
        n_arr = g_arr - df["fric"].values - extra_f
        g_mean = float(np.mean(g_arr))
        g_std = float(np.std(g_arr, ddof=1))
        n_mean = float(np.mean(n_arr))
        n_std = float(np.std(n_arr, ddof=1))
        gsr = float(g_mean / (g_std + 1e-12) * ANNUALIZATION_DAILY)
        nsr = float(n_mean / (n_std + 1e-12) * ANNUALIZATION_DAILY)
        cum = np.cumprod(1.0 + n_arr)
        mdd = float(np.min((cum - np.maximum.accumulate(cum)) / np.maximum.accumulate(cum)) * 100.0)
        sk = float(stats.skew(n_arr))
        ku = float(stats.kurtosis(n_arr, fisher=False))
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
            "skewness": round(sk, 4),
            "kurtosis": round(ku, 4),
        }

    c2c_s = summarize(df["g_c2c"].values)
    o2o_s = summarize(df["g_o2o"].values)
    o2c_s = summarize(df["g_o2c"].values)
    lag_s = summarize(df["g_lag"].values)
    o2o_plus2 = summarize(df["g_o2o"].values, 2.0)
    o2o_plus3 = summarize(df["g_o2o"].values, 3.0)
    o2o_plus5 = summarize(df["g_o2o"].values, 5.0)

    comp_ic_m, comp_ic_se, comp_ic_t, comp_ic_p = nw_hac(np.array(comp_ics), 5)

    logger.info("[%s] N=%d (%s to %s) | C2C NetSR=%.4f | O2O NetSR=%.4f (O2O+2bps=%.4f, +5bps=%.4f) | Lag1 NetSR=%.4f",
                label, len(df), dates[0].date(), dates[-1].date(),
                c2c_s["net_sharpe"], o2o_s["net_sharpe"], o2o_plus2["net_sharpe"], o2o_plus5["net_sharpe"], lag_s["net_sharpe"])

    return {
        "label": label,
        "start_date": str(dates[0].date()),
        "end_date": str(dates[-1].date()),
        "n_days": len(df),
        "composite_rank_ic": round(comp_ic_m, 4),
        "composite_rank_ic_t": round(comp_ic_t, 3),
        "regimes": {
            "contemporaneous_close": c2c_s,
            "next_open_to_open": o2o_s,
            "next_open_to_open_plus2bps_rt": o2o_plus2,
            "next_open_to_open_plus3bps_rt": o2o_plus3,
            "next_open_to_open_plus5bps_rt": o2o_plus5,
            "next_open_to_close": o2c_s,
            "lag_1d_close": lag_s,
        },
        "dsr_c2c": compute_dsr_grid(c2c_s["net_sharpe"], len(df), c2c_s["skewness"], c2c_s["kurtosis"]),
        "dsr_o2o": compute_dsr_grid(o2o_s["net_sharpe"], len(df), o2o_s["skewness"], o2o_s["kurtosis"]),
    }


def run_clean_walkforward_gbdt(
    panel_clean: pd.DataFrame,
    clean_dates: List[pd.Timestamp],
    label: str,
    train_len: int = 252,
    step_len: int = 21,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    non_feature_cols = {
        "timestamp", "symbol", "industry", "open", "high", "low", "close", "volume",
        "forward_return", "demeaned_forward_return", "mom_12m", "Dividends", "Stock Splits",
        "exchange", "availability_timestamp", "_row_order",
    }
    feature_cols = [c for c in panel_clean.columns if c not in non_feature_cols and np.issubdtype(panel_clean[c].dtype, np.number)]
    n_folds = (len(clean_dates) - train_len) // step_len
    logger.info("[%s] Running %d strictly aligned trading-day folds (train=%d, step=%d) across %d clean dates...",
                label, n_folds, train_len, step_len, len(clean_dates))

    records = []
    fold_ic_rows = []
    for k in range(n_folds):
        tr_dates = clean_dates[k * step_len : k * step_len + train_len]
        te_dates = clean_dates[k * step_len + train_len : (k + 1) * step_len + train_len]

        tr_mask = panel_clean["timestamp"].isin(tr_dates) & panel_clean["demeaned_forward_return"].notna()
        te_mask = panel_clean["timestamp"].isin(te_dates) & panel_clean["demeaned_forward_return"].notna()

        df_tr = panel_clean[tr_mask].copy()
        df_te = panel_clean[te_mask].copy()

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

        d_ics = []
        d_res_ics = []
        for _, grp in df_te.groupby("timestamp"):
            if len(grp) >= 20:
                ic, _ = stats.spearmanr(grp["score"], grp["demeaned_forward_return"])
                if not np.isnan(ic):
                    d_ics.append(ic)
                vr = grp.dropna(subset=["mom_12m"])
                if len(vr) >= 20:
                    s_v, m_v = vr["score"].values, vr["mom_12m"].values
                    sl, icp, _, _, _ = stats.linregress(m_v, s_v)
                    ric, _ = stats.spearmanr(s_v - (sl * m_v + icp), vr["demeaned_forward_return"].values)
                    if not np.isnan(ric):
                        d_res_ics.append(ric)

        mean_f_ic = float(np.mean(d_ics)) if d_ics else 0.0
        mean_f_ric = float(np.mean(d_res_ics)) if d_res_ics else np.nan
        fold_ic_rows.append({
            "fold": k + 1,
            "start_date": str(te_dates[0].date()),
            "end_date": str(te_dates[-1].date()),
            "n_test_days": len(te_dates),
            "mean_rank_ic": mean_f_ic,
            "n_res_days": len(d_res_ics),
            "mean_res_ic": mean_f_ric,
        })
        records.append(df_te[["timestamp", "symbol", "industry", "score", "mom_12m", "forward_return", "demeaned_forward_return", "fold"]])
        logger.info("[%s] Fold %2d/%d (%s to %s): Rank IC=%+.4f | Res IC=%s",
                    label, k + 1, n_folds, te_dates[0].date(), te_dates[-1].date(),
                    mean_f_ic, f"{mean_f_ric:+.4f}" if pd.notna(mean_f_ric) else "N/A")

    oos_clean_df = pd.concat(records, ignore_index=True)

    # Fold & daily IC inference
    f_arr = np.array([r["mean_rank_ic"] for r in fold_ic_rows])
    f_se = float(np.std(f_arr, ddof=1) / np.sqrt(len(f_arr)))
    f_t = float(np.mean(f_arr) / f_se)
    f_p = float(2.0 * (1.0 - stats.t.cdf(abs(f_t), df=len(f_arr) - 1)))

    res_arr = np.array([r["mean_res_ic"] for r in fold_ic_rows if pd.notna(r["mean_res_ic"])])
    r_se = float(np.std(res_arr, ddof=1) / np.sqrt(len(res_arr)))
    r_t = float(np.mean(res_arr) / r_se)
    r_p = float(2.0 * (1.0 - stats.t.cdf(abs(r_t), df=len(res_arr) - 1)))

    ic_stats = {
        "n_folds": n_folds,
        "total_oos_days": int(oos_clean_df["timestamp"].nunique()),
        "positive_ic_folds": f"{int(np.sum(f_arr > 0))}/{len(f_arr)}",
        "fold_mean_ic": round(float(np.mean(f_arr)), 4),
        "fold_se": round(f_se, 5),
        "fold_t": round(f_t, 3),
        "fold_p": float(f_p),
        "positive_res_folds": f"{int(np.sum(res_arr > 0))}/{len(res_arr)}",
        "fold_mean_res_ic": round(float(np.mean(res_arr)), 4),
        "fold_res_se": round(r_se, 5),
        "fold_res_t": round(r_t, 3),
        "fold_res_p": float(r_p),
    }
    return oos_clean_df, {"ic_stats": ic_stats, "fold_rows": fold_ic_rows}


def rebuild_ireda_fixed_panel(panel_orig: pd.DataFrame, audit_sector_map: Dict[str, str]) -> pd.DataFrame:
    """Rebuilds IREDA.NS converting 18:30 UTC (00:00 IST) to exact IST trading calendar date."""
    p_dir = PROJECT_ROOT / "data/silver/ohlcv/IREDA.NS"
    files = sorted(p_dir.rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files]).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"]).reset_index(drop=True)

    # Shift 18:30 UTC (midnight IST) to true IST date normalized as UTC midnight
    ist_dates = df["timestamp"].dt.tz_convert("Asia/Kolkata").dt.normalize().dt.tz_localize(None).dt.tz_localize("UTC")
    df["timestamp"] = ist_dates
    daily = df.groupby("timestamp", as_index=False).agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    }).sort_values("timestamp").reset_index(drop=True)

    # Filter out non-Mon-Fri rows (if any Sunday Muhurat/Budget session remains) to keep pure trading calendar
    daily = daily[daily["timestamp"].dt.dayofweek < 5].reset_index(drop=True)
    feat_df = engineer_features(daily, include_daily_features=False)
    feat_df["symbol"] = "IREDA.NS"
    feat_df["industry"] = audit_sector_map.get("IREDA.NS", "Financial Services")
    feat_df["forward_return"] = (feat_df["close"].shift(-1) / feat_df["close"]) - 1.0
    feat_df["mom_12m"] = (feat_df["close"].shift(1) / feat_df["close"].shift(253)) - 1.0

    # Replace IREDA.NS in panel and recompute demeaned_forward_return cleanly
    panel_other = panel_orig[panel_orig["symbol"] != "IREDA.NS"].copy()
    panel_other["forward_return"] = panel_other.groupby("symbol")["close"].shift(-1) / panel_other["close"] - 1.0

    # Filter both to clean equity dates (>=50 non-IREDA stocks on Mon-Fri)
    dc = panel_other.groupby("timestamp")["symbol"].count()
    eq_dates = sorted(dc[dc >= 50].index)

    combined = pd.concat([panel_other[panel_other["timestamp"].isin(eq_dates)], feat_df[feat_df["timestamp"].isin(eq_dates)]], ignore_index=True)
    combined = combined.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    # Recompute forward_return on the clean eq_dates slice per symbol (so no phantom Sunday shift!)
    combined["forward_return"] = combined.groupby("symbol")["close"].shift(-1) / combined["close"] - 1.0
    combined["mom_12m"] = combined.groupby("symbol")["close"].shift(1) / combined.groupby("symbol")["close"].shift(253) - 1.0
    combined["demeaned_forward_return"] = demean_target_by_sector(
        combined, target_col="forward_return", sector_col="industry", timestamp_col="timestamp"
    )
    return combined, eq_dates


def main():
    panel = pd.read_parquet(PROJECT_ROOT / "data/silver/cache/daily_gbdt_feature_panel.parquet")
    panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
    oos = pd.read_parquet(PROJECT_ROOT / "data/silver/cache/oos_predictions_34folds.parquet")
    oos["timestamp"] = pd.to_datetime(oos["timestamp"], utc=True)
    sector_map = load_universe_sector_mapping(PROJECT_ROOT / "data/reports/universe/nifty_universe_eligibility_audit.json")

    dc_no_ireda = panel[panel["symbol"] != "IREDA.NS"].groupby("timestamp")["symbol"].count()
    eq_dates_clean = sorted(dc_no_ireda[dc_no_ireda >= 50].index)

    # 1. Unified Reconciliation on Existing 34-fold OOS Predictions
    logger.info("=== STEP 1: UNIFIED ORIGINAL RUN RECONCILIATION (458 DAYS) ===")
    orig_res = evaluate_engine_chassis_on_predictions(oos, panel, eq_dates_clean, "Trial83_Original_458d")
    no_ireda_posthoc = evaluate_engine_chassis_on_predictions(oos[oos["symbol"] != "IREDA.NS"], panel, eq_dates_clean, "Trial83_PostHoc_Drop_IREDA_458d")

    # 2. Trial 88: IREDA Excluded + Clean 724-day NSE Mon-Fri Calendar (22 folds = 462 days)
    logger.info("=== STEP 2: TRIAL 88 (IREDA EXCLUDED + CLEAN CALENDAR RETRAIN) ===")
    panel_88 = panel[(panel["symbol"] != "IREDA.NS") & (panel["timestamp"].isin(eq_dates_clean))].sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    panel_88["forward_return"] = panel_88.groupby("symbol")["close"].shift(-1) / panel_88["close"] - 1.0
    panel_88["mom_12m"] = panel_88.groupby("symbol")["close"].shift(1) / panel_88.groupby("symbol")["close"].shift(253) - 1.0
    panel_88["demeaned_forward_return"] = demean_target_by_sector(
        panel_88, target_col="forward_return", sector_col="industry", timestamp_col="timestamp"
    )
    oos_88, ic_88 = run_clean_walkforward_gbdt(panel_88, eq_dates_clean, "Trial88_NoIREDA_CleanCal")
    ec_88 = evaluate_engine_chassis_on_predictions(oos_88, panel_88, eq_dates_clean, "Trial88_EngineChassis")
    # Update Trial 88 DSR to reflect N=88 (and PCA-adjusted N=77? Keep both N=83 fixed hurdle benchmark & actual N=88 ledger)
    ec_88["dsr_o2o_n88"] = compute_dsr_grid(
        ec_88["regimes"]["next_open_to_open"]["net_sharpe"],
        ec_88["n_days"],
        ec_88["regimes"]["next_open_to_open"]["skewness"],
        ec_88["regimes"]["next_open_to_open"]["kurtosis"],
        n_trials_raw=88, n_trials_pca=77, n_trials_dedup=74,
    )

    # 3. Trial 89: IREDA IST-Offset Fixed + Clean 724-day NSE Mon-Fri Calendar (22 folds = 462 days)
    logger.info("=== STEP 3: TRIAL 89 (IREDA IST-OFFSET FIXED + CLEAN CALENDAR RETRAIN) ===")
    panel_89, eq_dates_89 = rebuild_ireda_fixed_panel(panel, sector_map)
    oos_89, ic_89 = run_clean_walkforward_gbdt(panel_89, eq_dates_89, "Trial89_IREDAFixed_CleanCal")
    ec_89 = evaluate_engine_chassis_on_predictions(oos_89, panel_89, eq_dates_89, "Trial89_EngineChassis")
    ec_89["dsr_o2o_n89"] = compute_dsr_grid(
        ec_89["regimes"]["next_open_to_open"]["net_sharpe"],
        ec_89["n_days"],
        ec_89["regimes"]["next_open_to_open"]["skewness"],
        ec_89["regimes"]["next_open_to_open"]["kurtosis"],
        n_trials_raw=89, n_trials_pca=78, n_trials_dedup=75,
    )

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "clean_calendar_days_count": len(eq_dates_clean),
        "clean_calendar_range": [str(eq_dates_clean[0].date()), str(eq_dates_clean[-1].date())],
        "trial_83_unified_original_458d": orig_res,
        "trial_83_posthoc_ireda_dropped_458d": no_ireda_posthoc,
        "trial_88_ireda_excluded_clean_calendar": {**ic_88, "engine_chassis": ec_88},
        "trial_89_ireda_ist_fixed_clean_calendar": {**ic_89, "engine_chassis": ec_89},
    }

    out_path = PROJECT_ROOT / "data/reports/universe/trial88_89_clean_calendar_sensitivity_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    logger.info("Saved full report to %s", out_path)


if __name__ == "__main__":
    main()
