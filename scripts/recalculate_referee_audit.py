#!/usr/bin/env python3
"""
Comprehensive Referee Audit Recalculation (v1.5.3).

Recomputes all Trial 83, 88-94 walk-forward metrics on the canonical clean
calendar and current data mirror under both:
  1. legacy_fixed_no_slb: v1.5.0 static 9 NON_FNO_SYMBOLS, 8.50/27.50 bps RT, no SLB.
  2. pit_fno_stt_sebi_no_slb: daily point-in-time NSE F&O BhavCopy eligibility,
     Finance Act 2026 futures sell-side STT (2.00 bps pre-2026-04-01 -> 5.00 bps from
     2026-04-01), SEBI 0.02 bps RT (0.0001%/leg), CGST 18% precision (8.51/11.51 bps
     F&O RT, 27.51 bps Cash RT), no SLB.
  3. pit_fno_stt_sebi_with_slb: adds daily Cash SLB short-borrow carry (35 bps/month
     = 0.0035/21 per trading day on actual non-F&O short weights).
  4. Directional buy/sell side-specific check vs symmetric half-RT.
  5. Standalone daily-liquidated Intraday O2C (200% daily single-leg turnover) under
     PIT intraday rates (6.81/9.81 bps F&O, 8.81 bps Cash) and a flat 2.50 bps cash-STT sensitivity.
  6. Table 4 atomic return legs (Gap 1, Intraday, Gap 2) direct vs residual comparison,
     plus 462 vs 461 OOS IC & HAC t-stats.
  7. Paired circular block bootstrap CIs (B=10,000, b=10) on both frozen v1.5.0 daily
     returns and current v1.5.3 daily returns.
  8. Exact DSR grid (N = 1, 82, 83, 93, 94 at sigma = 1.0 and 0.65).
"""

import argparse
import hashlib
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_canonical_clean_pipeline_and_attribution import (
    ANNUALIZATION_DAILY,
    NON_FNO_SYMBOLS,
    P_BUY,
    P_HOLD,
    W_MOM,
    W_RES,
    build_audited_canonical_panel,
    load_universe_sector_mapping,
    nw_hac,
    run_walkforward_gbdt_custom,
)
from scripts.run_clean_calendar_sensitivity_trials import rebuild_ireda_fixed_panel
from src.agents.universe.sector_neutral import demean_target_by_sector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("referee_audit")

SCRATCH_PANELS_DIR = Path(
    os.environ.get("REFEREE_AUDIT_CACHE_DIR", PROJECT_ROOT / "data/silver/cache/referee_audit")
)
FNO_ELIG_PATH = PROJECT_ROOT / "data/reports/universe/nse_fno_daily_eligibility_2024_2026.json"
FROZEN_REPORT_PATH = PROJECT_ROOT / "data/reports/universe/canonical_clean_pipeline_and_attribution_report.json"
AUDIT_PATH = PROJECT_ROOT / "data/reports/universe/nifty_universe_eligibility_audit.json"
OUT_REPORT_PATH = PROJECT_ROOT / "data/reports/universe/referee_audit_recalculation_20261209.json"

STT_HIKE_DATE = pd.Timestamp("2026-04-01", tz="UTC")

# Corrected round-trip (RT) rates in decimal (per $1 gross round-trip traded)
# Futures pre-2026-04-01: 2.00 STT + 0.20 stamp + 0.35 exch + 0.02 SEBI + 0.70 GST + 1.70 roll + 3.54 brok/spr = 8.51 bps
# Futures >=2026-04-01:    5.00 STT + 0.20 stamp + 0.35 exch + 0.02 SEBI + 0.70 GST + 1.70 roll + 3.54 brok/spr = 11.51 bps
# Cash delivery:          20.00 STT + 1.50 stamp + 0.70 exch + 0.02 SEBI + 0.88 GST + 4.41 brok/spr = 27.51 bps
FNO_RT_PRE = 0.000851
FNO_RT_POST = 0.001151
CASH_RT = 0.002751
SLB_DAILY_RATE = 0.0035 / 21.0  # 35 bps/month across 21 trading days

# Legacy static single-leg rates (8.50 bps F&O RT, 27.50 bps Cash RT)
LEGACY_FNO_LEG = 0.000425
LEGACY_CASH_LEG = 0.001375

# Standalone Intraday O2C round-trip rates (no monthly roll for F&O; intraday STT for Cash)
# F&O Intraday: 8.51 - 1.70 = 6.81 bps pre-Apr2026, 9.81 bps post-Apr2026
# Cash Intraday: 2.50 STT + 0.30 stamp + 0.70 exch + 0.02 SEBI + 0.88 GST + 4.41 brok/spr = 8.81 bps
FNO_INTRA_RT_PRE = 0.000681
FNO_INTRA_RT_POST = 0.000981
CASH_INTRA_RT = 0.000881


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"


def _train_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    name = task["name"]
    panel_df = pd.read_parquet(task["panel_path"])
    panel_df["timestamp"] = pd.to_datetime(panel_df["timestamp"], utc=True)
    fold_windows = [
        ([pd.Timestamp(x) for x in tr], [pd.Timestamp(x) for x in te])
        for tr, te in task["windows_iso"]
    ]
    eval_standalone = task.get("eval_standalone", False)
    oos_df, ic_bundle = run_walkforward_gbdt_custom(
        panel_df, fold_windows, task["label"], eval_standalone_trading=eval_standalone
    )
    out_oos_path = SCRATCH_PANELS_DIR / f"oos_{name}.parquet"
    oos_df.to_parquet(out_oos_path, index=False)
    return {
        "name": name,
        "oos_path": str(out_oos_path),
        "ic_bundle": ic_bundle,
    }


def load_fno_eligibility() -> Tuple[Dict[str, Set[str]], List[str]]:
    with open(FNO_ELIG_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    non_fno_by_date: Dict[str, Set[str]] = {}
    for k, v in raw.items():
        non_fno_by_date[k] = set(v["non_fno"])
    sorted_keys = sorted(non_fno_by_date.keys())
    return non_fno_by_date, sorted_keys


def get_non_fno_set(exec_dt: pd.Timestamp, non_fno_by_date: Dict[str, Set[str]], sorted_keys: List[str]) -> Tuple[Set[str], bool]:
    key = exec_dt.strftime("%Y%m%d")
    if key in non_fno_by_date:
        return non_fno_by_date[key], True
    raise ValueError(f"No dated F&O eligibility record for {key}")


def compute_dsr_table_rows(
    obs_sr: float,
    n_obs: int,
    skew: float,
    kurt: float,
    trial_counts: List[int] = (1, 82, 83, 93, 94),
) -> Dict[str, Any]:
    euler = 0.5772156649015329
    sr_d = obs_sr / ANNUALIZATION_DAILY
    num = 1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d ** 2)
    se_d = float(np.sqrt(max(1e-14, num / max(1, n_obs - 1))))
    se_a = float(se_d * ANNUALIZATION_DAILY)

    out: Dict[str, Any] = {
        "observed_sr": round(float(obs_sr), 4),
        "n_observations": int(n_obs),
        "skewness": round(float(skew), 4),
        "kurtosis_pearson": round(float(kurt), 4),
        "bldp_se_annual": round(se_a, 4),
        "rows": {},
    }
    for N in trial_counts:
        for sigma in (1.0, 0.65):
            if N == 1 and sigma < 1.0:
                continue
            if N <= 1:
                hurdle_q = 0.0
                hurdle_evt = 0.0
            else:
                hurdle_q = sigma * (
                    (1.0 - euler) * stats.norm.ppf(1.0 - 1.0 / N)
                    + euler * stats.norm.ppf(1.0 - 1.0 / (N * np.e))
                )
                hurdle_evt = sigma * (
                    (1.0 - euler / np.log(N)) * np.sqrt(2.0 * np.log(N))
                    + euler / np.sqrt(2.0 * np.log(N))
                )
            z_q = (obs_sr - hurdle_q) / se_a
            dsr_q = float(stats.norm.cdf(z_q))
            z_evt = (obs_sr - hurdle_evt) / se_a
            dsr_evt = float(stats.norm.cdf(z_evt))
            key = f"N{N}_s{int(round(sigma*100))}"
            out["rows"][key] = {
                "n_trials": N,
                "sigma": sigma,
                "hurdle_quantile": round(float(hurdle_q), 4),
                "z_quantile": round(float(z_q), 4),
                "dsr_quantile": round(dsr_q, 4),
                "hurdle_evt": round(float(hurdle_evt), 4),
                "z_evt": round(float(z_evt), 4),
                "dsr_evt": round(dsr_evt, 4),
            }
    return out


def circular_block_bootstrap(
    c2c: np.ndarray,
    o2o: np.ndarray,
    block_len: int = 10,
    n_boot: int = 10000,
    seed: int = 20261209,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(c2c)
    assert len(o2o) == n
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, :]
    # shape (n_boot, n_blocks * block_len) -> slice [:n]
    idx = (starts[:, :, None] + offsets[None, :, :]).reshape(n_boot, -1)[:, :n] % n

    b_c2c = c2c[idx]
    b_o2o = o2o[idx]
    sr_c2c = np.mean(b_c2c, axis=1) / (np.std(b_c2c, axis=1, ddof=1) + 1e-12) * ANNUALIZATION_DAILY
    sr_o2o = np.mean(b_o2o, axis=1) / (np.std(b_o2o, axis=1, ddof=1) + 1e-12) * ANNUALIZATION_DAILY
    diff = sr_c2c - sr_o2o

    point_c2c = float(np.mean(c2c) / (np.std(c2c, ddof=1) + 1e-12) * ANNUALIZATION_DAILY)
    point_o2o = float(np.mean(o2o) / (np.std(o2o, ddof=1) + 1e-12) * ANNUALIZATION_DAILY)
    return {
        "n_obs": n,
        "block_len": block_len,
        "n_boot": n_boot,
        "seed": seed,
        "c2c_point": round(point_c2c, 4),
        "c2c_ci95": [round(float(np.percentile(sr_c2c, 2.5)), 4), round(float(np.percentile(sr_c2c, 97.5)), 4)],
        "o2o_point": round(point_o2o, 4),
        "o2o_ci95": [round(float(np.percentile(sr_o2o, 2.5)), 4), round(float(np.percentile(sr_o2o, 97.5)), 4)],
        "diff_point": round(point_c2c - point_o2o, 4),
        "diff_ci95": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
        "p_diff_le_zero": round(float(np.mean(diff <= 0.0)), 6),
    }


def summarize_stream(
    g_arr: np.ndarray,
    cost_arr: np.ndarray,
    turn_arr: np.ndarray,
    extra_rt_bps: float = 0.0,
    slb_arr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    extra_cost = turn_arr * (extra_rt_bps * 1e-4)
    n_arr = g_arr - cost_arr - extra_cost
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
    comp_total = float((np.prod(1.0 + n_arr) - 1.0) * 100.0)
    g_comp_total = float((np.prod(1.0 + g_arr) - 1.0) * 100.0)
    out = {
        "n_days": len(g_arr),
        "gross_sharpe": round(gsr, 4),
        "net_sharpe": round(nsr, 4),
        "gross_arr_pct": round(g_mean * 252.0 * 100.0, 2),
        "net_arr_pct": round(n_mean * 252.0 * 100.0, 2),
        "gross_vol_pct": round(g_std * ANNUALIZATION_DAILY * 100.0, 2),
        "ann_vol_pct": round(n_std * ANNUALIZATION_DAILY * 100.0, 2),
        "compounded_gross_pct": round(g_comp_total, 2),
        "compounded_net_pct": round(comp_total, 2),
        "max_drawdown_pct": round(mdd, 2),
        "daily_turnover_pct": round(float(np.mean(turn_arr) * 100.0), 2),
        "annual_fee_drag_pct": round(float((g_mean - n_mean) * 252.0 * 100.0), 2),
        "effective_blended_rt_bps": round(
            float((np.mean(cost_arr) + np.mean(extra_cost)) / max(1e-12, float(np.mean(turn_arr))) * 1e4), 2
        ),
        "skewness": round(sk, 4),
        "kurtosis": round(ku, 4),
    }
    if slb_arr is not None:
        out["annual_slb_drag_pct"] = round(float(np.mean(slb_arr) * 252.0 * 100.0), 2)
    return out


def compute_atomic_leg_panel(panel_clean: pd.DataFrame) -> pd.DataFrame:
    leg_frames = []
    for _, grp in panel_clean.groupby("symbol", sort=False):
        g = grp.sort_values("timestamp").reset_index(drop=True).copy()
        ratio = g["cont_close"] / g["close"]
        o_cont = g["open"] * ratio
        c_clean = g["cont_close"]
        g["ret_gap1"] = (o_cont.shift(-1) / c_clean) - 1.0
        g["ret_intra"] = (c_clean.shift(-1) / o_cont.shift(-1)) - 1.0
        g["ret_gap2"] = (o_cont.shift(-2) / c_clean.shift(-1)) - 1.0
        if "is_demerger_gap" in g.columns and g["is_demerger_gap"].any():
            for idx in np.where(g["is_demerger_gap"].values)[0]:
                g.loc[idx, "ret_gap1"] = 0.0
                g.loc[idx, "ret_gap2"] = 0.0
                if idx > 0:
                    g.loc[idx - 1, "ret_gap2"] = 0.0
        leg_frames.append(g)
    leg_panel = pd.concat(leg_frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    for col in ["ret_gap1", "ret_intra", "ret_gap2", "ret_o2o"]:
        leg_panel[f"dm_{col}"] = demean_target_by_sector(
            leg_panel, target_col=col, sector_col="industry", timestamp_col="timestamp"
        )
    return leg_panel


def simulate_all_cost_models(
    oos_df: pd.DataFrame,
    ret_map: Dict[Tuple[pd.Timestamp, str], Dict[str, float]],
    exec_date_map: Dict[pd.Timestamp, pd.Timestamp],
    non_fno_by_date: Dict[str, Set[str]],
    sorted_fno_keys: List[str],
    label: str,
    mode: str = "full_erc",
    leg_map: Optional[Dict[Tuple[pd.Timestamp, str], Dict[str, float]]] = None,
    keep_series: bool = False,
) -> Dict[str, Any]:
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
        if mode == "full_erc":
            valid["composite_score"] = W_MOM * valid["z_mom"] + W_RES * valid["z_res"]
            p_b, p_h = P_BUY, P_HOLD
        elif mode == "close_location":
            valid["composite_score"] = -valid["vfp_zscore"].fillna(0.0)
            p_b, p_h = P_BUY, P_HOLD
        elif mode == "base_mom":
            valid["composite_score"] = valid["z_mom"]
            p_b, p_h = P_BUY, P_HOLD
        elif mode == "tilt_res":
            valid["composite_score"] = valid["z_res"]
            p_b, p_h = P_BUY, P_HOLD
        elif mode == "unbuffered_erc":
            valid["composite_score"] = W_MOM * valid["z_mom"] + W_RES * valid["z_res"]
            p_b, p_h = P_BUY, P_BUY
        else:
            raise ValueError(mode)
        valid["rank_pct"] = valid.groupby("industry")["composite_score"].transform(
            lambda x: pd.Series(0.5, index=x.index) if len(x) <= 1 else (x.rank(method="average") - 1.0) / (len(x) - 1.0)
        )
        daily_records.append(valid)

    clean = pd.concat(daily_records, ignore_index=True)
    dates = sorted(clean["timestamp"].unique())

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
            is_l = (pct >= 1.0 - p_b) or ((pct >= 1.0 - p_h) and ow > 0.0)
            is_s = (pct <= p_b) or ((pct <= p_h) and ow < 0.0)
            cur_pos[sym] = 1.0 if (is_l and not is_s) else (-1.0 if (is_s and not is_l) else 0.0)

        nl = max(1, sum(1 for v in cur_pos.values() if v > 0))
        ns = max(1, sum(1 for v in cur_pos.values() if v < 0))
        tw = {
            s: (0.5 / nl if cur_pos.get(s, 0) > 0 else (-0.5 / ns if cur_pos.get(s, 0) < 0 else 0.0))
            for s in grp["symbol"]
        }
        all_s = set(tw) | set(prev_pos)

        # Execution dates: C2C trades at t close; O2O trades at t+1 open
        exec_c2c = t
        exec_o2o = exec_date_map.get(t, t)
        nf_c2c, exact_c2c = get_non_fno_set(exec_c2c, non_fno_by_date, sorted_fno_keys)
        nf_o2o, exact_o2o = get_non_fno_set(exec_o2o, non_fno_by_date, sorted_fno_keys)

        fno_leg_c2c = 0.5 * (FNO_RT_POST if exec_c2c >= STT_HIKE_DATE else FNO_RT_PRE)
        fno_leg_o2o = 0.5 * (FNO_RT_POST if exec_o2o >= STT_HIKE_DATE else FNO_RT_PRE)
        cash_leg = 0.5 * CASH_RT

        dw_tot = 0.0
        leg_fric = 0.0
        pit_c2c_fric = 0.0
        pit_o2o_fric = 0.0
        dir_c2c_fric = 0.0
        dir_o2o_fric = 0.0
        pit_c2c_turn_cash = 0.0
        pit_o2o_turn_cash = 0.0

        # Directional single-leg helpers matching exact RT sum
        fno_buy_pre = 0.000020 + 0.5 * (FNO_RT_PRE - 0.000200 - 0.000020)
        fno_sell_pre = 0.000200 + 0.5 * (FNO_RT_PRE - 0.000200 - 0.000020)
        fno_buy_post = 0.000020 + 0.5 * (FNO_RT_POST - 0.000500 - 0.000020)
        fno_sell_post = 0.000500 + 0.5 * (FNO_RT_POST - 0.000500 - 0.000020)
        cash_buy = 0.001000 + 0.000150 + 0.5 * (CASH_RT - 0.002000 - 0.000150)
        cash_sell = 0.001000 + 0.5 * (CASH_RT - 0.002000 - 0.000150)

        for s in all_s:
            dw_signed = tw.get(s, 0.0) - prev_pos.get(s, 0.0)
            dw = abs(dw_signed)
            if dw == 0.0:
                continue
            dw_tot += dw
            s_raw = s.replace(".NS", "")

            # Legacy static
            leg_fric += dw * (LEGACY_CASH_LEG if s in NON_FNO_SYMBOLS else LEGACY_FNO_LEG)

            # PIT C2C
            if s_raw in nf_c2c:
                pit_c2c_fric += dw * cash_leg
                dir_c2c_fric += dw * (cash_buy if dw_signed > 0 else cash_sell)
                pit_c2c_turn_cash += dw * 0.5
            else:
                pit_c2c_fric += dw * fno_leg_c2c
                if exec_c2c >= STT_HIKE_DATE:
                    dir_c2c_fric += dw * (fno_buy_post if dw_signed > 0 else fno_sell_post)
                else:
                    dir_c2c_fric += dw * (fno_buy_pre if dw_signed > 0 else fno_sell_pre)

            # PIT O2O
            if s_raw in nf_o2o:
                pit_o2o_fric += dw * cash_leg
                dir_o2o_fric += dw * (cash_buy if dw_signed > 0 else cash_sell)
                pit_o2o_turn_cash += dw * 0.5
            else:
                pit_o2o_fric += dw * fno_leg_o2o
                if exec_o2o >= STT_HIKE_DATE:
                    dir_o2o_fric += dw * (fno_buy_post if dw_signed > 0 else fno_sell_post)
                else:
                    dir_o2o_fric += dw * (fno_buy_pre if dw_signed > 0 else fno_sell_pre)

        # Daily SLB borrow carry on actual non-F&O short weights
        short_nonfno_c2c = sum(abs(w) for s, w in tw.items() if w < 0.0 and s.replace(".NS", "") in nf_c2c)
        short_nonfno_o2o = sum(abs(w) for s, w in tw.items() if w < 0.0 and s.replace(".NS", "") in nf_o2o)
        slb_c2c = short_nonfno_c2c * SLB_DAILY_RATE
        slb_o2o = short_nonfno_o2o * SLB_DAILY_RATE

        # Standalone Intraday O2C cost (100% daily RT entry at t+1 open + exit at t+1 close, zero SLB)
        fno_intra_rt = FNO_INTRA_RT_POST if exec_o2o >= STT_HIKE_DATE else FNO_INTRA_RT_PRE
        intra_pit_cost = sum(
            abs(w) * (CASH_INTRA_RT if s.replace(".NS", "") in nf_o2o else fno_intra_rt)
            for s, w in tw.items() if w != 0.0
        )
        intra_stt25_cost = sum(abs(w) * 0.00025 for w in tw.values() if w != 0.0)

        prev_pos = tw

        rets_y = dict(zip(grp["symbol"], grp["forward_return"]))
        g_c2c = sum(tw.get(s, 0.0) * rets_y.get(s, 0.0) for s in all_s)

        def _get_ret(col: str) -> float:
            tot = 0.0
            for s in all_s:
                w = tw.get(s, 0.0)
                if w == 0.0:
                    continue
                v = ret_map.get((t, s), {}).get(col, np.nan)
                if pd.notna(v):
                    tot += w * float(v)
            return tot

        g_o2o = _get_ret("ret_o2o")
        g_o2c = _get_ret("ret_o2c")
        g_lag = _get_ret("ret_lag")

        eq_b = float(np.nanmean(grp["forward_return"].values))

        row_dict = {
            "timestamp": t,
            "date_str": str(t.date()),
            "exec_c2c_str": str(exec_c2c.date()),
            "exec_o2o_str": str(exec_o2o.date()),
            "exact_c2c": exact_c2c,
            "exact_o2o": exact_o2o,
            "turn": dw_tot * 0.5,
            "turn_cash_frac_c2c": pit_c2c_turn_cash / max(1e-12, dw_tot * 0.5),
            "turn_cash_frac_o2o": pit_o2o_turn_cash / max(1e-12, dw_tot * 0.5),
            "short_nonfno_c2c": short_nonfno_c2c,
            "short_nonfno_o2o": short_nonfno_o2o,
            "leg_fric": leg_fric,
            "pit_c2c_fric": pit_c2c_fric,
            "pit_o2o_fric": pit_o2o_fric,
            "dir_c2c_fric": dir_c2c_fric,
            "dir_o2o_fric": dir_o2o_fric,
            "slb_c2c": slb_c2c,
            "slb_o2o": slb_o2o,
            "intra_pit_cost": intra_pit_cost,
            "intra_stt25_cost": intra_stt25_cost,
            "g_c2c": g_c2c,
            "g_o2o": g_o2o,
            "g_o2c": g_o2c,
            "g_lag": g_lag,
            "eq_bench": eq_b,
            "n_nonfno_elig_o2o": len(nf_o2o),
            "post_stt_o2o": bool(exec_o2o >= STT_HIKE_DATE),
        }

        if leg_map is not None:
            g1, g_in, g2, g_x = 0.0, 0.0, 0.0, 0.0
            for s, w in tw.items():
                if w == 0.0:
                    continue
                lm = leg_map.get((t, s), {})
                r1 = lm.get("ret_gap1", np.nan)
                ri = lm.get("ret_intra", np.nan)
                r2 = lm.get("ret_gap2", np.nan)
                if pd.notna(r1):
                    g1 += w * float(r1)
                if pd.notna(ri):
                    g_in += w * float(ri)
                if pd.notna(r2):
                    g2 += w * float(r2)
                if pd.notna(ri) and pd.notna(r2):
                    g_x += w * float(ri) * float(r2)
            row_dict["g_gap1"] = g1
            row_dict["g_intra"] = g_in
            row_dict["g_gap2"] = g2
            row_dict["g_cross"] = g_x

        rows.append(row_dict)

    df = pd.DataFrame(rows)
    comp_m, comp_se, comp_t, comp_p = nw_hac(np.array(comp_ics), 5)

    t_arr = df["turn"].values
    gc2c = df["g_c2c"].values
    go2o = df["g_o2o"].values
    go2c = df["g_o2c"].values
    glag = df["g_lag"].values

    # Cost arrays
    c_leg = df["leg_fric"].values
    c_pit_c2c_no_slb = df["pit_c2c_fric"].values
    c_pit_o2o_no_slb = df["pit_o2o_fric"].values
    c_pit_c2c_slb = c_pit_c2c_no_slb + df["slb_c2c"].values
    c_pit_o2o_slb = c_pit_o2o_no_slb + df["slb_o2o"].values
    c_dir_o2o_slb = df["dir_o2o_fric"].values + df["slb_o2o"].values

    def build_block(c_c2c: np.ndarray, c_o2o: np.ndarray, slb_c: Optional[np.ndarray] = None, slb_o: Optional[np.ndarray] = None) -> Dict[str, Any]:
        c2c_s = summarize_stream(gc2c, c_c2c, t_arr, slb_arr=slb_c)
        o2o_s = summarize_stream(go2o, c_o2o, t_arr, slb_arr=slb_o)
        o2o_p2 = summarize_stream(go2o, c_o2o, t_arr, extra_rt_bps=2.0, slb_arr=slb_o)
        o2o_p3 = summarize_stream(go2o, c_o2o, t_arr, extra_rt_bps=3.0, slb_arr=slb_o)
        o2o_p5 = summarize_stream(go2o, c_o2o, t_arr, extra_rt_bps=5.0, slb_arr=slb_o)
        # Scaling total trading cost at 0.5x, 1.5x, 2.0x (SLB held fixed as borrow carry, or scaled too; check both!)
        c_trade_o2o = c_o2o if slb_o is None else (c_o2o - slb_o)
        slb_term = 0.0 if slb_o is None else slb_o
        o2o_05x = summarize_stream(go2o, 0.5 * c_trade_o2o + slb_term, t_arr, slb_arr=slb_o)
        o2o_15x = summarize_stream(go2o, 1.5 * c_trade_o2o + slb_term, t_arr, slb_arr=slb_o)
        o2o_20x = summarize_stream(go2o, 2.0 * c_trade_o2o + slb_term, t_arr, slb_arr=slb_o)
        c2c_05x = summarize_stream(gc2c, 0.5 * (c_c2c if slb_c is None else (c_c2c - slb_c)) + (0.0 if slb_c is None else slb_c), t_arr, slb_arr=slb_c)
        c2c_15x = summarize_stream(gc2c, 1.5 * (c_c2c if slb_c is None else (c_c2c - slb_c)) + (0.0 if slb_c is None else slb_c), t_arr, slb_arr=slb_c)
        c2c_20x = summarize_stream(gc2c, 2.0 * (c_c2c if slb_c is None else (c_c2c - slb_c)) + (0.0 if slb_c is None else slb_c), t_arr, slb_arr=slb_c)

        # Inter-day attributed O2C (reuses inter-day turnover fee) & lag1
        o2c_inter = summarize_stream(go2c, c_o2o, t_arr, slb_arr=slb_o)
        lag_s = summarize_stream(glag, c_o2o, t_arr, slb_arr=slb_o)

        # Break-even total RT cost (inclusive of SLB annualized drag subtracted from gross ARR)
        ann_turn = float(np.mean(t_arr) * 252.0)
        slb_o_drag = 0.0 if slb_o is None else float(np.mean(slb_o) * 252.0)
        slb_c_drag = 0.0 if slb_c is None else float(np.mean(slb_c) * 252.0)
        be_o2o_bps = ((float(np.mean(go2o)) * 252.0) - slb_o_drag) / max(1e-12, ann_turn) * 1e4
        be_c2c_bps = ((float(np.mean(gc2c)) * 252.0) - slb_c_drag) / max(1e-12, ann_turn) * 1e4

        return {
            "c2c": c2c_s,
            "o2o": o2o_s,
            "o2o_plus2": o2o_p2,
            "o2o_plus3": o2o_p3,
            "o2o_plus5": o2o_p5,
            "o2o_05x": o2o_05x,
            "o2o_15x": o2o_15x,
            "o2o_20x": o2o_20x,
            "c2c_05x": c2c_05x,
            "c2c_15x": c2c_15x,
            "c2c_20x": c2c_20x,
            "o2c_interday_attrib": o2c_inter,
            "lag1": lag_s,
            "lag1_05x": summarize_stream(glag, 0.5 * c_trade_o2o + slb_term, t_arr),
            "lag1_20x": summarize_stream(glag, 2.0 * c_trade_o2o + slb_term, t_arr),
            "breakeven_rt_bps_c2c_net_of_slb": round(float(be_c2c_bps), 2),
            "breakeven_rt_bps_o2o_net_of_slb": round(float(be_o2o_bps), 2),
        }

    legacy_blk = build_block(c_leg, c_leg)
    pit_no_slb_blk = build_block(c_pit_c2c_no_slb, c_pit_o2o_no_slb)
    pit_slb_blk = build_block(c_pit_c2c_slb, c_pit_o2o_slb, df["slb_c2c"].values, df["slb_o2o"].values)
    dir_o2o_s = summarize_stream(go2o, c_dir_o2o_slb, t_arr, slb_arr=df["slb_o2o"].values)

    # Standalone Intraday O2C (200% daily single-leg turnover / 100% daily RT)
    t_intra = np.ones(len(df), dtype=float)
    intra_standalone_pit = summarize_stream(go2c, df["intra_pit_cost"].values, t_intra)
    intra_standalone_stt25 = summarize_stream(go2c, df["intra_stt25_cost"].values, t_intra)

    out: Dict[str, Any] = {
        "label": label,
        "mode": mode,
        "start_date": str(dates[0].date()),
        "end_date": str(dates[-1].date()),
        "n_days": len(df),
        "composite_rank_ic": round(comp_m, 4),
        "composite_rank_ic_t5": round(comp_t, 3),
        "composite_rank_ic_p5": float(comp_p),
        "pit_coverage_summary": {
            "post_stt_hike_days_c2c": int((df["timestamp"] >= STT_HIKE_DATE).sum()),
            "post_stt_hike_days_o2o": int(df["post_stt_o2o"].sum()),
            "missing_exact_bhavcopy_c2c": int((~df["exact_c2c"]).sum()),
            "missing_exact_bhavcopy_o2o": int((~df["exact_o2o"]).sum()),
            "mean_nonfno_cash_short_notional_pct": round(float(df["short_nonfno_o2o"].mean() * 100.0), 2),
            "mean_cash_turnover_share_o2o_pct": round(float(df["turn_cash_frac_o2o"].mean() * 100.0), 2),
            "mean_cash_turnover_share_c2c_pct": round(float(df["turn_cash_frac_c2c"].mean() * 100.0), 2),
        },
        "legacy_fixed_no_slb": legacy_blk,
        "pit_fno_stt_sebi_no_slb": pit_no_slb_blk,
        "pit_fno_stt_sebi_with_slb": pit_slb_blk,
        "pit_directional_sides_o2o_check": dir_o2o_s,
        "standalone_intraday_o2c_100pct_daily_rt": {
            "pit_intraday_costs": intra_standalone_pit,
            "statutory_stt_floor_2_50bps": intra_standalone_stt25,
        },
        "dsr_legacy_c2c": compute_dsr_table_rows(
            legacy_blk["c2c"]["net_sharpe"], len(df), legacy_blk["c2c"]["skewness"], legacy_blk["c2c"]["kurtosis"]
        ),
        "dsr_legacy_o2o": compute_dsr_table_rows(
            legacy_blk["o2o"]["net_sharpe"], len(df), legacy_blk["o2o"]["skewness"], legacy_blk["o2o"]["kurtosis"]
        ),
        "dsr_pit_slb_c2c": compute_dsr_table_rows(
            pit_slb_blk["c2c"]["net_sharpe"], len(df), pit_slb_blk["c2c"]["skewness"], pit_slb_blk["c2c"]["kurtosis"]
        ),
        "dsr_pit_slb_o2o": compute_dsr_table_rows(
            pit_slb_blk["o2o"]["net_sharpe"], len(df), pit_slb_blk["o2o"]["skewness"], pit_slb_blk["o2o"]["kurtosis"]
        ),
    }

    if leg_map is not None and "g_gap1" in df.columns:
        def _direct_gross_stat(arr: np.ndarray) -> Dict[str, Any]:
            m = float(np.mean(arr))
            s = float(np.std(arr, ddof=1))
            return {
                "gross_arr_pct": round(m * 252.0 * 100.0, 2),
                "ann_vol_pct": round(s * ANNUALIZATION_DAILY * 100.0, 2),
                "gross_sharpe": round(float(m / (s + 1e-12) * ANNUALIZATION_DAILY), 4),
                "compounded_gross_pct": round(float((np.prod(1.0 + arr) - 1.0) * 100.0), 2),
            }

        g1_s = _direct_gross_stat(df["g_gap1"].values)
        gi_s = _direct_gross_stat(df["g_intra"].values)
        g2_s = _direct_gross_stat(df["g_gap2"].values)
        gx_arr = float(np.mean(df["g_cross"].values) * 252.0 * 100.0)
        out["atomic_gross_legs_461d"] = {
            "gap1_direct": g1_s,
            "intraday_direct": gi_s,
            "gap2_direct": g2_s,
            "intra_x_gap2_cross_term_arr_pct": round(gx_arr, 4),
            "o2o_gross_arr_pct": legacy_blk["o2o"]["gross_arr_pct"],
            "c2c_gross_arr_pct": legacy_blk["c2c"]["gross_arr_pct"],
            "residual_o2o_minus_intra_arr_pct": round(
                legacy_blk["o2o"]["gross_arr_pct"] - gi_s["gross_arr_pct"], 2
            ),
            "share_gap1_of_c2c_pct": round(g1_s["gross_arr_pct"] / max(1e-12, legacy_blk["c2c"]["gross_arr_pct"]) * 100.0, 1),
        }

    if keep_series:
        out["daily_series"] = {
            "dates": df["date_str"].tolist(),
            "gross_c2c": np.round(gc2c, 8).tolist(),
            "gross_o2o": np.round(go2o, 8).tolist(),
            "legacy_net_c2c": np.round(gc2c - c_leg, 8).tolist(),
            "legacy_net_o2o": np.round(go2o - c_leg, 8).tolist(),
            "pit_slb_net_c2c": np.round(gc2c - c_pit_c2c_slb, 8).tolist(),
            "pit_slb_net_o2o": np.round(go2o - c_pit_o2o_slb, 8).tolist(),
            "eq_bench": np.round(df["eq_bench"].values, 8).tolist(),
        }

    logger.info(
        "[%s] N=%d | LEG C2C=%.4f O2O=%.4f | PIT+SLB C2C=%.4f O2O=%.4f (SLB=%.2f%%)",
        label,
        len(df),
        legacy_blk["c2c"]["net_sharpe"],
        legacy_blk["o2o"]["net_sharpe"],
        pit_slb_blk["c2c"]["net_sharpe"],
        pit_slb_blk["o2o"]["net_sharpe"],
        pit_slb_blk["o2o"].get("annual_slb_drag_pct", 0.0),
    )
    return out


def compute_ic_table_comparison(
    oos_90: pd.DataFrame,
    leg_panel: pd.DataFrame,
    portfolio_dates: Set[pd.Timestamp],
) -> Dict[str, Any]:
    m = oos_90.merge(
        leg_panel[["timestamp", "symbol", "dm_ret_gap1", "dm_ret_intra", "dm_ret_gap2", "dm_ret_o2o"]],
        on=["timestamp", "symbol"],
        how="left",
    )

    def _stats_for_subset(date_filter: Optional[Set[pd.Timestamp]]) -> Dict[str, Any]:
        sub = m if date_filter is None else m[m["timestamp"].isin(date_filter)]
        targets = [
            ("demeaned_forward_return", "c2c"),
            ("dm_ret_gap1", "gap1"),
            ("dm_ret_intra", "intra"),
            ("dm_ret_gap2", "gap2"),
            ("dm_ret_o2o", "o2o"),
        ]
        res: Dict[str, Any] = {}
        for col, name in targets:
            daily_vals = []
            fold_means = []
            for f_id, fgrp in sub.groupby("fold"):
                f_vals = []
                for _, grp in fgrp.groupby("timestamp"):
                    v = grp.dropna(subset=["score", col])
                    if len(v) >= 20:
                        ic = stats.spearmanr(v["score"], v[col])[0]
                        if not np.isnan(ic):
                            daily_vals.append(ic)
                            f_vals.append(ic)
                if f_vals:
                    fold_means.append(float(np.mean(f_vals)))
            arr = np.asarray(daily_vals, dtype=float)
            dm, dse5, dt5, dp5 = nw_hac(arr, 5)
            _, dse21, dt21, dp21 = nw_hac(arr, 21)
            farr = np.asarray(fold_means, dtype=float)
            fse = float(np.std(farr, ddof=1) / np.sqrt(len(farr)))
            ft = float(np.mean(farr) / fse)
            res[name] = {
                "n_days": len(arr),
                "daily_ic_mean": round(dm, 4),
                "daily_hac_l5_t": round(dt5, 3),
                "daily_hac_l21_t": round(dt21, 3),
                "n_folds": len(farr),
                "fold_ic_mean": round(float(np.mean(farr)), 4),
                "fold_se": round(fse, 4),
                "fold_t": round(ft, 3),
                "pos_folds": f"{int(np.sum(farr > 0))}/{len(farr)}",
            }

        # Residual GBDT IC against C2C and O2O
        for col, name in [("demeaned_forward_return", "res_c2c"), ("dm_ret_o2o", "res_o2o")]:
            daily_vals = []
            fold_means = []
            for f_id, fgrp in sub.groupby("fold"):
                f_vals = []
                for _, grp in fgrp.groupby("timestamp"):
                    vr = grp.dropna(subset=["score", "mom_12m", col])
                    if len(vr) >= 20:
                        sl, icp, _, _, _ = stats.linregress(vr["mom_12m"].values, vr["score"].values)
                        rs = vr["score"].values - (sl * vr["mom_12m"].values + icp)
                        ic = stats.spearmanr(rs, vr[col].values)[0]
                        if not np.isnan(ic):
                            daily_vals.append(ic)
                            f_vals.append(ic)
                if f_vals:
                    fold_means.append(float(np.mean(f_vals)))
            arr = np.asarray(daily_vals, dtype=float)
            dm, dse5, dt5, dp5 = nw_hac(arr, 5)
            _, dse21, dt21, dp21 = nw_hac(arr, 21)
            farr = np.asarray(fold_means, dtype=float)
            fse = float(np.std(farr, ddof=1) / np.sqrt(len(farr)))
            ft = float(np.mean(farr) / fse)
            res[name] = {
                "n_days": len(arr),
                "daily_ic_mean": round(dm, 4),
                "daily_hac_l5_t": round(dt5, 3),
                "daily_hac_l21_t": round(dt21, 3),
                "n_folds": len(farr),
                "fold_ic_mean": round(float(np.mean(farr)), 4),
                "fold_se": round(fse, 4),
                "fold_t": round(ft, 3),
                "pos_folds": f"{int(np.sum(farr > 0))}/{len(farr)}",
            }
        return res

    return {
        "active_test_days_462": _stats_for_subset(None),
        "portfolio_days_461": _stats_for_subset(portfolio_dates),
    }


def make_ret_map_generic(panel_df: pd.DataFrame) -> Dict[Tuple[pd.Timestamp, str], Dict[str, float]]:
    cols = [c for c in ["ret_o2o", "ret_o2c", "ret_lag"] if c in panel_df.columns]
    return panel_df.set_index(["timestamp", "symbol"])[cols].to_dict("index")


def reconstruct_ic_bundle_from_oos(oos_df: pd.DataFrame) -> Dict[str, Any]:
    """Reconstruct exact fold_rows & ic_stats from cached OOS predictions."""
    fold_ic_rows = []
    daily_ic_all = []
    daily_res_ic_all = []
    for k in sorted(oos_df["fold"].unique()):
        df_te = oos_df[oos_df["fold"] == k]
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
        fold_ic_rows.append({
            "fold": int(k),
            "test_start": str(active_dates[0].date()) if active_dates else "",
            "test_end": str(active_dates[-1].date()) if active_dates else "",
            "n_test_active_days": len(active_dates),
            "mean_rank_ic": float(np.mean(d_ics)) if d_ics else 0.0,
            "n_res_days": len(d_res_ics),
            "mean_res_ic": float(np.mean(d_res_ics)) if d_res_ics else np.nan,
        })
    f_arr = np.array([r["mean_rank_ic"] for r in fold_ic_rows])
    f_se = float(np.std(f_arr, ddof=1) / np.sqrt(len(f_arr)))
    f_t = float(np.mean(f_arr) / f_se)
    f_p = float(2.0 * (1.0 - stats.t.cdf(abs(f_t), df=len(f_arr) - 1)))
    res_arr = np.array([r["mean_res_ic"] for r in fold_ic_rows if pd.notna(r["mean_res_ic"])])
    r_se = float(np.std(res_arr, ddof=1) / np.sqrt(len(res_arr)))
    r_t = float(np.mean(res_arr) / r_se)
    r_p = float(2.0 * (1.0 - stats.t.cdf(abs(r_t), df=len(res_arr) - 1)))
    hac_ic_m, hac_ic_se5, hac_ic_t5, hac_ic_p5 = nw_hac(np.array(daily_ic_all), 5)
    _, _, hac_ic_t21, hac_ic_p21 = nw_hac(np.array(daily_ic_all), 21)
    hac_r_m, _, hac_r_t5, _ = nw_hac(np.array(daily_res_ic_all), 5)
    _, _, hac_r_t21, _ = nw_hac(np.array(daily_res_ic_all), 21)
    ic_stats = {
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
    return {"ic_stats": ic_stats, "fold_rows": fold_ic_rows}


def write_alias_sensitivity() -> None:
    """Replay the frozen Trial 90 book before and after two documented ticker changes."""
    schedule, dates = load_fno_eligibility()
    panel_path = SCRATCH_PANELS_DIR / "panel_clean.parquet"
    oos_path = SCRATCH_PANELS_DIR / "oos_t90.parquet"
    panel = pd.read_parquet(panel_path)
    oos = pd.read_parquet(oos_path)
    sessions = sorted(panel["timestamp"].unique())
    execution = dict(zip(sessions[:-1], sessions[1:]))
    returns = make_ret_map_generic(panel)
    def replay(classifications):
        return simulate_all_cost_models(oos, returns, execution, classifications, dates,
                                        "Trial90_Full_ERC", keep_series=True)

    frozen = json.loads(OUT_REPORT_PATH.read_text())["trial_90"]["full_erc"]
    baseline = replay(schedule)
    if baseline["daily_series"] != frozen["daily_series"]:
        raise ValueError("Cached predictions do not reproduce the frozen daily book.")
    # NSE/FAOP/65454, NSE/FAOP/65064 and NCL/CMPT/67472.
    # Bounds include the old ticker's first eligible session and exclude its rename date.
    for date, cash_names in schedule.items():
        if date < "20241211":
            cash_names.discard("GMRAIRPORT")
        if "20241129" <= date < "20250409":
            cash_names.discard("ETERNAL")
    revised = replay(schedule)
    series = revised["daily_series"]
    result = {
        "sources": ["https://nsearchives.nseindia.com/content/circulars/FAOP65454.pdf",
                    "https://nsearchives.nseindia.com/content/circulars/FAOP65064.pdf",
                    "https://nsearchives.nseindia.com/content/circulars/CMPT67472.pdf"],
        "input_sha256": {p.name: sha256_file(p) for p in (panel_path, oos_path, FNO_ELIG_PATH, OUT_REPORT_PATH)},
        "frozen_lag_cost_stress": {k: baseline["pit_fno_stt_sebi_with_slb"][k]
                                   for k in ("lag1_05x", "lag1_20x")},
        "opening_symbol_matches_after_two_aliases": 187 - len(schedule["20241004"]),
        "trial_90": revised,
        "paired_bootstrap": circular_block_bootstrap(np.array(series["pit_slb_net_c2c"]),
                                                    np.array(series["pit_slb_net_o2o"])),
    }
    output = OUT_REPORT_PATH.with_name("trial90_historical_ticker_sensitivity.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    logger.info("Saved historical ticker sensitivity to %s", output)


def write_close_location_comparison() -> None:
    """Post-review diagnostic on the frozen Trial 90 portfolio dates and universe."""
    panel = pd.read_parquet(SCRATCH_PANELS_DIR / "panel_clean.parquet")
    oos = pd.read_parquet(SCRATCH_PANELS_DIR / "oos_t90.parquet")
    keys = ["timestamp", "symbol"]
    oos = oos.merge(panel[keys + ["vfp_zscore"]], on=keys, validate="one_to_one")
    sessions = sorted(panel["timestamp"].unique())
    schedule, dates = load_fno_eligibility()
    replay = simulate_all_cost_models(
        oos, make_ret_map_generic(panel), dict(zip(sessions[:-1], sessions[1:])),
        schedule, dates, "Post-review close-location reversal", mode="close_location",
        keep_series=True,
    )
    frozen = json.loads(OUT_REPORT_PATH.read_text())["trial_90"]["full_erc"]["daily_series"]
    if replay["daily_series"]["dates"] != frozen["dates"]:
        raise ValueError("Single-feature comparison requires identical portfolio dates")
    result = {
        "status": "post-review diagnostic outside the frozen selection ledger",
        "score": "-vfp_zscore, zero for missing values before industry ranking",
        "n_days": len(frozen["dates"]),
        "cost_model": replay["pit_fno_stt_sebi_with_slb"],
        "paired_o2o_model_minus_feature": circular_block_bootstrap(
            np.array(frozen["pit_slb_net_o2o"]), np.array(replay["daily_series"]["pit_slb_net_o2o"])
        ),
    }
    path = OUT_REPORT_PATH.with_name("trial90_close_location_comparison.json")
    path.write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="Force retraining instead of loading cached OOS parquets.")
    parser.add_argument("--alias-sensitivity-only", action="store_true",
                        help="Replay cached Trial 90 predictions and verify the frozen book before correcting two aliases.")
    parser.add_argument("--close-location-only", action="store_true", help="Replay the post-review single-feature benchmark.")
    args = parser.parse_args()
    if args.close_location_only:
        write_close_location_comparison()
        return
    if args.alias_sensitivity_only:
        write_alias_sensitivity()
        return
    SCRATCH_PANELS_DIR.mkdir(parents=True, exist_ok=True)
    non_fno_by_date, sorted_fno_keys = load_fno_eligibility()

    sector_map = load_universe_sector_mapping(AUDIT_PATH)
    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        syms = [s["symbol"] for s in json.load(f)["surviving_universe"]]

    # 1. Build audited canonical panel (723 Mon-Fri clean dates)
    panel_clean, clean_dates, audit_counts = build_audited_canonical_panel(sector_map, syms)
    panel_clean_path = SCRATCH_PANELS_DIR / "panel_clean.parquet"
    panel_clean.to_parquet(panel_clean_path, index=False)

    # Trial 94: Lag same-day VWAP, intraday-volatility, and VFP features by 1 trading day
    lag_targets_vwap_ivol = [
        "session_vwap", "vwap_distance", "vwap_distance_z_20", "vwap_above_flag", "vwap_cross_up", "vwap_cross_down",
        "realized_vol_5h", "realized_vol_20h", "vol_ratio_5_20", "garman_klass_vol", "atr_14", "vol_zscore_20", "atr_zscore_14",
        "vfp_raw", "vfp_zscore", "VFP_raw", "VFP_zscore",
    ]
    panel_lag = panel_clean.sort_values(["symbol", "timestamp"]).copy()
    lagged_cols = []
    for c in lag_targets_vwap_ivol:
        if c in panel_lag.columns:
            panel_lag[c] = panel_lag.groupby("symbol")[c].shift(1)
            lagged_cols.append(c)
    panel_lag = panel_lag.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    panel_lag_path = SCRATCH_PANELS_DIR / "panel_lag.parquet"
    panel_lag.to_parquet(panel_lag_path, index=False)
    logger.info("Prepared panel_lag lagging %d columns: %s", len(lagged_cols), lagged_cols)

    # Trial 91: Original panel minus IREDA.NS
    panel_orig = pd.read_parquet(PROJECT_ROOT / "data/silver/cache/daily_gbdt_feature_panel.parquet")
    panel_orig["timestamp"] = pd.to_datetime(panel_orig["timestamp"], utc=True)
    panel_91 = panel_orig[panel_orig["symbol"] != "IREDA.NS"].sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    panel_91_path = SCRATCH_PANELS_DIR / "panel_91.parquet"
    panel_91.to_parquet(panel_91_path, index=False)

    # Trial 88: Interim clean 724d Mon-Fri without IREDA
    dc_88 = panel_orig[panel_orig["symbol"] != "IREDA.NS"].groupby("timestamp")["symbol"].count()
    dates_88 = sorted([t for t in dc_88[dc_88 >= 50].index if t.tz_convert("Asia/Kolkata").dayofweek < 5])
    panel_88 = panel_orig[(panel_orig["symbol"] != "IREDA.NS") & (panel_orig["timestamp"].isin(dates_88))].sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    panel_88_path = SCRATCH_PANELS_DIR / "panel_88.parquet"
    panel_88.to_parquet(panel_88_path, index=False)

    # Trial 89: Interim clean 724d Mon-Fri with IREDA shifted
    panel_89, dates_89 = rebuild_ireda_fixed_panel(panel_orig, sector_map)
    panel_89_path = SCRATCH_PANELS_DIR / "panel_89.parquet"
    panel_89.to_parquet(panel_89_path, index=False)

    def _to_iso_windows(ws):
        return [([t.isoformat() for t in tr], [t.isoformat() for t in te]) for tr, te in ws]

    n_folds_90 = (len(clean_dates) - 252) // 21
    windows_90 = [(clean_dates[k * 21 : k * 21 + 252], clean_dates[k * 21 + 252 : (k + 1) * 21 + 252]) for k in range(n_folds_90)]
    windows_92 = [(clean_dates[k * 21 + 252 - 201 : k * 21 + 252], clean_dates[k * 21 + 252 : (k + 1) * 21 + 252]) for k in range(n_folds_90)]
    offset_93 = 10
    n_folds_93 = (len(clean_dates) - 252 - offset_93) // 21
    windows_93 = [(clean_dates[offset_93 + k * 21 : offset_93 + k * 21 + 252], clean_dates[offset_93 + k * 21 + 252 : offset_93 + (k + 1) * 21 + 252]) for k in range(n_folds_93)]

    dates_91 = sorted(panel_91["timestamp"].unique())
    n_folds_91 = (len(dates_91) - 252) // 21
    windows_91 = [(dates_91[k * 21 : k * 21 + 252], dates_91[k * 21 + 252 : (k + 1) * 21 + 252]) for k in range(n_folds_91)]

    n_folds_88 = (len(dates_88) - 252) // 21
    windows_88 = [(dates_88[k * 21 : k * 21 + 252], dates_88[k * 21 + 252 : (k + 1) * 21 + 252]) for k in range(n_folds_88)]

    n_folds_89 = (len(dates_89) - 252) // 21
    windows_89 = [(dates_89[k * 21 : k * 21 + 252], dates_89[k * 21 + 252 : (k + 1) * 21 + 252]) for k in range(n_folds_89)]

    tasks = [
        {"name": "t90", "label": "Trial90_Clean", "panel_path": str(panel_clean_path), "windows_iso": _to_iso_windows(windows_90), "eval_standalone": True},
        {"name": "t94", "label": "Trial94_LagDiag", "panel_path": str(panel_lag_path), "windows_iso": _to_iso_windows(windows_90), "eval_standalone": False},
        {"name": "t92", "label": "Trial92_201Train", "panel_path": str(panel_clean_path), "windows_iso": _to_iso_windows(windows_92), "eval_standalone": False},
        {"name": "t93", "label": "Trial93_Shift10d", "panel_path": str(panel_clean_path), "windows_iso": _to_iso_windows(windows_93), "eval_standalone": False},
        {"name": "t91", "label": "Trial91_OrigNoIREDA", "panel_path": str(panel_91_path), "windows_iso": _to_iso_windows(windows_91), "eval_standalone": False},
        {"name": "t88", "label": "Trial88_724NoIREDA", "panel_path": str(panel_88_path), "windows_iso": _to_iso_windows(windows_88), "eval_standalone": False},
        {"name": "t89", "label": "Trial89_724IredaFix", "panel_path": str(panel_89_path), "windows_iso": _to_iso_windows(windows_89), "eval_standalone": False},
    ]

    all_cached = all((SCRATCH_PANELS_DIR / f"oos_{t['name']}.parquet").exists() for t in tasks)
    worker_results: Dict[str, Dict[str, Any]] = {}
    if all_cached and not args.retrain:
        logger.info("Reusing all %d cached OOS parquets from %s...", len(tasks), SCRATCH_PANELS_DIR)
        for t in tasks:
            op = SCRATCH_PANELS_DIR / f"oos_{t['name']}.parquet"
            odf = pd.read_parquet(op)
            odf["timestamp"] = pd.to_datetime(odf["timestamp"], utc=True)
            worker_results[t["name"]] = {
                "name": t["name"],
                "oos_path": str(op),
                "ic_bundle": reconstruct_ic_bundle_from_oos(odf),
            }
    else:
        logger.info("Launching parallel LightGBM walk-forward recalculation across %d specifications...", len(tasks))
        with ProcessPoolExecutor(max_workers=4, initializer=_init_worker) as pool:
            futs = {pool.submit(_train_worker, t): t["name"] for t in tasks}
            for fut in as_completed(futs):
                res = fut.result()
                worker_results[res["name"]] = res
                logger.info("Completed worker [%s] -> %s", res["name"], res["ic_bundle"]["ic_stats"]["fold_mean_ic"])

    # Load OOS predictions cleanly
    def _load_oos(name: str) -> pd.DataFrame:
        df = pd.read_parquet(worker_results[name]["oos_path"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    oos_90 = _load_oos("t90")
    oos_94 = _load_oos("t94")
    oos_92 = _load_oos("t92")
    oos_93 = _load_oos("t93")
    oos_91 = _load_oos("t91")
    oos_88 = _load_oos("t88")
    oos_89 = _load_oos("t89")

    # Build clean execution date maps and return maps
    exec_map_clean = {clean_dates[i]: clean_dates[i + 1] for i in range(len(clean_dates) - 1)}
    ret_map_clean = make_ret_map_generic(panel_clean)
    leg_panel = compute_atomic_leg_panel(panel_clean)
    leg_map_clean = leg_panel.set_index(["timestamp", "symbol"])[["ret_gap1", "ret_intra", "ret_gap2"]].to_dict("index")

    # Trial 91 return map & exec map (aligned on Mon-Fri >=50 equity dates of panel_91)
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
    ret_map_91 = make_ret_map_generic(p91_eq)
    exec_map_91 = {eq_dates_91[i]: eq_dates_91[i + 1] for i in range(len(eq_dates_91) - 1)}

    # Trial 88 & 89 return maps
    def _prep_ret_map(p_df: pd.DataFrame, eq_dts: List[pd.Timestamp]):
        peq = p_df[p_df["timestamp"].isin(eq_dts)].sort_values(["symbol", "timestamp"]).copy()
        peq["o1"] = peq.groupby("symbol")["open"].shift(-1)
        peq["c1"] = peq.groupby("symbol")["close"].shift(-1)
        peq["o2"] = peq.groupby("symbol")["open"].shift(-2)
        peq["c2"] = peq.groupby("symbol")["close"].shift(-2)
        peq["ret_o2o"] = peq["o2"] / peq["o1"] - 1.0
        peq["ret_o2c"] = peq["c1"] / peq["o1"] - 1.0
        peq["ret_lag"] = peq["c2"] / peq["c1"] - 1.0
        return make_ret_map_generic(peq), {eq_dts[i]: eq_dts[i + 1] for i in range(len(eq_dts) - 1)}

    ret_map_88, exec_map_88 = _prep_ret_map(panel_88, dates_88)
    ret_map_89, exec_map_89 = _prep_ret_map(panel_89, dates_89)

    # Trial 83 reference
    oos_83 = pd.read_parquet(PROJECT_ROOT / "data/silver/cache/oos_predictions_34folds.parquet")
    oos_83["timestamp"] = pd.to_datetime(oos_83["timestamp"], utc=True)
    dc_orig_all = panel_orig[panel_orig["symbol"] != "IREDA.NS"].groupby("timestamp")["symbol"].count()
    eq_dates_orig_83 = sorted([t for t in dc_orig_all[dc_orig_all >= 50].index if t.tz_convert("Asia/Kolkata").dayofweek < 5])
    # Wait: check exact Trial 83 return map from panel_orig aligned like run_canonical_clean_pipeline_and_attribution
    p83_eq = panel_orig[panel_orig["timestamp"].isin(sorted(dc_orig_all[dc_orig_all >= 50].index))].sort_values(["symbol", "timestamp"]).copy()
    p83_eq["o1"] = p83_eq.groupby("symbol")["open"].shift(-1)
    p83_eq["c1"] = p83_eq.groupby("symbol")["close"].shift(-1)
    p83_eq["o2"] = p83_eq.groupby("symbol")["open"].shift(-2)
    p83_eq["c2"] = p83_eq.groupby("symbol")["close"].shift(-2)
    p83_eq["ret_o2o"] = p83_eq["o2"] / p83_eq["o1"] - 1.0
    p83_eq["ret_o2c"] = p83_eq["c1"] / p83_eq["o1"] - 1.0
    p83_eq["ret_lag"] = p83_eq["c2"] / p83_eq["c1"] - 1.0
    eq_dates_83 = sorted(dc_orig_all[dc_orig_all >= 50].index)
    ret_map_83 = make_ret_map_generic(p83_eq)
    exec_map_83 = {eq_dates_83[i]: eq_dates_83[i + 1] for i in range(len(eq_dates_83) - 1)}

    # Run simulations
    logger.info("Evaluating full cost matrix across all specifications...")
    sim_90_full = simulate_all_cost_models(oos_90, ret_map_clean, exec_map_clean, non_fno_by_date, sorted_fno_keys, "Trial90_Full_ERC", mode="full_erc", leg_map=leg_map_clean, keep_series=True)
    sim_90_base = simulate_all_cost_models(oos_90, ret_map_clean, exec_map_clean, non_fno_by_date, sorted_fno_keys, "Trial90_Base_Mom", mode="base_mom", keep_series=True)
    sim_90_tilt = simulate_all_cost_models(oos_90, ret_map_clean, exec_map_clean, non_fno_by_date, sorted_fno_keys, "Trial90_Tilt_GBDT", mode="tilt_res", keep_series=True)
    sim_90_unbuf = simulate_all_cost_models(oos_90, ret_map_clean, exec_map_clean, non_fno_by_date, sorted_fno_keys, "Trial90_Unbuffered_12_12", mode="unbuffered_erc")

    sim_94_lag = simulate_all_cost_models(oos_94, ret_map_clean, exec_map_clean, non_fno_by_date, sorted_fno_keys, "Trial94_LagDiag", mode="full_erc", leg_map=leg_map_clean)
    sim_92_201 = simulate_all_cost_models(oos_92, ret_map_clean, exec_map_clean, non_fno_by_date, sorted_fno_keys, "Trial92_201Train", mode="full_erc")
    sim_93_sh10 = simulate_all_cost_models(oos_93, ret_map_clean, exec_map_clean, non_fno_by_date, sorted_fno_keys, "Trial93_Shift10d", mode="full_erc")
    sim_91_no_ir = simulate_all_cost_models(oos_91, ret_map_91, exec_map_91, non_fno_by_date, sorted_fno_keys, "Trial91_OrigNoIREDA", mode="full_erc")
    sim_88_no_ir = simulate_all_cost_models(oos_88, ret_map_88, exec_map_88, non_fno_by_date, sorted_fno_keys, "Trial88_724NoIREDA", mode="full_erc")
    sim_89_ir_fx = simulate_all_cost_models(oos_89, ret_map_89, exec_map_89, non_fno_by_date, sorted_fno_keys, "Trial89_724IredaFix", mode="full_erc")
    sim_83_def = simulate_all_cost_models(oos_83, ret_map_83, exec_map_83, non_fno_by_date, sorted_fno_keys, "Trial83_Defective_Ref", mode="full_erc", keep_series=True)
    oos_83_no_ireda = oos_83[oos_83["symbol"] != "IREDA.NS"].copy()
    sim_83_posthoc_noir = simulate_all_cost_models(oos_83_no_ireda, ret_map_83, exec_map_83, non_fno_by_date, sorted_fno_keys, "Trial83_PostHoc_NoIREDA", mode="full_erc")

    # 462 vs 461 IC check for Trial 90
    port_dates_90 = set(pd.to_datetime(sim_90_full["daily_series"]["dates"], utc=True))
    # Map date_str back to exact UTC timestamps from clean_dates
    dstr_to_ts = {str(t.date()): t for t in clean_dates}
    port_ts_90 = {dstr_to_ts[ds] for ds in sim_90_full["daily_series"]["dates"]}
    ic_cmp_90 = compute_ic_table_comparison(oos_90, leg_panel, port_ts_90)
    ic_cmp_94 = compute_ic_table_comparison(oos_94, leg_panel, port_ts_90)

    # Circular Block Bootstrap on:
    # (A) Frozen v1.5.0 series (canonical_clean_pipeline_and_attribution_report.json)
    with open(FROZEN_REPORT_PATH, "r", encoding="utf-8") as f:
        frozen_rep = json.load(f)
    fr_ser = frozen_rep["equity_series_for_fig2"]["trial_90_canonical_clean"]
    boot_frozen_v150 = circular_block_bootstrap(
        np.array(fr_ser["net_c2c"], dtype=float),
        np.array(fr_ser["net_o2o"], dtype=float),
    )

    # (B) Current clean mirror Trial 90 under legacy costs and PIT+SLB costs
    cur_ser = sim_90_full["daily_series"]
    boot_mirror_legacy = circular_block_bootstrap(
        np.array(cur_ser["legacy_net_c2c"], dtype=float),
        np.array(cur_ser["legacy_net_o2o"], dtype=float),
    )
    boot_mirror_pit_slb = circular_block_bootstrap(
        np.array(cur_ser["pit_slb_net_c2c"], dtype=float),
        np.array(cur_ser["pit_slb_net_o2o"], dtype=float),
    )

    # Snapshot SHA-256 hashes of current inputs
    silver_dir = PROJECT_ROOT / "data/silver/ohlcv"
    silver_hashes = {p.name: sha256_file(p) for p in sorted(silver_dir.glob("*.parquet"))}
    audit_hashes = {
        "nifty_universe_eligibility_audit.json": sha256_file(AUDIT_PATH),
        "nse_fno_daily_eligibility_2024_2026.json": sha256_file(FNO_ELIG_PATH),
        "daily_gbdt_feature_panel.parquet": sha256_file(PROJECT_ROOT / "data/silver/cache/daily_gbdt_feature_panel.parquet"),
        "oos_predictions_34folds.parquet": sha256_file(PROJECT_ROOT / "data/silver/cache/oos_predictions_34folds.parquet"),
    }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_hygiene_summary": audit_counts,
        "cost_model_parameters_bps": {
            "futures_pre_2026_04_01_rt": 8.51,
            "futures_post_2026_04_01_rt": 11.51,
            "cash_delivery_rt": 27.51,
            "cash_slb_borrow_monthly_bps": 35.0,
            "cash_slb_borrow_daily_bps": round(SLB_DAILY_RATE * 1e4, 4),
            "futures_intraday_pre_2026_04_01_rt": 6.81,
            "futures_intraday_post_2026_04_01_rt": 9.81,
            "cash_intraday_rt": 8.81,
            "cash_intraday_stt_only_floor_rt": 2.50,
            "legacy_fixed_fno_rt": 8.50,
            "legacy_fixed_cash_rt": 27.50,
        },
        "ic_462_vs_461_trial90": ic_cmp_90,
        "ic_462_vs_461_trial94": ic_cmp_94,
        "trial_90": {
            "ic_stats": worker_results["t90"]["ic_bundle"]["ic_stats"],
            "fold_rows": worker_results["t90"]["ic_bundle"]["fold_rows"],
            "full_erc": sim_90_full,
            "base_mom": sim_90_base,
            "tilt_res": sim_90_tilt,
            "unbuffered_12_12": sim_90_unbuf,
        },
        "trial_94_lag_diag": {
            "lagged_columns": lagged_cols,
            "ic_stats": worker_results["t94"]["ic_bundle"]["ic_stats"],
            "full_erc": sim_94_lag,
        },
        "trial_92_201_train": {
            "ic_stats": worker_results["t92"]["ic_bundle"]["ic_stats"],
            "full_erc": sim_92_201,
        },
        "trial_93_shifted_10d": {
            "ic_stats": worker_results["t93"]["ic_bundle"]["ic_stats"],
            "full_erc": sim_93_sh10,
        },
        "trial_91_orig_no_ireda": {
            "ic_stats": worker_results["t91"]["ic_bundle"]["ic_stats"],
            "full_erc": sim_91_no_ir,
        },
        "trial_88_724_no_ireda": {
            "ic_stats": worker_results["t88"]["ic_bundle"]["ic_stats"],
            "full_erc": sim_88_no_ir,
        },
        "trial_89_724_ireda_fixed": {
            "ic_stats": worker_results["t89"]["ic_bundle"]["ic_stats"],
            "full_erc": sim_89_ir_fx,
        },
        "trial_83_defective_reference": {
            "full_erc": sim_83_def,
        },
        "trial_83_posthoc_no_ireda": {
            "full_erc": sim_83_posthoc_noir,
        },
        "circular_block_bootstrap": {
            "frozen_v150_legacy_461d": boot_frozen_v150,
            "current_mirror_v153_legacy_461d": boot_mirror_legacy,
            "current_mirror_v153_pit_slb_461d": boot_mirror_pit_slb,
        },
        "data_hashes": {
            "core_artifacts": audit_hashes,
            "n_silver_parquets": len(silver_hashes),
            "silver_parquet_sha256_merkle_root": hashlib.sha256(
                "\n".join(f"{k}:{v}" for k, v in silver_hashes.items()).encode("utf-8")
            ).hexdigest(),
        },
    }

    with open(OUT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved full referee audit recalculation -> %s", OUT_REPORT_PATH)


if __name__ == "__main__":
    main()
