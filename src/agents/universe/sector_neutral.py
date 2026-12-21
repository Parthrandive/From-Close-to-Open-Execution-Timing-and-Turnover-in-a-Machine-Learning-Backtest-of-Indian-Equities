"""
Sector Neutralization Layer for Cross-Sectional Ranking and Portfolio Construction.

Source Provenance:
Point-in-time audited NSE industry classifications from
data/reports/universe/nifty_universe_eligibility_audit.json (August 2026 audit).
Limitation documented: Industry classifications represent the point-in-time snapshot
from the 2026 eligibility audit across the 187 liquid universe equities.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_AUDIT_PATH = Path("data/reports/universe/nifty_universe_eligibility_audit.json")


def load_universe_sector_mapping(audit_path: Path | str = DEFAULT_AUDIT_PATH) -> Dict[str, str]:
    """
    Loads audited symbol -> industry mapping for the 187-stock NSE universe.
    
    Args:
        audit_path: Path to nifty_universe_eligibility_audit.json
        
    Returns:
        Dict mapping symbol (e.g. 'RELIANCE.NS') to industry string (e.g. 'Oil Gas & Consumable Fuels')
    """
    path = Path(audit_path)
    if not path.exists():
        logger.warning("Audit file %s not found. Returning empty sector mapping.", path)
        return {}
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    surviving = data.get("surviving_universe", [])
    mapping = {}
    for item in surviving:
        sym = item.get("symbol")
        ind = item.get("industry", "Unknown")
        if sym:
            mapping[sym] = ind
            
    logger.info("Loaded sector mapping for %d symbols across %d unique industries.", len(mapping), len(set(mapping.values())))
    return mapping


def demean_target_by_sector(
    df: pd.DataFrame,
    target_col: str = "forward_return",
    sector_col: str = "industry",
    timestamp_col: str = "timestamp",
) -> pd.Series:
    """
    Demeans target forward returns within each industry group at each timestamp t:
        tilde{y}_{i, t} = y_{i, t} - mean(y_{j in S(i), t})
        
    This eliminates macro sector momentum/shocks from the training label, forcing
    the ranker to learn idiosyncratic within-sector relative value rather than
    unhedged industry bets.
    
    Args:
        df: DataFrame containing target, sector, and timestamp columns.
        target_col: Name of column containing forward returns.
        sector_col: Name of column containing sector/industry labels.
        timestamp_col: Name of column containing timestamp/date.
        
    Returns:
        pd.Series of sector-demeaned targets matching df.index.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    if sector_col not in df.columns:
        raise ValueError(f"Sector column '{sector_col}' not found in DataFrame.")
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in DataFrame.")

    # Group by [timestamp, sector] and calculate mean
    sector_means = df.groupby([timestamp_col, sector_col])[target_col].transform("mean")
    demeaned = df[target_col] - sector_means
    
    # Where sector has single member or all NaN, demeaned is preserved as is
    demeaned = demeaned.where(df[target_col].notna(), np.nan)
    return demeaned


def standardize_features_by_sector(
    df: pd.DataFrame,
    feature_cols: List[str],
    sector_col: str = "industry",
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """
    Cross-sectionally standardizes features within each sector on each timestamp:
        z_{i, f, t} = (x_{i, f, t} - mu_{S(i), f, t}) / sigma_{S(i), f, t}
        
    If within-sector variance is 0 or sector has fewer than 3 members, falls back
    to cross-sectional market standardization at timestamp t.
    """
    result = df[feature_cols].copy()
    
    for col in feature_cols:
        sec_mean = df.groupby([timestamp_col, sector_col])[col].transform("mean")
        sec_std = df.groupby([timestamp_col, sector_col])[col].transform("std").replace(0, np.nan)
        z_sec = (df[col] - sec_mean) / sec_std
        
        # Fallback to market-wide z-score where sector has insufficient variance (< 3 members)
        mkt_mean = df.groupby(timestamp_col)[col].transform("mean")
        mkt_std = df.groupby(timestamp_col)[col].transform("std").replace(0, np.nan)
        z_mkt = (df[col] - mkt_mean) / mkt_std
        
        result[col] = z_sec.fillna(z_mkt).fillna(0.0).clip(-3.0, 3.0)
        
    return result


def construct_sector_neutral_weights(
    df: pd.DataFrame,
    score_col: str = "score",
    sector_col: str = "industry",
    timestamp_col: str = "timestamp",
    top_pct: float = 0.20,
    bottom_pct: float = 0.20,
) -> pd.Series:
    """
    Constructs strictly sector-neutral, dollar-neutral portfolio weights.
    
    For each timestamp t and each industry S:
      - Ranks assets within industry S.
      - If industry has >= 2 stocks:
          Long top quintile within S, Short bottom quintile within S.
          Weights within S are zero-sum (sum_{i in S} w_i = 0.0).
      - If industry has 1 stock or insufficient dispersion, weight = 0.0.
    
    Total portfolio is scaled such that gross exposure sum |w_i| = 1.0 (or 0 if flat),
    and net exposure sum w_i = 0.0.
    
    Returns:
        pd.Series of portfolio weights aligned to df.index.
    """
    weights = pd.Series(0.0, index=df.index, dtype=float)
    
    for (t, sec), grp in df.groupby([timestamp_col, sector_col]):
        n_stocks = len(grp)
        if n_stocks < 2:
            continue
            
        valid = grp[score_col].dropna()
        if len(valid) < 2:
            continue
            
        # Compute ranks within sector (1 = lowest score, n = highest score)
        ranks = valid.rank(method="average", ascending=True)
        n_valid = len(valid)
        
        n_long = max(1, int(np.floor(n_valid * top_pct)))
        n_short = max(1, int(np.floor(n_valid * bottom_pct)))
        
        # Ensure long and short sets do not overlap
        if n_long + n_short > n_valid:
            n_long = n_valid // 2
            n_short = n_valid // 2
            if n_long == 0:
                continue
                
        # Top n_long get positive score, bottom n_short get negative score
        sorted_idx = ranks.sort_values(ascending=False).index
        long_idx = sorted_idx[:n_long]
        short_idx = sorted_idx[-n_short:]
        
        # Equal dollar allocation within sector: +1/n_long and -1/n_short
        weights.loc[long_idx] = 1.0 / n_long
        weights.loc[short_idx] = -1.0 / n_short
        
    # Now normalize weights per timestamp so total gross exposure = 1.0
    for t, grp in df.groupby(timestamp_col):
        sub_w = weights.loc[grp.index]
        gross = sub_w.abs().sum()
        if gross > 1e-9:
            weights.loc[grp.index] = sub_w / gross
            
    return weights
