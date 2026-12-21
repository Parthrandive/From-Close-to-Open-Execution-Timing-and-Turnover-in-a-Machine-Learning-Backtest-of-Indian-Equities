"""Compare the frozen panel with official NSE full cash BhavCopy CSVs by date and EQ symbol."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("archive_dir", type=Path,
                        help="Directory of sec_bhavdata_full_DDMMYYYY.csv or DDMMYYYY.csv files")
    parser.add_argument("output", type=Path)
    parser.add_argument("--oos", type=Path, help="Frozen Trial 90 scores for the open-price sensitivity")
    args = parser.parse_args()
    panel = pd.read_parquet(args.panel, columns=["timestamp", "symbol", "open", "close", "cont_close", "ret_o2o", "ret_o2c", "ret_lag"])
    panel["date"] = panel["timestamp"].dt.tz_convert("Asia/Kolkata").dt.normalize().dt.tz_localize(None)
    panel = panel[panel["date"].between("2024-10-03", "2026-08-21")].copy()
    panel["symbol"] = panel["symbol"].str.removesuffix(".NS")
    records = []
    for date in sorted(panel["date"].unique()):
        key = pd.Timestamp(date).strftime("%d%m%Y")
        path = args.archive_dir / f"sec_bhavdata_full_{key}.csv"
        if not path.exists():
            path = args.archive_dir / f"{key}.csv"
        daily = pd.read_csv(path, skipinitialspace=True)
        daily.columns = daily.columns.str.strip()
        daily = daily[daily["SERIES"].str.strip().eq("EQ")].copy()
        if not pd.to_datetime(daily["DATE1"].str.strip(), format="%d-%b-%Y").eq(date).all():
            raise ValueError(f"Unexpected exchange date in {path}")
        records.append(daily.assign(date=date))
    official = pd.concat(records).rename(columns={"SYMBOL": "symbol"})
    joined = panel.merge(official, on=["symbol", "date"], how="left", validate="one_to_one")
    matched = joined.dropna(subset=["OPEN_PRICE", "CLOSE_PRICE", "open", "close"])
    result = {"source": "https://archives.nseindia.com/products/content/sec_bhavdata_full_DDMMYYYY.csv",
              "series": "EQ", "first": str(panel.date.min().date()), "last": str(panel.date.max().date()),
              "dates": len(records), "panel_rows": len(panel), "matched": len(matched)}
    for col in ("open", "close"):
        official_price = matched[col.upper() + "_PRICE"]
        gap = (matched[col] / official_price - 1).abs() * 10000
        result[col] = {"within_1bp": int((gap <= 1).sum()), "within_10bp": int((gap <= 10).sum()),
                       "median_abs_bps": float(gap.median()), "p95_abs_bps": float(gap.quantile(.95)),
                       "over_1pct": int((gap > 100).sum())}
    # Within-session ratios remove any common historical price-scale adjustment.
    gap = (matched["close"] / matched["open"] - matched["CLOSE_PRICE"] / matched["OPEN_PRICE"]).abs() * 10000
    result["intraday_return"] = {"within_1bp": int((gap <= 1).sum()), "over_10bp": int((gap > 10).sum()),
                                 "p95_abs_bps": float(gap.quantile(.95))}
    if args.oos:
        from recalculate_referee_audit import (
            load_fno_eligibility, make_ret_map_generic, simulate_all_cost_models,
            circular_block_bootstrap, OUT_REPORT_PATH,
        )
        import numpy as np

        # Preserve the original return masks and corporate-action treatment.
        # A change in each endpoint's open/close ratio reprices the archived O2O return.
        joined = joined.sort_values(["symbol", "timestamp"])
        ratio = (joined.OPEN_PRICE / joined.CLOSE_PRICE) / (joined.open / joined.close)
        ratio = ratio.replace([np.inf, -np.inf], np.nan)
        groups = ratio.groupby(joined.symbol)
        correction = groups.shift(-2) / groups.shift(-1)
        revised = joined.ret_o2o.notna() & correction.notna() & joined.ret_o2o.ne(0)
        joined.loc[revised, "ret_o2o"] = (1 + joined.loc[revised, "ret_o2o"]) * correction[revised] - 1
        joined["symbol"] += ".NS"
        sessions = sorted(joined.timestamp.unique())
        schedule, keys = load_fno_eligibility()
        replay = simulate_all_cost_models(pd.read_parquet(args.oos), make_ret_map_generic(joined),
                                          dict(zip(sessions[:-1], sessions[1:])), schedule, keys,
                                          "Official open/close ratios", keep_series=True)
        series = replay["daily_series"]
        base = json.loads(OUT_REPORT_PATH.read_text())["trial_90"]["full_erc"]["daily_series"]
        if series["dates"] != base["dates"] or series["pit_slb_net_c2c"] != base["pit_slb_net_c2c"]:
            raise ValueError("Frozen dates or close-to-close benchmark changed")
        result["open_ratio_sensitivity"] = {
            "method": "Scale original nonzero O2O gross factors by the relative change in official versus panel open/close ratios across the two endpoints. Preserve unmatched legs and original zero and missing returns.",
            "adjusted_panel_legs": int(revised.sum()),
            "net_o2o": replay["pit_fno_stt_sebi_with_slb"]["o2o"],
            "timing_difference": circular_block_bootstrap(np.array(series["pit_slb_net_c2c"]),
                                                         np.array(series["pit_slb_net_o2o"])),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
