#!/usr/bin/env python3
"""
Real-Data FRED Macro & State Minimum-Wage Divergence Analysis (C2 Observed Data)
Reads public FRED CSVs from data/raw/fred/ (downloaded via fredgraph.csv?id=SERIES_ID).
Deflates nominal wages by CPIAUCSL (annual mean, normalized to 2024=100).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FRED_DIR = ROOT / "data" / "raw" / "fred"
TAB_DIR = ROOT / "output" / "tables"
FIG_DIR = ROOT / "output" / "figures"


def load_fred(series_id: str) -> pd.DataFrame:
    p = FRED_DIR / f"{series_id}.csv"
    if not p.exists():
        return pd.DataFrame(columns=["date", "year", "value"])
    df = pd.read_csv(p)
    dcol = "observation_date" if "observation_date" in df.columns else "DATE"
    if dcol not in df.columns or series_id not in df.columns:
        return pd.DataFrame(columns=["date", "year", "value"])
    df["date"] = pd.to_datetime(df[dcol], errors="coerce")
    df["value"] = pd.to_numeric(df[series_id], errors="coerce")
    df["year"] = df["date"].dt.year
    return df[["date", "year", "value"]].dropna()


def main():
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cpi = load_fred("CPIAUCSL").groupby("year", as_index=False)["value"].mean().rename(columns={"value": "cpi"})
    base_year = 2024 if 2024 in cpi["year"].values else int(cpi["year"].max())
    cpi_base = float(cpi.loc[cpi["year"] == base_year, "cpi"].iloc[0])
    cpi["cpi_norm"] = cpi["cpi"] / cpi_base

    fed_mw = load_fred("FEDMINNFRWG").groupby("year", as_index=False)["value"].max().rename(columns={"value": "fed_mw_nom"})
    ahe_raw = load_fred("CES0500000003")
    ahe = ahe_raw.groupby("year", as_index=False)["value"].mean().rename(columns={"value": "ahe_nom"}) if len(ahe_raw) else pd.DataFrame(columns=["year", "ahe_nom"])
    unrate = load_fred("UNRATE").groupby("year", as_index=False)["value"].mean().rename(columns={"value": "unrate"})
    ff_raw = load_fred("FEDFUNDS")
    ff = ff_raw.groupby("year", as_index=False)["value"].mean().rename(columns={"value": "fedfunds"}) if len(ff_raw) else pd.DataFrame(columns=["year", "fedfunds"])
    gdp = load_fred("GDPC1").groupby("year", as_index=False)["value"].mean().rename(columns={"value": "gdpc1"})
    gdp["gdp_yoy_pct"] = gdp["gdpc1"].pct_change() * 100.0

    state_files = sorted(FRED_DIR.glob("STTMINWG*.csv"))
    st_parts = []
    for sf in state_files:
        sid = sf.stem
        st = sid.replace("STTMINWG", "")
        sdf = load_fred(sid).groupby("year", as_index=False)["value"].max()
        sdf["state"] = st
        st_parts.append(sdf.rename(columns={"value": "st_mw_nom"}))
    st_all = pd.concat(st_parts, ignore_index=True)

    st_all = st_all.merge(fed_mw, on="year", how="left").merge(cpi[["year", "cpi_norm"]], on="year", how="inner")
    st_all["eff_mw_nom"] = np.maximum(st_all["st_mw_nom"], st_all["fed_mw_nom"].fillna(0.0))
    st_all["eff_mw_real"] = st_all["eff_mw_nom"] / st_all["cpi_norm"]
    st_all["above_fed"] = (st_all["st_mw_nom"] > st_all["fed_mw_nom"].fillna(0.0) + 0.01).astype(int)

    y_min = 2000
    y_max = int(min(st_all["year"].max(), cpi["year"].max()))
    st_win = st_all[(st_all["year"] >= y_min) & (st_all["year"] <= y_max)]

    ann = st_win.groupby("year").agg(
        n_states=("state", "nunique"),
        share_above_fed=("above_fed", "mean"),
        mw_real_p10=("eff_mw_real", lambda s: float(np.percentile(s, 10))),
        mw_real_med=("eff_mw_real", "median"),
        mw_real_p90=("eff_mw_real", lambda s: float(np.percentile(s, 90))),
        mw_real_max=("eff_mw_real", "max"),
    ).reset_index()

    ann = ann.merge(fed_mw, on="year", how="left").merge(cpi[["year", "cpi_norm"]], on="year", how="left")
    ann["fed_mw_real"] = ann["fed_mw_nom"] / ann["cpi_norm"]
    ann = ann.merge(ahe, on="year", how="left")
    ann["ahe_real"] = ann["ahe_nom"] / ann["cpi_norm"]
    ann = ann.merge(unrate, on="year", how="left").merge(ff, on="year", how="left").merge(gdp[["year", "gdp_yoy_pct"]], on="year", how="left")
    ann["bite_ratio_med"] = ann["mw_real_med"] / ann["ahe_real"]
    ann.to_csv(TAB_DIR / "fred_annual_summary.csv", index=False)

    target_years = sorted(set(y for y in [2009, 2014, 2019, 2021, 2023, 2024, y_max] if y in ann["year"].values))
    sub = ann[ann["year"].isin(target_years)]
    print(f"[04_fred] DONE! States={len(state_files)}, years={y_min}-{y_max}")


if __name__ == "__main__":
    main()
