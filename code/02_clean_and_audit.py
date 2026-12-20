#!/usr/bin/env python3
"""Defensive cleaning, primary-key checks, CPI deflation, and automated Table 1 (.tex)."""

import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "synthetic_cps_panel.csv"
DERIVED_DIR = ROOT / "data" / "derived"
TABLE_DIR = ROOT / "output" / "tables"


def main():
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_FILE)
    n_raw = len(df)

    assert df.duplicated(subset=["person_id", "year"]).sum() == 0, "Duplicate person-year key!"
    assert df["state_fips"].between(1, 56).all(), "Invalid state FIPS code!"
    assert (df["cpi_index"] > 0).all(), "Non-positive CPI index!"

    n_miss_wage = int(df["nominal_wage"].isna().sum())
    df = df.dropna(subset=["nominal_wage"]).copy()
    assert (df["nominal_wage"] > 0).all(), "Non-positive wage detected!"

    df["real_wage_2014"] = df["nominal_wage"] / (df["cpi_index"] / 100.0)
    df["log_real_wage"] = np.log(df["real_wage_2014"])
    df["ever_treated"] = (df["cohort_g"] > 0).astype(int)

    base = df[df["year"] == 2014]
    stats_rows = []
    for var, label in [
        ("real_wage_2014", "Real Hourly Wage (2014 USD)"),
        ("log_real_wage", "Log Real Wage"),
        ("educ_yrs", "Years of Education"),
        ("female", "Share Female"),
        ("training_d", "Training Indicator (D)"),
    ]:
        g0 = base[base["ever_treated"] == 0][var]
        g1 = base[base["ever_treated"] == 1][var]
        stats_rows.append({
            "variable": label,
            "never_treated_mean": round(float(g0.mean()), 3),
            "never_treated_sd": round(float(g0.std()), 3),
            "ever_treated_mean": round(float(g1.mean()), 3),
            "ever_treated_sd": round(float(g1.std()), 3),
            "diff_mean": round(float(g1.mean() - g0.mean()), 3),
        })
    t1 = pd.DataFrame(stats_rows)
    t1.to_csv(TABLE_DIR / "table1_summary_stats.csv", index=False)

    tex_lines = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Baseline (2014) Summary Statistics: Synthetic State-Year Panel (C1 Demo)}",
        r"\label{tab:summary}",
        r"\begin{tabular}{lccccc}",
        r"\hline\hline",
        r"Variable & Never Mean & Never SD & Ever Mean & Ever SD & Diff \\",
        r"\hline",
    ]
    for _, r in t1.iterrows():
        tex_lines.append(
            f"{r['variable']} & {r['never_treated_mean']:.3f} & {r['never_treated_sd']:.3f} & "
            f"{r['ever_treated_mean']:.3f} & {r['ever_treated_sd']:.3f} & {r['diff_mean']:.3f} \\\\"
        )
    tex_lines += [
        r"\hline\hline",
        r"\end{tabular}",
        rf"\begin{{flushleft}}\footnotesize Note: N\_raw={n_raw:,}, dropped missing wages={n_miss_wage:,}, N\_clean={len(df):,}. Synthetic C1 demonstration data.\end{{flushleft}}",
        r"\end{table}",
    ]
    (TABLE_DIR / "table1_summary_stats.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    df.to_csv(DERIVED_DIR / "clean_panel.csv", index=False)
    audit = {
        "n_raw": n_raw,
        "n_missing_wage_dropped": n_miss_wage,
        "n_clean": len(df),
        "n_states": int(df["state_fips"].nunique()),
        "years": [int(df["year"].min()), int(df["year"].max())],
        "cohorts": {str(int(k)): int(v) for k, v in df.groupby("cohort_g")["state_fips"].nunique().items()},
        "assertions_passed": True,
    }
    (DERIVED_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[02_clean] Passed all assertions. n_clean={len(df):,}, dropped={n_miss_wage}. Wrote Table 1 (.tex/.csv).")


if __name__ == "__main__":
    main()
