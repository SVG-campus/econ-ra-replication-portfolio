#!/usr/bin/env python3
"""
Main Econometric Estimation (Python):
  1. Naive TWFE DiD (clustered SEs by state_fips)
  2. Cohort-Aligned Clean-Control DiD (Callaway-Sant'Anna style 2x2 aggregation)
  3. Dynamic Event-Study (e = -4 .. +3) + Pre-Trend Placebo Check
  4. 2SLS / IV with First-Stage F-stat & Lee-McCrary-Moreira (2022 AER) tF note
  5. Automated LaTeX Table 2 + Event-Study Figure (PNG)
"""

import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN_FILE = ROOT / "data" / "derived" / "clean_panel.csv"
TABLE_DIR = ROOT / "output" / "tables"
FIG_DIR = ROOT / "output" / "figures"


def compute_cs_style_att(df: pd.DataFrame) -> dict:
    cohorts = sorted([int(g) for g in df["cohort_g"].unique() if g > 0])
    never = df[df["cohort_g"] == 0]
    ev_effects = {}
    post_atts = []
    post_wts = []

    for g in cohorts:
        dg = df[df["cohort_g"] == g]
        n_g = dg["state_fips"].nunique()
        base_y = g - 1
        y_g_base = dg[dg["year"] == base_y]["log_real_wage"].mean()
        y_0_base = never[never["year"] == base_y]["log_real_wage"].mean()
        for t in sorted(df["year"].unique()):
            e = int(t - g)
            if -4 <= e <= 3 and e != -1:
                y_g_t = dg[dg["year"] == t]["log_real_wage"].mean()
                y_0_t = never[never["year"] == t]["log_real_wage"].mean()
                att_gt = float((y_g_t - y_g_base) - (y_0_t - y_0_base))
                ev_effects.setdefault(e, []).append((att_gt, n_g))
                if e >= 0:
                    post_atts.append(att_gt)
                    post_wts.append(n_g)

    ev_agg = {}
    for e, pairs in sorted(ev_effects.items()):
        vals = np.array([p[0] for p in pairs])
        wts = np.array([p[1] for p in pairs], dtype=float)
        ev_agg[e] = float(np.sum(vals * wts) / np.sum(wts))
    ev_agg[-1] = 0.0
    overall_att = float(np.average(post_atts, weights=post_wts))
    return {"overall_att": overall_att, "event_study": ev_agg}


def state_cluster_bootstrap_cs(df: pd.DataFrame, n_boot: int = 120, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    states = df["state_fips"].unique()
    state_groups = {s: g for s, g in df.groupby("state_fips")}
    boots = []
    ev_boots = {}
    for b in range(n_boot):
        sampled = rng.choice(states, size=len(states), replace=True)
        parts = []
        for idx, s in enumerate(sampled):
            part = state_groups[s].copy()
            part["state_fips"] = idx + 1
            parts.append(part)
        bdf = pd.concat(parts, ignore_index=True)
        try:
            res = compute_cs_style_att(bdf)
            boots.append(res["overall_att"])
            for e, v in res["event_study"].items():
                ev_boots.setdefault(e, []).append(v)
        except Exception:
            continue
    return {
        "overall_se": float(np.std(boots, ddof=1)),
        "event_se": {e: float(np.std(vs, ddof=1)) for e, vs in ev_boots.items()},
    }


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_FILE)

    twfe = smf.ols(
        "log_real_wage ~ treated + educ_yrs + female + C(state_fips) + C(year)",
        data=df,
    ).fit(cov_type="cluster", cov_kwds={"groups": df["state_fips"]})
    twfe_att = float(twfe.params["treated"])
    twfe_se = float(twfe.bse["treated"])
    twfe_p = float(twfe.pvalues["treated"])

    cs_res = compute_cs_style_att(df)
    cs_boot = state_cluster_bootstrap_cs(df, n_boot=120, seed=42)
    cs_att = cs_res["overall_att"]
    cs_se = cs_boot["overall_se"]

    pre_ts = []
    for e in (-4, -3, -2):
        coef = cs_res["event_study"][e]
        se = max(1e-6, cs_boot["event_se"].get(e, 0.05))
        pre_ts.append(abs(coef / se))
    max_pre_t = float(max(pre_ts))
    pre_trend_pass = max_pre_t < 1.96

    cs24 = df[df["year"] == 2024].copy()
    fs = smf.ols("training_d ~ instrument_z + educ_yrs + female", data=cs24).fit(cov_type="HC1")
    first_stage_f = float(fs.tvalues["instrument_z"] ** 2)
    ols_naive = smf.ols("log_real_wage ~ training_d + educ_yrs + female", data=cs24).fit(cov_type="HC1")

    X_ex = sm.add_constant(cs24[["training_d", "educ_yrs", "female"]].to_numpy())
    Z_ex = sm.add_constant(cs24[["instrument_z", "educ_yrs", "female"]].to_numpy())
    y_v = cs24["log_real_wage"].to_numpy()
    P_z = Z_ex @ np.linalg.pinv(Z_ex.T @ Z_ex) @ Z_ex.T
    beta_iv = np.linalg.pinv(X_ex.T @ P_z @ X_ex) @ (X_ex.T @ P_z @ y_v)
    resid = y_v - X_ex @ beta_iv
    meat = (Z_ex * (resid[:, None] ** 2)).T @ Z_ex
    X_hat = P_z @ X_ex
    bread = np.linalg.pinv(X_hat.T @ X_hat)
    vcov_iv = bread @ (X_ex.T @ Z_ex @ np.linalg.pinv(Z_ex.T @ Z_ex) @ meat @ np.linalg.pinv(Z_ex.T @ Z_ex) @ Z_ex.T @ X_ex) @ bread
    iv_se = float(np.sqrt(max(0.0, vcov_iv[1, 1])))
    iv_att = float(beta_iv[1])

    tex = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Main Econometric Estimates: Staggered DiD and 2SLS (Synthetic C1 Demo)}",
        r"\label{tab:main}",
        r"\begin{tabular}{lcccc}",
        r"\hline\hline",
        r"Specification & Estimate & SE & Key Diagnostic & True DGP \\",
        r"\hline",
        rf"Naive TWFE DiD (State+Year FE) & {twfe_att:.4f} & ({twfe_se:.4f}) & p={twfe_p:.4f} & $\sim$0.072 \\",
        rf"Cohort-Aligned DiD (Never-Treated) & {cs_att:.4f} & ({cs_se:.4f}) & Max pre $|t|$={max_pre_t:.2f} & $\sim$0.072 \\",
        rf"Naive OLS (Training $D$, 2024) & {float(ols_naive.params['training_d']):.4f} & ({float(ols_naive.bse['training_d']):.4f}) & Biased (ability) & 0.090 \\",
        rf"2SLS / IV ($Z \to D$, 2024) & {iv_att:.4f} & ({iv_se:.4f}) & First-stage F={first_stage_f:.1f} & 0.090 \\",
        r"\hline\hline",
        r"\end{tabular}",
        r"\begin{flushleft}\footnotesize Note: State-clustered SEs for TWFE; 120-draw state-cluster bootstrap SEs for Cohort-Aligned DiD; HC1 robust SEs for 2024 OLS/2SLS. Verify $tF$ valid inference per Lee, McCrary, Moreira, \& Porter (2022, \textit{AER}). Synthetic C1 demonstration data.\end{flushleft}",
        r"\end{table}",
    ]
    (TABLE_DIR / "table2_main_results.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    fig_created = False
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        evs = sorted(cs_res["event_study"].keys())
        coefs = [cs_res["event_study"][e] for e in evs]
        ses = [cs_boot["event_se"].get(e, 0.0) for e in evs]
        ci = [1.96 * s for s in ses]
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.axhline(0, color="#555555", linewidth=0.9, linestyle="--")
        ax.axvline(-0.5, color="#b91c1c", linewidth=0.9, linestyle=":")
        ax.errorbar(evs, coefs, yerr=ci, fmt="o-", color="#1d4ed8", ecolor="#93c5fd", elinewidth=2.0, capsize=4)
        ax.set_title("Dynamic Event-Study ATT (Cohort-Aligned DiD, 95% Cluster Bootstrap CI)")
        ax.set_xlabel("Event Time (Years Relative to Policy Adoption)")
        ax.set_ylabel("Effect on Log Real Wage")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "event_study_did.png", dpi=150)
        plt.close(fig)
        fig_created = True
    except Exception as e:
        print(f"[03_estimate WARN] Plot skipped: {e}")

    receipt = {
        "twfe_att": round(twfe_att, 5),
        "twfe_se": round(twfe_se, 5),
        "cs_aligned_att": round(cs_att, 5),
        "cs_aligned_se": round(cs_se, 5),
        "max_pre_trend_abs_t": round(max_pre_t, 3),
        "pre_trend_pass_alpha_05": bool(pre_trend_pass),
        "ols_naive_2024": round(float(ols_naive.params["training_d"]), 5),
        "iv_2sls_2024": round(iv_att, 5),
        "iv_2sls_se_2024": round(iv_se, 5),
        "first_stage_F": round(first_stage_f, 2),
        "event_study_coefs": {str(k): round(v, 5) for k, v in sorted(cs_res["event_study"].items())},
        "figure_created": fig_created,
    }
    (TABLE_DIR / "replication_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[03_estimate] DONE! TWFE={twfe_att:.4f} CS-DiD={cs_att:.4f} (SE={cs_se:.4f}) pre_t={max_pre_t:.2f} IV={iv_att:.4f} (F={first_stage_f:.1f})")


if __name__ == "__main__":
    main()
