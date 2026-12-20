#!/usr/bin/env python3
"""
PROJECT D STARTER (Stefanie Stantcheva 2021 QJE — Social Economics Survey Randomization & Balance):
Deterministic stratified randomizer + covariate balance SMD check ready for Qualtrics/oTree exports.
"""

import json
import numpy as np
import pandas as pd


def stratified_randomize_and_check(df: pd.DataFrame, strata_col: str, cov_cols: list, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["treat"] = 0
    for _, idx in out.groupby(strata_col).groups.items():
        idx_arr = np.array(list(idx))
        rng.shuffle(idx_arr)
        half = len(idx_arr) // 2
        out.loc[idx_arr[:half], "treat"] = 1
    smds = {}
    for c in cov_cols:
        g1, g0 = out[out["treat"] == 1][c], out[out["treat"] == 0][c]
        pooled_sd = float(np.sqrt(0.5 * (g1.var() + g0.var()))) + 1e-9
        smds[c] = round(float((g1.mean() - g0.mean()) / pooled_sd), 4)
    return {"n_total": len(out), "n_treat": int(out["treat"].sum()), "max_abs_smd": round(max(abs(v) for v in smds.values()), 4), "smds": smds}


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    demo = pd.DataFrame({"region": rng.choice(["NE", "MW", "S", "W"], 400), "age": rng.normal(42, 12, 400), "female": rng.integers(0, 2, 400)})
    print(json.dumps(stratified_randomize_and_check(demo, "region", ["age", "female"]), indent=2))
