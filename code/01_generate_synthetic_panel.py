#!/usr/bin/env python3
"""Generate deterministic synthetic state-year labor panel (C1 demo, NOT real CPS data)."""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 20261220
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def generate_panel(n_states: int = 50, n_ind_per_state: int = 80, years=range(2014, 2025)) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    years = list(years)
    cohorts = np.array([0] * 20 + [2018] * 10 + [2020] * 10 + [2022] * 10)
    assert len(cohorts) == n_states
    rng.shuffle(cohorts)

    cpi_map = {
        2014: 100.0, 2015: 100.1, 2016: 101.4, 2017: 103.5, 2018: 106.1,
        2019: 108.0, 2020: 109.3, 2021: 114.5, 2022: 123.6, 2023: 128.7, 2024: 132.4,
    }

    state_fe = rng.normal(0.0, 0.14, size=n_states)
    year_fe = {y: 0.015 * (y - 2014) + rng.normal(0.0, 0.01) for y in years}

    rows = []
    base_eff = {2018: 0.045, 2020: 0.065, 2022: 0.075}
    for s_idx in range(n_states):
        fips = s_idx + 1
        g = int(cohorts[s_idx])
        for i_idx in range(n_ind_per_state):
            indiv_id = fips * 1000 + i_idx + 1
            female = int(rng.random() < 0.50)
            educ_yrs = int(np.clip(np.round(rng.normal(14.0, 2.2)), 10, 20))
            ability = rng.normal(0.0, 0.18)
            wt = float(np.round(rng.uniform(0.7, 1.4), 3))
            z_inst = float(rng.normal(0.0, 1.0))
            d_endog = int((0.55 * z_inst + 0.60 * ability + rng.normal(0.0, 0.8)) > 0.25)

            for y in years:
                treated = int(g > 0 and y >= g)
                ev_time = (y - g) if g > 0 else -999
                tau = 0.0
                if treated:
                    tau = base_eff[g] + 0.008 * min(ev_time, 4)
                cpi = cpi_map[y]
                log_real_wage = (
                    2.60 + state_fe[s_idx] + year_fe[y]
                    + 0.065 * educ_yrs - 0.08 * female + 0.09 * d_endog
                    + ability + tau + rng.normal(0.0, 0.16)
                )
                nominal_wage = float(np.exp(log_real_wage) * (cpi / 100.0))
                rows.append({
                    "person_id": indiv_id,
                    "state_fips": fips,
                    "year": y,
                    "cohort_g": g,
                    "treated": treated,
                    "event_time": ev_time,
                    "female": female,
                    "educ_yrs": educ_yrs,
                    "training_d": d_endog,
                    "instrument_z": round(z_inst, 4),
                    "nominal_wage": round(nominal_wage, 3),
                    "cpi_index": cpi,
                    "sample_weight": wt,
                })

    df = pd.DataFrame(rows)
    miss_idx = rng.choice(df.index, size=int(0.0015 * len(df)), replace=False)
    df.loc[miss_idx, "nominal_wage"] = np.nan
    return df


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_panel()
    out_path = RAW_DIR / "synthetic_cps_panel.csv"
    df.to_csv(out_path, index=False)
    print(f"[01_generate] Wrote {len(df):,} rows x {df.shape[1]} cols -> {out_path}")


if __name__ == "__main__":
    main()
