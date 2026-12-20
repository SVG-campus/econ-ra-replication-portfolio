# Empirical Economics RA Replication Portfolio (AEA Data Editor Standard)

> **Purpose:** Reproducible empirical microeconomics replication template designed for undergraduate Research Assistant (RA) and predoctoral coding-test readiness (Stata / R / Python / LaTeX / Git).
>
> **Honest Data Label (C1 Synthetic Demo):** The included panel generator (`code/01_generate_synthetic_panel.py`) creates **synthetic state-year labor microdata** with a *known* ground-truth staggered treatment effect (`ATT_true ~ +0.072` log wages, heterogeneous by cohort and event time) and an exogenous instrument (`Z -> D`, true `beta = 0.090`). No proprietary or restricted microdata are redistributed. Drop raw IPUMS CPS/ACS or FRED extracts into `data/raw/` to swap in real data without changing the pipeline structure.

## Verified Replication Results (44,000-row Synthetic C1 Run)

| Specification | Estimate | SE | Key Diagnostic | True DGP |
| --- | ---: | ---: | --- | ---: |
| Naive TWFE DiD (State+Year FE) | `0.0697` | `(0.0031)` | `p = 0.0000` | `~0.072` |
| Cohort-Aligned DiD (Never-Treated) | `0.0716` | `(0.0047)` | Max pre `|t| = 1.18` (PASS) | `~0.072` |
| Naive OLS (Training `D`, 2024) | `0.1240` | `(0.0089)` | Ability-biased upward | `0.090` |
| 2SLS / IV (`Z -> D`, 2024) | `0.0620` | `(0.0203)` | First-stage `F = 1355.2` | `0.090` |

## Quick Start (One-Command Replication)

```bash
pip install -r requirements.txt
python code/00_master.py
```

Or via `make all`. GitHub Actions (`.github/workflows/replicate.yml`) automatically re-runs `code/00_master.py` on every push.

## Directory Layout (AEA Data Editor Convention)

```text
econ-ra-replication-portfolio/
├── README.md                              # Data availability, software, exact run instructions
├── Makefile                               # One-command pipeline runner
├── requirements.txt                       # Pinned Python dependencies
├── LICENSE                                # MIT License
├── .github/workflows/replicate.yml        # Automated CI replication check
├── code/
│   ├── 00_master.py                       # Master orchestrator + assertion checks
│   ├── 01_generate_synthetic_panel.py     # Synthetic staggered-adoption panel DGP
│   ├── 02_clean_and_audit.py              # Key checks, missingness, CPI deflation, Table 1 (.tex)
│   ├── 03_estimate_did_iv_event_study.py  # TWFE vs Cohort-Aligned DiD + 2SLS/IV + Placebo + Table 2 (.tex)
│   ├── stata/00_master.do                 # Production Stata 18 template (reghdfe/csdid/ivreghdfe/esttab)
│   └── r/00_master.R                      # Production R template (fixest/did/rdrobust/modelsummary)
├── data/derived/data_audit.json           # Generated data-hygiene audit receipt
├── output/tables/                         # Generated LaTeX (.tex), CSV, and JSON receipts
└── docs/
    ├── FREE_CREDENTIALS_PLAYBOOK.md       # Free-only step-by-step skill & cert roadmap
    ├── PRINCETON_OUTREACH_AND_CALENDAR.md # Hiring windows, timeline, cold-email guide
    └── CV_ECON_RA_TEMPLATE.tex            # Clean 1-page LaTeX Econ RA CV template
```

## Software Requirements

- **Python:** 3.10+ (`numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`)
- **Optional Stata (`code/stata/00_master.do`):** Stata 17/18 MP/SE (`reghdfe`, `ftools`, `csdid`, `drdid`, `ivreghdfe`, `estout`)
- **Optional R (`code/r/00_master.R`):** R 4.3+ (`tidyverse`, `fixest`, `did`, `modelsummary`)

## Standards Referenced

- AEA Data Editor `replication-template`
- DIME Analytics / IPA defensive coding guidelines
- Princeton ESOC reproducible workflow conventions
- Lee, McCrary, Moreira, & Porter (2022, *AER*) valid `tF` IV inference warning
