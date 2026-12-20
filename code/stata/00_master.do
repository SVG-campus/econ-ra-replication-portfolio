*==============================================================================
* Princeton Econ RA Template — Master Stata 18 Do-File (IRS / RPDE / ECO 302)
* Standards: AEA Data Editor + DIME Analytics / IPA Defensive Coding
* Packages: reghdfe, ftools, csdid, drdid, ivreghdfe, estout
*==============================================================================
version 18.0
clear all
set more off
set seed 20261220

global ROOT "`c(pwd)'"
global RAW  "$ROOT/data/raw"
global DER  "$ROOT/data/derived"
global TAB  "$ROOT/output/tables"
global FIG  "$ROOT/output/figures"

cap mkdir "$DER"
cap mkdir "$TAB"
cap mkdir "$FIG"
cap log close
log using "$ROOT/output/stata_replication.log", replace text

import delimited "$RAW/synthetic_cps_panel.csv", clear varnames(1)
isid person_id year
assert inrange(state_fips, 1, 56)
assert cpi_index > 0
drop if missing(nominal_wage)
assert nominal_wage > 0

gen double real_wage_2014 = nominal_wage / (cpi_index / 100)
gen double log_real_wage  = ln(real_wage_2014)
label var log_real_wage "Log Real Wage (2014 USD)"
save "$DER/clean_panel_stata.dta", replace

eststo clear
eststo m_twfe: reghdfe log_real_wage treated educ_yrs female, ///
    absorb(state_fips year) vce(cluster state_fips)

csdid log_real_wage educ_yrs female, ivar(person_id) time(year) gvar(cohort_g) method(dripw)
estat simple, estore(m_cs)
estat event, window(-4 3)
csdid_plot, title("Dynamic Event-Study ATT (Stata csdid)")
graph export "$FIG/event_study_stata.png", replace width(1800)

preserve
keep if year == 2024
eststo m_ols: reg log_real_wage training_d educ_yrs female, robust
eststo m_iv:  ivreghdfe log_real_wage educ_yrs female (training_d = instrument_z), ///
    robust first
restore

esttab m_twfe m_ols m_iv using "$TAB/table2_stata_results.tex", replace ///
    booktabs se(4) b(4) star(* 0.10 ** 0.05 *** 0.01) ///
    keep(treated training_d) ///
    mtitles("TWFE DiD" "OLS (2024)" "2SLS/IV (2024)") ///
    addnotes("Note: Verify valid tF inference per Lee, McCrary, Moreira, & Porter (2022, AER).")

log close
