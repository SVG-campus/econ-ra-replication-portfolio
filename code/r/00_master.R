# ==============================================================================
# Princeton Econ RA Template — Master R Script (ORF 245 / DDSS / DSS Standard)
# Packages: tidyverse, fixest, did, modelsummary
# ==============================================================================
set.seed(20261220)

suppressPackageStartupMessages({
  library(tidyverse)
  library(fixest)
  library(did)
  library(modelsummary)
})

df <- read_csv("data/raw/synthetic_cps_panel.csv", show_col_types = FALSE)

stopifnot(nrow(df) == nrow(distinct(df, person_id, year)))
stopifnot(all(df$state_fips >= 1 & df$state_fips <= 56))
stopifnot(all(df$cpi_index > 0))

clean <- df %>%
  filter(!is.na(nominal_wage), nominal_wage > 0) %>%
  mutate(
    real_wage_2014 = nominal_wage / (cpi_index / 100),
    log_real_wage  = log(real_wage_2014)
  )

m_twfe <- feols(log_real_wage ~ treated + educ_yrs + female | state_fips + year,
                data = clean, cluster = ~state_fips)

cs_out <- att_gt(
  yname = "log_real_wage", tname = "year", idname = "person_id",
  gname = "cohort_g", xformla = ~educ_yrs + female,
  data = as.data.frame(clean), control_group = "nevertreated"
)
print(summary(aggte(cs_out, type = "simple")))

d24 <- clean %>% filter(year == 2024)
m_ols <- feols(log_real_wage ~ training_d + educ_yrs + female, data = d24, vcov = "HC1")
m_iv  <- feols(log_real_wage ~ educ_yrs + female | training_d ~ instrument_z, data = d24, vcov = "HC1")

dir.create("output/tables", recursive = TRUE, showWarnings = FALSE)
modelsummary(
  list("TWFE DiD" = m_twfe, "OLS (2024)" = m_ols, "2SLS/IV (2024)" = m_iv),
  coef_keep = c("treated", "training_d", "fit_training_d"),
  output = "output/tables/table2_r_results.tex",
  stars = c("*" = 0.10, "**" = 0.05, "***" = 0.01),
  title = "Empirical Estimates in R (fixest + HC1/Clustered SEs)"
)
