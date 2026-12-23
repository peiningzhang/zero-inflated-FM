# Data layout

| Path | Description |
|------|-------------|
| `meps/` | MEPS-HC 2022 full-year consolidated (HC-243), from [AHRQ](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-243) |
| `meps/h243.dta` | Stata PUF (unzipped from `h243dta.zip`) |
| `precip/` | Daily series + derived zero-inflated rainfall benchmark |

MEPS target: `TOTEXP22` (total expenditure). Covariates: age, sex, race, poverty category, insurance.

Precipitation: built from public daily minimum temperatures (`daily-min-temperatures.csv`) with a documented zero-inflated rainfall construction for benchmarking.
