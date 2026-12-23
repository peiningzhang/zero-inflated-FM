# Second real dataset search (zero-inflated continuous)

Precipitation **proxy** (`runs/precip_benchmark/`) is supplementary only: two-part lognormal RMSE **0.009**, trivial for classical models.

## Candidate ranking

| Rank | Dataset | Availability | Zero rate / tail | Covariates | Classical difficulty | Feasibility | Recommendation |
|------|---------|--------------|------------------|------------|----------------------|-------------|----------------|
| 1 | **NMES 1988 visits** | In-repo: `external/tabcascade/data/raw/nmes/NMES1988.csv` | ~15.5% zeros; count tail (max 89) | 8 cat + 4 cont + 3 int | Moderate (not trivial) | **High** | **Implement first** — `src/data/nmes.py` loader, 70/15/15 split |
| 2 | **freMTPL2 / CAS French claims** | Public actuarial (download) | Heavy zero freq + continuous tail | policy features | Hard | Medium | Best dollar-scale insurance analog; needs download script |
| 3 | **NOAA GHCN daily precip** | NOAA API / bulk files | Real gauge zeros + tail | station, lat/lon, season | Moderate–hard | Medium | Replace temperature proxy with gauge data |
| 4 | **BOLD fMRI activation** | `external/twostageSL/` R only | Semicontinuous | task covariates | Unknown | Low | Literature only unless R ported |
| 5 | **Precip proxy** | `src/data/precip.py` | Many zeros, easy tail | lag temps + DOY | **Too easy** | Done | Supplementary benchmark only |

## NMES 1988 (recommended next step)

- **Outcome:** `visits` (physician visits, non-negative integer / semicontinuous)
- **n:** 4,406
- **Zero rate:** ~15.5%
- **Features:** employed, insurance, medicaid, adl, region, afam, gender, married, health, age, income, ovisits, nvisits, novisits, emergency, hospital, chronic, school
- **TabCascade baseline:** detection AUC ~0.89 on test (strong but not trivial)
- **Gap:** No `load_dataset()` integration; no unified eval / classical baselines yet

## freMTPL2 (if continuous dollar outcome needed)

- Standard actuarial zero-inflated claim severity benchmark
- Requires: `scripts/download_data.py` extension, CSV loader, log-transform option for tail
- Estimated effort: 1–2 days

## NOAA GHCN (if environmental ZI needed)

- True precipitation gauges with exact zeros
- Requires: station selection, feature engineering (seasonality, geography), larger download
- Estimated effort: 2–3 days

## Decision

1. **Short term:** Add NMES loader + run same protocol as MEPS (baselines + best generative checkpoint transfer or retrain).
2. **Paper:** Keep MEPS as primary; NMES as second healthcare utilization benchmark; precip as supplementary.
3. **Defer:** freMTPL2 / GHCN unless reviewers request stronger non-healthcare or dollar-scale external validation.
