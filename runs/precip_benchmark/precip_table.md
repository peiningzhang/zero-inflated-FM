# Precip benchmark (temperature-derived proxy)

| Model | Family | RMSE | MAE | CRPS | Pos.W | Coverage 90 |
|---|---|---:|---:|---:|---:|---:|
| tweedie | baseline | 0.409 | 0.234 | 0.201 | 0.514 | 0.993 |
| two_part_lognormal | baseline | 0.009 | 0.004 | 0.011 | 0.030 | 1.000 |
| two_part_gamma | baseline | 0.011 | 0.004 | 0.009 | 0.017 | 1.000 |
| two_part_xgb | baseline | 0.086 | 0.031 | 0.023 | 0.033 | 0.974 |
| precip_zifm | generative | 0.061 | 0.035 | 0.024 | 0.066 | 0.912 |
| precip_vanilla_cfm | generative | 0.110 | 0.030 | 0.019 | 0.152 | 0.963 |

Note: target is a zero-inflated rainfall proxy from temperature drops, not gauge data.
