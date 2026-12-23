# MEPS ablation (progressive candidates, K=200)

| Step | Candidate | RMSE (mean±std) | Pos.W | Tail q | Gate AUC |
|---:|---|---:|---:|---:|---:|
| 1 | Original ZIFM | 23623 ± 48 | 692 ± 25 | 1330 ± 159 | 0.7737 |
| 2 | + logstd | 23661 ± 51 | 491 ± 29 | 2485 ± 186 | 0.7775 |
| 3 | + conditional residual | 23591 ± 40 | 615 ± 18 | 1909 ± 267 | 0.7789 |
| 4 | + distributional FT | 23626 ± 44 | 439 ± 21 | 1215 ± 222 | 0.7775 |
| 5 | + hybrid draw_split w=0.40 | 23569 ± 26 | 513 ± 31 | 2128 ± 326 | 0.7789 |

dist_ft and hybrid change **positive** generators only (hybrid uses cond gate).
