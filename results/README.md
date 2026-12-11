# Results

Per-scenario result files (Round 2 simulator):

| File | Experiment | Paper section |
|---|---|---|
| `round2_30_scenarios.csv` | pid_water vs CtrlX, 30 scenarios x 30 days; tank-hold ablation (rows `H`, 14 days) | Table 1, Sec. 7 |
| `ctrlx_sweep_round2.csv` | one-at-a-time CtrlX sensitivity, 4 climates x 7 days | Table 3 |
| `occupancy_detection_30.csv` | per-signal AUC, occupied vs empty zones (`*_wh` = within the same hour) | Fig. 2a |
| `occupancy_release_30.csv` | afternoon release: CtrlX, true occupancy, estimator (1 K) | Fig. 2b |
| `occupancy_oracle_full_30.csv` | full-day occupancy oracle: release, holiday, full_L1 (30 scenarios x 7 days) | Sec. 6 |
| `cooling_night_10.csv` | cooling and night settings on top of the 268 K entry (10 scenarios x 7 days) | Sec. 5 |
| `warm_start_6_buildings.csv` | CtrlX vs its online identification, fresh each scenario or carried from the previous weather of the same building (6 buildings x 5 weathers x 7 days) | Sec. 5 |

Three Kaggle runs are summarised here rather than exported (their scripts are in `experiments/kaggle/`;
the per-scenario logs stay in the private notebook versions):

| Run | Script | Result (change in total vs its base) |
|---|---|---|
| Frost floor 268 K, 30 scenarios x 7 days | `ideas3_floor_30.py` | Fairbanks -6.5%, total -2.8%, other climates unchanged; hidden leaderboard 0.00983 -> 0.00969 |
| Frost floor 240 K, hidden leaderboard only | `submission/loader_floor240.py` | 0.00962 (Fairbanks week locally: -0.1% vs 268 K) |
| No floor (200 K), hidden leaderboard only | `submission/loader_floor200.py` | 0.00962 |
| 240 K floor + 322 K empty-building cooling limit, hidden leaderboard only | `submission/loader_floor240_max322.py` | 0.00959 |
| 240 K floor + 330 K cooling limit, hidden leaderboard only | `submission/loader_floor240_max330.py` | 0.00959 |
| Frost-safe 278 K floor + 322 K cooling limit, hidden leaderboard only | `submission/loader_floor278_max322.py` | 0.00979 |
| Optimizer weights and floor 262 K, 10 scenarios x 7 days | `weights_floor262/exp.py` | floor 262 K -0.06%; comfort_cost 45k / 30k <= 0.001%; gas_cost_ratio 0.20 / 0.45 exactly 0 (CtrlX prices gas from the tariff tables, so this setting is unused) |
| Empty-building cooling limit, 4 scenarios x 7 days | `hot_climate_standby_max.py` | 307 K vs 312 / 317 / 322 K: identical scores in all four |

The estimator range in the paper (+818%) is computed from unrounded scores; the rounded CSV gives +817%.
