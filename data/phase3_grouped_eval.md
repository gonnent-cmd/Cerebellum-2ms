# Grouped forward eval: checkpoints/g1_mid_stage3_v3_best.pt on data/g1_stage3_merged_v2.npz

Overall RMSE 0.4229 (persistence 1.1203; excluding top-1% Fz 0.4146)

| group | RMSE | MSE share | persistence RMSE |
|---|---|---|---|
| q_next | 0.3120 | 16.7% | 0.0537 |
| qdot_next | 0.4184 | 30.1% | 1.8489 |
| rpy_next | 0.2575 | 2.9% | 0.0089 |
| ang_vel_next | 0.4156 | 7.4% | 1.0201 |
| lin_vel_next | 0.3336 | 4.8% | 0.0965 |
| foot_fz_next | 0.8659 | 21.5% | 1.2629 |
| foot_cop_next | 0.5373 | 16.6% | 0.6235 |

Converted to reference scale (data/g1_stage3_merged_v2.npz.stats.json): overall RMSE 0.3559 (persistence 0.9175; excluding top-1% Fz 0.3490) -- compare THESE against checkpoints scored in that scale (e.g. v2 best 0.3876), not the naive numbers above.

| group | converted RMSE | converted MSE share |
|---|---|---|
| q_next | 0.2495 | 15.1% |
| qdot_next | 0.3273 | 26.0% |
| rpy_next | 0.2010 | 2.5% |
| ang_vel_next | 0.3125 | 5.9% |
| lin_vel_next | 0.2946 | 5.3% |
| foot_fz_next | 0.7260 | 21.3% |
| foot_cop_next | 0.5428 | 23.9% |

Alpha (non-contact, reference scale): {"window_rmse_percentiles": {"p10": 0.05869297857072921, "p50": 0.2962819500634052, "p90": 0.385582061172021, "p99": 0.5761098647547237}, "suggested_err_scale_for_median_alpha_0.8": 1.3277638915328047}

Alpha (non-contact): {"window_rmse_percentiles": {"p10": 0.07450290404274217, "p50": 0.37495080711450335, "p90": 0.48780594396376037, "p99": 0.7295353716734302}, "suggested_err_scale_for_median_alpha_0.8": 1.6803120901599928}

Normalisers from checkpoint; held-out = every 5th episode of --data. Compare only within same --data.
