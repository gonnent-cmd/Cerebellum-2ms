# Grouped forward eval: checkpoints/g1_mid12_stage3_v3_lr5_decayend.pt on data/g1_stage3_merged_v2.npz

Overall RMSE 0.4466 (persistence 1.1203; excluding top-1% Fz 0.4382)

| group | RMSE | MSE share | persistence RMSE |
|---|---|---|---|
| q_next | 0.3416 | 18.0% | 0.0537 |
| qdot_next | 0.4502 | 31.3% | 1.8489 |
| rpy_next | 0.2611 | 2.6% | 0.0089 |
| ang_vel_next | 0.4506 | 7.8% | 1.0201 |
| lin_vel_next | 0.3439 | 4.6% | 0.0965 |
| foot_fz_next | 0.8858 | 20.2% | 1.2629 |
| foot_cop_next | 0.5497 | 15.5% | 0.6235 |

Converted to reference scale (data/g1_stage3_merged_v2.npz.stats.json): overall RMSE 0.3744 (persistence 0.9175; excluding top-1% Fz 0.3674) -- compare THESE against checkpoints scored in that scale (e.g. v2 best 0.3876), not the naive numbers above.

| group | converted RMSE | converted MSE share |
|---|---|---|
| q_next | 0.2732 | 16.4% |
| qdot_next | 0.3523 | 27.2% |
| rpy_next | 0.2040 | 2.3% |
| ang_vel_next | 0.3391 | 6.3% |
| lin_vel_next | 0.3027 | 5.0% |
| foot_fz_next | 0.7428 | 20.2% |
| foot_cop_next | 0.5552 | 22.6% |

Alpha (non-contact, reference scale): {"window_rmse_percentiles": {"p10": 0.06298307631959754, "p50": 0.3181760748705077, "p90": 0.4125173490524662, "p99": 0.6435859747895029}, "suggested_err_scale_for_median_alpha_0.8": 1.425880662903326}

Alpha (non-contact): {"window_rmse_percentiles": {"p10": 0.07975688739650368, "p50": 0.40281421881004553, "p90": 0.5212421066390475, "p99": 0.8120957632320198}, "suggested_err_scale_for_median_alpha_0.8": 1.8051797438808372}

Normalisers from checkpoint; held-out = every 5th episode of --data. Compare only within same --data.
