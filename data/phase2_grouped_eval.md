# Grouped forward eval: checkpoints/g1_mid_stage3_v2_best.pt on data/g1_stage3_merged_v2.npz

Overall RMSE 0.3876 (persistence 0.9175; excluding top-1% Fz 0.3810)

| group | RMSE | MSE share | persistence RMSE |
|---|---|---|---|
| q_next | 0.2883 | 17.0% | 0.0432 |
| qdot_next | 0.3686 | 27.8% | 1.5041 |
| rpy_next | 0.2219 | 2.5% | 0.0069 |
| ang_vel_next | 0.3707 | 7.0% | 0.7765 |
| lin_vel_next | 0.3157 | 5.1% | 0.0870 |
| foot_fz_next | 0.7452 | 19.0% | 1.0586 |
| foot_cop_next | 0.5615 | 21.5% | 0.6297 |

Alpha (non-contact): {"window_rmse_percentiles": {"p10": 0.08562157465804376, "p50": 0.3292889352982843, "p90": 0.43202905931565827, "p99": 0.6956257674818517}, "suggested_err_scale_for_median_alpha_0.8": 1.4756820591898292}

Normalisers from checkpoint; held-out = every 5th episode of --data. Compare only within same --data.
