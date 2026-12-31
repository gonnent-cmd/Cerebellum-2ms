# Grouped forward eval: checkpoints/g1_mid12_stage3_v3_best.pt on data/g1_stage3_merged_v2.npz

Overall RMSE 0.4767 (persistence 1.1203; excluding top-1% Fz 0.4684)

| group | RMSE | MSE share | persistence RMSE |
|---|---|---|---|
| q_next | 0.3617 | 17.7% | 0.0537 |
| qdot_next | 0.4946 | 33.1% | 1.8489 |
| rpy_next | 0.2800 | 2.7% | 0.0089 |
| ang_vel_next | 0.5008 | 8.5% | 1.0201 |
| lin_vel_next | 0.3786 | 4.9% | 0.0965 |
| foot_fz_next | 0.9056 | 18.5% | 1.2629 |
| foot_cop_next | 0.5696 | 14.6% | 0.6235 |

Converted to reference scale (data/g1_stage3_merged_v2.npz.stats.json): overall RMSE 0.3979 (persistence 0.9175; excluding top-1% Fz 0.3910) -- compare THESE against checkpoints scored in that scale (e.g. v2 best 0.3876), not the naive numbers above.

| group | converted RMSE | converted MSE share |
|---|---|---|
| q_next | 0.2895 | 16.3% |
| qdot_next | 0.3862 | 29.0% |
| rpy_next | 0.2184 | 2.3% |
| ang_vel_next | 0.3771 | 6.9% |
| lin_vel_next | 0.3341 | 5.4% |
| foot_fz_next | 0.7593 | 18.7% |
| foot_cop_next | 0.5749 | 21.4% |

Alpha (non-contact, reference scale): {"window_rmse_percentiles": {"p10": 0.06974450422821635, "p50": 0.34800980985749475, "p90": 0.4468149292194007, "p99": 0.6831175055016987}, "suggested_err_scale_for_median_alpha_0.8": 1.5595781630608727}

Alpha (non-contact): {"window_rmse_percentiles": {"p10": 0.08816990737030671, "p50": 0.441357452643638, "p90": 0.5670038506366352, "p99": 0.8667090755191292}, "suggested_err_scale_for_median_alpha_0.8": 1.9779081673848602}

Normalisers from checkpoint; held-out = every 5th episode of --data. Compare only within same --data.
