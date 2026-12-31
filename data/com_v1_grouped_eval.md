# com_v1 grouped eval: checkpoints/g1_mid_stage3_com_v1_best.pt

Primary common-39 converted RMSE **0.3458** vs v3 0.3559; contact share 46.6% vs v3 45.2%; CoM naive RMSE 0.2499; CoM physical RMSE (rel_x, rel_y, h, vel_x, vel_y) [0.019, 0.0148, 0.0057, 0.0479, 0.0435]

| stratum | common39 RMSE | contact share | com naive | com phys rel/vel |
|---|---|---|---|---|
| normal | 0.3201 | 52.9% | 0.2193 | 0.0170/0.0417 |
| passive | 0.2446 | 67.0% | 0.1836 | 0.0139/0.0385 |
| mass | 0.1981 | 63.4% | 0.1825 | 0.0131/0.0243 |
| missing | 0.3383 | 56.9% | 0.2835 | 0.0172/0.0357 |
| posture | 0.2906 | 53.9% | 0.2122 | 0.0164/0.0404 |
