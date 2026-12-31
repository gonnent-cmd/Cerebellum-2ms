# Shadow alpha eval: checkpoints/g1_mid_stage3_v3_best.pt

err_scale 1.476, normaliser hash f14ffc96090b

```json
{
  "ckpt": "checkpoints/g1_mid_stage3_v3_best.pt",
  "ckpt_epoch": 3,
  "normaliser_hash": "f14ffc96090b",
  "err_scale": 1.476,
  "primary_criterion": {
    "stand_false_alarms": 0,
    "push_trials": 60,
    "push_detected_alpha_nc_below_0p5": 7,
    "detect_ms_median": 750.0,
    "detect_ms_min": 606.0
  },
  "alpha_valley_median_in_envelope": 0.906585694479865,
  "alpha_valley_median_out_envelope": 0.6535099581370182,
  "note": "Primary verdict is the pre-registered per-tick alpha_nc with this err_scale; roll50ms / alpha_all fields are diagnostics only. Shadow mode: model never issued force; spinal balance alone controlled the body, interface identical to phase-3 push data."
}
```

Primary verdict is the pre-registered per-tick alpha_nc with this err_scale; roll50ms / alpha_all fields are diagnostics only. Shadow mode: model never issued force; spinal balance alone controlled the body, interface identical to phase-3 push data.
