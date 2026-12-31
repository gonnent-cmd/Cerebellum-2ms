#!/usr/bin/env bash
# Idempotent Stage 3 mid-model training pipeline. Safe to re-run:
# resumes from checkpoints, skips collected data, exits when done.
# Hardened 2026-12-13: set -e so a failed phase cannot touch the DONE
# marker; DONE is written only after the phase-2 checkpoint exists.
set -ex
cd ~/workspace/robot-control-training
exec 9>/tmp/training_pipeline.lock
flock -n 9 || { echo "pipeline already running"; exit 0; }
if [ -f data/TRAINING_PIPELINE_DONE ]; then echo "already done"; exit 0; fi

# Phase 1: 6 epochs on merged v1 (marker skips the resume-check reload
# on every VM restart once phase 1 is complete)
if [ -f data/.phase1_done ]; then
  echo "phase 1 already done"
elif [ ! -f checkpoints/g1_mid_stage3.pt ]; then
  .venv-torch/bin/python -u -m robot_control.train --config configs/g1_mid_stage3.yaml \
    --data data/g1_stage3_merged_v1.npz --out checkpoints/g1_mid_stage3.pt \
    >> data/g1_mid_stage3_train.log 2>&1
else
  .venv-torch/bin/python -u -m robot_control.train --config configs/g1_mid_stage3.yaml \
    --data data/g1_stage3_merged_v1.npz --resume checkpoints/g1_mid_stage3.pt \
    --out checkpoints/g1_mid_stage3.pt >> data/g1_mid_stage3_train.log 2>&1
fi
test -f checkpoints/g1_mid_stage3.pt
touch data/.phase1_done

# More data (new seed), audit, merge
[ -f data/g1_babbling_v2.npz ] || .venv-mujoco/bin/python -u -m scripts.collect_mujoco_data \
  --body g1 --episodes 400 --max-steps 1000 --target-vx-min 0.0 --seed 101 \
  --out data/g1_babbling_v2.npz >> data/chain_more_data_train.log 2>&1
[ -f data/g1_stage3_curriculum_v2.npz ] || .venv-mujoco/bin/python -u scripts/collect_stage3_curriculum.py \
  --episodes-per-cell 25 --seed 101 --out data/g1_stage3_curriculum_v2.npz \
  >> data/chain_more_data_train.log 2>&1
if [ ! -f data/.babbling_v2_audited ]; then
  .venv-mujoco/bin/python scripts/audit_dataset.py data/g1_babbling_v2.npz \
    >> data/chain_more_data_train.log 2>&1
  touch data/.babbling_v2_audited
fi
if [ ! -f data/g1_stage3_merged_v2.npz ]; then
.venv-mujoco/bin/python - <<'PY'
import os
import numpy as np
parts=[np.load(f'data/{n}.npz') for n in ['g1_babbling_v1','g1_stage3_curriculum_v1','g1_babbling_v2','g1_stage3_curriculum_v2']]
# Uncompressed + atomic replace: compression of ~1.35M ticks risks
# exceeding the ~10 min VM-restart window; disk is ample.
np.savez('data/g1_stage3_merged_v2.tmp.npz',
 obs=np.concatenate([p['obs'] for p in parts]),
 action=np.concatenate([p['action'] for p in parts]),
 next_state=np.concatenate([p['next_state'] for p in parts]),
 episode_lengths=np.concatenate([p['episode_lengths'] for p in parts]))
os.replace('data/g1_stage3_merged_v2.tmp.npz', 'data/g1_stage3_merged_v2.npz')
print('merged v2 ticks', sum(len(p['obs']) for p in parts))
PY
fi
test -f data/g1_stage3_merged_v2.npz

# Phase 2: resume to epoch 12 on merged v2
RESUME=checkpoints/g1_mid_stage3.pt
if [ -f checkpoints/g1_mid_stage3_v2.pt ]; then
  RESUME=checkpoints/g1_mid_stage3_v2.pt
fi
.venv-torch/bin/python -u -m robot_control.train --config configs/g1_mid_stage3.yaml \
  --data data/g1_stage3_merged_v2.npz --epochs 12 \
  --resume "$RESUME" --out checkpoints/g1_mid_stage3_v2.pt \
  >> data/g1_mid_stage3_v2_train.log 2>&1
test -f checkpoints/g1_mid_stage3_v2.pt
touch data/TRAINING_PIPELINE_DONE
echo "PIPELINE DONE"
