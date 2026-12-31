#!/usr/bin/env bash
set -x
cd ~/workspace/robot-control-training
while kill -0 9271 2>/dev/null; do sleep 60; done
echo "=== phase1 done, collecting more data ==="
.venv-mujoco/bin/python -u -m scripts.collect_mujoco_data --body g1 --episodes 400 --max-steps 1000 --target-vx-min 0.0 --seed 101 --out data/g1_babbling_v2.npz
.venv-mujoco/bin/python -u scripts/collect_stage3_curriculum.py --episodes-per-cell 25 --seed 101 --out data/g1_stage3_curriculum_v2.npz
.venv-mujoco/bin/python scripts/audit_dataset.py data/g1_babbling_v2.npz
.venv-mujoco/bin/python - <<'PY'
import numpy as np
parts=[np.load(f'data/{n}.npz') for n in ['g1_babbling_v1','g1_stage3_curriculum_v1','g1_babbling_v2','g1_stage3_curriculum_v2']]
np.savez_compressed('data/g1_stage3_merged_v2.npz',
 obs=np.concatenate([p['obs'] for p in parts]),
 action=np.concatenate([p['action'] for p in parts]),
 next_state=np.concatenate([p['next_state'] for p in parts]),
 episode_lengths=np.concatenate([p['episode_lengths'] for p in parts]))
print('merged v2 ticks', sum(len(p['obs']) for p in parts))
PY
echo "=== phase2 training resume on merged v2, epochs to 12 ==="
.venv-torch/bin/python -u -m robot_control.train --config configs/g1_mid_stage3.yaml \
  --data data/g1_stage3_merged_v2.npz --epochs 12 \
  --resume checkpoints/g1_mid_stage3.pt --out checkpoints/g1_mid_stage3_v2.pt
echo "=== ALL DONE ==="
