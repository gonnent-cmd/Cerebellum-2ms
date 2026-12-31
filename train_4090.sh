#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python -m scripts.smoke_test
python -m robot_control.train --config configs/g1_full_stage3.yaml \
    --data data/g1_babbling_v1.npz --out checkpoints/g1_full_stage3.pt
