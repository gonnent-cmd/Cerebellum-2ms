@echo off
cd /d %~dp0
python -m scripts.smoke_test || exit /b 1
python -m robot_control.train --config configs/g1_full_stage3.yaml --data data/g1_babbling_v1.npz --out checkpoints/g1_full_stage3.pt
pause
