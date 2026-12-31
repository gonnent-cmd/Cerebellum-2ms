# RTX 4090 完整模型训练包 — G1 第三阶段正向头

完整模型 99,960,898 参数，数据 `data/g1_babbling_v1.npz`
（400 回合、307340 拍，审计见 `data/g1_babbling_v1_audit.md`）。
本轮只训正向头（`inverse_loss_weight: 0`）：咿呀学语数据训逆向头
主要奖励复制上一拍动作，逆向训练等教师/DAgger 数据。

## 环境（Windows 或 Linux，Python 3.10+）

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install numpy pyyaml
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

最后一行应打印你的 4090。国内下载慢可换 pip 镜像源，torch 的
cu124 轮子建议走官方索引或清华镜像的 pytorch-wheels。

## 先冒烟，再训练

```bash
python -m scripts.smoke_test
python -m robot_control.train --config configs/g1_full_stage3.yaml \
    --data data/g1_babbling_v1.npz --out checkpoints/g1_full_stage3.pt
```

或直接运行 `train_4090.bat`（Windows）/ `bash train_4090.sh`（Linux），
它们做同样的事。设备自动选 CUDA，bf16 混合精度已开。

## 预期

- 每轮 445 步（stride 8，batch 64，seq 64），共 30 轮。
- 每轮估计 2–7 分钟（GRU 串行递推，利用率有限；以实测为准），
  总时长约 1–3.5 小时。显存占用应远低于 24 GB。
- 每轮打印 `val_forward_rmse` 并保存检查点；
  `checkpoints/g1_full_stage3_best.pt` 是验证集最优。
- 对照基线：0.65M 小模型 CPU 训 3 轮 val_forward_rmse 0.2632；
  线性岭回归基线 0.314。完整模型应明显低于 0.26，否则把日志发回。

## 中断恢复

```bash
python -m robot_control.train --config configs/g1_full_stage3.yaml \
    --data data/g1_babbling_v1.npz --out checkpoints/g1_full_stage3.pt \
    --resume checkpoints/g1_full_stage3.pt
```

## 训完发回什么

把训练日志（每轮的 loss / val_forward_rmse / 每轮秒数）和
`g1_full_stage3_best.pt` 发回即可，我来做 α 健康信号标定和
第三阶段原地极限动作的下一步课程。检查点约 1.2 GB（含优化器
状态），传不动就先发日志。
