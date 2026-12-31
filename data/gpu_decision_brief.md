# GPU decision brief — full 100M control model (2026-12-13)

## What has to fit

- Model: 99,960,898 params (configs/full.yaml, verified by count).
- Memory: bf16 weights ~0.2 GB, fp32 master + grads + AdamW states
  ~1.6 GB, activations at batch 64 × seq 64 × d768 × 12 GRU layers a
  few GB. **24 GB VRAM is plenty**; 80 GB cards buy nothing for this
  model at this batch size.
- Compute per epoch on current data (14,233 windows stride 16,
  223 steps at batch 64): ~0.55 PFLOP. The 0.65M CPU run took
  ~290 s/epoch on this VM; scaling by parameter count, the full model
  is ~12 h/epoch on this CPU and an estimated **2–7 min/epoch on a
  4090-class GPU** (GRU recurrence is sequential, so utilisation is
  well below peak; range is an estimate, not measured).
- A serious run (50–100 epochs, several seeds/configs) is therefore
  roughly **2–10 GPU-hours** at current data scale. The bottleneck is
  data diversity (307k ticks) and simulation throughput, not GPU
  FLOPs. A100/H100 only pay off later, for parallel simulation
  (MJX / Isaac Lab) in Stages 3–5 RL.

## Options (prices checked 2026-12-13, third-party listings)

| Option | VRAM | Price | Notes |
|---|---|---|---|
| Own RTX 4090 | 24 GB | ¥0 marginal | Data/code stay local; enough for full model |
| AutoDL RTX 4090 | 24 GB | ~¥1.98–2.68/h | Domestic, Alipay/WeChat, per-second billing |
| AutoDL A100 40/80 GB | 40/80 GB | ~¥3.45 / ¥5.98/h | Headroom for bigger batch / parallel sim |
| AutoDL H100 80 GB | 80 GB | ~¥12.98/h | Overkill at current scale |
| RunPod 4090 / A100 / H100 | 24/80/80 GB | $0.34–0.89 / $1.19–2.19 / $1.99–4.39/h | Needs international payment |

Sources: AutoDL listings via promptquorum.com (checked Nov 2026) and
gpuprice.dev (2026-12-07); RunPod via devshot.co / diyai.io
(Nov–Dec 2026). Checkout-page price is authoritative; availability
varies by region and time.

## Recommendation

1. **Own 4090 first** if available: zero marginal cost, no upload of
   code/data, compute is sufficient; spend effort on data scale and
   stage curriculum instead.
2. Rent **A100 80 GB on AutoDL** only when parallel simulation or
   many simultaneous runs justify it (~¥6/h, a 10 h run ≈ ¥60).
3. Skip H100 until Stage 4/5 RL with GPU-parallel physics exists;
   at current scale it mostly idles.

## If renting: what I need from the user

Account/payment is the user's (I cannot rent or pay). Once an
instance exists, I need SSH access details or the user runs the
provided training command; code + dataset upload is ~50 MB.
