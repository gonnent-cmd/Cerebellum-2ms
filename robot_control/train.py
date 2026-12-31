"""Training: joint forward + inverse loss, WSD schedule, Muon + AdamW.

Loss per window:
  L = w_f * MSE(forward_pred, next_state)
    + w_i * MSE((inverse_bounded - action) / action_std)
where the inverse loss is computed on the BOUNDED action (after
bound_inverse_action), because that is what the spinal layer sees, and
the action target stays in PHYSICAL units, divided by its per-dim std
so the term is scale-free. (Before 2026-12-12 the target was z-scored
while the prediction was bounded-physical, so even a perfect action
scored inverse RMSE ~1.28 on v2 statistics — see
data/action_space_audit.md.)

Optimiser groups (following the LLM-training recipe, adapted):
  * 2-D weight matrices  -> Muon (orthogonalised updates via Newton-Schulz)
  * 1-D params, biases, norms, heads' biases -> AdamW
If Muon is unavailable / disabled in the config, everything falls back
to AdamW and a warning is logged — training still runs.

WSD schedule: linear warmup -> stable -> linear decay to lr_min.
Checkpoints save model + optimiser + normaliser statistics + config.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .data import ControlDataset, Normalizer, generate_mock_sequences
from .eval import evaluate
from .model import CerebellarControlModel, bound_inverse_action, count_params


# ---------------------------------------------------------------------------
# Muon (minimal, from the published algorithm: Newton-Schulz orthogonalisation)
# ---------------------------------------------------------------------------
def _newton_schulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalise a 2-D gradient matrix with Newton-Schulz iterations."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    # bf16 matmul is a slow emulation path on this CPU (measured
    # 2026-12-17: 1024x256 triple product 1.49s bf16 vs 0.20s fp32,
    # single-threaded; Muon step dominated, >2 min/step, no step
    # advance in 18 min). Keep bf16 only on CUDA; fp32 on CPU is the
    # same Newton-Schulz iteration at higher precision.
    if g.dtype == torch.float32 and g.is_cuda:
        x = g.bfloat16()
    else:
        x = g.float()
    norm = x.norm()
    if norm == 0:
        return x
    x = x / (norm + 1e-7)
    for _ in range(steps):
        x = a * x + b * (x @ x.T @ x) + c * (x @ x.T @ x @ x.T @ x)
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Minimal Muon optimiser for 2-D parameters."""

    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    p.add_(g, alpha=-group["lr"])
                    continue
                state = self.state[p]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(g)
                buf = state["momentum"]
                buf.mul_(group["momentum"]).add_(g)
                update = _newton_schulz5(buf)
                # Scale to match the magnitude convention of the original Muon.
                update = update * max(1.0, p.size(0) / p.size(1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])
        return loss


def build_optimizers(model: nn.Module, cfg: dict):
    """Return a list of optimisers, one per parameter group."""
    matrix_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "norm" not in name and "synergy_map" not in name:
            matrix_params.append(p)
        else:
            other_params.append(p)
    tcfg = cfg["training"]
    optimizers = []
    if tcfg.get("optimizer") == "muon_adamw" and matrix_params:
        try:
            optimizers.append(Muon(matrix_params, lr=tcfg["lr"] * 20,
                                   momentum=0.95, weight_decay=tcfg["weight_decay"]))
        except Exception as exc:  # pragma: no cover - safety fallback
            print(f"[train] Muon unavailable ({exc}); falling back to AdamW for matrices.")
            optimizers.append(torch.optim.AdamW(matrix_params, lr=tcfg["lr"],
                                                weight_decay=tcfg["weight_decay"]))
    elif matrix_params:
        optimizers.append(torch.optim.AdamW(matrix_params, lr=tcfg["lr"],
                                            weight_decay=tcfg["weight_decay"]))
    if other_params:
        optimizers.append(torch.optim.AdamW(other_params, lr=tcfg["lr"],
                                            weight_decay=tcfg["weight_decay"]))
    return optimizers


def wsd_factor(step: int, total_steps: int, warmup_frac: float, decay_frac: float) -> float:
    """WSD: warmup -> stable (1.0) -> linear decay to lr_min_ratio (applied by caller)."""
    warmup = max(1, int(total_steps * warmup_frac))
    decay = max(1, int(total_steps * decay_frac))
    if step < warmup:
        return (step + 1) / warmup
    if step >= total_steps - decay:
        return max(0.0, (total_steps - step) / decay)
    return 1.0


def _atomic_save(ckpt, path):
    """Save via tmp+fsync+replace, keeping the previous checkpoint as
    path+'.bak' (hardlink, no extra IO). Observed 2026-12-15: tmp+replace
    without fsync still corrupted checkpoints/g1_mid_stage3_v2.pt across a
    VM restart (zip central directory missing), so flush file and
    directory, and keep a .bak to fall back to on resume."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if os.path.exists(path):
        bak_tmp = path + ".bak.tmp"
        try:
            os.unlink(bak_tmp)
        except FileNotFoundError:
            pass
        try:
            os.link(path, bak_tmp)
            os.replace(bak_tmp, path + ".bak")
        except OSError:
            pass  # .bak is best-effort; fsync+replace is the main guard
    os.replace(tmp, path)
    dfd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def train_one_epoch(model, loader, optimizers, cfg, device, epoch, total_steps, step_offset,
                    action_std=None, checkpoint_cb=None, checkpoint_every=5,
                    skip_batches=0):
    """action_std: (27,) per-dim std of physical actions, for the
    scale-free inverse loss. None = plain physical MSE (not comparable
    across dims; only for ad-hoc use).

    skip_batches: batches already trained in this epoch before a
    restart (step-accurate resume). The loader reshuffles, so skipped
    batches are not the identical windows; this continues the step
    count and LR schedule instead of restarting the epoch, which
    matters when restarts arrive faster than one epoch."""
    model.train()
    tcfg = cfg["training"]
    total_loss = 0.0
    n = skip_batches
    use_amp = tcfg.get("mixed_precision") == "bf16" and str(device).startswith("cuda")
    if skip_batches:
        # Do NOT iterate-and-continue over skipped batches: the loader
        # still fetches/collates every one, so resuming near the end
        # of an epoch (e.g. step 495/499, observed 2026-12-14) burns
        # most of a restart window before training a single step and
        # can loop forever without finishing the epoch. Slice the
        # sampler indices instead so skipped windows are never fetched.
        remaining = list(loader.sampler)[skip_batches * loader.batch_size:]
        loader = DataLoader(loader.dataset, batch_size=loader.batch_size,
                            sampler=remaining, num_workers=loader.num_workers,
                            pin_memory=loader.pin_memory,
                            drop_last=loader.drop_last,
                            collate_fn=loader.collate_fn)
    for batch_idx, (obs, action, next_state) in enumerate(loader):
        obs, action, next_state = obs.to(device), action.to(device), next_state.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            # Forward head conditioned on the recorded, actually-issued action.
            fwd, inv_raw, _ = model(obs, issued_action=action)
            inv = bound_inverse_action(inv_raw)
            loss_f = F.mse_loss(fwd.float(), next_state)
            if action_std is not None:
                loss_i = F.mse_loss(inv.float() / action_std, action / action_std)
            else:
                loss_i = F.mse_loss(inv.float(), action)
            loss = tcfg["forward_loss_weight"] * loss_f + tcfg["inverse_loss_weight"] * loss_i
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        # WSD schedule: scale every optimiser's LR by the same factor.
        factor = wsd_factor(step_offset + n, total_steps, tcfg["warmup_frac"], tcfg["decay_frac"])
        for opt in optimizers:
            for g in opt.param_groups:
                base_lr = g.get("base_lr", g["lr"])
                g.setdefault("base_lr", base_lr)
                g["lr"] = base_lr * (tcfg["lr_min_ratio"] + (1 - tcfg["lr_min_ratio"]) * factor)
        for opt in optimizers:
            opt.step()
        total_loss += float(loss.detach())
        n += 1
        # Intra-epoch checkpoint: VM restarts on 2026-12-13 repeatedly
        # killed training before the first epoch-end checkpoint
        # (~26-30 min/epoch vs ~20-30 min restart cadence), losing all
        # progress each time. Saving every `checkpoint_every` steps
        # bounds the loss to a few minutes.
        if checkpoint_cb is not None and n % checkpoint_every == 0:
            checkpoint_cb(n, total_loss / max(1, n - skip_batches))
    return total_loss / max(1, n - skip_batches)


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def load_npz_episodes(path: str, val_every: int = 5):
    """Load a collected .npz and split BY EPISODE (every `val_every`-th
    episode held out, matching scripts/analyze_v2_forward_baseline.py).
    Returns (train, val) tuples of (obs, action, next_state, episode_lengths)
    in physical units. Splitting by rows would leak episodes across the
    split and windows would straddle resets."""
    import numpy as np
    d = np.load(path)
    obs, action, next_state = d["obs"], d["action"], d["next_state"]
    lens = np.asarray(d["episode_lengths"], dtype=np.int64)
    assert int(lens.sum()) == len(obs), (int(lens.sum()), len(obs))
    bounds = np.concatenate([[0], np.cumsum(lens)])
    parts = {"train": [], "val": []}
    for i, length in enumerate(lens):
        parts["val" if (i + 1) % val_every == 0 else "train"].append(i)

    def gather(idxs):
        rows = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in idxs])
        return obs[rows], action[rows], next_state[rows], lens[idxs]

    return gather(parts["train"]), gather(parts["val"])


def _fsync_dir(directory):
    dfd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _atomic_write_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(os.path.dirname(path) or ".")


def _npz_member_memmap(path: str, member: str):
    """Memmap one array inside an UNCOMPRESSED .npz (np.savez).

    The merged training sets are written with np.savez, so each
    member is a stored (uncompressed) .npy inside the zip and its
    data can be mapped in place: locate the member's data offset
    from the zip local header + .npy header and np.memmap the .npz
    file itself at that offset. Raises ValueError for compressed
    members (raw collections use savez_compressed), which the
    caller falls back from.
    """
    import ast
    import struct
    import zipfile
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(member)
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{member} is compressed in {path}")
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        local = f.read(30)
        sig, _, _, _, _, _, _, _, _, name_len, extra_len = struct.unpack(
            "<IHHHHHIIIHH", local)
        assert sig == 0x04034B50, hex(sig)
        data_start = info.header_offset + 30 + name_len + extra_len
        f.seek(data_start)
        magic = f.read(10)
        assert magic[:6] == b"\x93NUMPY", magic[:6]
        if magic[6] == 1:
            header_len = struct.unpack("<H", magic[8:10])[0]
            header = f.read(header_len)
            array_offset = data_start + 10 + header_len
        else:  # npy format v2/v3: 4-byte header length
            f.seek(data_start + 8)
            header_len = struct.unpack("<I", f.read(4))[0]
            header = f.read(header_len)
            array_offset = data_start + 12 + header_len
    descr = ast.literal_eval(header.decode("latin1").strip())
    assert not descr["fortran_order"], descr
    return np.memmap(path, dtype=np.dtype(descr["descr"]), mode="r",
                     shape=tuple(descr["shape"]), offset=array_offset)


def _fit_normalizer_segments(arr, segments, std_floor):
    """Normalizer.fit equivalent over row segments of a memmap,
    accumulated in float64 chunks so the whole train split is never
    materialised. Statistics match the in-memory fit to ~1e-7
    relative (float64 accumulation vs float32); the std floors are
    identical, so loss scale is unchanged."""
    total = sum(b - a for a, b in segments)
    s = np.zeros(arr.shape[1], dtype=np.float64)
    ss = np.zeros(arr.shape[1], dtype=np.float64)
    for a, b in segments:
        for lo in range(a, b, 32768):
            block = np.asarray(arr[lo:min(lo + 32768, b)], dtype=np.float64)
            s += block.sum(axis=0)
            ss += (block * block).sum(axis=0)
    mean = s / total
    var = np.maximum(ss / total - mean * mean, 0.0)
    return Normalizer(mean.astype(np.float32),
                      np.sqrt(var).astype(np.float32), std_floor=std_floor)


def load_episode_datasets(path: str, seq_len: int, stride, val_every: int = 5):
    """Train/val ControlDatasets for a collected .npz, resume-cheap.

    Resume-overhead fix (2026-12-15): phase 2 on merged v2 slowed
    to ~5 steps in 1.5 h because every VM restart (~10 min cadence)
    reloaded the 797 MB .npz, re-gathered the episode split,
    re-derived normalisers and copied ~800 MB into tensors, often
    dying during load before training a step; writing an 800 MB
    preprocessed cache instead also stalls on this disk (fsync of
    one 383 MB array took ~6 min). So: memmap the arrays in place
    inside the uncompressed .npz (no reload/gather/copy at all),
    express the episode split as window starts per dataset, z-score
    each window slice in __getitem__, and cache only the small
    normaliser statistics in ``<path>.stats.json`` (signature =
    source size+mtime; computed once by streaming the train
    segments, then every resume is O(1) in data size).

    Split and floors are exactly the old path's: every
    `val_every`-th episode held out, obs std floors 1e-3 with the
    main-brain target slice 56:62 floored physically, action
    targets left physical. Checkpoint format is unchanged.
    Compressed .npz (raw collections) falls back to the old
    in-memory load. Returns (train_ds, val_ds, norm_obs, norm_act,
    norm_next, info) with info = (train_ticks, train_episodes,
    val_ticks, val_episodes).
    """
    try:
        arrays = {key: _npz_member_memmap(path, f"{key}.npy")
                  for key in ("obs", "action", "next_state")}
        lens = np.array(_npz_member_memmap(path, "episode_lengths.npy"),
                        dtype=np.int64)
    except Exception as exc:
        print(f"[train] memmap unavailable for {path} ({exc}); "
              f"falling back to in-memory load", flush=True)
        (obs, action, next_state, ep_lens), val = load_npz_episodes(path)
        obs_floor = np.full(obs.shape[1], 1e-3, dtype=np.float32)
        obs_floor[56:62] = [0.25, 0.15, 0.20, 0.05, 0.10, 0.10]
        norm_obs = Normalizer.fit(obs, std_floor=obs_floor)
        norm_act = Normalizer.fit(action, std_floor=1e-3)
        norm_next = Normalizer.fit(next_state, std_floor=1e-3)
        train_ds = ControlDataset(norm_obs(obs), action, norm_next(next_state),
                                  seq_len, episode_lengths=ep_lens, stride=stride)
        val_ds = ControlDataset(norm_obs(val[0]), val[1], norm_next(val[2]),
                                seq_len, episode_lengths=val[3], stride=stride)
        info = (len(obs), len(ep_lens), len(val[0]), len(val[3]))
        return train_ds, val_ds, norm_obs, norm_act, norm_next, info

    assert int(lens.sum()) == len(arrays["obs"]), (int(lens.sum()),
                                                   len(arrays["obs"]))
    bounds = np.concatenate([[0], np.cumsum(lens)])
    parts = {"train": [], "val": []}
    for i in range(len(lens)):
        parts["val" if (i + 1) % val_every == 0 else "train"].append(i)
    stride_eff = int(stride) if stride else seq_len

    def starts(idxs):
        out = []
        for i in idxs:
            out.extend(range(int(bounds[i]),
                             int(bounds[i + 1]) - seq_len + 1, stride_eff))
        return out

    st = os.stat(path)
    signature = {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                 "val_every": val_every, "version": 1}
    stats_path = path + ".stats.json"
    stats = None
    if os.path.exists(stats_path):
        try:
            with open(stats_path) as f:
                cand = json.load(f)
            if cand.get("signature") == signature:
                stats = cand
        except Exception:
            stats = None
    if stats is None:
        t0 = time.time()
        segments = [(int(bounds[i]), int(bounds[i + 1]))
                    for i in parts["train"]]
        floors = {}
        obs_floor = np.full(arrays["obs"].shape[1], 1e-3, dtype=np.float32)
        obs_floor[56:62] = [0.25, 0.15, 0.20, 0.05, 0.10, 0.10]
        floors["obs"] = obs_floor
        floors["action"] = 1e-3
        floors["next_state"] = 1e-3
        stats = {"signature": signature}
        for key in ("obs", "action", "next_state"):
            norm = _fit_normalizer_segments(arrays[key], segments, floors[key])
            stats[key] = {"mean": norm.mean.tolist(),
                          "std": norm.std.tolist()}
        _atomic_write_json(stats, stats_path)
        print(f"[train] normaliser stats computed in {time.time()-t0:.1f}s "
              f"-> {stats_path}", flush=True)
    else:
        print(f"[train] normaliser stats cache hit ({stats_path})",
              flush=True)
    norms = {key: Normalizer(np.asarray(stats[key]["mean"], dtype=np.float32),
                             np.asarray(stats[key]["std"], dtype=np.float32))
             for key in ("obs", "action", "next_state")}
    # In-RAM materialisation (2026-12-15 stall fix): shuffled window
    # access over the memmaps thrashes on this disk (process stuck in
    # D state, no step progress for ~40 min at epoch 5 step 840).
    # Copy the three arrays sequentially into RAM once (~0.84 GB
    # float32 for merged v2, fits the 6 GB budget) and keep lazy
    # window indexing in ControlDataset.__getitem__; do NOT
    # materialise all windows (that was the original blow-up).
    # Stats cache and checkpoint format are unchanged, and the
    # per-window z-scoring arithmetic is identical, so loss scale
    # is unchanged.
    t0 = time.time()
    arrays = {key: np.array(arrays[key], dtype=np.float32)
              for key in ("obs", "action", "next_state")}
    print(f"[train] arrays materialised in RAM "
          f"({sum(a.nbytes for a in arrays.values()) / 1e9:.2f} GB) "
          f"in {time.time()-t0:.1f}s", flush=True)
    datasets = {}
    for name in ("train", "val"):
        datasets[name] = ControlDataset(
            arrays["obs"], arrays["action"], arrays["next_state"], seq_len,
            stride=stride, starts=starts(parts[name]),
            obs_normalizer=norms["obs"], next_normalizer=norms["next_state"])
    info = (int(lens[parts["train"]].sum()), len(parts["train"]),
            int(lens[parts["val"]].sum()), len(parts["val"]))
    return (datasets["train"], datasets["val"], norms["obs"],
            norms["action"], norms["next_state"], info)


def main():
    ap = argparse.ArgumentParser(description="Train the cerebellar control model (scaffold).")
    ap.add_argument("--config", default="configs/tiny.yaml")
    ap.add_argument("--device", default="auto", help="auto = cuda if available else cpu")
    ap.add_argument("--resume", default=None, help="checkpoint .pt to resume model+optimisers from")
    ap.add_argument("--warm-restart", default=None,
                    help="checkpoint .pt to load MODEL WEIGHTS ONLY from: fresh "
                         "optimisers, epoch/step reset to 0, fresh WSD schedule "
                         "(warmup+stable+decay) for training on new data. "
                         "Subsequent restarts must --resume the new run's "
                         "checkpoint, not repeat the warm restart.")
    ap.add_argument("--transplant-from", default=None,
                    help="checkpoint to transplant weights from when the "
                         "interface grew append-only (com_v1 89->96/39->44): "
                         "overlapping slices copied, new input columns "
                         "zeroed, fresh optimisers/schedule like warm restart")
    ap.add_argument("--epochs", type=int, default=None, help="override config epochs")
    ap.add_argument("--out", default="checkpoints/last.pt")
    ap.add_argument("--data", default=None,
                    help="collected .npz (obs/action/next_state/episode_lengths); "
                         "default: mock data. Stage 1 (babbling) should set "
                         "training.inverse_loss_weight: 0 in the config.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # Guard against silent mock-data training (bit us 2026-12-21/22: a
    # relaunch that omitted --data trained on mock sequences and overwrote
    # the checkpoint). A config whose data.source names a real dataset must
    # be given that dataset explicitly via --data; never fall back to mock.
    _source = str(cfg.get("data", {}).get("source", "mock"))
    if args.data is None and _source != "mock":
        raise SystemExit(
            f"[train] REFUSING to start: config data.source={_source!r} is a "
            f"real dataset but --data was not given. Pass "
            f"--data data/{_source}.npz (or the intended .npz); mock data "
            f"is only for configs with data.source: mock.")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    print(f"[train] config={args.config} device={device} data={args.data or 'mock'}")
    print(f"[train] model params: {count_params(CerebellarControlModel(cfg))}")

    dcfg = cfg["data"]
    seq_len = cfg["training"]["seq_len"]
    stride = cfg["training"].get("stride")
    if args.data:
        # Memmap-in-place datasets + cached normaliser stats (see
        # load_episode_datasets): resume no longer reloads/gathers/
        # copies the whole .npz on every VM restart.
        train_ds, val_ds, norm_obs, norm_act, norm_next, info = \
            load_episode_datasets(args.data, seq_len, stride)
        print(f"[train] {args.data}: train {info[0]} ticks / {info[1]} episodes, "
              f"held out {info[2]} ticks / {info[3]} episodes")
    else:
        all_obs, all_action, all_next = generate_mock_sequences(
            dcfg["num_sequences"], cfg["training"]["seq_len"], seed=0)
        split = int(len(all_obs) * dcfg["train_split"])
        obs, action, next_state, ep_lens = (all_obs[:split], all_action[:split],
                                            all_next[:split], None)
        val = (all_obs[split:], all_action[split:], all_next[split:], None)
        # Normalisers fit on TRAIN only. Action targets stay PHYSICAL (the
        # inverse head outputs bounded physical values); only its std is
        # used, to scale the inverse loss.
        # Physical std floors for the obs normaliser: the main-brain target
        # slice (56:62 = vx, vy, yaw rate, height, gait sin/cos) is constant
        # in babbling data, so without floors a routine target change at run
        # time normalises to ~1e5 (audit 2026-12-13). Floors are the scale
        # over which each target quantity is expected to vary, not fitted.
        # (The --data path applies the identical floors in
        # load_episode_datasets.)
        obs_floor = np.full(obs.shape[1], 1e-3, dtype=np.float32)
        obs_floor[56:62] = [0.25, 0.15, 0.20, 0.05, 0.10, 0.10]
        norm_obs = Normalizer.fit(obs, std_floor=obs_floor)
        norm_act = Normalizer.fit(action, std_floor=1e-3)
        norm_next = Normalizer.fit(next_state, std_floor=1e-3)
        train_ds = ControlDataset(norm_obs(obs), action, norm_next(next_state),
                                  seq_len, episode_lengths=ep_lens, stride=stride)
        # Held-out evaluation every epoch (previously the val split was
        # loaded and never used, and only the last epoch was kept).
        val_ds = ControlDataset(norm_obs(val[0]), val[1], norm_next(val[2]),
                                seq_len, episode_lengths=val[3], stride=stride)
    loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True,
                        num_workers=cfg["training"].get("num_workers", 0),
                        pin_memory=str(device).startswith("cuda"))
    # Optional fixed-subset epoch-end validation (cfg training
    # val_max_windows): full validation can run long enough that a VM
    # restart during evaluate() loses the epoch's metric and its
    # best-checkpoint chance (12.8M epoch 0, 2026-12-18). Evenly
    # spaced indices cover every held-out episode; the identical
    # subset each epoch keeps within-run comparisons valid. Final
    # conclusions still come from full grouped eval after training.
    val_max = cfg["training"].get("val_max_windows")
    if val_max and len(val_ds) > int(val_max):
        idx = np.linspace(0, len(val_ds) - 1, int(val_max)).round().astype(int)
        val_eval_ds = Subset(val_ds, idx.tolist())
    else:
        val_eval_ds = val_ds
    val_loader = DataLoader(val_eval_ds, batch_size=cfg["training"]["batch_size"],
                            shuffle=False,
                            num_workers=cfg["training"].get("num_workers", 0),
                            pin_memory=str(device).startswith("cuda"))
    print(f"[train] windows: train {len(train_ds)} val {len(val_ds)} "
          f"(epoch-end eval on {len(val_eval_ds)}, seq_len {seq_len}, "
          f"stride {train_ds.stride})")
    action_std = torch.from_numpy(norm_act.std).to(device)
    total_steps = len(loader) * cfg["training"]["epochs"]

    model = CerebellarControlModel(cfg).to(device)
    if str(device).startswith("cuda"):
        print(f"[train] GPU: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB)")
    optimizers = build_optimizers(model, cfg)
    step_offset = 0
    start_epoch = 0
    resume_skip = 0
    if sum(bool(x) for x in (args.warm_restart, args.resume,
                             args.transplant_from)) > 1:
        raise SystemExit("--warm-restart/--resume/--transplant-from are "
                         "mutually exclusive")
    if args.transplant_from:
        ckpt = torch.load(args.transplant_from, map_location=device,
                          weights_only=False)
        src, dst = ckpt["state_dict"], model.state_dict()
        copied, grown = 0, []
        with torch.no_grad():
            for k, v in dst.items():
                if k not in src:
                    raise SystemExit(f"transplant: {k} missing in source")
                s = src[k]
                if s.shape == v.shape:
                    v.copy_(s); copied += 1
                elif s.ndim == v.ndim and all(a <= b for a, b in
                                              zip(s.shape, v.shape)):
                    sl = tuple(slice(0, a) for a in s.shape)
                    v[sl].copy_(s); grown.append((k, tuple(s.shape),
                                                  tuple(v.shape)))
                else:
                    raise SystemExit(f"transplant: incompatible {k} "
                                     f"{tuple(s.shape)} -> {tuple(v.shape)}")
            # New input columns zero: initial function on old dims is
            # exactly the source model's (given same normalisation).
            w = model.input_proj.weight
            if w.shape[1] > src["input_proj.weight"].shape[1]:
                w[:, src["input_proj.weight"].shape[1]:].zero_()
            # New forward rows: keep small-random init, zero bias.
            fb = model.forward_head[-1].bias
            src_fb = src["forward_head.2.bias"]
            if fb.shape[0] > src_fb.shape[0]:
                fb[src_fb.shape[0]:].zero_()
        model.load_state_dict(dst)
        print(f"[train] transplant from {args.transplant_from}: "
              f"{copied} tensors copied, grown={grown}, fresh "
              f"optimisers/schedule over {cfg['training']['epochs']} "
              f"epochs / {total_steps} steps", flush=True)
    if args.warm_restart:
        try:
            ckpt = torch.load(args.warm_restart, map_location=device,
                              weights_only=False)
        except Exception as e:
            bak = args.warm_restart + ".bak"
            if not os.path.exists(bak):
                raise
            print(f"[train] warm-restart checkpoint {args.warm_restart} "
                  f"unreadable ({e}); falling back to {bak}", flush=True)
            ckpt = torch.load(bak, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"[train] warm restart: model weights from {args.warm_restart} "
              f"(epoch {ckpt.get('epoch')}), fresh optimisers and WSD "
              f"schedule over {cfg['training']['epochs']} epochs / "
              f"{total_steps} steps", flush=True)
    if args.resume:
        try:
            ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        except Exception as e:
            bak = args.resume + ".bak"
            if not os.path.exists(bak):
                raise
            print(f"[train] resume checkpoint {args.resume} unreadable ({e}); "
                  f"falling back to {bak}", flush=True)
            ckpt = torch.load(bak, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        for opt, state in zip(optimizers, ckpt.get("optimizers", [])):
            opt.load_state_dict(state)
        if "step_in_epoch" in ckpt:
            # New semantics: epoch = epoch in progress (mid-epoch save)
            # or just completed (step_in_epoch == len(loader)).
            ckpt_epoch = int(ckpt.get("epoch", 0))
            ckpt_step = int(ckpt.get("step_in_epoch", 0))
            if ckpt_step >= len(loader):
                start_epoch = ckpt_epoch + 1
                resume_skip = 0
            else:
                start_epoch = ckpt_epoch
                resume_skip = ckpt_step
        else:
            # Legacy checkpoints: epoch = last completed epoch
            # (mid-epoch saves used epoch-1, restarting that epoch).
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            resume_skip = 0
        step_offset = start_epoch * len(loader)
        print(f"[train] resumed {args.resume} at epoch {start_epoch} "
              f"step {resume_skip}/{len(loader)}")
    best_fwd_rmse = float("inf")
    best_out = (args.out[:-3] + "_best.pt" if args.out.endswith(".pt")
                else args.out + ".best")
    if os.path.exists(best_out):
        # A resumed run must not overwrite a better earlier best with
        # its first (possibly worse) epoch.
        try:
            prev_best = torch.load(best_out, map_location="cpu", weights_only=False)
            best_fwd_rmse = float(prev_best["val_metrics"]["forward_rmse"])
            print(f"[train] existing best val_forward_rmse={best_fwd_rmse:.4f} at {best_out}")
        except Exception as e:
            print(f"[train] could not read existing best checkpoint: {e}")

    def make_ckpt(epoch_field, metrics, step_in_epoch=0):
        return {
            "config": cfg,
            "epoch": epoch_field,
            "step_in_epoch": step_in_epoch,
            "val_metrics": metrics,
            "state_dict": model.state_dict(),
            "optimizers": [opt.state_dict() for opt in optimizers],
            "normalizer": {"obs_mean": norm_obs.mean, "obs_std": norm_obs.std,
                           "act_mean": norm_act.mean, "act_std": norm_act.std,
                           "next_mean": norm_next.mean, "next_std": norm_next.std},
        }

    for epoch in range(start_epoch, cfg["training"]["epochs"]):
        t0 = time.time()

        def mid_epoch_cb(step_in_epoch, running_loss, epoch=epoch):
            # Step-accurate: resume continues this epoch at
            # step_in_epoch instead of restarting it, so epochs
            # complete even if restarts arrive faster than an epoch.
            _atomic_save(make_ckpt(epoch, None, step_in_epoch), args.out)
            print(f"[train] epoch {epoch} step {step_in_epoch}/{len(loader)} "
                  f"running_loss={running_loss:.6f} (mid-epoch checkpoint saved)",
                  flush=True)

        loss = train_one_epoch(model, loader, optimizers, cfg, device, epoch, total_steps, step_offset,
                               action_std=action_std, checkpoint_cb=mid_epoch_cb,
                               skip_batches=resume_skip if epoch == start_epoch else 0)
        step_offset += len(loader)
        # Save epoch-complete BEFORE validation: if a restart kills
        # the run during evaluate(), resume starts the next epoch
        # instead of redoing the tail of this one indefinitely
        # (observed 2026-12-14: three resumes at epoch 3 step
        # 495/499 never reached the epoch-end checkpoint). Only
        # this epoch's val metric / best-checkpoint chance is lost.
        _atomic_save(make_ckpt(epoch, None, len(loader)), args.out)
        metrics = evaluate(model, val_loader, device=device, action_std=action_std)
        metrics["val_windows"] = len(val_eval_ds)
        print(f"[train] epoch {epoch} loss={loss:.6f} "
              f"val_forward_rmse={metrics['forward_rmse']:.4f} "
              f"val_inverse_rmse={metrics['inverse_rmse']:.4f} "
              f"(val_windows={len(val_eval_ds)}, {time.time()-t0:.1f}s)")
        ckpt = make_ckpt(epoch, metrics, len(loader))
        _atomic_save(ckpt, args.out)
        if metrics["forward_rmse"] < best_fwd_rmse:
            best_fwd_rmse = metrics["forward_rmse"]
            _atomic_save(ckpt, best_out)
    print(f"[train] saved checkpoint to {args.out}; "
          f"best val_forward_rmse={best_fwd_rmse:.4f} at {best_out}")


if __name__ == "__main__":
    main()
