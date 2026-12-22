"""PushT behavior cloning: Patch Policy's VQ-BeT on frozen SlotWorld slots (3 slots x 256 per frame).

Trains with the released Patch Policy PushT VQ-BeT recipe, evaluates 100 fixed simulator episodes every 10 epochs
(seeds 42-141) to select a checkpoint, and scores the selected checkpoint on 100 other episodes at the end.

    python -m bc.pusht train --recipe configs/bc/pusht.yaml --out output/bc/pusht
    python -m bc.pusht eval  --recipe configs/bc/pusht.yaml --policy output/bc/pusht/best.pth --seed 30000
"""
import argparse
import json
import pickle
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bc.common import (encode_slots, fresh_dir, load_recipe, load_world_model, make_vqbet, save_json, sha256,
                       use_patch_policy)


class SlotEncoder:
    """Frozen SlotWorld encoder: RGB frames in [0, 1], (..., 3, 224, 224) -> slots (..., N, D)."""

    def __init__(self, world_dir, device):
        self.model = load_world_model(world_dir, device)
        self.device = device
        args = load_recipe(Path(world_dir) / "recipe.yaml")["args"]
        self.n_tokens, self.dim = args["num_slots"], args["slot_dim"]
        self.checkpoint_sha256 = sha256(Path(world_dir) / "last.pth")

    def __call__(self, images):
        if images.shape[-3:] != (3, 224, 224):
            raise ValueError(f"expected 224 px RGB frames, got {tuple(images.shape)}")
        prefix = images.shape[:-3]
        x = images.reshape(-1, 3, 224, 224).to(self.device)
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("the encoder expects finite RGB values in [0, 1]")
        return encode_slots(self.model, x).reshape(*prefix, self.n_tokens, self.dim)


def cache_features(encoder, data, out):
    """Encode every frame of the PushT demonstrations once (float32, episode order) into out/features.npy."""
    data, out = Path(data), Path(out)
    lengths = [int(n) for n in pickle.load(open(data / "seq_lengths.pkl", "rb"))]
    info = dict(encoder_sha256=encoder.checkpoint_sha256, lengths=lengths,
                shape=[sum(lengths), encoder.n_tokens, encoder.dim])
    if (out / "complete.json").exists():
        if json.loads((out / "complete.json").read_text()) != info:
            raise ValueError(f"{out} holds features of another encoder or dataset")
        return
    out.mkdir(parents=True, exist_ok=True)
    features = np.lib.format.open_memmap(out / "features.tmp.npy", mode="w+", dtype="float32",
                                         shape=tuple(info["shape"]))
    actions = torch.load(data / "abs_actions.pth", weights_only=True)
    pos = 0
    for i, n in enumerate(lengths):
        frames = torch.load(data / f"obses/episode_{i:03d}.pth", weights_only=True)
        if frames.shape != (n, 224, 224, 3) or not torch.isfinite(actions[i, :n]).all():
            raise ValueError(f"invalid PushT trajectory {i}")
        for t in range(0, n, 64):
            features[pos + t:pos + t + len(frames[t:t + 64])] = \
                encoder(frames[t:t + 64].permute(0, 3, 1, 2).float() / 255).cpu().numpy()
        pos += n
    features.flush()
    del features
    (out / "features.tmp.npy").replace(out / "features.npy")
    save_json(out / "complete.json", info)


class CachedTrajectories:
    """Patch Policy trajectory dataset over cached slots: episode i -> (slots [T, N, D], actions [T, 2], mask)."""

    def __init__(self, features, data, ids):
        self.ids = ids
        self.lengths = json.loads((Path(features) / "complete.json").read_text())["lengths"]
        self.offsets = np.cumsum([0] + self.lengths)
        self.features = np.load(Path(features) / "features.npy", mmap_mode="c")
        self.actions = torch.load(Path(data) / "abs_actions.pth", weights_only=True)

    def __len__(self):
        return len(self.ids)

    def get_seq_length(self, i):
        return self.lengths[self.ids[i]]

    def __getitem__(self, i):
        j = self.ids[i]
        a, b = self.offsets[j:j + 2]
        return torch.from_numpy(self.features[a:b]), self.actions[j, :b - a], torch.ones(b - a, 1, 1)


def make_env():
    # Matplotlib 3.9 removed cm.get_cmap, which Patch Policy uses only to color keypoints it does not render.
    import matplotlib
    import matplotlib.cm as cm
    if not hasattr(cm, "get_cmap"):
        cm.get_cmap = matplotlib.colormaps.get_cmap
    from envs.pusht import PushTKeypointsEnv, PushWrapper
    return PushWrapper(PushTKeypointsEnv(), id="pusht")


@torch.no_grad()
def evaluate(policy, encoder, count, seed, steps=302):
    """Mean final coverage over episodes seeded seed, seed+1, ... (10 parallel simulators).

    Every step encodes the newest frame, predicts a 5-command chunk from the last 5 frames, and executes the
    uniform average of the last 5 chunks' predictions for this step. Episodes run the full 302 commands."""
    from envs.venv import SubprocVectorEnv
    n = min(10, count)
    envs = SubprocVectorEnv([make_env for _ in range(n)])
    policy.eval()
    rows = []
    try:
        for base in range(0, count, n):
            envs.seed([seed + base + i for i in range(n)])  # seed before reset, one seed per episode
            pixels = envs.reset()
            history, chunks = deque(maxlen=5), deque(maxlen=5)
            for _ in range(steps):
                history.append(encoder(torch.as_tensor(pixels[:, 0], dtype=torch.float32)))
                chunks.append(policy(torch.stack(list(history), 1), None, None)[0][:, -1].cpu().numpy())
                action = np.stack(list(chunks)).mean(0)[:, 0]
                if not np.isfinite(action).all():
                    raise ValueError("non-finite action")
                chunks = deque([np.concatenate([c[:, 1:], np.zeros_like(c[:, :1])], 1) for c in chunks], maxlen=5)
                pixels, _, _, info = envs.step(action)
            rows.extend(dict(seed=seed + base + i, final_coverage=float(info[i]["final_coverage"]))
                        for i in range(min(n, count - base)))
    finally:
        envs.close()
    coverage = [r["final_coverage"] for r in rows]
    return dict(final_coverage=float(np.mean(coverage)), coverage_ge_095=float(np.mean(np.array(coverage) >= .95)),
                cases=rows)


def snapshot(path, policy, opt, epoch, updates):
    tmp = Path(path).with_suffix(".tmp.pth")
    torch.save(dict(policy=policy.state_dict(), optimizer=opt.state_dict(),
                    vq_optimizer=policy._vqvae_optim.state_dict(), vqvae_is_fit=policy.vqvae_is_fit,
                    epoch=epoch, updates=updates, rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None), tmp)
    tmp.replace(path)


def setup(r, device):
    """Seeded encoder, feature cache, data loaders, policy and optimizer, in the order that fixes the random state."""
    p, o = r["policy"], r["optim"]
    torch.set_num_threads(4)
    torch.manual_seed(r["seed"]); np.random.seed(r["seed"]); random.seed(r["seed"])
    encoder = SlotEncoder(r["encoder"], device)
    cache_features(encoder, r["data"], r["features"])
    from datasets.core import TrajectorySlicerDataset

    ids = torch.randperm(r["episodes"], generator=torch.Generator().manual_seed(r["seed"])).tolist()
    n_train = r["train_episodes"]

    def windows(episodes):
        return TrajectorySlicerDataset(CachedTrajectories(r["features"], r["data"], episodes), p["history"],
                                       p["chunk"], vqbet_get_future_action_chunk=False)
    loader = DataLoader(windows(ids[:n_train]), batch_size=o["batch"], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(r["seed"]))
    valid = DataLoader(windows(ids[n_train:]), batch_size=o["batch"], shuffle=False, num_workers=0)
    policy = make_vqbet(p, encoder.dim, encoder.n_tokens, device)
    opt = policy.configure_optimizers(o["weight_decay"], o["lr"], (.9, .999))
    return encoder, ids, loader, valid, policy, opt


def train(r, out, device):
    o = r["optim"]
    encoder, ids, loader, valid, policy, opt = setup(r, device)
    n_train = r["train_episodes"]
    save_json(out / "recipe.json", dict(r, encoder_sha256=encoder.checkpoint_sha256,
                                        train_ids=ids[:n_train], valid_ids=ids[n_train:]))
    updates, best, best_epoch = 0, -1., None
    for epoch in range(1, o["epochs"] + 1):
        # Epoch 1 only collects action chunks (zero loss); the action VQ-VAE is fitted at its end.
        policy.train()
        losses = []
        for obs, act, _ in loader:
            _, loss, _ = policy(obs.to(device), None, act.to(device))
            if not torch.isfinite(loss):
                raise ValueError("non-finite VQ-BeT loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            updates += 1
            losses.append(float(loss.detach()))
        policy.finish_epoch()
        row = dict(epoch=epoch, updates=updates, train_loss=float(np.mean(losses)))
        if epoch % r["eval_every"] == 0:
            policy.eval()
            with torch.no_grad():
                row["valid_loss"] = float(np.mean([float(policy(obs.to(device), None, act.to(device))[1])
                                                   for obs, act, _ in valid]))
            snapshot(out / "last.pth", policy, opt, epoch, updates)
            ev = evaluate(policy, encoder, r["monitor_episodes"], r["monitor_seed"])
            row["monitor_coverage"] = ev["final_coverage"]
            if ev["final_coverage"] > best:
                best, best_epoch = ev["final_coverage"], epoch
                snapshot(out / "best.pth", policy, opt, epoch, updates)
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    snapshot(out / "last.pth", policy, opt, epoch, updates)
    ck = torch.load(out / "best.pth", map_location=device, weights_only=True)
    policy.load_state_dict(ck["policy"], strict=True)
    policy.vqvae_is_fit = ck["vqvae_is_fit"]
    result = evaluate(policy, encoder, r["final_episodes"], r["final_seed"])
    result.update(selected_epoch=best_epoch, best_monitor_coverage=best)
    save_json(out / "final_eval.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}), flush=True)


def load_policy(r, path, encoder, device):
    policy = make_vqbet(r["policy"], encoder.dim, encoder.n_tokens, device)
    ck = torch.load(path, map_location=device, weights_only=True)
    policy.load_state_dict(ck["policy"], strict=True)
    policy.vqvae_is_fit = True
    policy.eval()
    return policy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--recipe", default="configs/bc/pusht.yaml")
    ap.add_argument("--out", type=Path, help="train: fresh run directory; eval: result JSON")
    ap.add_argument("--policy", type=Path, help="eval: policy checkpoint (best.pth of a run)")
    ap.add_argument("--seed", type=int, default=30000, help="eval: seed of the first episode")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--torch-seed", type=int, help="eval: seed of VQ-BeT's code sampling (default: unseeded)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    r = load_recipe(a.recipe)
    use_patch_policy()
    if a.mode == "train":
        train(r, fresh_dir(a.out), a.device)
        return
    encoder = SlotEncoder(r["encoder"], a.device)
    policy = load_policy(r, a.policy, encoder, a.device)
    if a.torch_seed is not None:
        torch.manual_seed(a.torch_seed)
    result = evaluate(policy, encoder, a.episodes, a.seed)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}))
    if a.out:
        save_json(a.out, dict(result, policy=str(a.policy), seed=a.seed))


if __name__ == "__main__":
    main()
