"""Two-cube stacking behavior cloning: Patch Policy's VQ-BeT on frozen SlotWorld slots (5 slots x 256 per frame).

The encoder is a SlotWorld model trained on the two-cube demonstrations. All demonstration frames are encoded once
into a token cache; the policy trains from it with Patch Policy's train_cube recipe, is evaluated on 100 monitoring
episodes (seeds 10000-10099) every 10 epochs to select a checkpoint, and the selected checkpoint is scored on 100 other
episodes (seeds 20000-20099). The score is the mean number of cubes placed on their targets (out of 2).

    python -m bc.two_cube cache --recipe configs/bc/two_cube.yaml
    python -m bc.two_cube train --recipe configs/bc/two_cube.yaml --out output/bc/two_cube
    python -m bc.two_cube eval  --recipe configs/bc/two_cube.yaml --policy output/bc/two_cube/best.pt --seed 20000
"""
import argparse
import io
import json
import pickle
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch

from bc.common import (encode_slots, fresh_dir, load_recipe, load_world_model, make_vqbet, save_json, sha256,
                       use_patch_policy, use_sdpa)


class Episodes:
    """Released two-cube episodes, from the unpacked cube_dataset/ directory or straight from cube_dataset.zip."""

    def __init__(self, data):
        self.data, self.zip = Path(data), None
        if self.data.suffix == ".zip":
            import zipfile
            self.zip = zipfile.ZipFile(self.data)

    def open(self, name):
        if self.zip is None:
            return open(self.data / name, "rb")
        return io.BytesIO(self.zip.read("cube_dataset/" + name))

    def lengths(self):
        return [int(n) for n in pickle.load(self.open("seq_lengths.pkl"))]

    def frames(self, i):
        # The release stores numpy arrays in its torch files.
        return torch.load(self.open(f"obses/episode_{i:05d}.pth"), weights_only=False)

    def actions(self):
        return torch.load(self.open("actions.pth"), weights_only=True)


def encode(model, images):
    """Slots of (N, 3, 224, 224) frames in [0, 1] under bf16 autocast, rounded to float16 as stored in the cache."""
    return encode_slots(model, images, bf16=True).half()


def build_cache(r, device):
    """Encode every demonstration frame (episode order) into float16 tokens [frames, 5, 256]."""
    episodes, out = Episodes(r["data"]), Path(r["tokens"])
    lengths = episodes.lengths()
    model = load_world_model(r["encoder"], device)
    info = dict(encoder_sha256=sha256(Path(r["encoder"]) / "last.pth"), lengths=lengths)
    if (out / "complete.json").exists():
        if json.loads((out / "complete.json").read_text()) != info:
            raise ValueError(f"{out} holds tokens of another encoder or dataset")
        return
    out.mkdir(parents=True, exist_ok=True)
    tokens = None
    pos = 0
    for i, n in enumerate(lengths):
        frames = torch.from_numpy(np.ascontiguousarray(episodes.frames(i)[:n])).to(device).permute(0, 3, 1, 2) / 255.0
        if frames.shape[1:] != (3, 224, 224):
            raise ValueError(f"episode {i}: {tuple(frames.shape)}")
        for t in range(0, n, 128):
            z = encode(model, frames[t:t + 128])
            if tokens is None:
                tokens = np.lib.format.open_memmap(out / "tokens.tmp.npy", mode="w+", dtype="float16",
                                                   shape=(sum(lengths), *z.shape[1:]))
            tokens[pos + t:pos + t + len(z)] = z.cpu().numpy()
        pos += n
        if i % 50 == 0:
            print(json.dumps(dict(episode=i, total=len(lengths))), flush=True)
    tokens.flush()
    del tokens
    (out / "tokens.tmp.npy").replace(out / "tokens.npy")
    save_json(out / "complete.json", info)


class Windows:
    """Index tensors of every training window, as Patch Policy's TrajectorySlicerDataset(history, chunk,
    vqbet_get_future_action_chunk=False) slices the episodes: frames (padded at the start by repeating the first) and
    the history + chunk - 1 actions they supervise (padded at the end by repeating the last)."""

    def __init__(self, lengths, episodes, history, chunk, device):
        offsets = np.cumsum([0] + lengths)
        obs_idx, act_idx = [], []
        L = history + chunk - 1
        for e in episodes:
            T, o = lengths[e], offsets[e]
            spans = [(0, end + 1) for end in range(history - 1)] + [(s, s + history) for s in range(T - history + 1)]
            for s, t in spans:
                obs = list(range(s, t))
                obs = [obs[0]] * (history - len(obs)) + obs
                act = list(range(s, min(t - 1 + chunk, T)))
                if t - s < history and len(act) < L:
                    act = [act[0]] * (L - len(act)) + act
                act = act + [act[-1]] * (L - len(act))
                obs_idx.append([o + i for i in obs])
                act_idx.append([o + i for i in act[:L]])
        self.obs = torch.tensor(obs_idx, device=device)
        self.act = torch.tensor(act_idx, device=device)

    def __len__(self):
        return len(self.obs)


class SeededCube:
    """Patch Policy's two-cube stacking task (task 5, 300 commands), reset with the requested seed."""

    def __init__(self):
        import gymnasium
        from envs.cube.cube_env import CubeWrapper
        self.env = CubeWrapper(gymnasium.make("cube-double-v1", reward_task_id=5, max_episode_steps=300, mode="task"),
                               task_id=5, id="cube")
        self._seed = 0

    def seed(self, seed): self._seed = int(seed)
    def reset(self): return self.env.reset(seed=self._seed)
    def step(self, a): return self.env.step(a)
    def close(self): self.env.close()
    def __getattr__(self, n): return getattr(self.env, n)


@torch.no_grad()
def evaluate(policy, model, p, seeds, n_env, device, bf16):
    """Mean cubes on target (out of 2) over the given episode seeds, n_env simulators in parallel.

    Every step encodes the newest frame, predicts a chunk from the last `history` frames and executes the uniform
    average of the last `chunk` chunks' predictions for this step."""
    from envs.venv import SubprocVectorEnv
    policy.eval()
    envs = SubprocVectorEnv([SeededCube for _ in range(n_env)])
    rows = []
    try:
        for b in range(0, len(seeds), n_env):
            ss = seeds[b:b + n_env]
            envs.seed(ss + [ss[-1]] * (n_env - len(ss)))
            pixels = envs.reset()
            history, chunks = deque(maxlen=p["history"]), []
            done = np.zeros(n_env, bool)
            for _ in range(300):
                x = torch.as_tensor(pixels[:, 0], dtype=torch.float32, device=device)
                history.append(encode(model, x).float())
                with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
                    pred = policy(torch.stack(list(history), 1), None, None)[0][:, -1].float().cpu().numpy()
                chunks = (chunks + [pred])[-p["chunk"]:]
                action = np.array(chunks).mean(0)[:, 0]
                chunks = [np.concatenate([c[:, 1:], np.zeros_like(c[:, :1])], 1) for c in chunks]
                pixels, _, d, info = envs.step(action)
                done |= np.asarray(d)
                if done.all():
                    break
            rows += [dict(seed=s, entered=int(info[i]["entered"]), moved=int(info[i]["moved"]))
                     for i, s in enumerate(ss)]
    finally:
        envs.close()
    entered = np.array([r["entered"] for r in rows])
    return dict(mean_entered=float(entered.mean()), both_rate=float((entered == 2).mean()),
                mean_moved=float(np.mean([r["moved"] for r in rows])), cases=rows)


def seeds(first, count):
    return list(range(first, first + count))


def fit_action_vq(policy, acts, train, out, vq_path):
    """Fit the action VQ-VAE on every training chunk (Patch Policy collects them during its first epoch), or load a
    VQ-VAE fitted earlier with the same actions, recipe and seed. The fitted VQ-VAE is saved to out/action_vq.pt."""
    if vq_path is not None:
        policy._vqvae_model.load_state_dict(torch.load(vq_path, map_location=acts.device, weights_only=True))
        policy._vqvae_model.eval()
        policy.vqvae_is_fit = True
    else:
        policy._collected_actions = [policy._unpack_actions(acts[train.act[i:i + 4096]])
                                     for i in range(0, len(train), 4096)]
        policy._maybe_fit_vq(force=True)
    torch.save(policy._vqvae_model.state_dict(), out / "action_vq.pt")


def setup(r, device):
    """Seeded token cache, actions, training windows, policy and optimizer."""
    p, o = r["policy"], r["optim"]
    torch.manual_seed(r["seed"]); np.random.seed(r["seed"]); random.seed(r["seed"])
    info = json.loads((Path(r["tokens"]) / "complete.json").read_text())
    lengths = info["lengths"]
    # float16 tokens in pinned host memory; batches are gathered there and moved to the GPU
    tokens = torch.from_numpy(np.load(Path(r["tokens"]) / "tokens.npy"))
    if device.startswith("cuda"):
        tokens = tokens.pin_memory()
    acts = Episodes(r["data"]).actions()
    acts = torch.cat([acts[i, :n] for i, n in enumerate(lengths)]).float().to(device)
    split = json.loads(Path(r["splits"]).read_text())
    train_w = Windows(lengths, split["train"], p["history"], p["chunk"], device)
    valid_w = Windows(lengths, split["valid"], p["history"], p["chunk"], device)

    def gather(idx):
        return tokens[idx.cpu()].to(device, non_blocking=True).float()

    if r["sdpa"]:
        use_sdpa()
    policy = make_vqbet(p, tokens.shape[-1], tokens.shape[-2], device)
    opt = policy.configure_optimizers(weight_decay=o["weight_decay"], learning_rate=o["lr"], betas=(0.9, 0.999))
    return info, acts, train_w, valid_w, gather, policy, opt


def train(r, out, device, vq_path=None):
    p, o = r["policy"], r["optim"]
    info, acts, train_w, valid_w, gather, policy, opt = setup(r, device)
    save_json(out / "recipe.json", dict(r, encoder_sha256=info["encoder_sha256"]))
    fit_action_vq(policy, acts, train_w, out, vq_path)
    model = load_world_model(r["encoder"], device)
    bf16 = r["bf16"]
    best, best_epoch, updates = -1.0, None, 0
    for epoch in range(1, o["epochs"] + 1):
        policy.train()
        perm = torch.randperm(len(train_w), device=device)
        loss_sum, n = 0.0, 0
        for i in range(0, len(perm), o["batch"]):
            jb = perm[i:i + o["batch"]]
            opt.zero_grad(set_to_none=True)
            for k in range(0, len(jb), o["micro_batch"]):  # gradient accumulation, same mean loss as the whole batch
                j = jb[k:k + o["micro_batch"]]
                with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
                    _, loss, ld = policy(gather(train_w.obs[j]), None, acts[train_w.act[j]])
                (loss * len(j) / len(jb)).backward()
            opt.step()
            updates += 1
            loss_sum += ld["offset_loss"]
            n += 1
        row = dict(epoch=epoch, updates=updates, train_offset_loss=loss_sum / n)
        if epoch % r["eval_every"] == 0:
            policy.eval()
            vl, vn = 0.0, 0
            with torch.no_grad():
                for i in range(0, len(valid_w), 256):
                    j = torch.arange(i, min(i + 256, len(valid_w)), device=device)
                    with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
                        _, _, ld = policy(gather(valid_w.obs[j]), None, acts[valid_w.act[j]])
                    vl += ld["offset_loss"]
                    vn += 1
            row["valid_offset_loss"] = vl / vn
            ev = evaluate(policy, model, p, seeds(r["monitor_seed"], r["monitor_episodes"]), r["n_env"], device, bf16)
            row.update({f"monitor_{k}": v for k, v in ev.items() if k != "cases"})
            if ev["mean_entered"] > best:
                best, best_epoch = ev["mean_entered"], epoch
                torch.save(dict(model=policy.state_dict(), epoch=epoch), out / "best.pt")
            torch.save(dict(model=policy.state_dict(), epoch=epoch), out / "last.pt")
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    policy.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True)["model"], strict=True)
    final = evaluate(policy, model, p, seeds(r["final_seed"], r["final_episodes"]), r["n_env"], device, bf16)
    result = dict(best_monitor_mean_entered=best, best_epoch=best_epoch, final=final)
    save_json(out / "complete.json", result)
    print(json.dumps(dict(best_monitor_mean_entered=best, best_epoch=best_epoch,
                          final_mean_entered=final["mean_entered"])), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["cache", "train", "eval"])
    ap.add_argument("--recipe", default="configs/bc/two_cube.yaml")
    ap.add_argument("--out", type=Path, help="train: fresh run directory; eval: result JSON")
    ap.add_argument("--action-vq", type=Path, help="train: load this fitted action VQ-VAE instead of fitting one")
    ap.add_argument("--policy", type=Path, help="eval: policy checkpoint (best.pt of a run)")
    ap.add_argument("--seed", type=int, default=20000, help="eval: seed of the first episode")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--torch-seed", type=int, help="eval: seed of VQ-BeT's code sampling (default: unseeded)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    r = load_recipe(a.recipe)
    use_patch_policy()
    if a.mode == "cache":
        build_cache(r, a.device)
        return
    if a.mode == "train":
        train(r, fresh_dir(a.out), a.device, a.action_vq)
        return
    if r["sdpa"]:
        use_sdpa()
    model = load_world_model(r["encoder"], a.device)
    args = load_recipe(Path(r["encoder"]) / "recipe.yaml")["args"]
    policy = make_vqbet(r["policy"], args["slot_dim"], args["num_slots"], a.device)
    policy.load_state_dict(torch.load(a.policy, map_location=a.device, weights_only=True)["model"], strict=True)
    policy.vqvae_is_fit = True
    if a.torch_seed is not None:
        torch.manual_seed(a.torch_seed)
    result = evaluate(policy, model, r["policy"], seeds(a.seed, a.episodes), r["n_env"], a.device, r["bf16"])
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}))
    if a.out:
        save_json(a.out, dict(result, policy=str(a.policy), seed=a.seed))


if __name__ == "__main__":
    main()
