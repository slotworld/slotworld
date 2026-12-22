"""BlockPush behavior cloning: evaluation of the trained VQ-BeT policy on frozen SlotWorld slots.

Patch Policy's BlockPush recipe: two camera views, each encoded into 5 slots x 256 by a SlotWorld model trained on the
BlockPush demonstrations (10 tokens per frame), a 3-frame history and one action per step. The score is the mean number
of blocks pushed into their targets (out of 2) over episodes seeded seed, seed+1, ...

    python -m bc.blockpush --recipe configs/bc/blockpush.yaml --policy checkpoints/bc/blockpush_policy.pt --seed 20000
"""
import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch

from bc.common import encode_slots, load_recipe, load_world_model, make_vqbet, save_json, use_patch_policy


class SeededBlockPush:
    """Patch Policy's multimodal BlockPush task with both camera views.

    Its reset draws the block and target layout from the environment's seeded generator and also flips a side with
    numpy's global generator; seeding both makes an episode a function of its seed. (The paper's evaluation seeded
    only the environment's generator, so its layouts are not exactly reproducible.)"""

    def __init__(self):
        from envs.block_pushing.block_pushing_multimodal import BlockPushMultimodalMultiview
        self.env = BlockPushMultimodalMultiview(view_idx=None)

    def seed(self, s):
        np.random.seed(int(s))
        self.env.seed(int(s))
    def reset(self): return self.env.reset()
    def step(self, a): return self.env.step(a)
    def close(self): self.env.close()
    def __getattr__(self, n): return getattr(self.env, n)


def encode_views(model, x):
    """(N, V, 3, H, W) frames in [0, 1] -> (N, V * num_slots, slot_dim): each view encoded on its own (bf16)."""
    n, v = x.shape[:2]
    z = encode_slots(model, x.flatten(0, 1), bf16=True)
    return z.reshape(n, v * z.shape[1], -1)


@torch.no_grad()
def evaluate(policy, model, p, seeds, n_env, device):
    from envs.venv import SubprocVectorEnv
    policy.eval()
    envs = SubprocVectorEnv([SeededBlockPush for _ in range(n_env)])
    rows = []
    try:
        for b in range(0, len(seeds), n_env):
            ss = seeds[b:b + n_env]
            envs.seed(ss + [ss[-1]] * (n_env - len(ss)))
            obs = envs.reset()
            history, done = deque(maxlen=p["history"]), np.zeros(n_env, bool)
            for _ in range(300):
                history.append(encode_views(model, torch.as_tensor(obs, dtype=torch.float32, device=device)))
                action = policy(torch.stack(list(history), 1), None, None)[0][:, -1, 0].cpu().numpy()
                obs, _, d, info = envs.step(action)
                done |= np.asarray(d)
                if done.all():
                    break
            rows += [dict(seed=s, entered=int(info[i]["entered"]), moved=int(info[i]["moved"]))
                     for i, s in enumerate(ss)]
            print(json.dumps(dict(done=len(rows), mean_entered=float(np.mean([r["entered"] for r in rows])))),
                  flush=True)
    finally:
        envs.close()
    entered = np.array([r["entered"] for r in rows])
    return dict(mean_entered=float(entered.mean()), both_rate=float((entered == 2).mean()),
                mean_moved=float(np.mean([r["moved"] for r in rows])), cases=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", default="configs/bc/blockpush.yaml")
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20000, help="seed of the first episode")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--torch-seed", type=int, help="seed of VQ-BeT's code sampling (default: unseeded)")
    ap.add_argument("--out", type=Path, help="result JSON")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    r = load_recipe(a.recipe)
    use_patch_policy()
    model = load_world_model(r["encoder"], a.device)
    args = load_recipe(Path(r["encoder"]) / "recipe.yaml")["args"]
    policy = make_vqbet(r["policy"], args["slot_dim"], args["num_slots"], "cpu")
    policy.load_state_dict(torch.load(a.policy, map_location="cpu", weights_only=False)["model"], strict=True)
    policy.vqvae_is_fit = True
    policy.to(a.device)
    if a.torch_seed is not None:
        torch.manual_seed(a.torch_seed)
    result = evaluate(policy, model, r["policy"], list(range(a.seed, a.seed + a.episodes)), r["n_env"], a.device)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}))
    if a.out:
        save_json(a.out, dict(result, policy=str(a.policy), seed=a.seed))


if __name__ == "__main__":
    main()
