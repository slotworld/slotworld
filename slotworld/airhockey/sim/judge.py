"""The simulator judge: two policies play each other in the MuJoCo Warp table, seen through the real camera's look.

    python -m airhockey.sim.judge --a <policy.pt> --b <policy.pt> --games 200 \
        --look checkpoints/airhockey/sim/look.pt --out output/airhockey/judge

A judge that is neither policy's training world: MuJoCo Warp physics (airhockey/sim/env.py, validation starts, seed
2026, puck speed capped at 0.95 m/s), every frame drawn as the camera crop (airhockey/sim/look.py) and quantized to uint8 as
camera frames are. A latent policy (trained in SlotWorld, airhockey/train_ppo.py) encodes the crops with the frozen
SlotWorld encoder and reads its ten-frame latent window normalized by the puck probe's statistics, the player
identity, the centre and possession timers from the env. A rally's start history is the puck moved back along its
start velocity, the mallets still. A state policy (trained in this simulator, airhockey/sim/train_ppo.py) reads the
env's state observation. Both policies must share the rule settings in SETTINGS.

Protocol: the first rally of each row, mean actions, decisions every `repeat` frames, A on the left in even rows.
margin (for A) = (2 (A goals - B goals) - (A faults - B faults) / 3) / games, written as a JSON to --out.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from airhockey.heads import TemporalPuckHead
from airhockey.ppo import ActorCritic, to_table
from airhockey.sim.env import SimEnv
from airhockey.sim.look import CameraLook
from airhockey.world import add_paths, load_head, load_world_model

HISTORY = 10
SETTINGS = ("possession_obs", "possession_s", "speed_scale", "stuck_s", "centre_band", "approach_own_half", "repeat")
KEYS = ("win", "loss", "own_fault", "centre_stall", "timeout", "unknown")


class RenderView:
    """A latent policy's ten-frame window of the rendered crops, encoded by the frozen SlotWorld model."""

    def __init__(self, model, head, n, dev):
        self.model, self.head = model, head
        self.buffer = torch.zeros(n, HISTORY, 4, 256, device=dev)

    def encode(self, crops):
        """uint8 crops [k, 72, 128, 3] -> slots [k, 4, 256]."""
        out = []
        for part in crops.split(256):
            video = part.permute(0, 3, 1, 2).float()[:, None] / 255
            perceived = self.model._perceive(self.model._encode(video))
            slots = perceived[0] if isinstance(perceived, (tuple, list)) else perceived
            out.append(self.model._apply_slot_norm(slots)[:, 0].float())
        return torch.cat(out)

    def push(self, crops, rows):
        new = self.encode(crops)
        self.buffer[rows] = torch.cat([self.buffer[rows, 1:], new[:, None]], 1)

    def fill(self, crops, rows):
        """crops [k * 10, ...]: the ten-frame start histories of `rows`."""
        self.buffer[rows] = self.encode(crops).reshape(len(rows), HISTORY, 4, 256)

    def frames(self):
        mean = self.head.slot_mean.reshape(1, 1, -1)
        std = self.head.slot_std.reshape(1, 1, -1).clamp_min(1e-3)
        return (self.buffer.flatten(2) - mean) / std


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True, help="policy file")
    ap.add_argument("--b", type=Path, required=True, help="policy file")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--look", type=Path, default=Path("checkpoints/airhockey/sim/look.pt"),
                    help="the camera look (airhockey/sim/build_look.py)")
    ap.add_argument("--out", type=Path, required=True)
    add_paths(ap)
    args = ap.parse_args()
    dev, n = torch.device("cuda"), args.games
    rows = torch.arange(n, device=dev)

    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
    blob_a, blob_b = load(args.a), load(args.b)
    for path, blob in ((args.a, blob_a), (args.b, blob_b)):
        if blob["obs"] not in ("latents", "states"):
            raise SystemExit(f"{path}: unknown observation {blob['obs']}")
    cfg = blob_a["cfg"]
    for k in SETTINGS:
        if blob_b["cfg"].get(k) != cfg.get(k):
            raise SystemExit(f"policies differ in {k}: {cfg.get(k)} vs {blob_b['cfg'].get(k)}")
    if "latents" in (blob_a["obs"], blob_b["obs"]):
        model = load_world_model(args.world_dir, dev)
        head = load_head(TemporalPuckHead, args.puck_head, dev)
    look = CameraLook(args.look, dev)
    args.out.mkdir(parents=True, exist_ok=True)

    env = SimEnv(args.slot_cache, n, args.seed, split="val", possession_s=float(cfg.get("possession_s", 15.0)),
                 gamma=cfg["gamma"], speed_scale=cfg.get("speed_scale", 1.0),
                 centre_band=float(cfg.get("centre_band", 0.15)), approach_own_half=cfg.get("approach_own_half", False),
                 stuck_s=float(cfg.get("stuck_s", 0.0)), puck_speed_cap=0.95)

    def crops(puck, mallets):
        frames = torch.cat([look.render_metres(puck[i:i + 1024], mallets[i:i + 1024]) for i in range(0, len(puck), 1024)])
        return (frames * 255).round().to(torch.uint8).permute(0, 2, 3, 1)                       # [k, 72, 128, 3]

    def make_player(path, blob, side):
        c = blob["cfg"]
        dim = blob["model"]["actor.body.0.weight"].shape[1]
        net = ActorCritic.from_policy(blob, dev)
        p = dict(net=net, mirror=bool(blob.get("mirror_actions")), side=side, dim=dim, obs=blob["obs"],
                 name=f"{path.parent.parent.name}/{path.name}", env_steps=blob.get("env_steps"), view=None)
        if blob["obs"] == "latents":
            p.update(past=4 * 256 * int(c.get("past_frames", 9)), view=RenderView(model, head, n, dev))
        return p

    def inputs(p):
        if p["view"] is None:                  # a state policy: the env's state observation
            return env.observe()["vector"][p["side"], rows]
        frames = p["view"].frames()
        side = p["side"]
        identity = torch.stack([side == 0, side == 1], -1).float()
        timer = env.rule_timer() * (1 - 2 * side.float())
        past = frames[:, :-1].flatten(1)[:, -p["past"]:] if p["past"] else frames[:, :0, 0]
        return torch.cat([frames[:, -1], identity, timer[:, None], env.possession()[side, rows][:, None],
                          past.to(torch.bfloat16).float()], -1)

    def observe(reset):
        puck, mallets = env.qpos[:, :2], env.qpos[:, 2:6].reshape(-1, 2, 2)
        keep = (~reset).nonzero()[:, 0]
        if len(keep):
            c = crops(puck[keep], mallets[keep])
            for v in views:
                v.push(c, keep)
        idx = reset.nonzero()[:, 0]
        if len(idx):
            vel = env.qvel[idx, :2]
            k = torch.arange(HISTORY - 1, -1, -1, device=dev, dtype=torch.float32)
            p = puck[idx, None] - vel[:, None] * (k[None, :, None] / 60)
            p = torch.maximum(torch.minimum(p, env.puck_hi), env.puck_lo)
            m = mallets[idx, None].expand(-1, HISTORY, -1, -1)
            c = crops(p.flatten(0, 1), m.flatten(0, 1))
            for v in views:
                v.fill(c, idx)

    repeat = int(cfg.get("repeat", 1))
    side_a = rows % 2
    started = time.time()
    a = make_player(args.a, blob_a, side_a)
    b = make_player(args.b, blob_b, 1 - side_a)
    views = [p["view"] for p in (a, b) if p["view"] is not None]
    with torch.no_grad():
        reset = torch.ones(n, dtype=torch.bool, device=dev)
        res = env.step(torch.zeros(n, 2, 2, device=dev), reset)
        observe(reset)
        pending = res["is_last"]
        counted = torch.zeros(n, dtype=torch.bool, device=dev)
        totals = {who: {k: 0.0 for k in KEYS} for who in "ab"}
        length = torch.zeros(n, device=dev)
        for frame in range(1201):
            if frame % repeat == 0:
                act_a = to_table(a["net"].dist(inputs(a)).mean, side_a, a["mirror"])
                act_b = to_table(b["net"].dist(inputs(b)).mean, 1 - side_a, b["mirror"])
            actions = torch.zeros(n, 2, 2, device=dev)
            actions[rows, side_a], actions[rows, 1 - side_a] = act_a, act_b
            reset = pending
            res = env.step(actions, reset)
            observe(reset)
            pending = res["is_last"]
            ended = res["is_last"] & ~counted
            for who, side in (("a", side_a), ("b", 1 - side_a)):
                for k in KEYS:
                    totals[who][k] += float(res["events"][k][side, rows][ended].sum())
            length[ended] = frame + 1
            counted |= ended
            if frame % 30 == 29 and bool(counted.all()):
                break
    env.check()
    games = int(counted.sum())
    ta, tb = totals["a"], totals["b"]
    margin = (2 * (ta["win"] - tb["win"]) - (ta["own_fault"] - tb["own_fault"]) / 3) / max(1, games)
    out = dict(judge="simulator", look=str(args.look), a=a["name"], a_obs=a["obs"], a_env_steps=a["env_steps"],
               b=b["name"], b_obs=b["obs"], b_env_steps=b["env_steps"],
               games=games, seconds=round(time.time() - started, 1), a_goals=ta["win"], b_goals=tb["win"],
               a_faults=ta["own_fault"], b_faults=tb["own_fault"], timeouts=ta["timeout"],
               centre_stalls=ta["centre_stall"], unknown=ta["unknown"],
               mean_length=float(length[counted].mean()) if games else None, margin_a=margin,
               a_events=ta, b_events=tb)
    stem = lambda path: f"{path.parent.parent.name}_{path.stem}"
    (args.out / f"{stem(args.a)}__vs__{stem(args.b)}__in_simulator.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[simulator judge] {a['name']} vs {b['name']}: A {ta['win']:.0f} goals {ta['own_fault']:.0f} faults "
          f"| B {tb['win']:.0f} {tb['own_fault']:.0f} | timeouts {ta['timeout']:.0f}, stalls {ta['centre_stall']:.0f} "
          f"of {games} | margin A {margin:+.3f} ({out['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
