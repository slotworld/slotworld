"""Head-to-head match of two policies inside the frozen SlotWorld model, judged with the unshaped reward.

    python -m airhockey.judge --a <policy A .pt> --b <policy B .pt> --games 200 --out <dir>
    python -m airhockey.judge --a planner --b <policy B .pt> --games 50 --out <dir>

Both policies play the first rally of each of `games` validation starts (the same starts for every match, seed 2026),
with their mean actions and a decision every `repeat` frames; A plays the left mallet in even rows and the right one
in odd rows. A SlotWorld policy reads the judge's latents directly. A state policy (the simulator-trained policy of
airhockey/sim) reads the probes' readings of the judge's latents, the "states" observation of airhockey/env.py. The
real-time planner (airhockey/planner.py) starts each search from the judge's state and acts one decision later.

Reported for A: the margin (A's reward minus B's per game; a goal is +-1 to both, so it counts 2), its 95% interval
from the per-game outcomes, the win rate (share of decided games won by A: A's goals and B's vanished pucks; faults
do not decide a game) and the tie rate (share of games not decided).
"""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from airhockey.env import SelfPlayEnv
from airhockey.planner import Planner
from airhockey.ppo import ActorCritic, to_table
from airhockey.rules import EVENTS, margin
from airhockey.world import SlotData, add_paths, load_world

# Settings of the game that both policies must have been trained with.
SETTINGS = dict(possession_obs=False, possession_s=15.0, speed_scale=1.0, stuck_s=0.0, centre_band=0.15, repeat=1)


def load_player(path, side, dev):
    if str(path) == "planner":
        return dict(side=side, cfg={}, env_steps=None, name="planner", kind="planner")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = blob["cfg"]
    net = ActorCritic.from_policy(blob, dev)
    dim = blob["model"]["actor.body.0.weight"].shape[1]
    player = dict(net=net, side=side, mirror=bool(blob.get("mirror_actions")), cfg=cfg, env_steps=blob.get("env_steps"),
                  name=f"{path.parent.parent.name}/{path.name}", kind=blob["obs"], past=0, dim=dim)
    if blob["obs"] == "latents":
        player["past"] = 4 * 256 * int(cfg.get("past_frames", 9))
        if dim != 4 * 256 + 3 + int(bool(cfg.get("possession_obs"))) + player["past"]:
            raise SystemExit(f"{path}: not a SlotWorld latent policy ({dim} inputs)")
    elif blob["obs"] != "states":
        raise SystemExit(f"{path}: unknown observation {blob['obs']}")
    return player


def interval95(r):
    """95% interval of the mean margin: each game contributes +-2 (goal), +-1/3 (fault), +-1 (vanish) or 0."""
    n, a, b = r["games"], r["a_events"], r["b_events"]
    sq = (4 * (a["win"] + a["loss"]) + (a["own_fault"] + b["own_fault"]) / 9 + a["own_vanish"] + b["own_vanish"]) / n
    return 1.96 * math.sqrt(max(sq - r["margin_a"] ** 2, 0.0) / n)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, required=True, help="policy file, or planner")
    parser.add_argument("--b", type=Path, required=True, help="policy file")
    parser.add_argument("--avoid", type=float, default=0.0,
                        help="planner: weight of the distance to its own goal (0 = none, as on the real table)")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, required=True, help="directory for the result JSON")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32",
                        help="world-model dynamics (the paper's matches ran in fp32)")
    add_paths(parser)
    args = parser.parse_args()
    dev, n = torch.device("cuda"), args.games
    rows = torch.arange(n, device=dev)
    side_a = rows % 2
    a, b = load_player(args.a, side_a, dev), load_player(args.b, 1 - side_a, dev)
    for key in SETTINGS:
        if key in a["cfg"] and key in b["cfg"] and a["cfg"][key] != b["cfg"][key]:
            raise SystemExit(f"the policies were trained with different {key}: {a['cfg'][key]} vs {b['cfg'][key]}")
    cfg = {k: (a["cfg"] or b["cfg"]).get(k, v) for k, v in SETTINGS.items()}
    world = load_world(args, "cuda", args.precision)
    val = SlotData("val", "cuda", args.slot_cache, world["world_sha"])
    env = SelfPlayEnv(world, val, n, args.seed, speed_scale=cfg["speed_scale"], possession_s=cfg["possession_s"],
                      stuck_s=cfg["stuck_s"], centre_band=cfg["centre_band"], states=True, graph=False)
    if a["kind"] == "planner":
        a["planner"] = Planner(env, world, avoid=args.avoid, repeat=int(cfg["repeat"]), seed=args.seed + 17)
        a["name"] += f"_avoid{args.avoid:g}"

    def act(p, o):
        if p["kind"] == "planner":
            return p["planner"].act(p["side"])
        if p["kind"] == "states":         # 35 probe readings and the possession timer, as many as it reads
            x = o["states"][p["side"], rows][:, :p["dim"]]
        else:
            x = torch.cat([o["vector"][p["side"], rows],
                           o["slot_past"][:, -p["past"]:].to(torch.bfloat16).float()], -1)
        return to_table(p["net"].dist(x).mean, p["side"], p["mirror"])

    repeat = int(cfg["repeat"])
    started = time.time()
    totals = {who: {k: 0.0 for k in EVENTS} for who in "ab"}
    with torch.no_grad():
        res = env.step(torch.zeros(n, 2, 2, device=dev), torch.ones(n, dtype=torch.bool, device=dev))
        o, pending = res["obs"], res["is_last"]
        counted = torch.zeros(n, dtype=torch.bool, device=dev)
        length = torch.zeros(n, device=dev)
        for frame in range(1201):
            if frame % repeat == 0:
                act_a, act_b = act(a, o), act(b, o)
            actions = torch.zeros(n, 2, 2, device=dev)
            actions[rows, side_a], actions[rows, 1 - side_a] = act_a, act_b
            res = env.step(actions, pending)
            o, pending = res["obs"], res["is_last"]
            ended = res["is_last"] & ~counted
            for who, side in (("a", side_a), ("b", 1 - side_a)):
                for k in EVENTS:
                    totals[who][k] += float(res["events"][k][side, rows][ended].sum())
            length[ended] = frame + 1
            counted |= ended
            if counted.all():
                break
    env.check()
    games = int(counted.sum())
    ta, tb = totals["a"], totals["b"]
    decided = ta["win"] + tb["win"] + ta["own_vanish"] + tb["own_vanish"]
    out = dict(judge="slotworld", a=a["name"], a_env_steps=a["env_steps"], b=b["name"], b_env_steps=b["env_steps"],
               games=games, seconds=round(time.time() - started, 1), a_goals=ta["win"], b_goals=tb["win"],
               a_faults=ta["own_fault"], b_faults=tb["own_fault"], a_vanish=ta["own_vanish"], b_vanish=tb["own_vanish"],
               timeouts=ta["timeout"], centre_stalls=ta["centre_stall"],
               mean_length=float(length[counted].mean()) if games else None, margin_a=margin(ta, tb, games),
               win_rate_a=(ta["win"] + tb["own_vanish"]) / decided if decided else None,
               tie_rate=1 - decided / max(1, games), a_events=ta, b_events=tb)
    out["interval95"] = interval95(out)
    if a["kind"] == "planner":
        out["plan_ms"] = sorted(a["planner"].plan_ms)[len(a["planner"].plan_ms) // 2]
    args.out.mkdir(parents=True, exist_ok=True)
    stem = lambda p: p["name"].removesuffix(".pt").replace("/", "_")
    path = args.out / f"{stem(a)}__vs__{stem(b)}__in_slotworld.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[slotworld judge] {a['name']} vs {b['name']}: A {ta['win']:.0f} goals {ta['own_fault']:.0f} faults "
          f"{ta['own_vanish']:.0f} vanishes | B {tb['win']:.0f} {tb['own_fault']:.0f} {tb['own_vanish']:.0f} | "
          f"timeouts {ta['timeout']:.0f}, stalls {ta['centre_stall']:.0f} of {games} | margin A {out['margin_a']:+.3f} "
          f"+- {out['interval95']:.3f} ({out['seconds']} s)"
          + (f" | search {out['plan_ms']:.1f} ms (median)" if "plan_ms" in out else ""), flush=True)


if __name__ == "__main__":
    main()
