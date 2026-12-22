"""PPO self-play inside the frozen SlotWorld air hockey model.

    python -m airhockey.train_ppo --recipe configs/airhockey/ppo_slotworld.yaml --seed 0 --max-steps 32e6 \
        --save-steps 491520 983040 1966080 4030464 7962624 16023552 32047104 --out output/airhockey/ppo_s0

Each iteration plays `rollout` decisions in each of `envs` rallies (airhockey/env.py), every decision held for `repeat`
frames, then runs the PPO update. The policy reads the latents of the newest frame and `past_frames` frames before it,
its player identity and the two referee timers. In every rally one side is the learner; the other is the live policy
too (p_live; both sides are trained on) or a snapshot of an earlier actor (p_pool). Rewards are the game's
(airhockey/rules.py) plus the two shaping terms, annealed on a schedule clock of env steps / schedule_steps_per_minute.

Outputs in --out: config.json, metrics.jsonl (one row per iteration), eval.jsonl (before training and at the end:
100 validation rallies against a player who stands still and one who moves at random), policies/policy_<steps>M.pt
(at the first iteration at or past each --save-steps, and at the end). "minutes" is the training clock: evaluation and
the one-time compilation before the first iteration are not counted.
"""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from airhockey.env import SelfPlayEnv
from airhockey.ppo import ActorCritic, OpponentBank, ReturnScale, gae, make_optimizer, ppo_update
from airhockey.rules import EVENTS
from airhockey.world import SlotData, add_paths, load_world

LIVE, SNAPSHOT = 0, 1
KINDS = ("live", "snapshot")


def policy_inputs(obs, past_cols):
    """[2, n, D]: each player's vector and the newest `past_cols` columns of the shared slot history, rounded to bf16
    as the rollout buffer stores them."""
    past = obs["slot_past"][:, -past_cols:]
    return torch.cat([obs["vector"], past.to(torch.bfloat16).float()[None].expand(2, -1, -1)], -1)


def make_env(world, data, cfg, count, seed, **kwargs):
    return SelfPlayEnv(world, data, count, seed, speed_scale=cfg["speed_scale"], possession_s=cfg["possession_s"],
                       stuck_s=cfg["stuck_s"], centre_band=cfg["centre_band"], **kwargs)


@torch.no_grad()
def evaluate(model, env, opponent, repeat, past_cols):
    """The first rally of each row of `env` (validation starts), mean actions, the policy on the left in even rows,
    against a player who stands still ("hold") or who picks a new random target every frame ("random")."""
    n, dev = env.n, env.device
    rows = torch.arange(n, device=dev)
    side = rows % 2
    res = env.step(torch.zeros(n, 2, 2, device=dev), torch.ones(n, dtype=torch.bool, device=dev))
    obs, pending = res["obs"], res["is_last"]
    counted = torch.zeros(n, dtype=torch.bool, device=dev)
    totals = {k: 0.0 for k in EVENTS}
    length = torch.zeros(n, device=dev)
    gen = torch.Generator(device=dev).manual_seed(2027)
    for frame in range(1201):
        if frame % repeat == 0:
            mine = model.dist(policy_inputs(obs, past_cols)[side, rows]).mean
        if opponent == "hold":
            theirs = env.hold_actions()[1 - side, rows]
        else:
            theirs = torch.rand(n, 2, device=dev, generator=gen) * 2 - 1
        actions = torch.zeros(n, 2, 2, device=dev)
        actions[rows, side], actions[rows, 1 - side] = mine, theirs
        res = env.step(actions, pending)
        obs, pending = res["obs"], res["is_last"]
        ended = res["is_last"] & ~counted
        for k in EVENTS:
            totals[k] += float(res["events"][k][side, rows][ended].sum())
        length[ended] = frame + 1
        counted |= ended
        if counted.all():
            break
    games = int(counted.sum())
    return dict(opponent=opponent, games=games, **totals, goal_difference_per_game=(totals["win"] - totals["loss"]) / max(1, games),
                mean_length=float(length[counted].mean()) if games else None)


def warm_up(model, inputs, obs, n_samples, minibatches, vec_dim, past_cols, cfg, nets):
    """One throwaway decision and PPO update on copies before the training clock starts, so that CUDA initialisation
    and the update's compilation are not timed. The CUDA RNG is restored afterwards."""
    dev = next(model.parameters()).device
    rng = torch.cuda.get_rng_state(dev)
    warm = copy.deepcopy(model)
    opt = make_optimizer(warm, cfg["lr"])
    with torch.no_grad():
        x = inputs(obs)
        d = warm.dist(x)
        d.log_prob(d.sample()).sum(-1)
        warm.value(x)
        for net in nets:
            net.dist(x[0, :max(1, x.shape[1] // max(1, len(nets)))]).sample()
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *shape: torch.randn(*shape, device=dev, generator=g)
    batch = dict(x=r(n_samples, vec_dim), action=r(n_samples, 2), logp=r(n_samples) - 2, adv=r(n_samples),
                 ret=r(n_samples), mean=r(n_samples, 2), std=torch.full((n_samples, 2), 0.5, device=dev),
                 value=r(n_samples), past=r(n_samples, past_cols).to(torch.bfloat16))
    ppo_update(warm, opt, batch, 1, -(-n_samples // minibatches), cfg["clip"], cfg["vf_coef"], cfg["ent_coef"],
               cfg["max_grad"], cfg["desired_kl"], (1e-5, cfg["lr_max"]), cfg["value_clip"])
    torch.cuda.synchronize(dev)
    torch.cuda.set_rng_state(rng, dev)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, default=Path("configs/airhockey/ppo_slotworld.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=float, required=True, help="stop at the first iteration at or past this")
    parser.add_argument("--save-steps", type=float, nargs="*", default=[],
                        help="save the policy at the first iteration at or past each of these env steps")
    parser.add_argument("--eval-games", type=int, default=100, help="validation rallies per opponent (0: none)")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16", help="world-model dynamics")
    add_paths(parser)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.recipe.read_text())
    (out / "config.json").write_text(json.dumps(dict(recipe=str(args.recipe), cfg=cfg, seed=args.seed,
                                                     max_steps=args.max_steps, save_steps=args.save_steps,
                                                     gpu=torch.cuda.get_device_name()), indent=1) + "\n")
    writer = ThreadPoolExecutor(1)              # policies are written in the background from CPU copies

    def save(obj, path):
        cpu = torch.utils._pytree.tree_map(lambda t: t.detach().cpu().clone() if torch.is_tensor(t) else t, obj)
        writer.submit(torch.save, cpu, path).add_done_callback(lambda f: f.result())

    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    world = load_world(args, "cuda", args.precision)
    mapping = world["mapping"]
    val = SlotData("val", "cuda", args.slot_cache, world["world_sha"])
    n, T, repeat, gamma = int(cfg["envs"]), int(cfg["rollout"]), int(cfg["repeat"]), float(cfg["gamma"])
    env = make_env(world, world["train"], cfg, n, args.seed, gamma=gamma, approach_own_half=cfg["approach_own_half"])
    past_cols = 4 * 256 * int(cfg["past_frames"])
    obs_dim = env.observe()["vector"].shape[-1] + past_cols
    net_args = (obs_dim, cfg["hidden"], cfg["layers"], cfg["critic_hidden"], cfg["init_std"], cfg["min_std"],
                cfg["max_std"])
    model = ActorCritic(*net_args).to(dev)
    optimizer = make_optimizer(model, cfg["lr"])
    scale = ReturnScale((2, n), gamma ** repeat, dev)
    pool = []                                   # actor snapshots (state dicts on the GPU)
    slots = []                                  # snapshot nets currently in play
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    rows = torch.arange(n, device=dev)
    mode = torch.full((n,), LIVE, dtype=torch.long, device=dev)
    learner = torch.zeros(n, dtype=torch.long, device=dev)

    def resample(mask):
        """New opponent kind and learner side for the `mask` rows (every row draws; no host read of the mask)."""
        u = torch.rand(n, device=dev, generator=gen)
        p_pool = cfg["p_pool"] if slots else 0.0                    # until the pool exists, its share plays live
        p_live = cfg["p_live"] + (cfg["p_pool"] - p_pool)
        mode.copy_(torch.where(mask, torch.where(u < p_live, LIVE, SNAPSHOT), mode))
        learner.copy_(torch.where(mask, torch.randint(2, (n,), device=dev, generator=gen), learner))

    def live_mask():
        """[2, n]: the players whose decisions are trained on (both in live rallies, the learner otherwise)."""
        both = mode == LIVE
        return torch.stack([both | (learner == 0), both | (learner == 1)])

    res = env.step(torch.zeros(n, 2, 2, device=dev), torch.ones(n, dtype=torch.bool, device=dev))
    obs, pending = res["obs"], res["is_last"]
    resample(torch.ones(n, dtype=torch.bool, device=dev))
    D = obs["vector"].shape[-1]
    buf = dict(vec=torch.zeros(T, 2, n, D, device=dev), action=torch.zeros(T, 2, n, 2, device=dev),
               logp=torch.zeros(T, 2, n, device=dev), value=torch.zeros(T, 2, n, device=dev),
               reward=torch.zeros(T, 2, n, device=dev), done=torch.zeros(T, 2, n, dtype=torch.bool, device=dev),
               terminal=torch.zeros(T, 2, n, dtype=torch.bool, device=dev),
               valid=torch.zeros(T, 2, n, dtype=torch.bool, device=dev), live=torch.zeros(T, 2, n, dtype=torch.bool, device=dev),
               final_value=torch.zeros(T, 2, n, device=dev), has_final=torch.zeros(T, 2, n, dtype=torch.bool, device=dev),
               mean=torch.zeros(T, 2, n, 2, device=dev), std=torch.zeros(T, 2, n, 2, device=dev),
               past=torch.zeros(T, n, past_cols, dtype=torch.bfloat16, device=dev))
    inputs = lambda o: policy_inputs(o, past_cols)
    bank = OpponentBank(n, dev)
    slot_nets = [ActorCritic(*net_args).to(dev).eval() for _ in range(int(cfg["opponent_slots"]))]
    warm_up(model, inputs, obs, int(0.68 * 2 * n * T), int(cfg["minibatches"]), D, past_cols, cfg, slot_nets)

    started = time.time()
    env_steps, iteration = 0, 0
    (out / "policies").mkdir(exist_ok=True)
    pending_saves = sorted(args.save_steps)

    def save_policy(tag):
        minutes = (time.time() - started) / 60
        save(dict(model=model.state_dict(), obs="latents", cfg=cfg, env_steps=env_steps, mirror_actions=False,
                  minutes=minutes, tag=tag, action_map={k: v.tolist() for k, v in mapping.state_dict().items()}),
             out / "policies" / f"policy_{env_steps / 1e6:07.2f}M.pt")
        print(f"[save {minutes:6.2f} min, {env_steps / 1e6:7.2f}M steps] {tag}", flush=True)

    def run_eval(tag):
        nonlocal started
        if not args.eval_games:
            return
        t0 = time.time()
        model.eval()
        record = dict(iteration=iteration, env_steps=env_steps, minutes=(t0 - started) / 60, tag=tag, evaluation=[
            evaluate(model, make_env(world, val, cfg, args.eval_games, 2026), opp, repeat, past_cols)
            for opp in ("hold", "random")])
        model.train()
        with (out / "eval.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        started += time.time() - t0             # evaluation is off the training clock
        print(f"[eval {record['minutes']:6.2f} min, {env_steps / 1e6:7.2f}M steps] " + " | ".join(
            f"vs {r['opponent']}: W/L {int(r['win'])}/{int(r['loss'])} of {r['games']} fault {int(r['own_fault'])} "
            f"vanish {int(r['own_vanish'])} stall {int(r['centre_stall'])}" for r in record["evaluation"]), flush=True)

    run_eval("start")
    while env_steps < args.max_steps:
        while pending_saves and env_steps >= pending_saves[0]:
            save_policy(f"save-steps {pending_saves.pop(0):.0f}")
        anneal = max(0.0, 1 - env_steps / cfg["schedule_steps_per_minute"] / cfg["shaping_anneal_minutes"])
        env.shaping, env.approach = cfg["shaping"] * anneal, cfg["approach"] * anneal
        t0 = time.time()
        kind_ends, kind_win, kind_loss = (torch.zeros(len(KINDS), device=dev) for _ in range(3))
        ev_sum = torch.zeros(len(EVENTS), device=dev)
        model.eval()
        with torch.no_grad():
            for t in range(T):
                resample(pending)
                live = live_mask()
                x = inputs(obs)
                d = model.dist(x)
                action = d.sample()
                buf["mean"][t], buf["std"][t] = d.mean, d.stddev
                buf["logp"][t] = d.log_prob(action).sum(-1)
                buf["value"][t] = model.value(x)
                buf["vec"][t] = obs["vector"]
                buf["past"][t] = obs["slot_past"][:, -past_cols:].to(torch.bfloat16)
                buf["action"][t] = action
                buf["valid"][t] = (~pending)[None].expand(2, -1)
                buf["live"][t] = live
                phys = action.permute(1, 0, 2).clone()                                  # [n, 2 players, 2]
                other = 1 - learner
                torch.rand(n, 2, device=dev, generator=gen)     # unused draw, kept: it fixes the opponent stream
                if slots:                       # row i plays snapshot net i mod len(slots) where its rally is one
                    phys[rows, other] = torch.where((mode == SNAPSHOT)[:, None], bank.sample(x, other), phys[rows, other])
                # The decision holds for `repeat` frames. A rally that ends inside them closes this decision; its
                # row restarts on the next frame and holds still until the next decision. Rewards are discounted
                # per frame within the decision.
                reward_acc = torch.zeros(2, n, device=dev)
                in_play, reset_now = ~pending, pending.clone()
                restarted = torch.zeros(n, dtype=torch.bool, device=dev)
                done_d = torch.zeros(n, dtype=torch.bool, device=dev)
                term_d = done_d.clone()
                vfinal = torch.zeros(2, n, device=dev)
                final_d = torch.zeros(n, dtype=torch.bool, device=dev)
                kind_of = torch.nn.functional.one_hot(mode, len(KINDS)).float()          # [n, kinds]
                lp = torch.where(mode == LIVE, 0, learner)                              # the learner's player
                for j in range(repeat):
                    acts = torch.where(restarted[:, None, None], env.hold_actions().permute(1, 0, 2), phys)
                    res = env.step(acts, reset_now)
                    reward_acc += (gamma ** j) * res["reward"] * in_play[None]
                    ended = res["is_last"] & in_play
                    done_d |= ended
                    term_d |= res["terminal"] & in_play
                    trunc = ended & ~res["terminal"]
                    if j < repeat - 1:      # on the last frame value[t + 1] / bootstrap is V(the same final obs)
                        vfinal = torch.where(trunc[None], model.value(inputs(res["obs"])), vfinal)
                        final_d |= trunc
                    ends = ended.float()
                    kind_ends += ends @ kind_of
                    kind_win += (res["events"]["win"][lp, rows] * ends) @ kind_of
                    kind_loss += (res["events"]["loss"][lp, rows] * ends) @ kind_of
                    ev_sum += torch.stack([(res["events"][k] * live * ended[None]).sum() for k in EVENTS])
                    restarted |= reset_now
                    in_play &= ~res["is_last"]
                    reset_now = res["is_last"].clone()
                    obs = res["obs"]
                    env_steps += n
                pending = reset_now
                buf["reward"][t] = scale(reward_acc, done_d[None].expand(2, -1), live & buf["valid"][t])
                buf["done"][t] = done_d[None].expand(2, -1)
                buf["terminal"][t] = term_d[None].expand(2, -1)
                buf["final_value"][t] = vfinal
                buf["has_final"][t] = final_d[None].expand(2, -1)
            bootstrap = model.value(inputs(obs))
        env.check()
        stats = {f"{kind}_{k}": float(v) for k, values in (("ends", kind_ends), ("win", kind_win), ("loss", kind_loss))
                 for kind, v in zip(KINDS, values.tolist())}
        ev_tot = dict(zip(EVENTS, ev_sum.tolist()))
        collect_s = time.time() - t0
        adv, ret = gae(buf["reward"], buf["value"], bootstrap, buf["done"], buf["terminal"], buf["valid"],
                       gamma ** repeat, cfg["lam"], buf["final_value"], buf["has_final"])
        use = buf["valid"] & buf["live"]
        idx = use.nonzero(as_tuple=False)                                              # (t, player, row)
        i0, i1, i2 = idx.unbind(-1)
        batch = dict(x=buf["vec"][i0, i1, i2], action=buf["action"][i0, i1, i2], logp=buf["logp"][i0, i1, i2],
                     adv=adv[i0, i1, i2], ret=ret[i0, i1, i2], mean=buf["mean"][i0, i1, i2],
                     std=buf["std"][i0, i1, i2], value=buf["value"][i0, i1, i2], past=buf["past"][i0, i2])
        model.train()
        t1 = time.time()
        minibatch = -(-int(use.sum()) // int(cfg["minibatches"]))
        upd = ppo_update(model, optimizer, batch, cfg["epochs"], minibatch, cfg["clip"], cfg["vf_coef"],
                         cfg["ent_coef"], cfg["max_grad"], cfg["desired_kl"], (1e-5, cfg["lr_max"]), cfg["value_clip"])
        update_s = time.time() - t1
        del batch
        iteration += 1
        # Opponent pool: snapshot the actor; keep `opponent_slots` nets drawn from the pool.
        if iteration % cfg["snapshot_every"] == 0:
            pool.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            if len(pool) > cfg["pool_size"]:
                pool.pop(int(torch.randint(len(pool) - 1, (1,), generator=torch.Generator().manual_seed(iteration))))
        if pool and (len(slots) < cfg["opponent_slots"] or iteration % cfg["slot_refresh_every"] == 0):
            net = (slot_nets[len(slots)] if len(slots) < cfg["opponent_slots"]
                   else slots[iteration // cfg["slot_refresh_every"] % len(slots)])
            net.load_state_dict(pool[int(torch.randint(len(pool), (1,), generator=torch.Generator().manual_seed(iteration * 7)))])
            if len(slots) < cfg["opponent_slots"]:
                slots.append(net)
            bank.load(slots)
        with torch.no_grad():
            explained = 1 - (ret[use] - buf["value"][use]).var() / ret[use].var().clamp_min(1e-8)
        elapsed = time.time() - started
        record = dict(iteration=iteration, env_steps=env_steps, minutes=elapsed / 60,
                      steps_per_s=n * T * repeat / (collect_s + update_s), collect_s=collect_s, update_s=update_s,
                      samples=int(use.sum()), std=model.log_std.exp().tolist(), explained_var=float(explained),
                      return_std=scale.var ** 0.5, pool=len(pool), shaping=env.shaping, approach=env.approach,
                      mallet_puck_m=float(-env.approach_phi.mean()), **upd, **stats,
                      **{f"ev_{k}": v for k, v in ev_tot.items()})
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        if iteration % 10 == 0:
            e = stats["snapshot_ends"]
            print(f"it {iteration:5d} {elapsed / 60:6.2f} min {env_steps / 1e6:7.2f}M steps {record['steps_per_s']:7.0f}/s "
                  f"collect {collect_s:.2f}s update {update_s:.2f}s | vs snapshots W/L "
                  f"{stats['snapshot_win'] / max(1, e):.2f}/{stats['snapshot_loss'] / max(1, e):.2f} ({int(e)}) | "
                  f"std {np.round(record['std'], 3).tolist()} kl {upd['approx_kl']:.4f} lr {upd['lr']:.1e} "
                  f"clip {upd['clipfrac']:.2f} ev {record['explained_var']:.2f}", flush=True)
    save_policy("final")
    run_eval("final")
    writer.shutdown(wait=True)
    (out / "stopped.json").write_text(json.dumps(dict(iteration=iteration, env_steps=env_steps,
                                                       minutes=(time.time() - started) / 60)) + "\n")


if __name__ == "__main__":
    main()
