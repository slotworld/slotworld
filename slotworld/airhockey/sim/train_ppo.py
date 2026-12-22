"""PPO self-play in the MuJoCo Warp table (the paper's simulator policy), the same algorithm as airhockey/train_ppo.py
on the true state, with the whole iteration in CUDA graphs.

    python -m airhockey.sim.train_ppo --recipe configs/airhockey/ppo_sim.yaml --seed 0 --max-steps 32e6 \
        --save-steps 491520 983040 1966080 4030464 7962624 16023552 32047104 --out output/airhockey/ppo_sim

Same as the SlotWorld trainer: rules, rewards and the state observation (airhockey/sim/env.py), opponents (p_live the
live policy, p_pool a snapshot of an earlier actor), decisions every `repeat` frames with per-frame discounting inside,
return scaling, GAE with timeout bootstraps, the clipped PPO loss with value clipping, per-minibatch advantage
normalization, gradient clipping, the adaptive learning rate, the snapshot pool, and the shaping anneal on the
env-step clock. The actor reads the 35 states and the possession timer, with actions mirrored for the right player.

How it is computed (no host round trips):
  * One decision is `repeat` + 1 captured torch graphs (decision start + the first frame's action mapping; each frame's
    rules + the next frame's mapping; the last frame's rules + buffer writes) around the captured physics graphs.
  * The return scale keeps its running mean/var/count on the device (float64).
  * The update is one captured graph per epoch: the valid samples are put first in a random order (argsort of random
    keys), cut into `minibatches` minibatches of ceil(valid / minibatches) and padded to a fixed size with a mask;
    every mean in the loss is a masked mean (the advantage std unbiased). The learning rate is a device tensor (Adam
    capturable=True) updated from the minibatch KL before each step.
  * The opponent nets always play fixed row groups (row i: net i mod opponent_slots); until the pool holds that many
    snapshots, the empty nets hold copies of the others.
MuJoCo Warp is not bit-reproducible run to run, so two runs with the same seed differ after a few iterations.

Outputs in --out: config.json, metrics.jsonl (one row per iteration), policies/policy_<steps>M.pt (at the first
iteration at or past each --save-steps, and at the end). "seconds" is the training clock (after the graphs are built).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import torch
import warp as wp
import yaml

from airhockey.ppo import ActorCritic, gae, to_table
from airhockey.rules import EVENTS
from airhockey.sim.env import STATE_DIM, SimEnv
from airhockey.sim.scene import params_json
from airhockey.world import SLOT_CACHE

LIVE, SNAPSHOT = 0, 1
KINDS = ("live", "snapshot")


class DeviceReturnScale:
    """airhockey.ppo.ReturnScale, updated in place (the captured graphs keep its tensors)."""

    def __init__(self, shape, gamma, device, clip=10.0):
        self.ret = torch.zeros(shape, device=device)
        self.gamma, self.clip = gamma, clip
        self.mean = torch.zeros((), dtype=torch.float64, device=device)
        self.var = torch.ones((), dtype=torch.float64, device=device)
        self.count = torch.full((), 1e-4, dtype=torch.float64, device=device)

    def __call__(self, reward, done, mask):
        self.ret.mul_(self.gamma).add_(reward)
        m = mask.double()
        c = m.sum()
        r = self.ret.double()
        mean_b = (r * m).sum() / c.clamp_min(1)
        var_b = ((r - mean_b) ** 2 * m).sum() / c.clamp_min(1)
        delta, total = mean_b - self.mean, self.count + c
        new_mean = self.mean + delta * c / total
        new_var = (self.var * self.count + var_b * c + delta ** 2 * self.count * c / total) / total
        has = c > 0
        self.mean.copy_(torch.where(has, new_mean, self.mean))
        self.var.copy_(torch.where(has, new_var, self.var))
        self.count.copy_(torch.where(has, total, self.count))
        self.ret.copy_(torch.where(done, torch.zeros_like(self.ret), self.ret))
        return (reward / torch.sqrt(self.var + 1e-8).float()).clamp(-self.clip, self.clip)

    def state(self):
        return [self.ret, self.mean, self.var, self.count]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, default=Path("configs/airhockey/ppo_sim.yaml"))
    parser.add_argument("--slot-cache", type=Path, default=SLOT_CACHE, help="rally starts and the mallet range")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=float, default=32e6, help="stop at the first iteration at or past this")
    parser.add_argument("--save-steps", type=float, nargs="*", default=[])
    parser.add_argument("--seconds", type=float, default=36000.0, help="training clock budget")
    args = parser.parse_args()
    t_setup = time.time()
    out = args.out.resolve()
    (out / "policies").mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.recipe.read_text())
    torch.manual_seed(args.seed)
    torch.distributions.Distribution.set_default_validate_args(False)    # no host reads in Normal()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    n, T = int(cfg["envs"]), int(cfg["rollout"])
    repeat, gamma = int(cfg["repeat"]), float(cfg["gamma"])
    M, epochs = int(cfg["minibatches"]), int(cfg["epochs"])
    env = SimEnv(args.slot_cache, n, args.seed, split="train", gamma=gamma, speed_scale=cfg["speed_scale"],
                 graph=False, approach_own_half=bool(cfg["approach_own_half"]), stuck_s=float(cfg["stuck_s"]),
                 possession_s=float(cfg["possession_s"]), centre_band=float(cfg["centre_band"]),
                 puck_speed_cap=float(cfg["puck_speed_cap"]), mallet_catchup=float(cfg["mallet_catchup"]))
    (out / "config.json").write_text(json.dumps(dict(recipe=str(args.recipe), ppo=cfg, seed=args.seed, world="mujoco_warp",
                                                     scene=params_json(env.p), max_steps=args.max_steps,
                                                     save_steps=args.save_steps, gpu=torch.cuda.get_device_name()),
                                                indent=1) + "\n")
    obs_dim = STATE_DIM + 1
    make_net = lambda: ActorCritic(obs_dim, cfg["hidden"], cfg["layers"], cfg["critic_hidden"], cfg["init_std"],
                                   cfg["min_std"], cfg["max_std"]).to(dev)
    model = make_net()
    params = list(model.parameters())
    lr_t = torch.tensor(float(cfg["lr"]), device=dev)
    optimizer = torch.optim.Adam(params, lr=lr_t, eps=1e-5, capturable=True)
    mirror = bool(cfg["mirror_actions"])
    scale = DeviceReturnScale((2, n), gamma ** repeat, dev)
    K = int(cfg["opponent_slots"])
    slot_nets = [make_net().eval() for _ in range(K)]
    for net in slot_nets:
        net.requires_grad_(False)
    slot_idx = [torch.arange(s, n, K, device=dev) for s in range(K)]
    pool, slot_src = [], []                       # snapshot state dicts; which pool entry each active slot holds
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    ugen = torch.Generator(device=dev).manual_seed(args.seed + 2)
    rows = torch.arange(n, device=dev)
    players = torch.arange(2, device=dev)
    mode = torch.full((n,), LIVE, dtype=torch.long, device=dev)
    learner = torch.zeros(n, dtype=torch.long, device=dev)
    p_pool = torch.zeros((), device=dev)          # cfg p_pool once the pool has snapshots
    writer = ThreadPoolExecutor(1)
    action_map = {k: v.tolist() for k, v in env.mapping.state_dict().items()}

    def save(tag, seconds, env_steps):
        blob = dict(model={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}, obs="states",
                    cfg=cfg, env_steps=env_steps, mirror_actions=mirror, seconds=seconds, tag=tag,
                    action_map=action_map, world="mujoco_warp")
        writer.submit(torch.save, blob, out / "policies" / f"policy_{env_steps / 1e6:07.2f}M.pt").add_done_callback(
            lambda f: f.result())
        print(f"[save {seconds:6.2f} s, {env_steps / 1e6:7.2f}M steps] {tag}", flush=True)

    # -- persistent rollout state ----------------------------------------------------------------
    res = env.step(torch.zeros(n, 2, 2, device=dev), torch.ones(n, dtype=torch.bool, device=dev))
    obs = res["obs"]["vector"].clone()
    pending = res["is_last"].clone()
    D = obs.shape[-1]
    zb = lambda *s: torch.zeros(*s, dtype=torch.bool, device=dev)
    buf = dict(vec=torch.zeros(T, 2, n, D, device=dev), action=torch.zeros(T, 2, n, 2, device=dev),
               logp=torch.zeros(T, 2, n, device=dev), value=torch.zeros(T, 2, n, device=dev),
               reward=torch.zeros(T, 2, n, device=dev), done=zb(T, 2, n), terminal=zb(T, 2, n), valid=zb(T, 2, n),
               live=zb(T, 2, n), final_value=torch.zeros(T, 2, n, device=dev), has_final=zb(T, 2, n),
               mean=torch.zeros(T, 2, n, 2, device=dev), std=torch.zeros(T, 2, n, 2, device=dev))
    bootstrap = torch.zeros(2, n, device=dev)
    phys = torch.zeros(n, 2, 2, device=dev)
    reward_acc = torch.zeros(2, n, device=dev)
    in_play, reset_now, restarted, done_d, term_d = zb(n), zb(n), zb(n), zb(n), zb(n)
    vfinal = torch.zeros(2, n, device=dev)
    kind_of = torch.zeros(n, len(KINDS), device=dev)
    lp = torch.zeros(n, dtype=torch.long, device=dev)
    stats = dict(kind_ends=torch.zeros(len(KINDS), device=dev), kind_win=torch.zeros(len(KINDS), device=dev),
                 kind_loss=torch.zeros(len(KINDS), device=dev), ev=torch.zeros(len(EVENTS), device=dev))
    live_now = [None]

    def resample(mask):
        u = torch.rand(n, device=dev, generator=gen)
        p_live = cfg["p_live"] + (cfg["p_pool"] - p_pool)            # until the pool has snapshots, all live
        mode.copy_(torch.where(mask, torch.where(u < p_live, LIVE, SNAPSHOT), mode))
        learner.copy_(torch.where(mask, torch.randint(2, (n,), device=dev, generator=gen), learner))

    def frame_end(j):
        r = env._post(reset_now)
        reward_acc.add_((gamma ** j) * r["reward"] * in_play[None])
        ended = r["is_last"] & in_play
        done_d.logical_or_(ended)
        term_d.logical_or_(r["terminal"] & in_play)
        trunc = ended & ~r["terminal"]
        vfinal.copy_(torch.where(trunc[None], model.value(r["obs"]["vector"]), vfinal))
        ends = ended.float()
        stats["kind_ends"].add_(ends @ kind_of)
        stats["kind_win"].add_((r["events"]["win"][lp, rows] * ends) @ kind_of)
        stats["kind_loss"].add_((r["events"]["loss"][lp, rows] * ends) @ kind_of)
        stats["ev"].add_(torch.stack([(r["events"][k] * live_now[0] * ended[None]).sum() for k in EVENTS]))
        restarted.logical_or_(reset_now)
        in_play.logical_and_(~r["is_last"])
        reset_now.copy_(r["is_last"])
        obs.copy_(r["obs"]["vector"])

    def frame_start():
        acts = torch.where(restarted[:, None, None], env.hold_actions().permute(1, 0, 2), phys)
        env._pre(acts)

    def draw(d):
        # Normal.sample from the registered generator (the same law as torch.normal(mean, std)).
        return d.mean + d.stddev * torch.randn(d.mean.shape, device=dev, generator=gen)

    def part_a(t):
        resample(pending)
        both = mode == LIVE
        live = torch.stack([both | (learner == 0), both | (learner == 1)])
        live_now[0] = buf["live"][t]
        d = model.dist(obs)
        action = draw(d)
        buf["mean"][t].copy_(d.mean); buf["std"][t].copy_(d.stddev)
        buf["logp"][t].copy_(d.log_prob(action).sum(-1))
        buf["value"][t].copy_(model.value(obs))
        buf["vec"][t].copy_(obs)
        buf["action"][t].copy_(action)
        buf["live"][t].copy_(live)
        buf["valid"][t].copy_((~pending)[None].expand(2, -1))
        ph = to_table(action, players, mirror).permute(1, 0, 2).clone()
        other = 1 - learner
        # A random-target draw the trainer was written with (no rally uses it); kept so the random stream is the same.
        theirs = torch.rand(n, 2, device=dev, generator=gen) * 2 - 1
        for s, net in enumerate(slot_nets):
            idx = slot_idx[s]
            act = to_table(draw(net.dist(obs[other[idx], idx])), other[idx], mirror)
            theirs[idx] = torch.where((mode[idx] == SNAPSHOT)[:, None], act, theirs[idx])
        ph[rows, other] = torch.where((mode != LIVE)[:, None], theirs, ph[rows, other])
        phys.copy_(ph)
        reward_acc.zero_(); in_play.copy_(~pending); reset_now.copy_(pending); restarted.zero_()
        done_d.zero_(); term_d.zero_(); vfinal.zero_()
        kind_of.copy_(torch.nn.functional.one_hot(mode, len(KINDS)).float())
        lp.copy_(torch.where(mode == LIVE, 0, learner))
        frame_start()

    def part_b(t, j):
        # Frame j (0 .. repeat - 2) of the decision ends and the next one starts.
        live_now[0] = buf["live"][t]
        frame_end(j)
        frame_start()

    def part_c(t):
        live_now[0] = buf["live"][t]
        frame_end(repeat - 1)
        pending.copy_(reset_now)
        buf["reward"][t].copy_(scale(reward_acc, done_d[None].expand(2, -1), buf["live"][t] & buf["valid"][t]))
        buf["done"][t].copy_(done_d[None].expand(2, -1))
        buf["terminal"][t].copy_(term_d[None].expand(2, -1))
        buf["final_value"][t].copy_(vfinal)
        buf["has_final"][t].copy_((done_d & ~term_d)[None].expand(2, -1))
        if t == T - 1:
            bootstrap.copy_(model.value(obs))

    # -- PPO update over fixed-size padded minibatches ------------------------------------------------
    N = T * 2 * n
    MB = -(-N // M)
    flat = {k: v.reshape(N, *v.shape[3:]) for k, v in buf.items()}
    ADV, RET = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    USE = torch.zeros(N, dtype=torch.bool, device=dev)
    ar = torch.arange(MB, device=dev)
    ustats = torch.zeros(5, device=dev)          # pg, v, entropy, approx_kl, clipfrac (sums over minibatches)
    clip, vclip, vf, ent_c = float(cfg["clip"]), float(cfg["value_clip"]), float(cfg["vf_coef"]), float(cfg["ent_coef"])
    dkl, lo, hi = float(cfg["desired_kl"]), 1e-5, float(cfg["lr_max"])

    def epoch():
        keys = torch.where(USE, torch.rand(N, device=dev, generator=ugen), torch.full((N,), 2.0, device=dev))
        order = torch.argsort(keys)
        n_valid = USE.sum()
        mb = (n_valid + M - 1) // M
        for k in range(M):
            cnt = torch.clamp(torch.minimum(mb, n_valid - k * mb), min=0)
            m = (ar < cnt).float()
            idx = order[(k * mb + ar).clamp(max=N - 1)]
            c = m.sum().clamp_min(1)
            x = flat["vec"][idx]
            d = model.dist(x)
            logp = d.log_prob(flat["action"][idx]).sum(-1)
            log_ratio = logp - flat["logp"][idx]
            ratio = log_ratio.exp()
            adv = ADV[idx]
            am = (adv * m).sum() / c
            asd = torch.sqrt(((adv - am) ** 2 * m).sum() / (c - 1).clamp_min(1))
            adv = (adv - am) / (asd + 1e-8)
            pg = -(torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv) * m).sum() / c
            value = model.value(x)
            ret = RET[idx]
            old = flat["value"][idx]
            clipped = old + (value - old).clamp(-vclip, vclip)
            v_loss = 0.5 * (torch.max((value - ret) ** 2, (clipped - ret) ** 2) * m).sum() / c
            entropy = (d.entropy().sum(-1) * m).sum() / c
            loss = pg + vf * v_loss - ent_c * entropy
            with torch.no_grad():
                mu0, sd0 = flat["mean"][idx], flat["std"][idx]
                kl = ((torch.log(d.stddev / sd0) + (sd0 ** 2 + (mu0 - d.mean) ** 2) / (2 * d.stddev ** 2) - 0.5).sum(-1)
                      * m).sum() / c
                new = torch.where(kl > 2 * dkl, torch.clamp(lr_t / 1.5, min=lo),
                                  torch.where((kl > 0) & (kl < dkl / 2), torch.clamp(lr_t * 1.5, max=hi), lr_t))
                lr_t.copy_(new)
            for p in params:
                p.grad = None
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, float(cfg["max_grad"]), foreach=True)
            optimizer.step()
            with torch.no_grad():
                ustats.add_(torch.stack([pg.detach(), v_loss.detach(), entropy.detach(),
                                         (((ratio - 1) - log_ratio) * m).sum() / c,
                                         (((ratio - 1).abs() > clip).float() * m).sum() / c]))

    # -- capture: warm up on a side stream, restore every state, then record the graphs ----------------------
    rollout_state = ([obs, pending, mode, learner, p_pool, bootstrap, phys, reward_acc, in_play, reset_now,
                      restarted, done_d, term_d, vfinal, kind_of, lp] + list(buf.values()) + list(stats.values())
                     + scale.state() + env.state())
    saved = [s.clone() for s in rollout_state]
    gen_states = [g.get_state() for g in (gen, env.generator, ugen)]
    model_saved = [p.detach().clone() for p in params]
    lr_saved = lr_t.clone()
    wp_stream = wp.stream_from_torch(torch.cuda.current_stream())
    with wp.ScopedDevice(env.wp_device):
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            env.physics()
    phys_graph = cap.graph

    def physics():
        wp.capture_launch(phys_graph, stream=wp_stream)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.no_grad():
        for _ in range(2):
            part_a(0)
            for j in range(repeat - 1):
                part_b(0, j)
            part_c(T - 1)
    with torch.cuda.stream(side):
        USE.copy_((buf["valid"] | True).reshape(N))
        epoch()                                      # creates Adam's state and warms autograd
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    for s, v in zip(rollout_state, saved):
        s.copy_(v)
    for g, st in zip((gen, env.generator, ugen), gen_states):
        g.set_state(st)
    with torch.no_grad():
        for p, v in zip(params, model_saved):
            p.copy_(v)
        for st in optimizer.state.values():
            st["exp_avg"].zero_(); st["exp_avg_sq"].zero_(); st["step"].zero_()
        lr_t.copy_(lr_saved)
        ustats.zero_()
    graphs = []
    for t in range(T):
        parts = []
        for part in [part_a] + [lambda t, j=j: part_b(t, j) for j in range(repeat - 1)] + [part_c]:
            g = torch.cuda.CUDAGraph()
            g.register_generator_state(gen)
            g.register_generator_state(env.generator)
            with torch.cuda.graph(g), torch.no_grad():
                part(t)
            parts.append(g)
        graphs.append(parts)
    update_graph = torch.cuda.CUDAGraph()
    update_graph.register_generator_state(ugen)
    optimizer.zero_grad(set_to_none=True)
    with torch.cuda.graph(update_graph):
        epoch()
    torch.cuda.synchronize()
    setup_s = time.time() - t_setup
    print(f"setup (env, graphs) {setup_s:.1f} s; {n} rallies x {T} decisions x {repeat} frames", flush=True)
    save("untrained", 0.0, 0)

    started = time.time()
    env_steps, iteration = 0, 0
    pending_steps = sorted(args.save_steps)
    metrics = (out / "metrics.jsonl").open("a")
    while (time.time() - started) < args.seconds and not (args.max_steps and env_steps >= args.max_steps):
        elapsed = time.time() - started
        while pending_steps and env_steps >= pending_steps[0]:
            save(f"save-steps {pending_steps.pop(0):g}", elapsed, env_steps)
        anneal = max(0.0, 1 - env_steps / cfg["schedule_steps_per_minute"] / cfg["shaping_anneal_minutes"])
        env.shaping = cfg["shaping"] * anneal
        env.approach = cfg["approach"] * anneal
        env.sync_weights()
        t0 = time.time()
        for v in stats.values():
            v.zero_()
        for t in range(T):
            first, *middle, last = graphs[t]
            first.replay(); physics()
            for g in middle:
                g.replay(); physics()
            last.replay()
        env_steps += n * T * repeat
        with torch.no_grad():
            adv, ret = gae(buf["reward"], buf["value"], bootstrap, buf["done"], buf["terminal"], buf["valid"],
                           gamma ** repeat, cfg["lam"], buf["final_value"], buf["has_final"])
            ADV.copy_(adv.reshape(N)); RET.copy_(ret.reshape(N))
            USE.copy_((buf["valid"] & buf["live"]).reshape(N))
        t1 = time.time()
        ustats.zero_()
        for _ in range(epochs):
            update_graph.replay()
        iteration += 1
        # One host read per iteration (statistics, the environment's finite check).
        host = torch.cat([stats["kind_ends"], stats["kind_win"], stats["kind_loss"], stats["ev"], ustats,
                          lr_t[None], USE.sum()[None].float(), env.bad[None].float(), (-env.approach_phi.mean())[None]]).tolist()
        t2 = time.time()
        k = len(KINDS)
        ke, kw, kl_, ev = host[:k], host[k:2 * k], host[2 * k:3 * k], host[3 * k:3 * k + len(EVENTS)]
        us = host[3 * k + len(EVENTS):3 * k + len(EVENTS) + 5]
        lr_now, samples, bad, dist = host[-4:]
        if bad:
            raise RuntimeError("non-finite MuJoCo state")
        if iteration % cfg["snapshot_every"] == 0:
            pool.append({kk: v.detach().clone() for kk, v in model.state_dict().items()})
            if len(pool) > cfg["pool_size"]:
                pool.pop(int(torch.randint(len(pool) - 1, (1,), generator=torch.Generator().manual_seed(iteration))))
        if pool and (len(slot_src) < K or iteration % cfg["slot_refresh_every"] == 0):
            pick = int(torch.randint(len(pool), (1,), generator=torch.Generator().manual_seed(iteration * 7)))
            if len(slot_src) < K:
                slot_src.append(pick)
                active = len(slot_src)
                for s in range(K):                     # empty nets copy the active ones (row groups stay fixed)
                    slot_nets[s].load_state_dict(pool[slot_src[s % active]])
                p_pool.fill_(cfg["p_pool"])
            else:
                s = iteration // cfg["slot_refresh_every"] % K
                slot_src[s] = pick
                slot_nets[s].load_state_dict(pool[pick])
        elapsed = time.time() - started
        stats_d = {f"{kind}_{name}": vals[i] for name, vals in (("ends", ke), ("win", kw), ("loss", kl_))
                   for i, kind in enumerate(KINDS)}
        upd = dict(zip(("pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac"), (u / (epochs * M) for u in us)), lr=lr_now)
        record = dict(iteration=iteration, env_steps=env_steps, seconds=elapsed, collect_s=t1 - t0, update_s=t2 - t1,
                      steps_per_s=n * T * repeat / (t2 - t0), samples=int(samples), std=model.log_std.exp().tolist(),
                      shaping=env.shaping, approach=env.approach, mallet_puck_m=dist, pool=len(pool), **upd, **stats_d,
                      **{f"ev_{kk}": v for kk, v in zip(EVENTS, ev)})
        metrics.write(json.dumps(record) + "\n")
        if iteration % 50 == 0:
            print(f"it {iteration:5d} {elapsed:7.1f} s {env_steps / 1e6:7.2f}M {record['steps_per_s']:9.0f}/s "
                  f"kl {upd['approx_kl']:.4f} lr {lr_now:.1e} dist {dist:.3f}", flush=True)
            metrics.flush()
    elapsed = time.time() - started
    save("final", elapsed, env_steps)
    writer.shutdown(wait=True)
    metrics.close()
    (out / "stopped.json").write_text(json.dumps(dict(iteration=iteration, env_steps=env_steps, seconds=elapsed,
                                                      setup_s=setup_s)) + "\n")
    print(f"done: {iteration} iterations, {env_steps / 1e6:.2f}M env frames in {elapsed:.1f} s; setup {setup_s:.1f} s",
          flush=True)


if __name__ == "__main__":
    main()
