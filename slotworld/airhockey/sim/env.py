"""Batched MuJoCo Warp air hockey with the SlotWorld environment's rules, rewards, observations and calling convention.

    env = SimEnv(world_data, count=4096, seed=0, split="train", speed_scale=0.8, puck_speed_cap=0.95)
    out = env.step(actions [n, 2, 2], reset [n] bool)        # as airhockey.env.SelfPlayEnv

Players 0 = left (orange), 1 = right (blue). Actions are normalized mallet targets in [-1, 1] over the recorded mallet
range, filtered (0.75 old + 0.25 new), stepped toward at most speed_scale x the recorded per-frame mallet speed; each
mallet is then driven at the velocity that covers the way to its target in the frame (at most mallet_catchup x the
recorded speed). 60 frames per second, 10 physics substeps of 1/600 s each (airhockey/sim/scene.py).

All rallies are worlds of one MuJoCo Warp model; the physics of a frame is one captured Warp graph, the action mapping
before it and the rules after it two captured torch graphs. qpos/qvel are shared with torch (warp.to_torch, zero copy).

Rules (airhockey/rules.py, on the puck centre converted to crop pixels; the puck is always visible here):
  goal          the puck centre passes the end line inside the goal mouth: +-1, immediately.
  centre stall  240 frames inside the centre band: -1/3 to both, the rally ends.
  possession    900 frames (15 s) on one half since it last crossed, outside the band: -1/3 to that half's player.
  stuck         the puck moves less than 2 cm in 4 s outside the band: -1/3 to that half's player.
  timeout       1,200 frames, a draw.
  vanish        impossible; a puck escaping through a wall (never observed) ends the rally without reward ("unknown").
Shaping as in SelfPlayEnv: progress of the puck (weight `shaping`) and the approach term (`approach`), set by the trainer.

Observation "vector" [2, n, 36]: SelfPlayEnv's "states" (centre timer, 9 puck positions, 3 own and 5 opponent mallet
positions, normalized by the table's half extent and rotated by 180 degrees for the right player) and the possession
timer.

Rally starts are the recorded frames SelfPlayEnv restarts from (the puck labelled in the newest three frames): the
puck's position, its velocity from the labels (two-frame difference, at most 2 m/s) and both mallet positions.

puck_speed_cap: mallets do not collide with walls and their recorded range reaches past where the puck touches a wall,
so a mallet can press the puck into a wall and the contact solver ejects it at several m/s. After every frame the
puck's speed and its travel in that frame are capped at puck_speed_cap (0.95 m/s in the paper: the fastest of 6,175
recorded mallet hits sent the puck at 0.945 m/s).
"""
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
import mujoco
import mujoco_warp as mjw

from airhockey.rules import EVENTS, stuck_step
from airhockey.sim.scene import FPS, mjcf, table_params
from airhockey.world import XYActions, calibration

N_PUCK, N_OWN, N_OPP = 9, 3, 5
N_MALLET = max(N_OWN, N_OPP)
STATE_DIM = 1 + 2 * (N_PUCK + N_OWN + N_OPP)        # 35, plus the possession timer


def load_cache(slot_cache, split):
    """The recorded mallet positions [E, T, 4] and puck labels of one split of the slot cache (no latents)."""
    slot_cache = Path(slot_cache)
    meta = json.loads((slot_cache / "metadata.json").read_text())
    acts, xy, vis = [], [], []
    for e in meta["episodes"]:
        if e["split"] == split:
            with np.load(slot_cache / (e["key"] + ".npz")) as d:
                acts.append(d["actions"]); xy.append(d["xy"]); vis.append(d["xy_valid"])
    return np.stack(acts), np.stack(xy), np.stack(vis)


def fit_mapping(slot_cache, device):
    """XYActions of the training split, fitted on the CPU (the trained policies' stored action_map)."""
    actions, _, _ = load_cache(slot_cache, "train")
    m = XYActions.fit(torch.from_numpy(actions))
    return XYActions(m.low.to(device), m.high.to(device), m.max_step.to(device))


def rally_starts(slot_cache, split, device):
    """[k, 8]: puck xy (m), puck velocity (m/s), left mallet xy, right mallet xy, at every reset frame of SlotData."""
    cal = calibration()
    scale = np.array([cal["pixel_per_metre_x"], cal["pixel_per_metre_y"]])
    offset = np.array([cal["pixel_offset_x"], cal["pixel_offset_y"]])
    actions, xy, vis = load_cache(slot_cache, split)
    rows = []
    for act, p_px, v in zip(actions.astype(np.float64), xy.astype(np.float64), vis):
        valid = v.copy()
        valid[1:] &= v[:-1]
        valid[2:] &= v[:-2]
        valid[:9] = False
        puck = (p_px - offset) / scale
        for t in np.nonzero(valid)[0]:
            vel = (puck[t] - puck[t - 2]) * FPS / 2
            speed = np.linalg.norm(vel)
            if speed > 2.0:
                vel *= 2.0 / speed
            rows.append(np.concatenate([puck[t], vel, act[t - 1]]))      # the mallets of the last recorded action
    return torch.from_numpy(np.asarray(rows, np.float32)).to(device)


class SimEnv:
    def __init__(self, slot_cache, count, seed, split="train", episode_steps=1200, possession_s=15.0, gamma=0.995,
                 speed_scale=1.0, centre_s=4.0, centre_band=0.15, approach_own_half=False, stuck_s=0.0,
                 puck_speed_cap=0.0, mallet_catchup=1.0, graph=True, device="cuda"):
        dev = self.device = torch.device(device)
        self.n = n = int(count)
        self.p = table_params()
        self.episode_steps, self.side_limit = int(episode_steps), round(float(possession_s) * 60)
        self.centre_limit, self.centre_band = round(float(centre_s) * 60), float(centre_band)
        self.shaping, self.approach, self.gamma = 0.0, 0.0, float(gamma)
        self.approach_own_half = bool(approach_own_half)
        self.stuck_limit = round(float(stuck_s) * 60)
        self.puck_speed_cap, self.mallet_catchup = float(puck_speed_cap), float(mallet_catchup)
        self.use_graph = graph
        self.mapping = fit_mapping(slot_cache, dev)
        self.starts = rally_starts(slot_cache, split, dev)
        self.generator = torch.Generator(device=dev).manual_seed(int(seed))
        cal = calibration()
        self.pixel_scale = torch.tensor([cal["pixel_per_metre_x"], cal["pixel_per_metre_y"]], device=dev)
        self.pixel_offset = torch.tensor([cal["pixel_offset_x"], cal["pixel_offset_y"]], device=dev)
        t = cal["table_metres"]
        self.half_extent = torch.tensor([max(abs(t["x_low"]), abs(t["x_high"])), max(abs(t["y_low"]), abs(t["y_high"]))],
                                        device=dev)
        p = self.p
        self.puck_lo = torch.tensor([p.x_low + p.puck_radius, p.y_low + p.puck_radius], device=dev)
        self.puck_hi = torch.tensor([p.x_high - p.puck_radius, p.y_high - p.puck_radius], device=dev)

        # MuJoCo Warp model and data, one world per rally.
        wp.init()
        self.wp_device = wp.get_device(f"cuda:{dev.index if dev.index is not None else torch.cuda.current_device()}")
        self.mjm = mujoco.MjModel.from_xml_string(mjcf(p))
        mjd = mujoco.MjData(self.mjm)
        mujoco.mj_forward(self.mjm, mjd)
        self.substeps = int(round(1 / FPS / self.mjm.opt.timestep))
        with wp.ScopedDevice(self.wp_device):
            self.m = mjw.put_model(self.mjm)
            self.m.opt.warn_overflow = 0                # line-search limit notices: the 8-iteration cap is deliberate
            self.d = mjw.make_data(self.mjm, nworld=n, nconmax=16, njmax=48)
        self.qpos = wp.to_torch(self.d.qpos)            # [n, 6]: puck x y, left x y, right x y
        self.qvel = wp.to_torch(self.d.qvel)
        self.phys_graph = None

        # Rule and observation state, updated in place.
        z = lambda *s, dtype=torch.float32: torch.zeros(*s, dtype=dtype, device=dev)
        self.commanded = z(n, 4)
        self.filtered = z(n, 4)
        self.steps = z(n, dtype=torch.long)
        self.centre_frames = z(n, dtype=torch.long)
        self.timer_frames = z(n, dtype=torch.long)
        self.timer_side = z(n, dtype=torch.long)
        self.potential = z(n)
        self.approach_phi = z(2, n)
        self.puck_history = z(n, N_PUCK, 2)
        self.mallet_history = z(n, N_MALLET, 2, 2)
        self.bad = torch.zeros((), dtype=torch.bool, device=dev)
        self.stuck_anchor, self.stuck_last = z(n, 2), z(n, 2)
        self.stuck_frames = z(n, dtype=torch.long)
        self.puck_before = z(n, 2)                      # the puck before this frame's physics (puck_speed_cap)
        self.speed_limit = (float(speed_scale) * self.mapping.max_step)[None].expand(n, 2).contiguous()
        self._weights = {k: torch.zeros((), device=dev) for k in ("shaping", "approach")}
        self.pre_graph = self.post_graph = None
        self._wp_stream = None
        self._reset_all()

    # -- helpers ------------------------------------------------------------------------------
    def _px(self, puck):
        return puck * self.pixel_scale + self.pixel_offset

    def _draw(self):
        """A fresh start for every row: puck xy, velocity, mallets [n, 4] (a puck inside a mallet pushed out)."""
        p = self.p
        idx = torch.randint(len(self.starts), (self.n,), device=self.device, generator=self.generator)
        s = self.starts[idx]
        puck, vel, mallets = s[:, :2], s[:, 2:4], s[:, 4:8].reshape(-1, 2, 2)
        mallets = torch.maximum(torch.minimum(mallets, self.mapping.high.reshape(2, 2)), self.mapping.low.reshape(2, 2))
        puck = torch.maximum(torch.minimum(puck, self.puck_hi), self.puck_lo)
        reach = p.puck_radius + p.mallet_radius + 0.002
        for k in range(2):
            off = puck - mallets[:, k]
            dist = off.norm(dim=-1, keepdim=True)
            out = mallets[:, k] + off / dist.clamp_min(1e-6) * reach
            puck = torch.where(dist < reach, out, puck)
            puck = torch.maximum(torch.minimum(puck, self.puck_hi), self.puck_lo)
        return puck, vel, mallets.reshape(-1, 4)

    def _reset_all(self):
        everyone = torch.ones(self.n, dtype=torch.bool, device=self.device)
        puck, vel, mallets = self._draw()
        self.qpos.copy_(torch.cat([puck, mallets], 1))
        self.qvel.copy_(torch.cat([vel, torch.zeros_like(mallets)], 1))
        self.commanded.copy_(mallets)
        self.filtered.copy_(self.mapping.normalize(mallets))
        self.potential.copy_(self._potential(puck))
        self.approach_phi.copy_(self._approach(puck, mallets.reshape(-1, 2, 2)))
        self.stuck_anchor.copy_(self._px(puck)); self.stuck_last.copy_(self._px(puck)); self.stuck_frames.zero_()
        self._sense(everyone, puck, mallets.reshape(-1, 2, 2))

    def _potential(self, puck):
        return (2 * self._px(puck)[:, 0] / 127 - 1).clamp(-1, 1)

    def _approach(self, puck, mallets):
        phi = -(mallets - puck[:, None]).norm(dim=-1).T
        if self.approach_own_half:
            phi = phi * torch.stack([puck[:, 0] < 0, puck[:, 0] > 0]).float()
        return phi

    def _sense(self, reset, puck, mallets):
        r = reset[:, None, None]
        pn = (puck / self.half_extent)[:, None]
        mn = (mallets / self.half_extent)[:, None]
        ph = torch.cat([self.puck_history[:, 1:], pn], 1)
        mh = torch.cat([self.mallet_history[:, 1:], mn], 1)
        self.puck_history.copy_(torch.where(r, pn.expand(-1, N_PUCK, -1), ph))
        self.mallet_history.copy_(torch.where(r[..., None], mn.expand(-1, N_MALLET, -1, -1), mh))

    def rule_timer(self):
        return (self.centre_frames.float() / max(1, self.centre_limit)).clamp(0, 1)

    def possession(self):
        frac = (self.timer_frames.float() / self.side_limit).clamp(0, 1) * self.timer_side.float()
        return torch.stack([-frac, frac])

    def observe(self):
        timer = self.rule_timer()
        out = []
        for player, flip in ((0, 1.0), (1, -1.0)):
            puck = (self.puck_history * flip).flatten(1)
            own = self.mallet_history[:, :, player] * flip
            opp = self.mallet_history[:, :, 1 - player] * flip
            out.append(torch.cat([(timer * flip)[:, None], puck, own[:, -N_OWN:].flatten(1),
                                  opp[:, -N_OPP:].flatten(1)], -1).clamp(-1, 1))
        return dict(vector=torch.cat([torch.stack(out), self.possession()[..., None]], -1))

    def hold_actions(self):
        return self.mapping.normalize(self.commanded).reshape(-1, 2, 2).transpose(0, 1)

    def check(self):
        if bool(self.bad):
            raise RuntimeError("non-finite MuJoCo state")

    # -- one frame -----------------------------------------------------------------------------
    def _pre(self, actions):
        """Action mapping and the mallet drive (sets the mallets' velocities for this frame's physics)."""
        n, m = self.n, self.mapping
        joint = actions.reshape(n, 4).clamp(-1, 1)
        filtered = .75 * self.filtered + .25 * joint
        target = m.low + .5 * (filtered + 1) * (m.high - m.low)
        old = self.commanded
        delta = (target - old).reshape(-1, 2, 2) / m.max_step[None, :, None]
        delta = delta / delta.norm(dim=-1, keepdim=True).clamp_min(1)          # XYActions.step
        tgt = torch.maximum(torch.minimum(old + (delta * m.max_step[None, :, None]).flatten(1), m.high), m.low)
        move = (tgt - old).reshape(-1, 2, 2)
        move = move * (self.speed_limit[..., None] / move.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1)
        tgt = torch.maximum(torch.minimum(old + move.flatten(1), m.high), m.low)
        self.filtered.copy_(filtered)
        self.commanded.copy_(tgt)
        v = ((tgt - self.qpos[:, 2:6]) * FPS).reshape(-1, 2, 2)
        vmax = self.mallet_catchup * m.max_step[None, :, None] * FPS
        if self.puck_speed_cap:
            self.puck_before.copy_(self.qpos[:, :2])
        v = v * (vmax / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1)
        self.qvel[:, 2:6].copy_(v.flatten(1))

    def _post(self, reset):
        """Rules, rewards and observations after the physics; restarts the `reset` rows."""
        n, dev, p = self.n, self.device, self.p
        W = self._weights
        keep = ~reset
        if self.puck_speed_cap:
            cap = self.puck_speed_cap
            v = self.qvel[:, :2]
            self.qvel[:, :2].copy_(v * (cap / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1))
            step = self.qpos[:, :2] - self.puck_before
            self.qpos[:, :2].copy_(self.puck_before
                                   + step * (cap / FPS / step.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1))
        q = self.qpos
        puck, mallets = q[:, :2], q[:, 2:6].reshape(-1, 2, 2)
        bad = ~torch.isfinite(q).all()
        xy = self._px(puck)
        x_n = 2 * xy[:, 0] / 127 - 1
        in_mouth = (puck[:, 1] >= p.mouth_low) & (puck[:, 1] <= p.mouth_high)
        left_goal = (puck[:, 0] < p.x_low) & in_mouth
        right_goal = (puck[:, 0] > p.x_high) & in_mouth
        escaped = ~torch.isfinite(puck).all(-1) | (((puck[:, 0] < p.x_low) | (puck[:, 0] > p.x_high)) & ~in_mouth) \
            | (puck[:, 1] < p.y_low) | (puck[:, 1] > p.y_high)
        goal = right_goal.float() - left_goal.float()                 # reward to the left player
        g_terminal = left_goal | right_goal | escaped
        steps = self.steps + 1
        inside = (xy[:, 1] >= 0) & (xy[:, 1] <= 71) & (x_n.abs() < self.centre_band)
        centre_frames = torch.where(inside, self.centre_frames + 1, torch.zeros_like(self.centre_frames))
        centre_stall = (centre_frames >= self.centre_limit) & ~g_terminal
        terminal = g_terminal | centre_stall
        potential = torch.where(g_terminal, torch.zeros_like(x_n), x_n.clamp(-1, 1))
        truncated = (steps >= self.episode_steps) & ~terminal
        # possession timer (rules.possession_step with the puck always visible)
        trusted = (xy[:, 1] >= 0) & (xy[:, 1] <= 71) & ~g_terminal
        s = x_n.sign().long()
        change = trusted & (s != self.timer_side)
        t_frames = torch.where(change, torch.zeros_like(self.timer_frames), self.timer_frames)
        t_side = torch.where(trusted, s, self.timer_side)
        t_frames = t_frames + (trusted & ~change & (s != 0)).long()
        fault = trusted & (x_n.abs() >= self.centre_band) & (t_frames >= self.side_limit) & ~terminal
        left_fault, right_fault = fault & (t_side == -1), fault & (t_side == 1)
        if self.stuck_limit:
            s_anchor, s_last, s_frames, stuck, s_side = stuck_step(self.stuck_anchor, self.stuck_last, self.stuck_frames,
                                                                    xy, torch.ones_like(x_n), self.stuck_limit,
                                                                    self.centre_band)
            stuck = stuck & ~terminal & ~fault
            left_fault, right_fault = left_fault | (stuck & (s_side < 0)), right_fault | (stuck & (s_side > 0))
            fault = fault | stuck
        faults = torch.stack([left_fault, right_fault]).float()
        terminal = terminal | fault
        timeout = truncated & ~terminal
        centre = centre_stall.float()
        goals = torch.stack([goal, -goal])
        reward = goals - centre / 3 - faults / 3
        not_term = (~terminal).float()
        shaped = W["shaping"] * (self.gamma * potential * not_term - self.potential)
        reward = reward + torch.stack([shaped, -shaped])
        phi = self._approach(puck, mallets)
        reward = reward + W["approach"] * (self.gamma * phi * not_term - self.approach_phi)
        unknown = escaped & ~(left_goal | right_goal)
        zero2 = torch.zeros(2, n, device=dev)
        events = dict(win=(goals > 0).float(), loss=(goals < 0).float(), unknown=torch.stack([unknown, unknown]).float(),
                      centre_stall=torch.stack([centre, centre]), own_fault=faults,
                      timeout=torch.stack([timeout, timeout]).float(), own_vanish=zero2)
        k2 = keep[None]
        reward = torch.where(k2, reward, 0.0)
        events = {k: torch.where(k2, events[k], 0.0) for k in EVENTS}
        terminal, timeout = terminal & keep, timeout & keep
        # Fresh starts for the reset rows (every row draws; the reset rows keep it).
        f_puck, f_vel, f_mallets = self._draw()
        r1 = reset[:, None]
        new_puck = torch.where(r1, f_puck, puck)
        new_mallets = torch.where(r1, f_mallets, mallets.flatten(1))
        self.qpos.copy_(torch.cat([new_puck, new_mallets], 1))
        self.qvel.copy_(torch.where(r1, torch.cat([f_vel, torch.zeros_like(f_mallets)], 1), self.qvel))
        self.commanded.copy_(torch.where(r1, f_mallets, self.commanded))
        self.filtered.copy_(torch.where(r1, self.mapping.normalize(f_mallets), self.filtered))
        self.steps.copy_(torch.where(reset, 0, steps))
        self.centre_frames.copy_(torch.where(reset, 0, centre_frames))
        self.timer_frames.copy_(torch.where(reset, 0, t_frames))
        self.timer_side.copy_(torch.where(reset, 0, t_side))
        self.potential.copy_(torch.where(reset, self._potential(new_puck), potential))
        nm = new_mallets.reshape(-1, 2, 2)
        self.approach_phi.copy_(self._approach(new_puck, nm))
        if self.stuck_limit:            # a restarted rally starts still where its new puck is
            npx = self._px(new_puck)
            self.stuck_anchor.copy_(torch.where(r1, npx, s_anchor))
            self.stuck_last.copy_(torch.where(r1, npx, s_last))
            self.stuck_frames.copy_(torch.where(reset, 0, s_frames))
        self._sense(reset, new_puck, nm)
        self.bad.logical_or_(bad)
        return dict(obs=self.observe(), reward=reward, terminal=terminal, is_last=terminal | timeout, events=events)

    def physics(self):
        for _ in range(self.substeps):
            mjw.step(self.m, self.d)

    # -- graphs ---------------------------------------------------------------------------------
    def sync_weights(self):
        for k, t in self._weights.items():
            t.fill_(float(getattr(self, k)))

    def state(self):
        return [self.qpos, self.qvel, self.commanded, self.filtered, self.steps, self.centre_frames, self.timer_frames,
                self.timer_side, self.potential, self.approach_phi, self.puck_history, self.mallet_history, self.bad,
                self.stuck_anchor, self.stuck_last, self.stuck_frames, self.puck_before]

    def _capture(self, actions, reset):
        saved = [t.clone() for t in self.state()]
        gen_state = self.generator.get_state()
        self._in_actions, self._in_reset = actions.clone(), reset.clone()
        torch.cuda.synchronize()
        with wp.ScopedDevice(self.wp_device):           # one Warp graph of all substeps (kernels compiled eagerly first)
            self.physics()
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                self.physics()
            self.phys_graph = cap.graph
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._pre(self._in_actions)
                self._post(self._in_reset)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        for t, v in zip(self.state(), saved):
            t.copy_(v)
        self.generator.set_state(gen_state)
        self.pre_graph, self.post_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.pre_graph):
            self._pre(self._in_actions)
        self.post_graph.register_generator_state(self.generator)
        with torch.cuda.graph(self.post_graph):
            self._out = self._post(self._in_reset)
        torch.cuda.synchronize()

    @torch.no_grad()
    def step(self, actions, reset):
        self.sync_weights()
        if not self.use_graph:
            self._pre(actions)
            with wp.ScopedDevice(self.wp_device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
                self.physics()
            return self._post(reset)
        if self.pre_graph is None:
            self._capture(actions, reset)
        self._in_actions.copy_(actions)
        self._in_reset.copy_(reset)
        self.pre_graph.replay()
        stream = torch.cuda.current_stream()
        if self._wp_stream is None or self._wp_stream[0] != stream.cuda_stream:
            self._wp_stream = (stream.cuda_stream, wp.stream_from_torch(stream))
        wp.capture_launch(self.phys_graph, stream=self._wp_stream[1])
        self.post_graph.replay()
        out = self._out
        return dict(obs={k: v.clone() for k, v in out["obs"].items()}, reward=out["reward"].clone(),
                    terminal=out["terminal"].clone(), is_last=out["is_last"].clone(),
                    events={k: v.clone() for k, v in out["events"].items()})
