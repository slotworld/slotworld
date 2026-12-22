"""Two-player air hockey inside the frozen SlotWorld model, thousands of rallies at once, on the GPU.

    env = SelfPlayEnv(world, data, n, seed, ...)
    out = env.step(actions [n, 2, 2], reset [n])

Players: 0 = left (orange) mallet, 1 = right (blue). An action is each player's mallet target, normalized to [-1, 1]
over the recorded range of its mallet (XYActions). Rows in `reset` (the previous step's is_last) restart from a random
ten-frame history of the recordings and their actions are ignored; the returned observation is then the new rally's
first. A step is one 60 Hz world-model frame:

    action -> per-frame filter (0.75 old + 0.25 new) -> target in metres
           -> step toward it, at most speed_scale x the recorded per-frame mallet speed
           -> the mallet position given to the world model (capped at the recorded speed, inside the recorded range)
           -> SlotWorld predicts the next four slots from the last ten frames
           -> the puck and mallet probes read the new ten-frame history -> referee (airhockey/rules.py)

Rewards per player (rules.py): goal +-1, centre stall -1/3 to both, possession and stuck faults -1/3, vanish -1, plus
during training two potential-based shaping terms, weighted by the trainer: the puck's progress toward the opponent's
goal (`shaping`, zero-sum) and minus the distance of the player's mallet to the puck while the puck is on its half
(`approach`).

Observations: "vector" [2, n, 1028] (the newest frame's four slots normalized by the puck probe's statistics, a one-hot
player identity, the centre-stall timer signed for the player, the possession timer signed for the player), and
"slot_past" [n, 9 x 1024] (the nine frames before, shared). With states=True also "states" [2, n, 36]: each player's
view of the probe readings (centre timer, 9 puck positions, 3 own and 5 opponent mallet positions, mirrored for the
right player, and the possession timer), the input of the simulator-trained policy.

The step has no host reads and updates all state in place, so it is captured once as a CUDA graph (graph=True). Both
probes start with a per-frame layer over the ten frames; its features are cached per rally and only the new frame's
are computed (a restarted rally takes its start's features, precomputed for every frame of the split).
"""
import torch

from airhockey import rules
from airhockey.world import calibration

FPS = 60
N_PUCK, N_OWN, N_OPP = 9, 3, 5           # history lengths of the "states" observation
N_MALLET = max(N_OWN, N_OPP)


def limit_speed(move, cap):
    """Per-frame displacement `move` [..., 2] (metres) shortened to at most `cap` [...] metres."""
    return move * (cap[..., None] / move.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1)


class SelfPlayEnv:
    def __init__(self, world, data, count, seed, *, episode_steps=1200, speed_scale=1.0, possession_s=15.0,
                 centre_s=4.0, stuck_s=4.0, centre_band=0.15, gamma=0.997, approach_own_half=False, states=False,
                 graph=True):
        model, head, mallet, mapping = world["dynamics"], world["head"], world["mallet"], world["mapping"]
        self.n, self.device = count, data.device
        self.data, self.head, self.mallet, self.mapping = data, head, mallet, mapping
        self.dyn = lambda s, a: model.dynamics(s, pred_len=1, actions=a)
        self.episode_steps, self.gamma = episode_steps, float(gamma)
        self.approach_own_half, self.states = bool(approach_own_half), bool(states)
        self.centre_limit, self.possession_limit = round(centre_s * 60), round(possession_s * 60)
        self.stuck_limit, self.band = round(float(stuck_s) * 60), float(centre_band)
        self.speed_limit = (float(speed_scale) * mapping.max_step)[None]
        self.back_left, self.back_right = float(mapping.low[0]), float(mapping.high[2])
        # The arm controller's safety box per mallet, in table metres: a 2 m square around the table centre, so it
        # never binds. It is kept because the trained runs applied it as two matrix products (box frame and back),
        # which round under TF32 on the GPU.
        self.box_axes = torch.eye(2, device=self.device).expand(2, 2, 2).contiguous()
        self.box_half = torch.ones(2, 2, device=self.device)
        # Shaping weights, set by the trainer between steps (device scalars, read by the captured graph).
        self.shaping, self.approach = 0.0, 0.0
        self._weights = {k: torch.zeros((), device=self.device) for k in ("shaping", "approach")}
        dev = self.device
        cal = calibration()
        self.pixel_scale = torch.tensor([cal["pixel_per_metre_x"], cal["pixel_per_metre_y"]], device=dev)
        self.pixel_offset = torch.tensor([cal["pixel_offset_x"], cal["pixel_offset_y"]], device=dev)
        table = cal["table_metres"]
        self.half_extent = torch.tensor([max(abs(table["x_low"]), abs(table["x_high"])),
                                         max(abs(table["y_low"]), abs(table["y_high"]))], device=dev)
        self._puck_scale = torch.tensor([127., 71.], device=dev)
        self.slot_mean = head.slot_mean.reshape(1, 1, -1)
        self.slot_std = head.slot_std.reshape(1, 1, -1).clamp_min(1e-3)

        # Initial rallies. The draws (start, then an unused per-row latency of the arm model the trainer was written
        # with) fix the generator stream that every later reset continues.
        self.generator = torch.Generator(device=dev).manual_seed(seed)
        self.slots, self.settled, _ = data.sample(count, self.generator)      # [n, 10, 4, 256], [n, 9, 4]
        self.slots, self.settled = self.slots.clone(), self.settled.clone()
        self.steps = torch.zeros(count, dtype=torch.long, device=dev)
        self.centre_frames = torch.zeros_like(self.steps)
        xy, presence = head.predict(self.slots)
        self.potential = rules.puck_potential(xy, presence)
        zero = torch.zeros_like(self.steps)
        self.goal = list(rules.goal_step(zero.bool(), zero, zero, zero, zero.bool(), xy, presence)[0])
        self.commanded = self.settled[:, -1].clone()        # each player's own last target (metres)
        self.sent = self.settled[:, -1].clone()             # the last mallet target given to the arm (metres)
        torch.rand(count, device=dev, generator=self.generator)
        self.filtered = mapping.normalize(self.commanded).clone()
        self.timer_frames, self.timer_side = torch.zeros_like(self.steps), torch.zeros_like(self.steps)
        self.stuck_anchor, self.stuck_last = (torch.zeros(count, 2, device=dev) for _ in range(2))
        self.stuck_frames = torch.zeros_like(self.steps)
        self.shape_puck = torch.zeros(count, 2, device=dev)
        mallets_m = mallet.predict(self.slots).reshape(-1, 2, 2)
        self.approach_phi = self._approach_phi(xy, presence, mallets_m)
        self.last_puck = torch.zeros(count, 2, device=dev)
        self.puck_history = torch.zeros(count, N_PUCK, 2, device=dev)
        self.mallet_history = torch.zeros(count, N_MALLET, 2, 2, device=dev)
        self.bad = torch.zeros((), dtype=torch.bool, device=dev)
        self.heads = (head, mallet)
        with torch.no_grad():
            self.feats = [self._frame_features(h, self.slots) for h in self.heads]           # [n, 10, width]
            self.data_feats = [torch.cat([self._frame_features(h, data.slots[i:i + 16])
                                          for i in range(0, data.slots.shape[0], 16)]) for h in self.heads]
        self.use_graph, self.graph = graph, None

    # -- observations -----------------------------------------------------------------
    def _approach_phi(self, xy, presence, mallets_m):
        """[2, n] minus the distance (metres) of each mallet to the puck (its last trusted position); updates it."""
        puck = (xy - self.pixel_offset) / self.pixel_scale
        ok = (presence >= rules.TRUSTED_PRESENCE) & torch.isfinite(presence) & torch.isfinite(puck).all(-1)
        puck = torch.where(ok[:, None], puck, self.shape_puck)
        self.shape_puck = puck
        phi = -(mallets_m - puck[:, None]).norm(dim=-1).T
        if self.approach_own_half:
            phi = phi * torch.stack([puck[:, 0] < 0, puck[:, 0] > 0]).float()
        return phi

    def rule_timer(self):
        """[n] the centre-stall timer as a fraction of its limit."""
        return (self.centre_frames.float() / max(1, self.centre_limit)).clamp(0, 1)

    def possession(self):
        """[2, n]: positive when the puck has been on that player's half, as a fraction of the limit."""
        frac = (self.timer_frames.float() / self.possession_limit).clamp(0, 1) * self.timer_side.float()
        return torch.stack([-frac, frac])

    def state_vector(self):
        """[2, n, 35]: each player's probe readings in its own frame (the right player's rotated by 180 degrees)."""
        timer = self.rule_timer()
        out = []
        for player, flip in ((0, 1.0), (1, -1.0)):
            puck = (self.puck_history * flip).flatten(1)
            own = self.mallet_history[:, :, player] * flip
            opp = self.mallet_history[:, :, 1 - player] * flip
            out.append(torch.cat([(timer * flip)[:, None], puck, own[:, -N_OWN:].flatten(1),
                                  opp[:, -N_OPP:].flatten(1)], -1).clamp(-1, 1))
        return torch.stack(out)

    def observe(self):
        timer = self.rule_timer()
        frames = (self.slots.flatten(2) - self.slot_mean) / self.slot_std            # [n, 10, 1024]
        current = frames[:, -1]
        out = []
        for player, sign in ((0, 1.0), (1, -1.0)):
            identity = torch.zeros(self.n, 2, device=self.device)
            identity[:, player] = 1
            out.append(torch.cat([current, identity, (timer * sign)[:, None]], -1))
        obs = dict(vector=torch.cat([torch.stack(out), self.possession()[..., None]], -1),
                   slot_past=frames[:, :-1].flatten(1))
        if self.states:
            obs["states"] = torch.cat([self.state_vector(), self.possession()[..., None]], -1)
        return obs

    def hold_actions(self):
        """[2, n, 2] each player's own last target, normalized: the action of a player who stands still."""
        return self.mapping.normalize(self.commanded).reshape(-1, 2, 2).transpose(0, 1)

    def check(self):
        """One host read: raise if a world-model or puck-probe output was non-finite since the last check."""
        if bool(self.bad):
            raise RuntimeError("Nonfinite world-model rollout or puck-probe prediction")

    # -- one step, no host reads, state written in place --------------------------------
    @staticmethod
    def _frame_features(h, slots):
        """The per-frame layer of a probe: [..., 4, 256] -> [..., width]."""
        return h.frame((slots.float().flatten(-2) - h.slot_mean) / h.slot_std.clamp_min(1e-3))

    @staticmethod
    def _from_features(h, frames):
        """The rest of the probe on [n, 10, width] per-frame features."""
        _, hidden = h.temporal(frames)
        return h.readout(torch.cat([hidden[-1], frames[:, -1]], -1))

    def _sample(self):
        d, n, gen = self.data, self.n, self.generator
        rows = d.starts[torch.randint(len(d.starts), (n,), device=self.device, generator=gen)]
        ep, t = rows.unbind(-1)
        idx = t[:, None] + torch.arange(-9, 1, device=self.device)
        return d.slots[ep[:, None], idx], d.actions[ep[:, None], idx[:, :-1]], rows

    def move_mallets(self, joint, state):
        """One frame of mallet motion from both players' normalized targets [n, 4] and the commanded, filtered, sent and
        settled tensors of `state` -> (filtered, commanded, sent, mallet positions given to the world model)."""
        m, old = self.mapping, state["commanded"]
        filtered = .75 * state["filtered"] + .25 * joint
        target = m.low + .5 * (filtered + 1) * (m.high - m.low)
        delta = ((target - old).reshape(-1, 2, 2) / m.max_step[None, :, None]).flatten(1)
        tgt = m.step(old, delta)
        tgt = old + limit_speed((tgt - old).reshape(-1, 2, 2), self.speed_limit).reshape(-1, 4)
        sent = tgt.clone()
        sent[:, 0] = sent[:, 0].clamp_min(self.back_left)        # never behind the recorded back line
        sent[:, 2] = sent[:, 2].clamp_max(self.back_right)
        local = torch.einsum("sij,nsj->nsi", self.box_axes, sent.reshape(-1, 2, 2))
        local = torch.maximum(torch.minimum(local, self.box_half[None]), -self.box_half[None])
        sent = torch.einsum("sji,nsj->nsi", self.box_axes, local).reshape(-1, 4)
        # The mallet moves from its last target to the new one, at most the recorded per-frame speed. (Written as
        # offsets from the last target and the last position, as the trained runs computed it, to keep its rounding.)
        sent = state["sent"] + (sent - state["sent"])
        last = state["settled"][:, -1]
        move = (sent - last).reshape(-1, 2, 2)
        move = move / (move.norm(dim=-1, keepdim=True) / m.max_step[None, :, None]).clamp_min(1)
        return filtered, tgt, sent, torch.maximum(torch.minimum(last + move.reshape(-1, 4), m.high), m.low)

    def _core(self, actions, reset):
        n, dev, m, W = self.n, self.device, self.mapping, self._weights
        keep = ~reset
        # Mallet targets.
        joint = actions.reshape(n, 4).clamp(-1, 1)
        potential_before = self.potential
        filtered, tgt, sent, arm = self.move_mallets(joint, vars(self))
        # World model.
        window = torch.cat([self.settled, arm[:, None]], 1)
        prediction = self.dyn(self.slots, window)
        bad = ~torch.isfinite(prediction).all()
        slots = torch.cat([self.slots[:, 1:], prediction[:, None]], 1)
        settled = window[:, 1:]
        steps = self.steps + 1
        # Fresh starts, drawn for every row and kept for the reset rows (then two unused draws, as above).
        c_slots, c_actions, c_sources = self._sample()
        slots = torch.where(reset[:, None, None, None], c_slots, slots)
        settled = torch.where(reset[:, None, None], c_actions, settled)
        torch.rand(n, device=dev, generator=self.generator)
        torch.randint(2, (n,), device=dev, generator=self.generator)
        # Probes on the final slots, from cached per-frame features.
        ep, t0 = c_sources.unbind(-1)
        frame_idx = t0[:, None] + torch.arange(-9, 1, device=dev)
        feats = []
        for k, h in enumerate(self.heads):
            rolled = torch.cat([self.feats[k][:, 1:], self._frame_features(h, prediction)[:, None]], 1)
            feats.append(torch.where(reset[:, None, None], self.data_feats[k][ep[:, None], frame_idx], rolled))
        out = self._from_features(self.head, feats[0])
        xy, presence = (out[:, :2] + 1) * self._puck_scale / 2, out[:, 2].sigmoid()
        mallets_m = (self._from_features(self.mallet, feats[1]) * self.mallet.target_std
                     + self.mallet.target_mean).reshape(-1, 2, 2)
        bad = bad | ~torch.isfinite(xy).all() | ~torch.isfinite(presence).all()
        # Referee. A restarted rally starts with an empty goal memory and timers.
        goal_state = [torch.where(reset, torch.zeros_like(f), f) for f in self.goal]
        goal_state, goal, g_terminal, unknown = rules.goal_step(*goal_state, xy, presence)
        centre_frames = rules.centre_step(self.centre_frames, xy, presence, self.band)
        centre_stall = (centre_frames >= self.centre_limit) & (self.centre_limit > 0) & ~g_terminal
        terminal = g_terminal | centre_stall
        potential = rules.puck_potential(xy, presence)
        truncated = (steps >= self.episode_steps) & ~terminal
        t_frames, t_side, fault = rules.possession_step(self.timer_frames, self.timer_side, xy, presence,
                                                        self.possession_limit, self.band)
        fault = fault & ~terminal
        left_fault, right_fault = fault & (t_side == -1), fault & (t_side == 1)
        s_anchor, s_last, s_frames, stuck, s_side = rules.stuck_step(self.stuck_anchor, self.stuck_last,
                                                                     self.stuck_frames, xy, presence,
                                                                     self.stuck_limit, self.band)
        stuck = stuck & ~terminal & ~fault
        stuck_faults = torch.stack([stuck & (s_side < 0), stuck & (s_side > 0)]).float()
        left_fault, right_fault = left_fault | (stuck & (s_side < 0)), right_fault | (stuck & (s_side > 0))
        fault = fault | stuck
        terminal = terminal | fault
        timeout = truncated & ~terminal
        centre = centre_stall.float()
        vanish = torch.stack([unknown & (t_side == -1), unknown & (t_side == 1)]).float()
        faults = torch.stack([left_fault, right_fault]).float()
        goals = torch.stack([goal, -goal])
        reward = goals - centre / 3 - (faults - stuck_faults) / 3 - stuck_faults / 3 - vanish
        # Shaping (potential-based; zero at absorbing terminals).
        not_term = (~terminal).float()
        shaped = W["shaping"] * (self.gamma * potential * not_term - potential_before)
        reward = reward + torch.stack([shaped, -shaped])
        puck = (xy - self.pixel_offset) / self.pixel_scale
        ok = (presence >= rules.TRUSTED_PRESENCE) & torch.isfinite(presence) & torch.isfinite(puck).all(-1)
        puck = torch.where(ok[:, None], puck, self.shape_puck)
        phi = -(mallets_m - puck[:, None]).norm(dim=-1).T
        if self.approach_own_half:
            phi = phi * torch.stack([puck[:, 0] < 0, puck[:, 0] > 0]).float()
        reward = reward + W["approach"] * (self.gamma * phi * not_term - self.approach_phi)
        events = dict(win=(goals > 0).float(), loss=(goals < 0).float(), unknown=torch.stack([unknown, unknown]).float(),
                      centre_stall=torch.stack([centre, centre]), own_fault=faults,
                      timeout=torch.stack([timeout, timeout]).float(), own_vanish=vanish)
        k2 = keep[None]
        reward = torch.where(k2, reward, 0.0)
        events = {k: torch.where(k2, events[k], 0.0) for k in rules.EVENTS}
        terminal, timeout = terminal & keep, timeout & keep
        # New state.
        r1 = reset[:, None]
        commanded = torch.where(r1, settled[:, -1], tgt)
        self.commanded.copy_(commanded)
        self.sent.copy_(torch.where(r1, settled[:, -1], sent))
        self.slots.copy_(slots)
        self.settled.copy_(settled)
        self.steps.copy_(torch.where(reset, 0, steps))
        self.centre_frames.copy_(torch.where(reset, 0, centre_frames))
        self.potential.copy_(potential)
        for buf, value in zip(self.goal, goal_state):
            buf.copy_(value)
        self.timer_frames.copy_(torch.where(reset, 0, t_frames))
        self.timer_side.copy_(torch.where(reset, 0, t_side))
        self.filtered.copy_(torch.where(r1, m.normalize(commanded), filtered))
        self.shape_puck.copy_(puck)
        r_px = torch.where(torch.isfinite(xy).all(-1)[:, None], xy, s_last)       # a restart is still at its start
        self.stuck_anchor.copy_(torch.where(r1, r_px, s_anchor))
        self.stuck_last.copy_(torch.where(r1, r_px, s_last))
        self.stuck_frames.copy_(torch.where(reset, 0, s_frames))
        self.approach_phi.copy_(phi)
        self.bad.logical_or_(bad)
        for buf, value in zip(self.feats, feats):
            buf.copy_(value)
        if self.states:
            self._sense_states(reset, xy, presence, mallets_m)
        return dict(obs=self.observe(), reward=reward, terminal=terminal, is_last=terminal | timeout, events=events)

    def _sense_states(self, reset, xy, presence, mallets_m):
        """Append the probe readings to the "states" histories (a restarted rally starts a flat history)."""
        puck = (xy - self.pixel_offset) / self.pixel_scale / self.half_extent
        ok = (presence >= rules.TRUSTED_PRESENCE) & torch.isfinite(presence) & torch.isfinite(puck).all(-1)
        puck = torch.where(ok[:, None], puck, self.last_puck)
        self.last_puck.copy_(puck)
        mallets = mallets_m / self.half_extent
        ph = torch.cat([self.puck_history[:, 1:], puck[:, None]], 1)
        mh = torch.cat([self.mallet_history[:, 1:], mallets[:, None]], 1)
        r = reset[:, None, None]
        self.puck_history.copy_(torch.where(r, puck[:, None].expand_as(ph), ph))
        self.mallet_history.copy_(torch.where(r[..., None], mallets[:, None].expand_as(mh), mh))

    # -- public step --------------------------------------------------------------------
    def state_tensors(self):
        return [self.slots, self.settled, self.steps, self.potential, self.centre_frames, *self.goal, self.commanded,
                self.sent, self.filtered, self.timer_frames, self.timer_side, self.shape_puck, self.approach_phi,
                self.stuck_anchor, self.stuck_last, self.stuck_frames, self.last_puck, self.puck_history,
                self.mallet_history, self.bad, *self.feats]

    def _capture(self, actions, reset):
        state = self.state_tensors()
        saved = [s.clone() for s in state]
        gen_state = self.generator.get_state()
        self._in_actions, self._in_reset = actions.clone(), reset.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):                       # warm-up (compiles, cuDNN/cuBLAS plans), then restore
                self._core(self._in_actions, self._in_reset)
        torch.cuda.current_stream().wait_stream(stream)
        for s, v in zip(state, saved):
            s.copy_(v)
        self.generator.set_state(gen_state)
        g = torch.cuda.CUDAGraph()
        g.register_generator_state(self.generator)
        with torch.cuda.graph(g):
            self._out = self._core(self._in_actions, self._in_reset)
        self.graph = g

    @torch.no_grad()
    def step(self, actions, reset):
        """actions [n, 2, 2], reset [n] bool -> dict(obs, reward [2, n], terminal [n], is_last [n], events {[2, n]})."""
        for k, t in self._weights.items():
            t.fill_(float(getattr(self, k)))
        if not self.use_graph:
            return self._core(actions, reset)
        if self.graph is None:
            self._capture(actions, reset)
        self._in_actions.copy_(actions)
        self._in_reset.copy_(reset)
        self.graph.replay()
        out = self._out
        return dict(obs={k: v.clone() for k, v in out["obs"].items()}, reward=out["reward"].clone(),
                    terminal=out["terminal"].clone(), is_last=out["is_last"].clone(),
                    events={k: v.clone() for k, v in out["events"].items()})
