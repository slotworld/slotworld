"""The real-time planner: CEM in SlotWorld's latents at every decision, without a policy, value function, referee or reward.

    python -m airhockey.judge --a planner --b <policy .pt> --games 50 --out <dir>

Goal. The latents of recorded frames in which the puck enters a goal (goal_latents) are fitted with a diagonal Gaussian;
its negative log-likelihood per dimension, over the `goal_dims` latent dimensions that say most about the goal, is the
distance of an imagined frame to that goal (goal_gaussian). The cost of an action sequence is the mean distance to the
opponent's goal over the imagined frames, minus `avoid` times the mean distance to the player's own goal (0 on the real
table).

Search. Every decision (`repeat` frames), `rounds` rounds of CEM over `candidates` sequences of `decisions` actions, each
given by `knots` points interpolated linearly. Imagination steps the world model (fp16) and the environment's mallet
commands; the opponent holds its mallet still. A plan is computed while the previous one's first action is played and
starts from the state predicted at the end of that decision.
"""
import time

import torch

from fast.fast_dynamics import FastDynamics

STATE = ("slots", "settled", "commanded", "sent", "filtered")       # the part of SelfPlayEnv's state a rollout needs


def goal_latents(data, mean, std, before=8, confirm=8, count=512):
    """Normalized latents [<= count, 1024] of recorded frames of the puck entering the left and the right goal: the
    visible frames among the last `before` + 1 up to a sighting in the goal mouth that `confirm` unseen frames follow."""
    visible, (x, y) = data.visible.bool(), data.xy.float().unbind(-1)
    mouth = visible & (y >= 18) & (y <= 54)
    gone = torch.ones_like(visible)
    for k in range(1, confirm + 1):
        gone[:, :-k] &= ~visible[:, k:]
    gone[:, -confirm:] = False
    generator = torch.Generator().manual_seed(0)
    out = []
    for inside in (mouth & (x <= 16), mouth & (x >= 111)):
        entry = inside & gone
        near = entry.clone()
        for k in range(1, before + 1):
            near[:, :-k] |= entry[:, k:]
        rows = (near & visible).nonzero()
        if len(rows) > count:
            rows = rows[torch.randperm(len(rows), generator=generator)[:count].to(rows.device)]
        out.append((data.slots[rows[:, 0], rows[:, 1]].float().flatten(1) - mean) / std)
    return out


def goal_gaussian(z, dims):
    """Mean and weight per dimension of a goal's Gaussian. Only the `dims` dimensions with the largest KL divergence from
    the latents' overall distribution (N(0, 1) after normalization) get a weight, scaled to keep the distance's scale."""
    mean, weight = z.mean(0), 1 / z.var(0).clamp_min(1e-2)
    var = 1 / weight
    kl = 0.5 * (var + mean ** 2 - 1 - var.log())
    keep = torch.zeros_like(weight)
    keep[kl.topk(dims).indices] = len(kl) / dims
    return mean, weight * keep


class Planner:
    def __init__(self, env, world, candidates=64, decisions=10, rounds=2, elites=8, std=0.3, knots=4, goal_dims=256,
                 avoid=0.0, repeat=4, seed=0):
        """Plans for one player of every rally of `env` (SelfPlayEnv); world: load_world's dict."""
        self.env, self.K, self.D, self.rounds, self.elites = env, candidates, decisions, rounds, elites
        self.std, self.knots, self.avoid, self.repeat = std, knots, avoid, repeat
        dev, n = env.device, env.n * candidates
        self.dynamics = FastDynamics(world["model"]).dynamics
        self.mean, self.sd = env.slot_mean.reshape(-1), env.slot_std.reshape(-1)
        self.left_goal, self.right_goal = (goal_gaussian(z, goal_dims)
                                           for z in goal_latents(world["train"], self.mean, self.sd))
        # Knots -> actions, linear in between, and back (least squares).
        at = torch.linspace(0, knots - 1, decisions, device=dev)
        low = at.floor().clamp(max=knots - 1).long()
        rows = torch.arange(decisions, device=dev)
        self.interp = torch.zeros(decisions, knots, device=dev)
        self.interp[rows, low] += 1 - (at - low)
        self.interp[rows, (low + 1).clamp(max=knots - 1)] += at - low
        self.fit = torch.linalg.pinv(self.interp)
        self.generator = torch.Generator(device=dev).manual_seed(seed)
        self.warm = torch.zeros(env.n, decisions, 2, device=dev)        # the last plan, one decision on
        self.next = torch.zeros(env.n, 2, device=dev)
        self.start, self.state = ({k: getattr(env, k).repeat_interleave(candidates, 0) for k in STATE} for _ in range(2))
        self.mine, self.theirs = (torch.zeros(n, 2, device=dev) for _ in range(2))
        self.plays_right = torch.zeros(n, dtype=torch.bool, device=dev)
        self.graph, self.plan_ms = None, []

    def _decision(self):
        """Advance the candidates by one decision -> each frame's distance to the opponent's goal and to our own [n, repeat]."""
        s, right = self.state, self.plays_right[:, None]
        joint = torch.where(right, torch.cat([self.theirs, self.mine], 1), torch.cat([self.mine, self.theirs], 1))
        target, own = [], []
        for _ in range(self.repeat):
            filtered, commanded, sent, mallets = self.env.move_mallets(joint, s)
            window = torch.cat([s["settled"], mallets[:, None]], 1)
            prediction = self.dynamics(s["slots"], actions=window)
            new = dict(slots=torch.cat([s["slots"][:, 1:], prediction[:, None]], 1), settled=window[:, 1:],
                       commanded=commanded, sent=sent, filtered=filtered)
            for k in STATE:
                s[k].copy_(new[k])
            z = (prediction.float().flatten(1) - self.mean) / self.sd
            left, right_ = (((z - m) ** 2 * w).mean(1) for m, w in (self.left_goal, self.right_goal))
            target.append(torch.where(self.plays_right, left, right_))
            own.append(torch.where(self.plays_right, right_, left))
        return torch.stack(target, 1), torch.stack(own, 1)

    def _capture(self):
        """_decision as one CUDA graph that reads and updates self.state, self.mine, self.theirs and self.plays_right."""
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            for _ in range(2):                       # compile and warm up
                self._decision()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.out = self._decision()

    def _play(self, action):
        """Run the captured decision with our action [n, 2]."""
        self.mine.copy_(action)
        self.graph.replay()
        return [t.clone() for t in self.out]

    def _score(self, plans):
        """Minus the cost [G, K] of the action sequences [G, K, D, 2] from the start state."""
        for k in STATE:
            self.state[k].copy_(self.start[k])
        target, own = zip(*(self._play(plans[:, :, d].flatten(0, 1)) for d in range(self.D)))
        return (self.avoid * torch.cat(own, 1).mean(1) - torch.cat(target, 1).mean(1)).view(-1, self.K)

    @torch.no_grad()
    def plan(self, side, action, fresh):
        """The best action sequence [G, D, 2] that follows `action` [G, 2], our action of the current decision. side [G]:
        our player; fresh [G]: rallies that started since the last plan (no warm start)."""
        if self.graph is None:
            self._capture()
        env, G, K = self.env, self.env.n, self.K
        rows, dev = torch.arange(G, device=env.device), env.device
        hold = env.hold_actions()
        ours = hold[side, rows][:, None]
        self.theirs.copy_(hold[1 - side, rows].repeat_interleave(K, 0))
        self.plays_right.copy_(side.repeat_interleave(K) == 1)
        for k in STATE:
            self.state[k].copy_(getattr(env, k).repeat_interleave(K, 0))
        self._play(action.repeat_interleave(K, 0))
        for k in STATE:
            self.start[k].copy_(self.state[k])
        base = torch.where(fresh[:, None, None], ours.expand(G, self.D, 2), self.warm)
        mean = torch.einsum("kd,gdx->gkx", self.fit, base).clamp(-1, 1)
        std = torch.full_like(mean, self.std)
        for r in range(self.rounds):
            points = mean[:, None] + std[:, None] * torch.randn(G, K, self.knots, 2, device=dev, generator=self.generator)
            if r == 0:          # a quarter uniform over the action box, the warm start, and holding still
                points[:, K - K // 4:] = torch.rand(G, K // 4, self.knots, 2, device=dev, generator=self.generator) * 2 - 1
                points[:, 0], points[:, 1] = mean, ours
            else:               # keep the best so far
                points[:, 0] = best
            points = points.clamp(-1, 1)
            score = self._score(torch.einsum("dk,gckx->gcdx", self.interp, points))
            elite = points[rows[:, None], score.topk(self.elites, dim=1).indices]
            mean, std = elite.mean(1), elite.std(1).clamp_min(0.02)
            best = points[rows, score.argmax(1)]
        plan = torch.einsum("dk,gkx->gdx", self.interp, best)
        self.warm = torch.cat([plan[:, 1:], plan[:, -1:]], 1)
        return plan

    def act(self, side):
        """Our action [G, 2] for this decision, the first of the plan made one decision ago (a new rally: hold still), and
        the plan for the next one."""
        started = time.perf_counter()
        fresh = self.env.steps < self.repeat
        hold = self.env.hold_actions()[side, torch.arange(self.env.n, device=self.env.device)]
        action = torch.where(fresh[:, None], hold, self.next)
        self.next = self.plan(side, action, fresh)[:, 0]
        torch.cuda.synchronize()
        self.plan_ms.append(1000 * (time.perf_counter() - started))
        return action
