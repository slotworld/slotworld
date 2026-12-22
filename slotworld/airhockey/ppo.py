"""PPO pieces: actor-critic MLP, running return scale, GAE, the clipped update with an adaptive learning rate, and the
snapshot opponents' batched forward.

The actor outputs the mean of a Gaussian over the player's two normalized mallet-target channels (the environment
clamps them to [-1, 1]); its mean is the deployed action.
"""
import math
import os

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, inputs, hidden, layers, outputs):
        super().__init__()
        parts, width = [], inputs
        for _ in range(layers):
            parts += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU()]
            width = hidden
        self.body = nn.Sequential(*parts)
        self.head = nn.Linear(width, outputs)

    def forward(self, x):
        return self.head(self.body(x))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, hidden=256, layers=2, critic_hidden=512, init_std=0.5, min_std=0.05, max_std=1.0):
        super().__init__()
        self.actor = MLP(obs_dim, hidden, layers, 2)
        self.critic = MLP(obs_dim, critic_hidden, layers, 1)
        self.log_std = nn.Parameter(torch.full((2,), math.log(init_std)))
        self.min_log, self.max_log = math.log(min_std), math.log(max_std)
        nn.init.orthogonal_(self.actor.head.weight, 0.01)
        nn.init.zeros_(self.actor.head.bias)

    @classmethod
    def from_policy(cls, blob, device="cpu"):
        """The actor-critic of a saved policy file."""
        c = blob["cfg"]
        dim = blob["model"]["actor.body.0.weight"].shape[1]
        net = cls(dim, c["hidden"], c["layers"], c["critic_hidden"], c["init_std"], c["min_std"], c.get("max_std", 1.0))
        net.load_state_dict(blob["model"])
        return net.to(device).eval()

    def dist(self, x):
        mean = self.actor(x)
        std = self.log_std.clamp(self.min_log, self.max_log).exp().expand_as(mean)
        # validate_args=False: the default checks loc/scale/sample on the host (a GPU sync per call).
        return torch.distributions.Normal(mean, std, validate_args=False)

    def value(self, x):
        return self.critic(x).squeeze(-1)


def to_table(action, player, mirror):
    """A policy action in the player's own frame -> the table-frame action. Policies on mirrored inputs (the
    simulator-trained state policy) act in a frame rotated by 180 degrees for the right player (player 1)."""
    if not mirror:
        return action
    sign = 1 - 2 * torch.as_tensor(player, device=action.device).float()
    return action * sign.reshape(sign.shape + (1,) * (action.dim() - sign.dim()))


class ReturnScale:
    """Divide rewards by the running std of discounted returns (per player stream). The running mean, var and count
    live on the device (float64), so a call never reads the GPU from the host."""

    def __init__(self, shape, gamma, device, clip=10.0):
        self.ret = torch.zeros(shape, device=device)
        self.gamma, self.clip = gamma, clip
        self.stats = torch.tensor([0.0, 1.0, 1e-4], dtype=torch.float64, device=device)      # mean, var, count

    def __call__(self, reward, done, mask):
        self.ret = self.ret * self.gamma + reward
        w = mask.to(torch.float64)
        ret = self.ret.double()
        c = w.sum()
        m = (ret * w).sum() / c.clamp_min(1)
        v = ((ret - m) ** 2 * w).sum() / c.clamp_min(1)
        mean, var, count = self.stats.unbind()
        delta, total = m - mean, count + c
        new = torch.stack([mean + delta * c / total,
                           (var * count + v * c + delta ** 2 * count * c / total) / total, total])
        self.stats.copy_(torch.where(c > 0, new, self.stats))
        self.ret = torch.where(done, torch.zeros_like(self.ret), self.ret)
        return (reward / (self.stats[1] + 1e-8).sqrt().float()).clamp(-self.clip, self.clip)

    @property
    def var(self):
        return float(self.stats[1])

    def state_dict(self):
        mean, var, count = self.stats.tolist()
        return dict(mean=mean, var=var, count=count)

    def load_state_dict(self, s):
        self.stats.copy_(torch.tensor([s["mean"], s["var"], s["count"]], dtype=torch.float64))


def gae(reward, value, bootstrap, done, terminal, valid, gamma, lam, final_value, has_final):
    """reward/value/done/terminal/valid [T, ...]; bootstrap [...] = V(obs_T).

    A row's step is invalid when the environment restarted it (its action was ignored); value[t] there is V(the final
    observation of the ended rally). A rally can end inside a decision that spans several frames; then final_value[t]
    (where has_final[t]) is that rally's timeout bootstrap."""
    T = reward.shape[0]
    adv = torch.zeros_like(reward)
    last = torch.zeros_like(bootstrap)
    for t in reversed(range(T)):
        next_value = bootstrap if t == T - 1 else value[t + 1]
        next_value = torch.where(has_final[t], final_value[t], next_value)
        delta = reward[t] + gamma * next_value * (~terminal[t]).float() - value[t]
        last = delta + gamma * lam * (~done[t]).float() * last
        last = torch.where(valid[t], last, torch.zeros_like(last))
        adv[t] = last
    return adv, adv + value


def _minibatch_loss(model, x, action, logp_old, adv, ret, old_value, mu0, sd0, clip, vf_coef, ent_coef, value_clip):
    """PPO loss of one minibatch -> (loss, [pg, v_loss, entropy, approx_kl, clipfrac], KL to the rollout policy)."""
    d = model.dist(x)
    value = model.value(x)
    logp = d.log_prob(action).sum(-1)
    log_ratio = logp - logp_old
    ratio = log_ratio.exp()
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    pg = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    clipped = old_value + (value - old_value).clamp(-value_clip, value_clip)
    v_loss = 0.5 * torch.max((value - ret).pow(2), (clipped - ret).pow(2)).mean()
    entropy = d.entropy().sum(-1).mean()
    loss = pg + vf_coef * v_loss - ent_coef * entropy
    with torch.no_grad():
        sd, mu = d.stddev.detach(), d.mean.detach()
        kl = (torch.log(sd / sd0) + (sd0.pow(2) + (mu0 - mu).pow(2)) / (2 * sd.pow(2)) - 0.5).sum(-1).mean()
        stats = torch.stack([pg.detach(), v_loss.detach(), entropy.detach(), ((ratio - 1) - log_ratio).mean().detach(),
                             ((ratio - 1).abs() > clip).float().mean()])
    return loss, stats, kl


_compiled_loss = None


def minibatch_loss_fn():
    """The minibatch loss (forward and backward) through torch.compile with a dynamic batch size
    (PPO_COMPILE_UPDATE=0: eager)."""
    global _compiled_loss
    if os.environ.get("PPO_COMPILE_UPDATE", "1") != "1":
        return _minibatch_loss
    if _compiled_loss is None:
        _compiled_loss = torch.compile(_minibatch_loss, dynamic=True)
    return _compiled_loss


def make_optimizer(model, lr):
    """Fused Adam with its learning rate as a device tensor, so the KL schedule changes it without a host read."""
    dev = next(model.parameters()).device
    return torch.optim.Adam(model.parameters(), lr=torch.tensor(float(lr), device=dev), eps=1e-5, fused=True)


def ppo_update(model, optimizer, batch, epochs, minibatch, clip, vf_coef, ent_coef, max_grad, desired_kl, lr_bounds,
               value_clip):
    """batch: x [N, D] and past [N, P] (bf16; joined per minibatch), action [N, 2], logp [N], adv [N], ret [N], the
    rollout policy's mean/std [N, 2] and the rollout critic's value [N].

    After every minibatch the learning rate is divided or multiplied by 1.5 to keep the KL between the rollout policy
    and the updated one near `desired_kl` (rsl_rl's adaptive schedule); the critic's change is clipped around its old
    prediction (value_clip)."""
    n = batch["x"].shape[0]
    dev = batch["x"].device
    lr_t = optimizer.param_groups[0]["lr"]
    stats = torch.zeros(5, device=dev)          # pg_loss, v_loss, entropy, approx_kl, clipfrac
    updates = 0
    params = [p for p in model.parameters()]
    loss_fn = minibatch_loss_fn()
    for _ in range(epochs):
        order = torch.randperm(n, device=dev)
        for start in range(0, n - minibatch // 2, minibatch):
            idx = order[start:start + minibatch]
            x = batch["x"][idx].float()
            if "past" in batch:
                x = torch.cat([x, batch["past"][idx].float()], -1)
            loss, mb_stats, kl = loss_fn(model, x, batch["action"][idx], batch["logp"][idx], batch["adv"][idx],
                                         batch["ret"][idx], batch["value"][idx], batch["mean"][idx], batch["std"][idx],
                                         clip, vf_coef, ent_coef, value_clip)
            with torch.no_grad():
                lr_t.copy_(torch.where(kl > 2 * desired_kl, (lr_t / 1.5).clamp_min(lr_bounds[0]),
                                       torch.where((kl > 0) & (kl < desired_kl / 2),
                                                   (lr_t * 1.5).clamp_max(lr_bounds[1]), lr_t)))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_grad, foreach=True)
            optimizer.step()
            stats += mb_stats
            updates += 1
    k = max(1, updates)
    out = dict(zip(("pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac"), (stats / k).tolist()))
    out["lr"] = float(optimizer.param_groups[0]["lr"])
    return out


class OpponentBank:
    """The snapshot opponents' actors as one batched forward: their weights stacked, each layer one bmm over
    [nets, rows, inputs]. Row i plays net i mod k."""

    def __init__(self, n, device):
        self.n, self.device, self.k = n, device, 0

    @torch.no_grad()
    def load(self, nets):
        self.k = len(nets)
        if not self.k:
            return
        bodies = [list(net.actor.body) for net in nets]
        lin = [[m for m in b if isinstance(m, nn.Linear)] for b in bodies]
        norm = [[m for m in b if isinstance(m, nn.LayerNorm)] for b in bodies]
        self.layers = [(torch.stack([l[i].weight.t() for l in lin]), torch.stack([l[i].bias for l in lin])[:, None],
                        torch.stack([nm[i].weight for nm in norm])[:, None], torch.stack([nm[i].bias for nm in norm])[:, None],
                        norm[0][i].eps) for i in range(len(lin[0]))]
        self.head_w = torch.stack([net.actor.head.weight.t() for net in nets])
        self.head_b = torch.stack([net.actor.head.bias for net in nets])[:, None]
        self.std = torch.stack([net.log_std.clamp(net.min_log, net.max_log).exp() for net in nets])[:, None]
        m = -(-self.n // self.k)
        self.rows = torch.arange(m * self.k, device=self.device).view(m, self.k).t().clamp_max(self.n - 1)   # [k, m]

    @torch.no_grad()
    def sample(self, x, player):
        """x [2, n, D] both players' inputs, player [n] the opponent's player -> sampled actions [n, 2]."""
        rows = self.rows
        h = x[player[rows], rows]                                       # [k, m, D]
        for w, b, g, beta, eps in self.layers:
            h = torch.nn.functional.silu(torch.nn.functional.layer_norm(torch.baddbmm(b, h, w), (w.shape[-1],), eps=eps)
                                         * g + beta)
        mean = torch.baddbmm(self.head_b, h, self.head_w)
        act = mean + self.std * torch.randn_like(mean)
        return act.transpose(0, 1).reshape(-1, 2)[:self.n]
