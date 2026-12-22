"""fp16 dynamics step for RL rollouts (the "fp16, RL path" setting of the throughput tables).

FastDynamics(model).dynamics(slots, pred_len=1, actions=window) computes what model.dynamics computes for the
air hockey model (per-slot FiLM actions, block-causal pre-norm Transformer, ReLU, unit-normalised residual output)
with:
  * fp16 weights and activations and an fp16 residual stream (one-step mean |error| against fp32 about 1e-5, against
    about 1e-4 for bf16 autocast, since fp16 has 3 more mantissa bits);
  * the last layer computed only for the newest frame's 4 slot tokens, the only outputs the model returns;
  * the Transformer layers' GEMMs (QKV, out, both FFN layers) as one Triton kernel with fp16 accumulation and the
    bias (+ ReLU) in its epilogue;
  * no host synchronisation, so a step can be captured in a CUDA graph;
  * torch.compile (default mode) for the LayerNorm / FiLM / residual fusions.
"""
import copy

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .load import check_dynamics

_CONFIGS = [triton.Config({"BM": bm, "BN": bn, "BK": bk, "G": 8}, num_stages=st, num_warps=wp)
            for bm, bn, bk, st, wp in [(256, 128, 64, 3, 8), (256, 128, 32, 4, 8), (128, 256, 64, 3, 8), (128, 128, 64, 4, 4)]]


@triton.autotune(configs=_CONFIGS, key=["M", "N", "K"], cache_results=True)       # tuned once per shape, cached on disk
@triton.jit
def _linear16_kernel(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K, RELU: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr):
    """y[M, N] = x[M, K] @ w[N, K].T + b (ReLU), fp16 in/out, fp16 accumulation; K a multiple of BK (checked)."""
    pid = tl.program_id(0)
    num_m, num_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    first_m = pid // (G * num_n) * G
    size_m = min(num_m - first_m, G)
    pm = first_m + (pid % size_m)
    pn = (pid % (G * num_n)) // size_m
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xp = x_ptr + rm[:, None].to(tl.int64) * K + rk[None, :]
    wp = w_ptr + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float16)
    for _ in range(0, K, BK):
        a = tl.load(xp, mask=rm[:, None] < M, other=0.0)
        b = tl.load(wp, mask=rn[None, :] < N, other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float16)
        xp += BK
        wp += BK
    out = acc.to(tl.float32) + tl.load(b_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    if RELU:
        out = tl.maximum(out, 0.0)
    tl.store(y_ptr + rm[:, None].to(tl.int64) * N + rn[None, :], out.to(tl.float16),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


@torch.library.custom_op("slotworld::linear16", mutates_args=())
def linear16(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, relu: bool) -> torch.Tensor:
    """(relu)(x @ w.T + b) for fp16 x [..., K], w [N, K], b [N] in one Triton GEMM with fp16 accumulation."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    M, K = x2.shape
    N = w.shape[0]
    if K % 64 or x.dtype != torch.float16:
        out = torch._addmm_activation(b, x2, w.t()) if relu else F.linear(x2, w, b)
        return out.view(*shape[:-1], N)
    y = torch.empty(M, N, device=x.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    _linear16_kernel[grid](x2, w.contiguous(), b.contiguous(), y, M, N, K, RELU=relu)
    return y.view(*shape[:-1], N)


@linear16.register_fake
def _(x, w, b, relu):
    return x.new_empty(*x.shape[:-1], w.shape[0])


# Flash attention launches one block row per batch entry in a grid dimension capped at 65,535, so larger batches
# go in chunks.
SDPA_BATCH = 32768


def _attention(q, k, v, mask=None):
    if q.shape[0] <= SDPA_BATCH:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return torch.cat([F.scaled_dot_product_attention(q[i:i + SDPA_BATCH], k[i:i + SDPA_BATCH], v[i:i + SDPA_BATCH],
                                                     attn_mask=mask) for i in range(0, q.shape[0], SDPA_BATCH)])


class LeanDynamics:
    """One dynamics step, (slots (B, H, 4, D_slot), actions (B, H, A)) -> next slots (B, 4, D_slot), in fp16."""

    def __init__(self, dyn, n=4):
        check_dynamics(dyn)
        dtype = torch.float16
        d = copy.deepcopy(dyn).float()
        lo = lambda t: t.detach().to(dtype).contiguous()
        self.dyn, self.dtype, self.n = dyn, dtype, n
        self.in_w, self.in_b, self.pos = lo(d.in_proj.weight), lo(d.in_proj.bias), lo(d.temporal_pos)
        self.enc = [(lo(d.action_encoder[i].weight), lo(d.action_encoder[i].bias)) for i in (0, 2, 4)]
        self.film_w, self.film_b, self.nf = lo(d.film_per_slot_proj.weight), lo(d.film_per_slot_proj.bias), d._num_slots_film
        self.out_w, self.out_b = lo(d.out_proj.weight), d.out_proj.bias.detach().float()
        self.layers = [dict(n1=(lo(l.norm1.weight), lo(l.norm1.bias), l.norm1.eps),
                            n2=(lo(l.norm2.weight), lo(l.norm2.bias), l.norm2.eps),
                            qkv_w=lo(l.self_attn.in_proj_weight), qkv_b=lo(l.self_attn.in_proj_bias),
                            o_w=lo(l.self_attn.out_proj.weight), o_b=lo(l.self_attn.out_proj.bias),
                            f1_w=lo(l.linear1.weight), f1_b=lo(l.linear1.bias),
                            f2_w=lo(l.linear2.weight), f2_b=lo(l.linear2.bias)) for l in d.transformer.layers]
        self.heads, self.D = d.transformer.layers[0].self_attn.num_heads, d.in_proj.weight.shape[0]
        for p in self.layers:           # the last layer's separate query and key/value projections, contiguous
            p.update(q_w=p["qkv_w"][:self.D].contiguous(), q_b=p["qkv_b"][:self.D].contiguous(),
                     kv_w=p["qkv_w"][self.D:].contiguous(), kv_b=p["qkv_b"][self.D:].contiguous())
        self.masks = {}

    def _lin(self, x, w, b, relu=False):
        return linear16(x, w, b, relu)

    def _mask(self, h, device):
        if h not in self.masks:
            blocked = self.dyn._causal_mask(h, self.n, device)
            self.masks[h] = torch.zeros(h * self.n, h * self.n, device=device, dtype=self.dtype).masked_fill(
                blocked, float("-inf"))
        return self.masks[h]

    def __call__(self, slots, window):
        B, h, n, _ = slots.shape
        dt, D, H = self.dtype, self.D, self.heads
        hd, L = D // H, h * n
        h_in = F.normalize(slots.float(), dim=-1)
        x = F.linear(h_in.to(dt), self.in_w, self.in_b) + self.pos[:, :h]
        a = window.to(dt)
        a = F.silu(F.linear(a, *self.enc[0]))
        a = F.silu(F.linear(a, *self.enc[1]))
        film = F.linear(F.linear(a, *self.enc[2]), self.film_w, self.film_b).view(B, h, self.nf, 2, D)
        x = (x * (1.0 + film[:, :, :n, 0]) + film[:, :, :n, 1]).flatten(1, 2)
        mask = self._mask(h, slots.device)
        last = len(self.layers) - 1
        for i, p in enumerate(self.layers):
            y = F.layer_norm(x, (D,), *p["n1"])
            if i == last:       # only the newest frame's tokens are returned; that frame sees every token
                kv = self._lin(y, p["kv_w"], p["kv_b"]).view(B, L, 2, H, hd).permute(2, 0, 3, 1, 4)
                q = self._lin(y[:, -n:], p["q_w"], p["q_b"]).view(B, n, H, hd).transpose(1, 2)
                o = _attention(q, kv[0], kv[1])
                x = x[:, -n:]
            else:
                q, k, v = self._lin(y, p["qkv_w"], p["qkv_b"]).view(B, L, 3, H, hd).permute(2, 0, 3, 1, 4)
                o = _attention(q, k, v, mask)
            x = x + self._lin(o.transpose(1, 2).reshape(B, -1, D), p["o_w"], p["o_b"])
            y = F.layer_norm(x, (D,), *p["n2"])
            x = x + self._lin(self._lin(y, p["f1_w"], p["f1_b"], relu=True), p["f2_w"], p["f2_b"])
        delta = F.linear(x[:, -n:], self.out_w).float() + self.out_b
        return F.normalize(h_in[:, -1] + delta, dim=-1)


class FastDynamics:
    """Stands in for the SlotWorld model in the RL environments: .dynamics(slots, pred_len=1, actions=window); every other
    attribute is the model's. compile_mode: "default" (None), "max-autotune-no-cudagraphs", or "none" (eager)."""

    def __init__(self, model, compile_mode=None):
        self.model = model
        self.lean = LeanDynamics(model.dynamics)
        mode = compile_mode or "default"
        self.step = self.lean.__call__ if mode == "none" else torch.compile(
            self.lean.__call__, mode=None if mode == "default" else mode, dynamic=False, fullgraph=True)

    def dynamics(self, slots, pred_len=1, actions=None):
        if pred_len != 1:
            raise ValueError("One frame per environment step")
        return self.step(slots, actions)

    def __getattr__(self, name):
        return getattr(self.model, name)
