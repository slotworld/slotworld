"""The dynamics step in 30 fused Triton kernels, for any number of environments ("fused kernels" setting).

At small batches the stock step (bf16 autocast + torch.compile + one CUDA graph) is ~170 kernels, though the step is
about 1 GFLOP per environment and its weights (28 MB in fp16) fit in L2: every kernel in a graph costs at least ~0.7 us,
cuBLAS picks split-K GEMMs for 40 rows, attention runs a generic kernel and autocast casts every weight on every call.
Here a step is 30 kernels for any batch, made to be captured in one CUDA graph (rows = environment x 40 tokens):

  embed    the action MLP's last layer and the per-slot FiLM projection folded into one matrix; unit-normalised
           slots -> in_proj + temporal position -> FiLM
  per layer (pre-norm, ReLU, 7 layers):
    ln_gemm      LayerNorm1 fused into the QKV GEMM (column x row tiles spread over the GPU)
    attn_out     block-causal attention for one environment and head, times its slice of out_proj, atomically added
                 to the residual (head 0 also adds the residual and the bias)
    ln_gemm      LayerNorm2 fused into FFN1 + ReLU
    gemm_splitk  FFN2 split over K, atomically added to the residual (split 0 adds the residual and the bias)
  out      out_proj of the newest frame's slots + the unit-normalised input slots, unit-normalised (column tiles; per
           environment, the last program to finish normalises)

Kernels launch with programmatic dependent launch (PDL): each loads its weights, then waits for the previous kernel
(griddepcontrol.wait), so launch latency and weight loads overlap the previous kernel.
The residual stream stays fp32 (the RL path, fast_dynamics.py, keeps it in fp16); GEMM inputs and weights are fp16 with
fp32 accumulation; the last layer computes only the newest frame's 4 tokens (its keys and values still cover all 40).
Atomic adds make the low bits run-to-run nondeterministic (fp32 sums in a different order).
"""
import copy

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from .load import check_dynamics, require_sm90


@triton.jit
def _embed_kernel(slots_ptr, act_ptr, e0w, e0b, e1w, e1b, wc, bc, win, bin, pos_ptr, scr_ptr, x_ptr,
                  L: tl.constexpr, H: tl.constexpr, A: tl.constexpr, NS: tl.constexpr, SD: tl.constexpr,
                  D: tl.constexpr, BN: tl.constexpr):
    """x[env, r, cols] = (in_proj(unit(slots[env, r])) + pos[frame]) * (1 + film_scale) + film_shift for this program's
    BN columns (program_id 1 = environment). FiLM for the 10 frames goes through a per-program scratch so each token
    row can pick its frame's row."""
    pid = tl.program_id(0)
    env = tl.program_id(1).to(tl.int64)
    gdc_launch_dependents()
    rf = tl.arange(0, 16)
    fmask = rf < H
    r64 = tl.arange(0, 64)
    r128 = tl.arange(0, 128)
    NSB: tl.constexpr = NS * 2 * BN          # (slot, scale/shift, column) for this program's columns
    rk = tl.arange(0, NSB)
    ns = rk // BN
    col = (ns // 2) * (2 * D) + (ns % 2) * D + pid * BN + rk % BN
    rn = pid * BN + tl.arange(0, BN)
    rs = tl.arange(0, SD)
    w1 = tl.load(e1w + r128[None, :] * 64 + r64[:, None])
    b0 = tl.load(e0b + r64)
    b1 = tl.load(e1b + r128)
    wcs = tl.load(wc + col[None, :] * 128 + r128[:, None])
    bcs = tl.load(bc + col)
    wi = tl.load(win + rn[None, :] * SD + rs[:, None])
    bi = tl.load(bin + rn)
    gdc_wait()
    a1 = tl.zeros([16, 64], tl.float32) + b0[None, :]
    for j in tl.static_range(A):
        aj = tl.load(act_ptr + env * H * A + rf * A + j, mask=fmask, other=0.0)
        a1 += aj[:, None] * tl.load(e0w + r64 * A + j)[None, :]
    a1 = a1 * tl.sigmoid(a1)
    a2 = tl.dot(a1.to(tl.float16), w1) + b1[None, :]
    a2 = (a2 * tl.sigmoid(a2)).to(tl.float16)
    film = tl.dot(a2, wcs) + bcs[None, :]
    scr = scr_ptr + (env * tl.num_programs(0) + pid) * 16 * NSB
    tl.store(scr + rf[:, None] * NSB + rk[None, :], film)
    rm = tl.arange(0, 64)
    mmask = rm < L
    s = tl.load(slots_ptr + (env * L + rm)[:, None] * SD + rs[None, :], mask=mmask[:, None], other=0.0)
    s = s / tl.maximum(tl.sqrt(tl.sum(s * s, 1)), 1e-12)[:, None]
    x = tl.dot(s.to(tl.float16), wi) + bi[None, :]
    fr = rm // NS
    sl = rm % NS
    rj = tl.arange(0, BN)
    x += tl.load(pos_ptr + fr[:, None] * D + rn[None, :], mask=mmask[:, None], other=0.0)
    tl.debug_barrier()
    fb = scr + fr[:, None] * NSB + (sl * 2 * BN)[:, None] + rj[None, :]
    sc = tl.load(fb, mask=mmask[:, None], other=0.0)
    sh = tl.load(fb + BN, mask=mmask[:, None], other=0.0)
    tl.store(x_ptr + (env * L + rm)[:, None] * D + rn[None, :], x * (1.0 + sc) + sh, mask=mmask[:, None])


@triton.jit
def _phys_rows(j, L, NS: tl.constexpr, LASTROWS: tl.constexpr):
    """Logical row j -> residual-stream row: every row, or (LASTROWS) only each environment's newest-frame tokens."""
    if LASTROWS:
        return (j // NS) * L + (L - NS) + j % NS
    else:
        return j


@triton.jit
def _ln_gemm_kernel(x_ptr, g_ptr, b_ptr, w_ptr, bias_ptr, y_ptr, z_ptr, M, L, eps,
                    N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, RELU: tl.constexpr, NS: tl.constexpr,
                    LASTROWS: tl.constexpr, ZB: tl.constexpr, ZN):
    """y[j, :] = (relu)(LayerNorm(x[row(j)]) @ w.T + bias) for this program's BN columns and BM logical rows (D = 384,
    three chunks of 128 kept in registers); also zeroes its share of z (the buffer the next kernel accumulates
    into)."""
    D: tl.constexpr = 384
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    gdc_launch_dependents()
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, 128)
    w0 = tl.load(w_ptr + rn[None, :] * D + rk[:, None])
    w1 = tl.load(w_ptr + rn[None, :] * D + 128 + rk[:, None])
    w2 = tl.load(w_ptr + rn[None, :] * D + 256 + rk[:, None])
    g0 = tl.load(g_ptr + rk)
    g1 = tl.load(g_ptr + 128 + rk)
    g2 = tl.load(g_ptr + 256 + rk)
    b0 = tl.load(b_ptr + rk)
    b1 = tl.load(b_ptr + 128 + rk)
    b2 = tl.load(b_ptr + 256 + rk)
    bias = tl.load(bias_ptr + rn)
    gdc_wait()
    j = pm.to(tl.int64) * BM + tl.arange(0, BM)
    mmask = j < M
    base = x_ptr + _phys_rows(j, L, NS, LASTROWS)[:, None] * D + rk[None, :]
    x0 = tl.load(base, mask=mmask[:, None], other=0.0)
    x1 = tl.load(base + 128, mask=mmask[:, None], other=0.0)
    x2 = tl.load(base + 256, mask=mmask[:, None], other=0.0)
    mean = (tl.sum(x0, 1) + tl.sum(x1, 1) + tl.sum(x2, 1)) / D
    x0 = x0 - mean[:, None]
    x1 = x1 - mean[:, None]
    x2 = x2 - mean[:, None]
    rstd = 1.0 / tl.sqrt((tl.sum(x0 * x0, 1) + tl.sum(x1 * x1, 1) + tl.sum(x2 * x2, 1)) / D + eps)
    acc = tl.dot((x0 * rstd[:, None] * g0[None, :] + b0[None, :]).to(tl.float16), w0)
    acc = tl.dot((x1 * rstd[:, None] * g1[None, :] + b1[None, :]).to(tl.float16), w1, acc)
    acc = tl.dot((x2 * rstd[:, None] * g2[None, :] + b2[None, :]).to(tl.float16), w2, acc)
    acc += bias[None, :]
    if RELU:
        acc = tl.maximum(acc, 0.0)
    tl.store(y_ptr + j[:, None] * N + rn[None, :], acc.to(tl.float16), mask=mmask[:, None])
    if ZB > 0:
        lin = (pm * tl.num_programs(0) + pn).to(tl.int64)
        rz = lin * ZB + tl.arange(0, ZB)
        tl.store(z_ptr + rz, tl.zeros([ZB], tl.float32), mask=rz < ZN)


@triton.jit
def _attn_out_kernel(qkv_ptr, wo_ptr, bo_ptr, xin_ptr, xout_ptr, Q0, scale,
                     L: tl.constexpr, D: tl.constexpr, HD: tl.constexpr, NS: tl.constexpr,
                     BQ: tl.constexpr, BL: tl.constexpr, BH: tl.constexpr, BN: tl.constexpr):
    """Environment e, head h: block-causal attention for query rows Q0.., times the head's slice of out_proj for
    columns c*BN..; added atomically to xout (head 0 adds xin and the bias as well)."""
    h = tl.program_id(0)
    c = tl.program_id(1)
    env = tl.program_id(2).to(tl.int64)
    gdc_launch_dependents()
    rd = tl.arange(0, BH)
    dmask = rd < HD
    rn = c * BN + tl.arange(0, BN)
    wo = tl.load(wo_ptr + rn[None, :] * D + h * HD + rd[:, None], mask=dmask[:, None], other=0.0)
    bo = tl.load(bo_ptr + rn)
    gdc_wait()
    qkv_ptr += env * L * (3 * D)
    xin_ptr += env * L * D
    xout_ptr += env * L * D
    rq = Q0 + tl.arange(0, BQ)
    qmask = rq < L
    rl = tl.arange(0, BL)
    lmask = rl < L
    q = tl.load(qkv_ptr + rq[:, None] * (3 * D) + h * HD + rd[None, :], mask=qmask[:, None] & dmask[None, :], other=0.0)
    k = tl.load(qkv_ptr + rl[:, None] * (3 * D) + D + h * HD + rd[None, :], mask=lmask[:, None] & dmask[None, :], other=0.0)
    v = tl.load(qkv_ptr + rl[:, None] * (3 * D) + 2 * D + h * HD + rd[None, :], mask=lmask[:, None] & dmask[None, :], other=0.0)
    s = tl.dot(q, tl.trans(k)) * scale
    blocked = ((rl[None, :] // NS) > (rq[:, None] // NS)) | (rl[None, :] >= L)
    s = tl.where(blocked, float("-inf"), s)
    m = tl.max(s, 1)
    m = tl.where(m == float("-inf"), 0.0, m)
    p = tl.exp(s - m[:, None])
    p = p / tl.maximum(tl.sum(p, 1), 1e-30)[:, None]
    o = tl.dot(p.to(tl.float16), v).to(tl.float16)
    part = tl.dot(o, wo)
    if h == 0:
        part += tl.load(xin_ptr + rq[:, None] * D + rn[None, :], mask=qmask[:, None], other=0.0) + bo[None, :]
    tl.atomic_add(xout_ptr + rq[:, None] * D + rn[None, :], part, mask=qmask[:, None], sem="relaxed")


@triton.jit
def _gemm_splitk_kernel(h_ptr, w_ptr, bias_ptr, xin_ptr, xout_ptr, M, L,
                        N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                        NS: tl.constexpr, LASTROWS: tl.constexpr):
    """xout[row(j), cols] += h[j, ks] @ w[cols, ks].T (split 0 adds xin and the bias as well)."""
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    pm = tl.program_id(2)
    gdc_launch_dependents()
    rn = pn * BN + tl.arange(0, BN)
    rk = pk * BK + tl.arange(0, BK)
    w = tl.load(w_ptr + rn[None, :] * K + rk[:, None])
    bias = tl.load(bias_ptr + rn)
    gdc_wait()
    j = pm.to(tl.int64) * BM + tl.arange(0, BM)
    mmask = j < M
    rows = _phys_rows(j, L, NS, LASTROWS)
    acc = tl.dot(tl.load(h_ptr + j[:, None] * K + rk[None, :], mask=mmask[:, None], other=0.0), w)
    if pk == 0:
        acc += tl.load(xin_ptr + rows[:, None] * N + rn[None, :], mask=mmask[:, None], other=0.0) + bias[None, :]
    tl.atomic_add(xout_ptr + rows[:, None] * N + rn[None, :], acc, mask=mmask[:, None], sem="relaxed")


@triton.jit
def _out_kernel(x_ptr, slots_ptr, wout, bout, p_ptr, ss_ptr, cnt_ptr, out_ptr, L,
                NS: tl.constexpr, SD: tl.constexpr, BN: tl.constexpr, NPROG: tl.constexpr):
    """Environment e (program_id 1): p[:, cols] = unit(slots[e, last frame])[:, cols] + x[e, last frame] @ wout[cols].T
    + bout[cols] for this program's BN columns (D = 384); row sums of squares added atomically; the last of the
    environment's programs to finish writes p / |p|."""
    D: tl.constexpr = 384
    pid = tl.program_id(0)
    env = tl.program_id(1).to(tl.int64)
    gdc_launch_dependents()
    rn = pid * BN + tl.arange(0, BN)
    rk = tl.arange(0, 128)
    w0 = tl.load(wout + rn[None, :] * D + rk[:, None])
    w1 = tl.load(wout + rn[None, :] * D + 128 + rk[:, None])
    w2 = tl.load(wout + rn[None, :] * D + 256 + rk[:, None])
    bias = tl.load(bout + rn)
    gdc_wait()
    rm = tl.arange(0, 16)
    mmask = rm < NS
    rows = env * L + L - NS + rm
    base = x_ptr + rows[:, None] * D + rk[None, :]
    acc = tl.dot(tl.load(base, mask=mmask[:, None], other=0.0).to(tl.float16), w0)
    acc = tl.dot(tl.load(base + 128, mask=mmask[:, None], other=0.0).to(tl.float16), w1, acc)
    acc = tl.dot(tl.load(base + 256, mask=mmask[:, None], other=0.0).to(tl.float16), w2, acc)
    rs = tl.arange(0, SD)
    s = tl.load(slots_ptr + rows[:, None] * SD + rs[None, :], mask=mmask[:, None], other=0.0)
    inv = 1.0 / tl.maximum(tl.sqrt(tl.sum(s * s, 1)), 1e-12)
    sc = tl.load(slots_ptr + rows[:, None] * SD + rn[None, :], mask=mmask[:, None], other=0.0)
    p = sc * inv[:, None] + acc + bias[None, :]
    p_ptr += env * 16 * SD
    ss_ptr += env * 16
    cnt_ptr += env
    tl.store(p_ptr + rm[:, None] * SD + rn[None, :], p, mask=mmask[:, None])
    tl.atomic_add(ss_ptr + rm, tl.sum(p * p, 1), mask=mmask, sem="relaxed")
    done = tl.atomic_add(cnt_ptr, 1, sem="acq_rel")
    if done == NPROG - 1:
        pall = tl.load(p_ptr + rm[:, None] * SD + rs[None, :], mask=mmask[:, None], other=0.0, cache_modifier=".cg")
        ss = tl.load(ss_ptr + rm, mask=mmask, other=1.0, cache_modifier=".cg")
        tl.store(out_ptr + (env * NS + rm)[:, None] * SD + rs[None, :], pall / tl.maximum(tl.sqrt(ss), 1e-12)[:, None],
                 mask=mmask[:, None])
        tl.store(ss_ptr + rm, tl.zeros([16], tl.float32), mask=mmask)
        tl.atomic_xchg(cnt_ptr, 0, sem="relaxed")


def _pow2(n):
    return 1 << (max(int(n), 1) - 1).bit_length()


class FusedDynamics:
    """model.dynamics(slots, 1, actions) for B environments: slots (B, 10, 4, 256), actions (B, 10, 4), both fp32 and
    contiguous on the GPU. Returns a (B, 1, 4, 256) buffer that the next call with the same B overwrites. Allocates
    nothing per call after the first for a given B, so calls can be captured in a CUDA graph (PDL launches become
    programmatic edges in the graph). Column tiles widen with the row count (tiles=... overrides)."""

    WARPS = dict(ln=8, attn=4, splitk=4, embed=4, out=4)

    def __init__(self, dyn, tiles=None, warps=None):
        check_dynamics(dyn)
        require_sm90(dyn.in_proj.weight.device, "FusedDynamics")
        self.tiles_override = tiles or {}
        self.w = dict(self.WARPS, **(warps or {}))
        d = copy.deepcopy(dyn).float()
        dev = d.in_proj.weight.device
        self.dev = dev
        h16 = lambda t: t.detach().to(torch.float16).contiguous()
        f32 = lambda t: t.detach().float().contiguous()
        self.D, self.SD = d.in_proj.weight.shape
        self.NF = d._num_slots_film
        self.heads = d.transformer.layers[0].self_attn.num_heads
        self.hd = self.D // self.heads
        self.ffn = d.transformer.layers[0].linear1.weight.shape[0]
        enc = d.action_encoder
        self.A = enc[0].weight.shape[1]
        assert (enc[0].weight.shape[0], enc[2].weight.shape[0], enc[4].weight.shape[0]) == (64, 128, self.D)
        assert self.D == 384 and self.ffn % 128 == 0 and self.SD & (self.SD - 1) == 0
        self.in_w, self.in_b = h16(d.in_proj.weight), f32(d.in_proj.bias)
        self.pos = f32(d.temporal_pos.reshape(-1, self.D))
        self.e = [(f32(enc[0].weight), f32(enc[0].bias)), (h16(enc[2].weight), f32(enc[2].bias))]
        fw, e2w, e2b = d.film_per_slot_proj.weight.double(), enc[4].weight.double(), enc[4].bias.double()
        self.wc = (fw @ e2w).to(torch.float16).contiguous()                       # (NF*2*D, 128)
        self.bc = (fw @ e2b + d.film_per_slot_proj.bias.double()).float().contiguous()
        self.out_w, self.out_b = h16(d.out_proj.weight), f32(d.out_proj.bias)
        self.layers = [dict(g1=f32(l.norm1.weight), b1=f32(l.norm1.bias), eps1=l.norm1.eps,
                            g2=f32(l.norm2.weight), b2=f32(l.norm2.bias), eps2=l.norm2.eps,
                            qkv_w=h16(l.self_attn.in_proj_weight), qkv_b=f32(l.self_attn.in_proj_bias),
                            o_w=h16(l.self_attn.out_proj.weight), o_b=f32(l.self_attn.out_proj.bias),
                            f1_w=h16(l.linear1.weight), f1_b=f32(l.linear1.bias),
                            f2_w=h16(l.linear2.weight), f2_b=f32(l.linear2.bias)) for l in d.transformer.layers]
        self.scale = self.hd ** -0.5
        self.state = {}

    def tiles(self, B):
        rows = B * 40
        t = dict(qkv=16, ffn1=16, ffn2_n=32, ffn2_k=128, embed=16, attn_n=64, out=64, pdl=1)
        if rows > 160:
            t.update(qkv=32, ffn1=32, ffn2_n=64)
        if rows > 1280:
            t.update(qkv=64, ffn1=64, ffn2_k=256, attn_n=128)
        t.update(self.tiles_override)
        return t

    def _buffers(self, B, L):
        t = self.tiles(B)
        rows = triton.cdiv(B * L, 64) * 64
        dev = self.dev
        st = dict(t=t, xa=torch.zeros(rows, self.D, device=dev), xb=torch.zeros(rows, self.D, device=dev),
                  qkv=torch.zeros(rows, 3 * self.D, device=dev, dtype=torch.float16),
                  hbuf=torch.zeros(rows, self.ffn, device=dev, dtype=torch.float16),
                  scr=torch.zeros(B, self.D // t["embed"], 16, self.NF * 2 * t["embed"], device=dev),
                  p=torch.zeros(B, 16, self.SD, device=dev), ss=torch.zeros(B, 16, device=dev),
                  cnt=torch.zeros(B, device=dev, dtype=torch.int32), out=torch.zeros(B, 1, 4, self.SD, device=dev),
                  pdl=dict(launch_pdl=bool(t["pdl"])))
        self.state[(B, L)] = st
        return st

    def _ln_gemm(self, st, x, g, b, eps, w, bias, y, z, m, L, bn, relu, last):
        n = w.shape[0]
        bm = 64 if m > 16 else 16
        grid = (n // bn, triton.cdiv(m, bm))
        zn = z.numel()
        _ln_gemm_kernel[grid](x, g, b, w, bias, y, z, m, L, eps, N=n, BM=bm, BN=bn, RELU=relu, NS=4, LASTROWS=last,
                              ZB=_pow2(triton.cdiv(zn, grid[0] * grid[1])), ZN=zn, num_warps=self.w["ln"], **st["pdl"])

    def __call__(self, slots, actions):
        B, h, n, sd = slots.shape
        assert n == 4 and sd == self.SD and h * n <= 64 and slots.is_contiguous() and actions.is_contiguous()
        L, D = h * n, self.D
        st = self.state.get((B, L)) or self._buffers(B, L)
        t = st["t"]
        _embed_kernel[(D // t["embed"], B)](slots, actions, *self.e[0], *self.e[1], self.wc, self.bc, self.in_w,
                                            self.in_b, self.pos, st["scr"], st["xa"], L=L, H=h, A=self.A, NS=n, SD=sd,
                                            D=D, BN=t["embed"], num_warps=self.w["embed"], **st["pdl"])
        last = len(self.layers) - 1
        xa, xb = st["xa"], st["xb"]
        for i, p in enumerate(self.layers):
            lst = i == last
            q0, mq = (L - n, n) if lst else (0, L)
            # xa -> (attention) -> xb -> (FFN) -> xa
            self._ln_gemm(st, xa, p["g1"], p["b1"], p["eps1"], p["qkv_w"], p["qkv_b"], st["qkv"], xb, B * L, L,
                          t["qkv"], False, False)
            _attn_out_kernel[(self.heads, D // t["attn_n"], B)](
                st["qkv"], p["o_w"], p["o_b"], xa, xb, q0, self.scale, L=L, D=D, HD=self.hd, NS=n,
                BQ=64 if mq > 16 else 16, BL=64, BH=_pow2(self.hd), BN=t["attn_n"], num_warps=self.w["attn"],
                **st["pdl"])
            self._ln_gemm(st, xb, p["g2"], p["b2"], p["eps2"], p["f1_w"], p["f1_b"], st["hbuf"], xa, B * mq, L,
                          t["ffn1"], True, lst)
            bm = 64 if B * mq > 16 else 16
            _gemm_splitk_kernel[(D // t["ffn2_n"], self.ffn // t["ffn2_k"], triton.cdiv(B * mq, bm))](
                st["hbuf"], p["f2_w"], p["f2_b"], xb, xa, B * mq, L, N=D, K=self.ffn, BM=bm, BN=t["ffn2_n"],
                BK=t["ffn2_k"], NS=n, LASTROWS=lst, num_warps=self.w["splitk"], **st["pdl"])
        _out_kernel[(sd // t["out"], B)](xa, slots, self.out_w, self.out_b, st["p"], st["ss"], st["cnt"], st["out"], L,
                                         NS=n, SD=sd, BN=t["out"], NPROG=sd // t["out"], num_warps=self.w["out"],
                                         **st["pdl"])
        return st["out"]
