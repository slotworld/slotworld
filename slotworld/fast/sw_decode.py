"""The slot decoder in fused Triton kernels, for any batch (the fused decoder of the throughput tables).

The stock decoder (spatial broadcast 5 x 8 -> four ConvTranspose2d(k5, s2, p2, op1) + ReLU -> 80 x 128 -> centre crop
72 x 128 -> 1x1 RGB and alpha heads -> softmax over the 4 slots -> composite) spends most of its time in the last
transposed conv and in the copies, heads and composite around it. Here:

  layer 0  the input is one slot vector broadcast over the 5 x 8 grid plus a fixed position term, so the conv is
           sum over the valid taps at each output pixel of (slot @ W_tap) + a precomputed conv of the position term:
           one small GEMM (P = slots @ W_all, 25 taps) and a gather-sum (+ ReLU)
  layers 1-3  each transposed conv split into its four output phases (even/odd rows x columns): a regular implicit
           GEMM over that phase's 9, 6, 6 or 4 taps, fp16 inputs, NHWC; bias + ReLU in the epilogue
  layer 3  only the 72 output rows that survive the crop, and the epilogue also applies the RGB/alpha heads, the
           softmax over the 4 slots and the composite, writing the final image (the 128-channel feature map is never
           stored)

Accumulation is fp32 by default (acc16=True: fp16 accumulation, about 1.4x the tensor-core rate on GeForce GPUs; the
setting of the paper's measurements). All kernels use programmatic dependent launch. Per batch size, the tile
configuration of each layer is picked by timing a few candidates on the first call (outside any CUDA graph).
"""
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from .load import require_sm90


@triton.jit
def _l0_proj_kernel(s_ptr, w_ptr, p_ptr, M, K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                    BK: tl.constexpr):
    """P[M, N] = slots[M, K] @ W_all[K, N] (fp16 in, fp32 out)."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    gdc_launch_dependents()
    rm = pm.to(tl.int64) * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mmask = rm < M
    acc = tl.zeros([BM, BN], tl.float32)
    gdc_wait()
    for k0 in tl.static_range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(s_ptr + rm[:, None] * K + rk[None, :], mask=mmask[:, None], other=0.0).to(tl.float16)
        acc = tl.dot(a, tl.load(w_ptr + rk[:, None] * N + rn[None, :]), acc)
    tl.store(p_ptr + rm[:, None] * N + rn[None, :], acc, mask=mmask[:, None])


@triton.jit
def _l0_sum_kernel(p_ptr, tap_ptr, c_ptr, y_ptr, R, NT: tl.constexpr, C: tl.constexpr, OP: tl.constexpr,
                   BR: tl.constexpr):
    """y[bs, o, :] = relu(sum over the valid taps t of P[bs, t, :] + Cpos[o, :]) for rows r = bs * OP + o (NHWC fp16
    out); tap: per output pixel its (at most 9) valid taps, -1 padded."""
    pid = tl.program_id(0)
    gdc_launch_dependents()
    r = pid.to(tl.int64) * BR + tl.arange(0, BR)
    rmask = r < R
    bs = r // OP
    o = r % OP
    rc = tl.arange(0, C)
    acc = tl.load(c_ptr + o[:, None] * C + rc[None, :], mask=rmask[:, None], other=0.0)
    gdc_wait()
    for j in tl.static_range(9):
        t = tl.load(tap_ptr + o * 9 + j, mask=rmask, other=-1)
        acc += tl.load(p_ptr + (bs * NT + t)[:, None] * C + rc[None, :], mask=(rmask & (t >= 0))[:, None], other=0.0)
    tl.store(y_ptr + r[:, None] * C + rc[None, :], tl.maximum(acc, 0.0).to(tl.float16), mask=rmask[:, None])


@triton.jit
def _convt_kernel(x_ptr, w_ptr, b_ptr, tab_ptr, y_ptr, wh_ptr, bh_ptr, R, Hin, Win, M0, HC, OY0,
                  C: tl.constexpr, CO: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  LAST: tl.constexpr, NSLOT: tl.constexpr, ACC16: tl.constexpr, STAGES: tl.constexpr):
    """One output phase (program_id 1: row parity a, column parity b) of ConvTranspose2d(k5, s2, p2, op1) as an
    implicit GEMM over that phase's taps (tab: per phase [count, (dy, dx, tap) * count]). Not LAST: rows are input
    pixels (bs, m, n); writes relu(conv + bias) at (2m + a, 2n + b), NHWC fp16. LAST: rows are (image, m, n, slot)
    with m in [M0, M0 + HC) (the crop), BN = CO; the epilogue applies the heads, the softmax over slots and the
    composite and writes the image (B, 3, 2 HC, 2 Win), rows offset by OY0."""
    pm = tl.program_id(0)
    ph = tl.program_id(1)
    pn = tl.program_id(2)
    gdc_launch_dependents()
    pa = ph // 2
    pb = ph % 2
    rm = pm.to(tl.int64) * BM + tl.arange(0, BM)
    rmask = rm < R
    if LAST:
        slot = rm % NSLOT
        pix = rm // NSLOT
        n = pix % Win
        m = M0 + (pix // Win) % HC
        bs = (pix // (Win * HC)) * NSLOT + slot
    else:
        n = rm % Win
        m = (rm // Win) % Hin
        bs = rm // (Win * Hin)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    KC: tl.constexpr = C // BK
    ntap = tl.load(tab_ptr + ph * 32)
    if ACC16:
        acc = tl.zeros([BM, BN], tl.float16)
    else:
        acc = tl.zeros([BM, BN], tl.float32)
    gdc_wait()
    for it in tl.range(0, ntap * KC, num_stages=STAGES):
        ti = it // KC
        kc = it % KC
        dy = tl.load(tab_ptr + ph * 32 + 1 + ti * 3)
        dx = tl.load(tab_ptr + ph * 32 + 2 + ti * 3)
        t = tl.load(tab_ptr + ph * 32 + 3 + ti * 3)
        iy = m + dy
        ix = n + dx
        valid = rmask & (iy >= 0) & (iy < Hin) & (ix >= 0) & (ix < Win)
        base = ((bs * Hin + iy) * Win + ix) * C + kc * BK
        a = tl.load(x_ptr + base[:, None] + rk[None, :], mask=valid[:, None], other=0.0)
        bw = tl.load(w_ptr + (t * C + kc * BK + rk)[:, None] * CO + rn[None, :])
        if ACC16:
            acc = tl.dot(a, bw, acc, out_dtype=tl.float16)
        else:
            acc = tl.dot(a, bw, acc)
    acc = tl.maximum(acc.to(tl.float32) + tl.load(b_ptr + rn)[None, :], 0.0)
    if LAST:
        rh = tl.arange(0, 16)
        hd = tl.dot(acc.to(tl.float16), tl.load(wh_ptr + rn[:, None] * 16 + rh[None, :])) + tl.load(bh_ptr + rh)[None, :]
        P: tl.constexpr = BM // NSLOT
        h3 = tl.reshape(hd, [P, NSLOT, 16])
        col = rh[None, None, :]
        alpha = tl.sum(tl.where(col == 3, h3, 0.0), 2)
        mx = tl.max(alpha, 1)
        e = tl.exp(alpha - mx[:, None])
        wsm = e / tl.sum(e, 1)[:, None]
        rec = tl.sum(h3 * wsm[:, :, None], 1)
        rp = pm.to(tl.int64) * P + tl.arange(0, P)
        qn = rp % Win
        qm = M0 + (rp // Win) % HC
        qb = rp // (Win * HC)
        HO = 2 * HC
        WO = 2 * Win
        oy = 2 * qm + pa - OY0
        ox = 2 * qn + pb
        ptr = y_ptr + ((qb[:, None] * 3 + rh[None, :]) * HO + oy[:, None]) * WO + ox[:, None]
        tl.store(ptr, rec, mask=(rp < R // NSLOT)[:, None] & (rh[None, :] < 3))
    else:
        Ho = 2 * Hin
        Wo = 2 * Win
        ybase = ((bs * Ho + 2 * m + pa) * Wo + 2 * n + pb) * CO
        tl.store(y_ptr + ybase[:, None] + rn[None, :], acc.to(tl.float16), mask=rmask[:, None])


def _tap_table(device):
    """Per output phase (a, b): [count, (dy, dx, tap) x count] with tap = ky * 5 + kx, ky = 2 ty + a < 5, dy = 1 - ty."""
    tab = torch.zeros(4, 32, dtype=torch.int32)
    for ph in range(4):
        a, b = divmod(ph, 2)
        entries = [(1 - ty, 1 - tx, (2 * ty + a) * 5 + 2 * tx + b) for ty in range(3) for tx in range(3)
                   if 2 * ty + a < 5 and 2 * tx + b < 5]
        tab[ph, 0] = len(entries)
        for i, e in enumerate(entries):
            tab[ph, 1 + 3 * i: 4 + 3 * i] = torch.tensor(e)
    return tab.flatten().to(device)


CONV_CONFIGS = [dict(BM=bm, BN=bn, BK=bk, warps=w, stages=s) for bm, bn, bk, w, s in
                [(64, 128, 64, 4, 3), (64, 128, 64, 8, 3), (128, 128, 64, 8, 3), (128, 128, 32, 8, 4),
                 (64, 64, 64, 4, 3), (32, 128, 64, 4, 3), (32, 64, 64, 4, 3), (64, 32, 64, 4, 3), (32, 32, 64, 4, 3),
                 (128, 64, 64, 4, 3), (256, 128, 32, 8, 3), (16, 64, 64, 4, 3), (16, 128, 64, 4, 3),
                 (32, 64, 128, 4, 2), (32, 32, 128, 4, 2), (64, 64, 128, 4, 2), (16, 32, 128, 2, 2), (16, 64, 128, 4, 2),
                 (32, 64, 32, 4, 4), (64, 64, 32, 4, 4), (128, 128, 64, 8, 2), (64, 128, 32, 4, 4)]]


class FusedDecoder:
    """decoder(slots)[0] for the air hockey SpatialBroadcastDecoder: slots (B, 4, 256) fp32 contiguous -> image
    (B, 3, 72, 128) fp32, in a buffer reused by the next call with the same B. Allocates nothing per call after the
    first for a given B (which also picks the tile configurations), so later calls can be captured in a CUDA graph."""

    def __init__(self, decoder, acc16=False, tune=True, pdl=True, tune_max=None):
        d = decoder
        convs = [d.backbone[i] for i in (0, 2, 4, 6)]
        assert all(isinstance(c, torch.nn.ConvTranspose2d) and c.kernel_size == (5, 5) and c.stride == (2, 2)
                   and c.padding == (2, 2) and c.output_padding == (1, 1) for c in convs)
        assert all(isinstance(d.backbone[i], torch.nn.ReLU) for i in (1, 3, 5, 7))
        dev = convs[0].weight.device
        require_sm90(dev, "FusedDecoder")    # its kernels call griddepcontrol even with pdl=False
        self.dev, self.acc16, self.tune, self.pdl = dev, acc16, tune, pdl
        self.tune_max = tune_max        # batch sizes above it take the first configuration untimed
        self.rh, self.rw = d.resolution
        self.oh, self.ow = d.output_resolution
        H, W = self.rh * 16, self.rw * 16
        assert (H - self.oh) % 4 == 0 and W == self.ow, "crop must keep whole phase rows and every column"
        self.oy0 = (H - self.oh) // 2
        w0 = convs[0].weight.detach().float()                        # (256, 128, 5, 5)
        self.cin0, self.c = w0.shape[0], w0.shape[1]
        self.w_all = w0.permute(0, 2, 3, 1).reshape(self.cin0, 25 * self.c).to(torch.float16).contiguous()
        # the position term's conv (+ bias), and which taps reach each output pixel of layer 0
        with torch.no_grad():
            gy = torch.linspace(-1.0, 1.0, self.rh, device=dev)
            gx = torch.linspace(-1.0, 1.0, self.rw, device=dev)
            coords = torch.stack(torch.meshgrid(gy, gx, indexing="ij"), -1)
            pos = d.pos_embed.project.float()(coords).permute(2, 0, 1)[None]          # (1, 256, 5, 8)
            cpos = F.conv_transpose2d(pos, w0, convs[0].bias.float(), stride=2, padding=2, output_padding=1)
        self.oh0, self.ow0 = 2 * self.rh, 2 * self.rw
        self.cpos = cpos[0].permute(1, 2, 0).reshape(self.oh0 * self.ow0, self.c).contiguous()
        v = torch.zeros(self.oh0, self.ow0, 25)
        for oy in range(self.oh0):
            for ox in range(self.ow0):
                for ky in range(5):
                    for kx in range(5):
                        if (oy + 2 - ky) % 2 == 0 and (ox + 2 - kx) % 2 == 0:
                            iy, ix = (oy + 2 - ky) // 2, (ox + 2 - kx) // 2
                            if 0 <= iy < self.rh and 0 <= ix < self.rw:
                                v[oy, ox, ky * 5 + kx] = 1.0
        v = v.reshape(-1, 25)
        taps = torch.full((v.shape[0], 9), -1, dtype=torch.int32)
        for o in range(v.shape[0]):
            nz = torch.nonzero(v[o]).flatten()
            assert len(nz) <= 9
            taps[o, :len(nz)] = nz.int()
        self.taps = taps.to(dev).contiguous()
        self.ws = [c.weight.detach().float().permute(2, 3, 0, 1).reshape(25, self.c, self.c).to(torch.float16).contiguous()
                   for c in convs[1:]]
        self.bs = [c.bias.detach().float().contiguous() for c in convs[1:]]
        wh = torch.zeros(self.c, 16, device=dev)
        wh[:, :3] = d.image_head.weight.detach().float()[:, :, 0, 0].t()
        wh[:, 3] = d.alpha_head.weight.detach().float()[0, :, 0, 0]
        bh = torch.zeros(16, device=dev)
        bh[:3] = d.image_head.bias.detach().float()
        bh[3] = d.alpha_head.bias.detach().float()[0]
        self.wh, self.bh = wh.to(torch.float16).contiguous(), bh.contiguous()
        self.tab = _tap_table(dev)
        self.state = {}

    def _layer(self, i, x, y, nimg, hin, win, cfg):
        last = i == 2
        nslot = 4
        if last:
            hc = self.oh // 2
            r = nimg * hc * win * nslot
            m0 = self.oy0 // 2
        else:
            hc, m0 = hin, 0
            r = nimg * nslot * hin * win
        bn = self.c if last else cfg["BN"]
        grid = (triton.cdiv(r, cfg["BM"]), 4, self.c // bn)
        _convt_kernel[grid](x, self.ws[i], self.bs[i], self.tab, y, self.wh, self.bh, r, hin, win, m0, hc, self.oy0,
                            C=self.c, CO=self.c, BM=cfg["BM"], BN=bn, BK=cfg["BK"], LAST=last, NSLOT=nslot,
                            ACC16=self.acc16, STAGES=cfg["stages"], num_warps=cfg["warps"], launch_pdl=self.pdl)

    def _setup(self, B):
        bs = B * 4
        st = dict(p=torch.empty(bs, 25 * self.c, device=self.dev),
                  y0=torch.empty(bs, self.oh0, self.ow0, self.c, device=self.dev, dtype=torch.float16),
                  y1=torch.empty(bs, self.oh0 * 2, self.ow0 * 2, self.c, device=self.dev, dtype=torch.float16),
                  y2=torch.empty(bs, self.oh0 * 4, self.ow0 * 4, self.c, device=self.dev, dtype=torch.float16),
                  img=torch.empty(B, 3, self.oh, self.ow, device=self.dev), cfg=[None, None, None])
        self.state[B] = st
        shapes = [(st["y0"], st["y1"], self.oh0, self.ow0), (st["y1"], st["y2"], self.oh0 * 2, self.ow0 * 2),
                  (st["y2"], st["img"], self.oh0 * 4, self.ow0 * 4)]
        for i, (x, y, hin, win) in enumerate(shapes):
            cands = [c for c in CONV_CONFIGS if not (i == 2 and c["BN"] != self.c)]
            if i == 2:
                cands = [c for c in cands if c["BM"] % 4 == 0]
            if not self.tune or (self.tune_max is not None and B > self.tune_max):
                cands = cands[:1]
            best = None
            for c in cands:
                try:
                    self._layer(i, x, y, B, hin, win, c)
                    torch.cuda.synchronize()
                    reps = 20 if B <= 64 else 3
                    times = []
                    for _ in range(3):
                        t0 = time.perf_counter()
                        for _ in range(reps):
                            self._layer(i, x, y, B, hin, win, c)
                        torch.cuda.synchronize()
                        times.append((time.perf_counter() - t0) / reps)
                    dt = min(times)
                except Exception:   # noqa: BLE001  (out of shared memory / registers for this tile)
                    continue
                if best is None or dt < best[0]:
                    best = (dt, c)
            if best is None:
                raise RuntimeError(f"FusedDecoder: no tile configuration of layer {i + 1} runs at batch {B} on "
                                   f"{torch.cuda.get_device_name(self.dev)} (each failed, e.g. out of shared memory)")
            st["cfg"][i] = best[1]
        return st

    def __call__(self, slots):
        B = slots.shape[0]
        assert slots.shape[1:] == (4, self.cin0) and slots.is_contiguous()
        st = self.state.get(B) or self._setup(B)
        bs = B * 4
        _l0_proj_kernel[(triton.cdiv(bs, 16), 25 * self.c // 128)](slots, self.w_all, st["p"], bs, K=self.cin0,
                                                                  N=25 * self.c, BM=16, BN=128, BK=64, num_warps=4,
                                                                  launch_pdl=self.pdl)
        r0 = bs * self.oh0 * self.ow0
        _l0_sum_kernel[(triton.cdiv(r0, 16),)](st["p"], self.taps, self.cpos, st["y0"], r0, NT=25, C=self.c,
                                               OP=self.oh0 * self.ow0, BR=16, num_warps=4, launch_pdl=self.pdl)
        self._layer(0, st["y0"], st["y1"], B, self.oh0, self.ow0, st["cfg"][0])
        self._layer(1, st["y1"], st["y2"], B, self.oh0 * 2, self.ow0 * 2, st["cfg"][1])
        self._layer(2, st["y2"], st["img"], B, self.oh0 * 4, self.ow0 * 4, st["cfg"][2])
        return st["img"]
