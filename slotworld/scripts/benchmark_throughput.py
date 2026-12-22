"""World-model throughput of the air hockey model against the number of parallel environments, and the accuracy of
the fused kernels (the throughput tables of the paper's appendix).

    cd slotworld
    python scripts/benchmark_throughput.py --setting all --out output/throughput/sweep.jsonl
    python scripts/benchmark_throughput.py --setting fused --out output/throughput/sweep.jsonl
    python scripts/benchmark_throughput.py --check        # RL path and fused kernels against fp32, 128 test windows
    python scripts/benchmark_throughput.py --flops        # GFLOP per dynamics step and per decoded frame

The fused settings need a Hopper or Blackwell GPU (compute capability 9.0+); on older GPUs they stop with a clear error,
`--setting all` skips them, and --check compares only the RL path's dynamics.

One env step = the next latent state of every environment from its ten-frame slot history and ten actions; with
decoding also that frame rendered to RGB (72 x 128, every slot composited). Settings (one per process; `all` runs each
in a fresh subprocess):

    fp32                eager fp32 with TF32 off (the numerics of every accuracy comparison)
    bf16                bf16 autocast + TF32 + torch.compile (default mode, compiled per batch size)
    bf16_graph          bf16 with channels-last conv weights and the whole step captured as one CUDA graph
    fp16                the RL path (fast/fast_dynamics.py: fp16, Triton GEMMs, compiled); decoding as bf16
    fp16_graph          fp16 with channels-last conv weights and one CUDA graph per step
    fused               fast/sw_bs1.py FusedDynamics (30 Triton kernels) and fast/sw_decode.py FusedDecoder (fp16
                        accumulation), one CUDA graph per step
    fp16_fused_decoder  the RL path's dynamics with FusedDecoder, one CUDA graph per step

Every setting autotunes cuDNN over all algorithms. The batch doubles from 1 until one call fails (out of memory or a
kernel that cannot take the batch; the failure is recorded) or 131,072 environments. Each point: 3 warm-up calls, then
calls until 2 s (at most 200). Inputs are random slot histories of the right shape (the cost does not depend on the
values). Measure on a GPU with no other process on it: the script refuses a GPU with another compute process unless
--allow-busy-gpu is given (rows are then marked).
"""
import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import main  # noqa: E402,F401  (path setup and imports)
from fast.load import SLOT_CACHE, WORLD_DIR, load_world_model, sha256  # noqa: E402

SETTINGS = ("fp32", "bf16", "bf16_graph", "fp16", "fp16_graph", "fused", "fp16_fused_decoder")
GRAPHS = ("bf16_graph", "fp16_graph", "fused", "fp16_fused_decoder")
MAX_ENVS = 1 << 17
SLOTS = (4, 256)
HISTORY = 10
ACTION_DIM = 4


def foreign_gpu_processes():
    """Compute processes of other PIDs on the current GPU (nvidia-smi), or None if it cannot be queried."""
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        index = visible.split(",")[torch.cuda.current_device()] if visible else str(torch.cuda.current_device())
        uuid = subprocess.check_output(["nvidia-smi", "-i", index, "--query-gpu=uuid", "--format=csv,noheader"],
                                       text=True).strip()
        listing = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name",
                                           "--format=csv,noheader,nounits"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    rows = [[p.strip() for p in line.split(",", 2)] for line in listing.splitlines()]
    return [dict(pid=int(r[1]), process=r[2]) for r in rows
            if len(r) == 3 and r[0] == uuid and int(r[1]) != os.getpid()]


def skip_causal_mask_check(model):
    """Pass is_causal=False to the dynamics' nn.TransformerEncoder. Without it the encoder compares the attention mask
    with a causal one on the host on every call (the block-causal mask is not causal, so the answer is always False and
    the outputs are the same); that host synchronisation makes the step impossible to capture in a CUDA graph."""
    enc = model.dynamics.transformer
    forward = type(enc).forward
    enc.forward = lambda src, mask=None, src_key_padding_mask=None, is_causal=None: forward(
        enc, src, mask, src_key_padding_mask, False)


def per_call(fn, min_s=2.0, max_calls=200):
    with torch.no_grad():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        calls, start = 0, time.perf_counter()
        while True:
            fn()
            calls += 1
            if calls % 4 == 0 or calls >= max_calls:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                if elapsed >= min_s or calls >= max_calls:
                    return elapsed / calls


def graphed(fn):
    """fn (static inputs and outputs) captured as one CUDA graph: (replay, graph)."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph):
        fn()
    return graph.replay, graph


def step_functions(model, setting):
    """(dynamics(x, a) -> next slots (B, 4, 256), decode(slots (B, 1, 4, 256)) -> image (B, 3, 72, 128))."""
    bf16 = torch.autocast("cuda", dtype=torch.bfloat16, enabled=setting != "fp32")

    def dyn_plain(x, a):
        with bf16:
            return model.dynamics(x, 1, a)

    def dec_plain(s):
        with bf16:
            return model._decode(s)[0]

    if setting == "fp32":
        return dyn_plain, dec_plain
    if setting in ("fused", "fp16_fused_decoder"):
        from fast.sw_decode import FusedDecoder
        fdec = FusedDecoder(model.decoder, acc16=True)
        dec = lambda s: fdec(s[:, 0])
        if setting == "fused":
            from fast.sw_bs1 import FusedDynamics
            fdyn = FusedDynamics(model.dynamics)
            return (lambda x, a: fdyn(x, a)[:, 0]), dec
    else:
        dec = torch.compile(dec_plain, dynamic=False)
        if setting in ("bf16", "bf16_graph"):
            return torch.compile(dyn_plain, dynamic=False), dec
    from fast.fast_dynamics import FastDynamics
    fast = FastDynamics(model)
    return (lambda x, a: fast.dynamics(x, pred_len=1, actions=a)), dec


def write(out, row):
    print(json.dumps(row), flush=True)
    with out.open("a") as f:
        f.write(json.dumps(row) + "\n")


def sweep(args):
    gpu_others = foreign_gpu_processes()
    if gpu_others and not args.allow_busy_gpu:
        raise SystemExit(f"Other processes on this GPU, throughput would not be comparable: {gpu_others}")
    setting = args.setting
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = setting != "fp32"
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 0
    torch._dynamo.config.cache_size_limit = 64
    model = load_world_model(args.world_dir, "cuda")
    skip_causal_mask_check(model)
    if setting in ("bf16_graph", "fp16_graph"):
        for module in model.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                module.to(memory_format=torch.channels_last)
    dyn, dec = step_functions(model, setting)
    graphs = setting in GRAPHS
    meta = dict(setting=setting, host=socket.gethostname(), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                other_gpu_processes=gpu_others)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cap = min(MAX_ENVS, args.max_batch or MAX_ENVS)
    for decode in [d for d in (False, True) if args.only is None or d == (args.only == "decode")]:
        n = 1
        while n <= cap:
            x = torch.randn(n, HISTORY, *SLOTS, device="cuda")
            acts = torch.zeros(n, HISTORY, ACTION_DIM, device="cuda")
            step = (lambda: dec(dyn(x, acts)[:, None])) if decode else (lambda: dyn(x, acts))
            graph = None
            if graphs:
                try:
                    step, graph = graphed(step)
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    error = f"{type(exc).__name__} while capturing the CUDA graph: {str(exc)[:160]}"
                    write(args.out, dict(meta, decode=decode, envs=n, cuda_graph=True, oom=True, error=error))
                    break
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            row = dict(meta, decode=decode, envs=n, cuda_graph=graphs)
            started = time.perf_counter()
            try:
                seconds = per_call(step)
            except (torch.OutOfMemoryError, RuntimeError) as exc:     # RuntimeError: e.g. cuDNN/cuBLAS at huge batches
                write(args.out, dict(row, oom=True, error=f"{type(exc).__name__}: {str(exc)[:200]}"))
                break
            write(args.out, dict(row, oom=False, ms_per_step=round(seconds * 1e3, 4),
                                 steps_per_s=round(n / seconds, 1),
                                 peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                                 wall_s=round(time.perf_counter() - started, 1)))
            del x, acts, graph, step
            n *= 2


def load_windows(args, count=128):
    """The accuracy check's real test windows: slots (count, 10, 4, 256), actions (count, 10, 4)."""
    if args.windows:
        w = torch.load(args.windows)
        return w["slots"][:count].contiguous(), w["actions"][:count].contiguous()
    index = json.loads((ROOT / "fast/check_windows.json").read_text())["windows"][:count]
    slots, actions, cache = [], [], {}
    for rally, t in index:
        if rally not in cache:
            with np.load(args.slot_cache / f"{rally}.npz") as d:
                cache[rally] = d["slots"].copy(), d["actions"].copy()
        s, a = cache[rally]
        slots.append(s[t - 9:t + 1])
        actions.append(a[t - 8:t + 2])
    return torch.from_numpy(np.stack(slots)).float(), torch.from_numpy(np.stack(actions)).float()


@torch.no_grad()
def check(args):
    """The RL path's dynamics, the fused dynamics and the fused decoder against eager fp32 (TF32 off) on the 128 test
    windows. Dynamics: mean / max |error| of the unit-norm next-frame slots, one window per call (fused also all 128 in
    one call). Decoder: PSNR of the image of each window's last slots (values clamped to [0, 1]), with fp16 accumulation
    (the measured setting) and fp32."""
    from fast.fast_dynamics import LeanDynamics
    from fast.sw_bs1 import FusedDynamics
    from fast.sw_decode import FusedDecoder

    torch.backends.cudnn.benchmark = True
    model = load_world_model(args.world_dir, "cuda")
    S, A = (t.cuda().contiguous() for t in load_windows(args))
    n = len(S)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ref = torch.cat([model.dynamics(S[i:i + 16], 1, A[i:i + 16]).reshape(-1, *SLOTS) for i in range(0, n, 16)])
    rl = LeanDynamics(model.dynamics)
    rl_out = torch.cat([rl(S[i:i + 1], A[i:i + 1]).reshape(1, *SLOTS) for i in range(n)])
    err = lambda o: dict(mean=float((o - ref).abs().mean()), max=float((o - ref).abs().max()))
    result = dict(windows=n, world_sha256=sha256(Path(args.world_dir) / "last.pth"), rl_path_dynamics=err(rl_out))
    if torch.cuda.get_device_capability() < (9, 0):
        print(json.dumps(result, indent=1))
        print(f"{torch.cuda.get_device_name()} is older than compute capability 9.0: fused kernels not checked")
        return result
    fused = FusedDynamics(model.dynamics)
    x, a = torch.zeros(1, HISTORY, *SLOTS, device="cuda"), torch.zeros(1, HISTORY, ACTION_DIM, device="cuda")
    one = []
    for i in range(n):
        x.copy_(S[i:i + 1])
        a.copy_(A[i:i + 1])
        one.append(fused(x, a).reshape(*SLOTS).clone())
    one = torch.stack(one)
    many = fused(S, A).reshape(n, *SLOTS).clone()
    result.update(fused_dynamics_batch1=err(one), fused_dynamics_batch_all=err(many))

    frames = S[:, -1].contiguous()
    ref_img = torch.cat([model.decoder(frames[i:i + 16])[0] for i in range(0, n, 16)]).clamp(0, 1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    psnr = lambda o: round(10 * math.log10(1 / float(((o.clamp(0, 1) - ref_img) ** 2).mean())), 2)
    for acc16 in (True, False):
        dec = FusedDecoder(model.decoder, acc16=acc16)
        x1 = torch.zeros(1, *SLOTS, device="cuda")
        one = []
        for i in range(n):
            x1.copy_(frames[i:i + 1])
            one.append(dec(x1).clone())
        result[f"fused_decoder_{'fp16' if acc16 else 'fp32'}_accumulation"] = dict(
            psnr_batch1=psnr(torch.cat(one)), psnr_batch_all=psnr(dec(frames).clone()))
    print(json.dumps(result, indent=1))
    return result


@torch.no_grad()
def flops(args):
    """FLOPs (2 per multiply-add) of one dynamics step and of decoding one frame, batch 1 (torch.utils.flop_counter;
    the fused attention path of nn.MultiheadAttention is turned off so that every product is counted)."""
    from torch.utils.flop_counter import FlopCounterMode

    model = load_world_model(args.world_dir, "cpu")
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    x, a = torch.randn(1, HISTORY, *SLOTS), torch.zeros(1, HISTORY, ACTION_DIM)
    result = {}
    parts = (("dynamics", lambda: model.dynamics(x, 1, a)), ("decode_one_frame", lambda: model._decode(x[:, -1:])))
    try:
        for name, fn in parts:
            counter = FlopCounterMode(display=False)
            with counter:
                fn()
            result[f"{name}_gflop"] = round(counter.get_total_flops() / 1e9, 3)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    print(json.dumps(result))
    return result


def run():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--setting", choices=SETTINGS + ("all",))
    ap.add_argument("--out", type=Path, default=Path("output/throughput/sweep.jsonl"))
    ap.add_argument("--world-dir", type=Path, default=WORLD_DIR, help="model run directory (last.pth, recipe.yaml)")
    ap.add_argument("--max-batch", type=int, default=None)
    ap.add_argument("--only", choices=("dynamics", "decode"), default=None)
    ap.add_argument("--allow-busy-gpu", action="store_true")
    ap.add_argument("--check", action="store_true", help="accuracy of the fused kernels against fp32")
    ap.add_argument("--slot-cache", type=Path, default=SLOT_CACHE, help="per-rally slot cache (for --check)")
    ap.add_argument("--windows", type=Path, default=None,
                    help="instead of the slot cache: a .pt file with 'slots' (N, 10, 4, 256) and 'actions' (N, 10, 4)")
    ap.add_argument("--flops", action="store_true", help="GFLOP per dynamics step and per decoded frame (CPU)")
    args = ap.parse_args()
    if args.flops:
        return flops(args)
    if args.check:
        return check(args)
    if args.setting is None:
        ap.error("give --setting, --check or --flops")
    if args.setting == "all":
        settings = SETTINGS
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability() < (9, 0):
            settings = tuple(s for s in SETTINGS if "fused" not in s)
            print(f"{torch.cuda.get_device_name()} is older than compute capability 9.0: skipping the fused settings")
        for setting in settings:        # a fresh process per setting: compiled graphs and CUDA graphs do not mix
            cmd = [sys.executable, __file__, "--setting", setting, "--out", str(args.out),
                   "--world-dir", str(args.world_dir)]
            cmd += ["--max-batch", str(args.max_batch)] if args.max_batch else []
            cmd += ["--only", args.only] if args.only else []
            cmd += ["--allow-busy-gpu"] if args.allow_busy_gpu else []
            subprocess.run(cmd, check=True)
        return None
    return sweep(args)


if __name__ == "__main__":
    run()
