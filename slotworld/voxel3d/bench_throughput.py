"""Environment steps per second against the number of parallel environments, for our model and the 3D World
Simulator's released model, with and without decoding (the paper's 3D throughput table).

One env step is the next latent of every environment from its history and actions (ours: 4 frames of 4 x 256 slots;
theirs: their history of latent grids plus the noised future one, as their step()). With decoding, that latent is also
decoded to the occupancy grid (ours: every slot and the masks; theirs: their convolutional and voxel decoders, dense).
Gaussians and rendering are not included. Our model is built from a recipe with random weights (the weights do not
change the cost).

Configurations, the same for both models:
  fp32     eager float32, TF32 off
  bf16c    bfloat16 autocast with TF32, torch.compile
  bf16max  bf16c with channels-last 3D convolution weights and torch.compile(mode="max-autotune") (CUDA graphs)

Batch sizes double from 1 until a call fails (the failure is recorded); each point is 3 warm-up calls, then calls
until 2 s have passed (at most 200). With decoding, our decoder takes the whole batch in one call, halving the frames
per call when a batch runs out of memory.

    python -m voxel3d.bench_throughput --model ours --recipe configs/voxel3d/cloth.yaml --config bf16max --out output/voxel3d/throughput.jsonl
    python -m voxel3d.bench_throughput --model theirs --theirs data/3dws/hub/checkpoints/cloth --authors_src third_party/3d-world-simulator \\
        --config bf16max --out output/voxel3d/throughput.jsonl
"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import voxel3d  # noqa: F401  (import paths)

import torch
import yaml

CAPS = dict(ours=1 << 17, theirs=1 << 16)
MAX_CHUNKS = 16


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


def out_of_memory(exc):
    if isinstance(exc, torch._dynamo.exc.TorchDynamoException):
        return False
    msg = str(exc)
    return isinstance(exc, torch.OutOfMemoryError) or (isinstance(exc, RuntimeError) and any(
        k in msg for k in ("out of memory", "CUDNN_STATUS", "CUBLAS_STATUS_ALLOC", "cannot take the batch")))


def main(cli):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cli.config != "fp32"
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 0
    torch._dynamo.config.cache_size_limit = 64
    bf16 = torch.autocast("cuda", dtype=torch.bfloat16, enabled=cli.config != "fp32")

    if cli.model == "ours":
        from voxel3d.model import build_model
        args = SimpleNamespace(**yaml.safe_load(Path(cli.recipe).read_text())["args"])
        torch.manual_seed(0)
        model = build_model(args).cuda().eval().float()
        H, N, S, A = int(model.dynamics.max_history), int(args.num_slots), int(args.slot_dim), int(args.action_dim)
        decoder_modules, dynamics = [model.decoder], model.dynamics

        def inputs(n):
            return torch.randn(n, H, N, S, device="cuda"), torch.randn(n, H, A, device="cuda")

        def dyn_plain(x, a):
            with bf16:
                return model.dynamics(x, pred_len=1, actions=a)

        def dec_plain(z):
            with bf16:
                return model._decode(z.reshape(z.shape[0], 1, N, S))[0]
        info = dict(recipe=Path(cli.recipe).name, history=H, latent_numbers=N * S,
                    params_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 3))
    else:
        sys.path.insert(0, str(Path(cli.authors_src).expanduser()))
        from models.world_model import WorldModel
        wm = WorldModel(Path(cli.theirs).expanduser(), fast=False, bf16=cli.config != "fp32", arms=False)
        H = wm.n_hist
        decoder_modules, dynamics = [wm.vae.conv_decoder, wm.vae.decoder], wm.dyn
        z_ep, _ = wm.load_episode()
        C, G = z_ep.shape[1], tuple(z_ep.shape[2:])
        noise_row = [wm.hist_noise] * H + [1.0]

        def inputs(n):
            x = torch.randn(n, H + 1, C, *G, device="cuda")
            a = torch.randn(H + 1, n, 14, device="cuda")
            return x, (a, torch.tensor([noise_row], device="cuda").expand(n, -1).contiguous())

        def dyn_plain(x, a):
            with bf16:
                return wm.dyn(x, a[0], noise_std=a[1], future_only=True)[:, -1]

        def dec_plain(z):
            with bf16:
                return wm.vae.decoder(wm.vae.conv_decoder(z), occ_mask_0=None, use_gt_mask=False)["scene_occ_2"]
        info = dict(history=H, latent_numbers=C * G[0] * G[1] * G[2])

    if cli.config == "bf16max":
        for mod in decoder_modules + [dynamics]:
            for m in mod.modules():
                if isinstance(m, (torch.nn.Conv3d, torch.nn.ConvTranspose3d)):
                    m.to(memory_format=torch.channels_last_3d)
    mode = "max-autotune" if cli.config == "bf16max" else None
    if cli.config == "fp32":
        dyn, dec = dyn_plain, dec_plain
    else:
        dyn = torch.compile(dyn_plain, dynamic=False, mode=mode)
        dec = torch.compile(dec_plain, dynamic=False, mode=mode)

    cap = min(CAPS[cli.model], cli.max_batch or CAPS[cli.model])
    meta = dict(model=cli.model, config=cli.config, host=socket.gethostname(), gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, **info)
    cli.out.parent.mkdir(parents=True, exist_ok=True)

    def write(row):
        print(json.dumps(row), flush=True)
        with cli.out.open("a") as f:
            f.write(json.dumps(row) + "\n")

    chunk_dec = model.decoder if cli.model == "ours" else None
    if chunk_dec is not None:
        meta["train_chunk"] = int(chunk_dec.chunk_size)
    chunk = 0                                    # frames per decoder call (0: the whole batch)
    for decode in [d for d in (False, True) if cli.only is None or d == (cli.only == "decode")]:
        n, retried = 1, False
        while n <= cap:
            row = dict(meta, decode=decode, envs=n, cuda_graph=mode == "max-autotune")
            if decode and chunk_dec is not None:
                row["chunk_frames"] = chunk if 0 < chunk < n else 0
            try:
                if decode and chunk_dec is not None:
                    chunk_dec.chunk_size = (chunk if chunk < n else 0) * N
                x, a = inputs(n)
                inner = (lambda: dec(dyn(x, a))) if decode else (lambda: dyn(x, a))

                def step(inner=inner):
                    if mode:                     # compile's CUDA graphs reuse their output buffers
                        torch.compiler.cudagraph_mark_step_begin()
                    return inner()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                seconds = per_call(step)
            except Exception as exc:
                x = a = inner = step = None
                torch.cuda.empty_cache()
                memory = out_of_memory(exc)
                if memory and decode and chunk_dec is not None and (chunk or n) > 1 and n // max(1, (chunk or n) // 2) <= MAX_CHUNKS:
                    print(f"envs {n}: {chunk} frames per call failed ({type(exc).__name__}); halving", flush=True)
                    chunk = max(1, (chunk or n) // 2)
                    continue
                if not memory and not retried:
                    print(f"envs {n}: {type(exc).__name__}: {str(exc)[:300]}; retrying once", flush=True)
                    retried = True
                    continue
                row.update(oom=True, error=f"{type(exc).__name__}: {str(exc)[:200]}")
                write(row)
                break
            retried = False
            row.update(oom=False, ms_per_step=round(seconds * 1e3, 4), steps_per_s=round(n / seconds, 2),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                       wall_s=round(time.perf_counter() - started, 1))
            write(row)
            del x, a, inner, step
            n *= 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("ours", "theirs"), required=True)
    ap.add_argument("--config", choices=("fp32", "bf16c", "bf16max"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recipe", default="configs/voxel3d/cloth.yaml", help="ours: the recipe that builds the model.")
    ap.add_argument("--theirs", default="", help="theirs: the released task folder.")
    ap.add_argument("--authors_src", default="", help="theirs: checkout of the 3D World Simulator code (README: Dependencies).")
    ap.add_argument("--max-batch", dest="max_batch", type=int, default=0)
    ap.add_argument("--only", choices=("dynamics", "decode"), default=None)
    main(ap.parse_args())
