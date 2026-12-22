# Fast inference for the air hockey model

Faster implementations of one SlotWorld step (dynamics, and decoding of the 72 x 128 frame) for the air hockey
model, and the benchmark behind the throughput tables of the paper's appendix
("World model throughput", "By precision and kernel setting").

| File | What it is |
|---|---|
| `fast_dynamics.py` | `FastDynamics`: the dynamics step used for RL ("fp16, RL path"). fp16 with one Triton kernel for the matrix products, and `torch.compile`. |
| `sw_bs1.py` | `FusedDynamics`: the dynamics step as 30 fused Triton kernels for any batch ("fused kernels"). fp16 matrix products with fp32 accumulation. |
| `sw_decode.py` | `FusedDecoder`: the slot decoder in fused Triton kernels. Computes only the rows kept by the crop. |
| `load.py` | Loads the model from a run directory (`last.pth`, `recipe.yaml`) through `main.build_model`. |
| `check_windows.json` | The 128 held-out test windows of the accuracy check, as (rally, frame) into the slot cache. |
| `../scripts/benchmark_throughput.py` | Throughput sweep, accuracy check and FLOP count. |

All three implementations take the model's own modules (`FastDynamics(model)`, `FusedDynamics(model.dynamics)`,
`FusedDecoder(model.decoder)`) and copy their weights; they reproduce the air hockey configuration only (per-slot FiLM,
pre-norm ReLU layers, 4 slots of 256, history 10, d_model 384) and check it on construction. `FusedDynamics` and
`FusedDecoder` reuse their output buffers between calls with the same batch size and allocate nothing after the
first call, so a step can be captured in a CUDA graph.

## Setup

No dependencies beyond `requirements.txt`: Triton ships with PyTorch (torch 2.10 comes with Triton 3.6).

**GPU requirement.** The fused kernels (`sw_bs1.py`, `sw_decode.py`; the settings `fused` and `fp16_fused_decoder`)
use programmatic dependent launch, which needs an NVIDIA GPU of compute capability 9.0 or newer: Hopper (H100, H200)
or Blackwell (B200, RTX 50 series). On older GPUs (A100, RTX 4090, ...) `FusedDynamics` and `FusedDecoder` stop with
an error that says so. Everything else (`FastDynamics`, the RL path, and the `fp32`, `bf16`, `fp16` settings) runs on
any recent NVIDIA GPU. The paper's measurements are on an RTX 5090.

Paths (relative to `slotworld/`, as for the air hockey RL code):

- `checkpoints/airhockey/world/{last.pth, recipe.yaml}`: the air hockey model (`configs/paper/airhockey.yaml`);
  `--world-dir` changes it.
- `data/airhockey_slots/<rally>.npz`: the per-rally slot cache, needed only by `--check`; `--slot-cache` changes it.

## Commands

```bash
cd slotworld
# throughput, every setting, each in a fresh process (about 20 minutes on an RTX 5090)
python scripts/benchmark_throughput.py --setting all --out output/throughput/sweep.jsonl
# one setting, dynamics only
python scripts/benchmark_throughput.py --setting fused --only dynamics --out output/throughput/sweep.jsonl
# accuracy of the RL path and the fused kernels against fp32 on the 128 test windows
python scripts/benchmark_throughput.py --check
# FLOPs per dynamics step and per decoded frame (CPU)
python scripts/benchmark_throughput.py --flops
```

Settings: `fp32` (eager, TF32 off), `bf16` (autocast + `torch.compile`), `bf16_graph` (+ one CUDA graph per step),
`fp16` (the RL path; with decoding, the decoder runs as `bf16`), `fp16_graph`, `fused` (fused dynamics and decoder,
one CUDA graph), `fp16_fused_decoder` (RL-path dynamics with the fused decoder, one CUDA graph). The batch doubles from 1
until a call fails; each row of the output is one batch size (`steps_per_s` = environments x calls per second). The
script refuses a GPU that runs another process, since shared GPUs do not give comparable numbers.

## Expected results

Throughput, environment steps per second, one RTX 5090 (paper, Table "Throughput by setting", measured
with torch 2.11):

| Setting | 1 env | 8 | 64 | Peak (batch) |
|---|---|---|---|---|
| Dynamics, fp32 | 1,211 | 7,273 | 27.4k | 37.9k (1,024) |
| Dynamics, bf16, compiled | 1,226 | 9,193 | 67.9k | 103k (256) |
| Dynamics, bf16, compiled, CUDA graphs | 4,234 | 19.1k | 70.7k | 104k (256) |
| Dynamics, fp16 RL path | 762 | 5,936 | 47.4k | 201k (1,024) |
| Dynamics, fp16 RL path, CUDA graphs | 2,681 | 19.2k | 115k | 201k (512) |
| Dynamics, fused kernels, CUDA graphs | 9,224 | 31.7k | 60.6k | 68.9k (256) |
| With decoding, fp32 | 794 | 1,822 | 2,153 | 2,181 (256) |
| With decoding, bf16, compiled | 928 | 5,545 | 8,681 | 9,196 (256) |
| With decoding, bf16, compiled, CUDA graphs | 2,542 | 6,489 | 8,369 | 8,711 (256) |
| With decoding, fp16 dynamics | 626 | 4,474 | 8,867 | 9,561 (256) |
| With decoding, fp16 dynamics, CUDA graphs | 1,950 | 6,579 | 8,816 | 9,052 (256) |
| With decoding, fused kernels, CUDA graphs | 5,569 | 14.8k | 18.4k | 19.0k (128) |
| With decoding, fp16 dynamics, fused decoder | 2,266 | 11.1k | 21.7k | 22.8k (256) |

`--check`: the fused dynamics deviates from fp32 by 3.1e-6 on average, and the fused decoder reproduces the fp32 image at
80.7 dB PSNR (87.4 dB with fp32 accumulation). The RL path's dynamics deviates by 1.3e-5 on average.

`--flops`: 1.0 GFLOP per dynamics step and 11.3 GFLOP per decoded frame.

## Numbers from outside this code

- **IWS and LPWM** in the paper's throughput tables were measured on the same GPU type and with the same protocol, using
  their own code: our fork of [IWS](https://github.com/WangYixuan12/interactive_world_sim) (commit 3ba69b4, with air
  hockey added) and `taldatech/lpwm` (commit 4cf53c4). The wrappers are not included.
- **In the browser**: the WebGPU numbers come from the interactive demo on the
  [project page](https://slotworld.github.io/), which is not part of this code.
