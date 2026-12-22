"""Dataset-level PSNR, SSIM, and LPIPS evaluation on the real bimanual datasets.

The evaluator follows LPWM's image-metric reduction: PIQA returns one value
per frame, values from all inference batches are accumulated, and the final
report contains the global mean and sample standard deviation. Reconstruction
and autoregressive prediction are reported separately.

Example (T-Pushing):

    python evaluate_image_metrics.py \
        --run_dir output/slotworld_tpushing \
        --config configs/sa-mujoco.py \
        --split val \
        --num_episodes 10 \
        --episode_seed 42 \
        --batch_size 2
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import torch as pt
import tqdm

# Match main.py's path setup so this file works both as
# ``python evaluate_image_metrics.py`` from slotworld/ and ``python
# slotworld/evaluate_image_metrics.py`` from the repository root.
_SA_DIR = pathlib.Path(__file__).resolve().parent
if str(_SA_DIR) in sys.path:
    sys.path.remove(str(_SA_DIR))
sys.path.insert(0, str(_SA_DIR))

from tools.config_tools import apply_recipe_override
from tools.utils import Config

from lib.metrics import ReconstructionImageMetrics


@dataclass
class RunningMoments:
    """Numerically stable moments merged from arbitrary-sized frame batches."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, values: pt.Tensor) -> None:
        values = values.detach().reshape(-1).to(device="cpu", dtype=pt.float64)
        batch_count = int(values.numel())
        if batch_count == 0:
            return

        batch_mean = float(values.mean())
        batch_m2 = float(((values - batch_mean) ** 2).sum())
        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            return

        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean += delta * batch_count / total
        self.m2 += batch_m2 + delta * delta * self.count * batch_count / total
        self.count = total

    def summary(self) -> Dict[str, float | int]:
        # torch.std() uses Bessel's correction by default; match LPWM exactly.
        variance = self.m2 / (self.count - 1) if self.count > 1 else 0.0
        variance = max(variance, 0.0)
        return {
            "mean": self.mean,
            "std": math.sqrt(variance),
            "variance": variance,
            "count": self.count,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SlotWorld reconstruction and open-loop image metrics"
    )
    parser.add_argument("--run_dir", required=True,
                        help="Checkpoint directory; recipe.yaml may be in a parent directory")
    parser.add_argument("--config", default="configs/sa-mujoco.py",
                        help="Base Python config used for the run")
    parser.add_argument("--checkpoint", default=None,
                        help="Explicit checkpoint path; otherwise run_dir/last.pth, else the newest .pth in run_dir")
    parser.add_argument("--data_dir", default=None,
                        help="Dataset root; defaults to data_dir saved in recipe.yaml")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--num_episodes", type=int, default=10,
                        help="Whole episodes sampled without replacement")
    parser.add_argument("--episode_seed", type=int, default=42,
                        help="Seed controlling the random episode selection")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Whole episodes processed together; variable lengths are masked")
    parser.add_argument("--perception_chunk_frames", type=int, default=10,
                        help="Full-episode reconstruction timesteps processed at once")
    parser.add_argument("--metric_chunk_frames", type=int, default=32,
                        help="Maximum flattened images sent through PIQA at once")
    parser.add_argument("--decode_chunk_frames", type=int, default=4,
                        help="Future timesteps decoded together per inference batch")
    parser.add_argument("--cond_len", type=int, default=0,
                        help="GT conditioning frames; 0 reads dynamics_cond_len from the "
                             "saved recipe (1 if absent)")
    parser.add_argument("--prediction_horizon", type=int, default=0,
                        help="Future frames per episode; 0 generates through episode end")
    parser.add_argument("--metrics", nargs="+", default=("psnr", "ssim", "lpips"),
                        choices=("psnr", "ssim", "lpips"))
    parser.add_argument("--reconstruction_only", action="store_true",
                        help="Skip autoregressive dynamics evaluation")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--amp_dtype", default="bfloat16", choices=("none", "bfloat16"),
                        help="Autocast on CUDA; the models were trained with bfloat16")
    parser.add_argument("--quantize_uint8", action="store_true",
                        help="Round the model's images to 8 bits before scoring, as if they "
                             "had been written to image files")
    parser.add_argument("--output", default=None,
                        help="JSON output path; default includes split, episode count, and seed")
    return parser.parse_args()


def _channels_first(video: pt.Tensor, device: pt.device) -> pt.Tensor:
    video = video.to(device, non_blocking=True).float()
    if video.ndim == 5 and video.shape[-1] in (1, 3):
        video = video.permute(0, 1, 4, 2, 3).contiguous()
    if video.ndim != 5 or video.shape[2] not in (1, 3):
        raise ValueError(f"expected B,T,C,H,W video, got {tuple(video.shape)}")
    return video


@pt.no_grad()
def _perceive(model: pt.nn.Module, frames: pt.Tensor) -> pt.Tensor:
    slots, _ = model._perceive(model._encode(frames))
    return model._apply_slot_norm(slots)


@pt.no_grad()
def _open_loop_slots(
    model: pt.nn.Module,
    slots: pt.Tensor,
    actions: Optional[pt.Tensor],
    cond_len: int,
    horizon: int,
) -> pt.Tensor:
    max_history = int(model.dynamics.max_history)
    rolling = slots[:, :cond_len]
    predictions = []
    for step in range(horizon):
        history_len = min(rolling.size(1), max_history)
        history = rolling[:, -history_len:]
        action_history = None
        if actions is not None:
            # action[t] causes frame t -> t+1. The final action in this slice
            # therefore creates the next predicted frame.
            history_end = cond_len + step
            history_start = max(0, history_end - history_len)
            action_history = actions[:, history_start:history_end]
        pred = model.dynamics(
            history,
            pred_len=1,
            actions=action_history,
        )
        predictions.append(pred)
        rolling = pt.cat((history, pred.unsqueeze(1)), dim=1)[:, -max_history:]

    return pt.stack(predictions, dim=1)


@pt.no_grad()
def _update_image_metrics(
    metric: ReconstructionImageMetrics,
    prediction: pt.Tensor,
    target: pt.Tensor,
    moments: Dict[str, RunningMoments],
    chunk_frames: int,
    valid_mask: pt.Tensor,
    quantize_uint8: bool,
    step_index: Optional[pt.Tensor] = None,
    per_step: Optional[Dict[str, Dict[int, RunningMoments]]] = None,
) -> None:
    prediction = metric._flatten_images(prediction)
    target = metric._flatten_images(target)
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target shapes differ: {prediction.shape} vs {target.shape}"
        )
    if quantize_uint8:
        prediction = (prediction.float().clamp(0, 1) * 255).round() / 255
    valid_mask = valid_mask.reshape(-1)
    if step_index is not None:
        step_index = step_index.reshape(-1)[valid_mask]
    valid_mask = valid_mask.to(prediction.device)
    prediction = prediction[valid_mask]
    target = target[valid_mask]
    chunk_frames = max(1, int(chunk_frames))
    for start in range(0, prediction.shape[0], chunk_frames):
        end = min(start + chunk_frames, prediction.shape[0])
        values = metric.per_image(
            {metric.pred_key: prediction[start:end]},
            {metric.target_key: target[start:end]},
        )
        for name, current in values.items():
            moments[name].update(current)
            if per_step is not None:
                steps = step_index[start:end]
                for step in steps.unique().tolist():     # prediction steps count from 1
                    per_step[name][step + 1].update(current.reshape(-1).cpu()[steps == step])


def _summarize(moments: Dict[str, RunningMoments]) -> Dict[str, dict]:
    return {name: value.summary() for name, value in moments.items()}


def _format_row(label: str, summary: Dict[str, dict], metrics: Iterable[str]) -> str:
    cells = [label]
    for name in metrics:
        stat = summary.get(name)
        cells.append(
            "n/a" if stat is None
            else f"{stat['mean']:.4f} +/- {stat['std']:.4f}"
        )
    return "  ".join(f"{cell:>24}" for cell in cells)


def _resolve_config_path(config: str) -> pathlib.Path:
    """Resolve a config from either the current directory or the slotworld directory."""
    path = pathlib.Path(config).expanduser()
    candidates = [path] if path.is_absolute() else [path, _SA_DIR / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    checked = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"config file not found; checked: {checked}")


def _collate_full_episodes(samples: list[dict]) -> dict:
    """Pad variable-length episodes while retaining a real-frame mask."""
    lengths = pt.tensor([sample["video"].shape[0] for sample in samples], dtype=pt.long)
    max_len = int(lengths.max())
    first_video = samples[0]["video"]
    video = first_video.new_zeros((len(samples), max_len, *first_video.shape[1:]))
    action = pt.zeros(len(samples), max_len, samples[0]["action"].shape[1])
    for row, sample in enumerate(samples):
        length = int(lengths[row])
        video[row, :length] = sample["video"]
        # Repeating the final observation keeps unused padded rollout state
        # benign; padded positions are excluded from every reported metric.
        video[row, length:] = sample["video"][-1]
        action[row, :length] = sample["action"]
    return {"video": video, "action": action, "lengths": lengths}


def main() -> None:
    args = parse_args()

    # Delay model/dataset imports until after argparse so ``--help`` remains
    # available even in a lightweight environment without training extras.
    from main import ModelAdapter, build_dataset
    from visualize_slots import (
        _find_recipe_file,
        _load_model,
        _load_recipe,
        _resolve_checkpoint,
    )

    # The best_loss/ checkpoints that main.py writes pickle the ModelAdapter
    # under the name __main__.ModelAdapter.
    sys.modules["__main__"].ModelAdapter = ModelAdapter

    run_dir = pathlib.Path(args.run_dir)
    if not run_dir.is_dir():
        raise NotADirectoryError(f"run_dir not found: {run_dir}")

    recipe_file = _find_recipe_file(run_dir)
    recipe_args = _load_recipe(recipe_file)["args"]
    data_dir = args.data_dir or recipe_args["data_dir"]
    if recipe_args["dataset"] != "mujoco":
        raise ValueError(
            "whole-episode evaluation supports the bimanual datasets (dataset: mujoco); "
            f"for air hockey use scripts/eval_airhockey.py, got {recipe_args['dataset']!r}"
        )

    config_file = _resolve_config_path(args.config)
    print(f"[eval] config: {config_file}")
    cfg = Config.fromfile(str(config_file))
    apply_recipe_override(cfg, str(recipe_file))

    checkpoint = _resolve_checkpoint(run_dir, args.checkpoint)
    if args.device == "auto":
        device = pt.device("cuda" if pt.cuda.is_available() else "cpu")
    else:
        device = pt.device(args.device)
    if device.type == "cuda" and not pt.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")

    print(f"[eval] checkpoint: {checkpoint}")
    print(f"[eval] split={args.split} data_dir={data_dir}")
    model = _load_model(checkpoint, recipe_args, device)

    dataset = build_dataset(
        cfg, data_dir, "mujoco", args.split, recipe_args["action_dim"], skip_invalid_files=True
    )
    total_episodes = len(dataset.episode_files)
    if args.num_episodes <= 0:
        raise ValueError("--num_episodes must be positive")
    if args.num_episodes > total_episodes:
        raise ValueError(
            f"requested {args.num_episodes} episodes but {args.split} contains "
            f"only {total_episodes}"
        )
    selected_indices = random.Random(args.episode_seed).sample(
        range(total_episodes), args.num_episodes
    )
    selected_episodes = [
        {
            "episode_idx": episode_idx,
            "name": pathlib.Path(dataset.episode_files[episode_idx]).name,
            "num_frames": dataset._ep_lengths[episode_idx],
        }
        for episode_idx in selected_indices
    ]
    print(
        f"[eval] randomly selected {len(selected_indices)}/{total_episodes} "
        f"whole episodes with seed={args.episode_seed}:"
    )
    for episode in selected_episodes:
        print(
            f"  [{episode['episode_idx']}] {episode['name']} "
            f"({episode['num_frames']} frames)"
        )

    metric = ReconstructionImageMetrics(metrics=args.metrics).to(device).eval()
    reconstruction = {name: RunningMoments() for name in args.metrics}
    prediction = {name: RunningMoments() for name in args.metrics}
    prediction_per_step = {name: defaultdict(RunningMoments) for name in args.metrics}

    cond_len_requested = args.cond_len or recipe_args.get("dynamics_cond_len", 1)
    print(f"[eval] conditioning frames: {cond_len_requested}")
    autocast = lambda: pt.autocast(
        device_type=device.type, dtype=pt.bfloat16,
        enabled=device.type == "cuda" and args.amp_dtype == "bfloat16",
    )

    shortest_episode = min(item["num_frames"] for item in selected_episodes)
    if cond_len_requested < 1 or cond_len_requested >= shortest_episode:
        raise ValueError(
            f"cond_len={cond_len_requested} must be in [1, {shortest_episode - 1}] "
            "for every selected episode"
        )

    episode_batch_size = max(1, int(args.batch_size))
    perception_chunk = max(1, int(args.perception_chunk_frames))
    batches = range(0, len(selected_indices), episode_batch_size)
    for batch_start in tqdm.tqdm(batches, desc="Whole-episode metrics"):
        batch_indices = selected_indices[batch_start:batch_start + episode_batch_size]
        samples = [dataset.get_full_episode(index) for index in batch_indices]
        batch = _collate_full_episodes(samples)
        lengths = batch["lengths"]
        max_length = int(lengths.max())

        # Perception and reconstruction are frame-independent. Stream temporal
        # chunks so 200-frame episodes do not require holding all
        # encoder tokens and decoder feature maps on the GPU simultaneously.
        for frame_start in range(0, max_length, perception_chunk):
            frame_end = min(frame_start + perception_chunk, max_length)
            frames = _channels_first(batch["video"][:, frame_start:frame_end], device)
            with autocast():
                recon = model._decode(_perceive(model, frames))[0]
            valid = (
                pt.arange(frame_start, frame_end).unsqueeze(0)
                < lengths.unsqueeze(1)
            )
            _update_image_metrics(
                metric,
                recon,
                frames,
                reconstruction,
                args.metric_chunk_frames,
                valid,
                args.quantize_uint8,
            )

        if not args.reconstruction_only:
            cond_frames = _channels_first(batch["video"][:, :cond_len_requested], device)
            actions = batch["action"].to(device)
            with autocast():
                cond_slots = _perceive(model, cond_frames)

            horizons = lengths - cond_len_requested
            if args.prediction_horizon > 0:
                horizons = horizons.clamp_max(args.prediction_horizon)
            max_horizon = int(horizons.max())
            with autocast():
                pred_slots = _open_loop_slots(
                    model,
                    cond_slots,
                    actions,
                    cond_len_requested,
                    max_horizon,
                )

            decode_chunk = max(1, int(args.decode_chunk_frames))
            for pred_start in range(0, max_horizon, decode_chunk):
                pred_end = min(pred_start + decode_chunk, max_horizon)
                with autocast():
                    pred_frames = model._decode(
                        pred_slots[:, pred_start:pred_end]
                    )[0]
                target_frames = _channels_first(
                    batch["video"][
                        :,
                        cond_len_requested + pred_start:
                        cond_len_requested + pred_end,
                    ],
                    device,
                )
                valid = pt.arange(pred_start, pred_end).unsqueeze(0) < horizons.unsqueeze(1)
                steps = pt.arange(pred_start, pred_end).unsqueeze(0).expand_as(valid)
                _update_image_metrics(
                    metric,
                    pred_frames,
                    target_frames,
                    prediction,
                    args.metric_chunk_frames,
                    valid,
                    args.quantize_uint8,
                    step_index=steps,
                    per_step=prediction_per_step,
                )

            horizon_by_index = {
                episode_idx: int(horizon)
                for episode_idx, horizon in zip(batch_indices, horizons.tolist())
            }
            for episode in selected_episodes:
                if episode["episode_idx"] in horizon_by_index:
                    episode["prediction_frames"] = horizon_by_index[episode["episode_idx"]]

        if device.type == "cuda":
            pt.cuda.empty_cache()

    recon_summary = _summarize(reconstruction)
    pred_summary = None if args.reconstruction_only else _summarize(prediction)
    result = {
        "checkpoint": str(checkpoint),
        "recipe": str(recipe_file),
        "split": args.split,
        "available_episodes": total_episodes,
        "episodes_evaluated": len(selected_episodes),
        "episode_seed": args.episode_seed,
        "selected_episodes": selected_episodes,
        "quantize_uint8": args.quantize_uint8,
        "reduction": "per_frame_global_mean_and_sample_std",
        "conditioning_frames": None if args.reconstruction_only else cond_len_requested,
        "prediction_horizon_limit": args.prediction_horizon or None,
        "reconstruction": recon_summary,
        "prediction": pred_summary,
        "prediction_per_step": None if args.reconstruction_only else {
            name: {
                "step": sorted(acc),
                "mean": [acc[k].mean for k in sorted(acc)],
                "count": [acc[k].count for k in sorted(acc)],
            }
            for name, acc in prediction_per_step.items()
        },
    }

    print("\n" + "  ".join(f"{name.upper():>24}" for name in ("mode", *args.metrics)))
    print(_format_row("reconstruction", recon_summary, args.metrics))
    if pred_summary is not None:
        print(_format_row("prediction", pred_summary, args.metrics))

    output = (
        pathlib.Path(args.output)
        if args.output
        else run_dir / (
            f"image_metrics_{args.split}_n{args.num_episodes}_"
            f"seed{args.episode_seed}.json"
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(f"\n[eval] saved: {output}")


if __name__ == "__main__":
    main()
