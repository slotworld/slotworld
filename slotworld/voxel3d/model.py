"""The 3D model: a 3D convolutional encoder, Slot Attention and the dynamics of the 2D model, and a per-slot
voxel decoder.

Slot Attention (``modules.SlotAttention``), the projection onto the hypersphere and the dynamics
(``modules.SlotDynamicsTransformer``) are the 2D model's, imported unchanged. What is new here:

  Cnn3d / VoxelEncoder   four 3D convolutions; tokens are the voxels of the last feature grid
  VoxelDecoder           each slot is broadcast onto a coarse grid and upsampled by residual stages to its own
                         occupancy logit, colour and alpha logit; the slots are blended with a softmax over the alpha
                         logits, as in the 2D decoder
  VoxelSA                the 2D ``SA`` model, decoding a random subset of the frames of each training clip

A voxel grid has 4 channels: occupancy and the RGB colour of occupied voxels. Grids are (C, D, H, W) with the axes
(z, y, x) of the workspace.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import torch as pt
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.checkpoint import checkpoint

from modules import (
    MLP,
    SA,
    BboxEmbedding,
    FrameEncoder,
    GaussianSlotInitializer,
    LearnedSlotInitializer,
    SegMaskEmbedding,
    SlotAttention,
    SlotDynamicsTransformer,
)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------


class Cnn3d(nn.Sequential):
    """Conv3d + ReLU per layer, for voxel grids (B, C, D, H, W)."""

    def __init__(self, in_channel: int, channels: list, kernels: list, strides: list):
        layers = []
        c_in = in_channel
        for c, k, s in zip(channels, kernels, strides):
            layers += [nn.Conv3d(c_in, c, k, stride=s, padding=k // 2), nn.ReLU(inplace=True)]
            c_in = c
        super().__init__(*layers)


class PositionEmbeddingNd(nn.Module):
    """Learned position embedding of a grid with ``num_dims`` axes, on channels-last tensors (B, *grid, C).
    Coordinates run from -1 to 1 on every axis."""

    def __init__(self, num_channel: int, num_dims: int = 3):
        super().__init__()
        self.num_dims = int(num_dims)
        self.project = nn.Linear(self.num_dims, num_channel)

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        assert x.ndim == self.num_dims + 2, f"Expected (B, {self.num_dims} grid axes, C), got {tuple(x.shape)}"
        axes = [pt.linspace(-1.0, 1.0, n, device=x.device, dtype=x.dtype) for n in x.shape[1:-1]]
        coords = pt.stack(pt.meshgrid(*axes, indexing="ij"), dim=-1).unsqueeze(0)
        return x + self.project(coords)


class VoxelEncoder(FrameEncoder):
    """``FrameEncoder`` on a voxel grid: (B, C, D, H, W) -> (B, D' H' W', token_dim)."""

    def forward(self, frames: pt.Tensor) -> pt.Tensor:
        x = self.backbone(frames).movedim(1, -1)       # (B, D', H', W', C')
        x = self.project(self.pos_embed(x))
        return x.flatten(1, -2)


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------


def _num_groups(num_channels: int, requested_groups: int) -> int:
    groups = max(1, min(int(requested_groups), int(num_channels)))
    while num_channels % groups != 0:
        groups -= 1
    return groups


class Upsample(nn.Module):
    """Nearest-neighbour upsampling by 2 (a module, so that it can sit in a Sequential)."""

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        return F.interpolate(x, scale_factor=2, mode="nearest")


class DepthToSpace(nn.Module):
    """3D pixel shuffle: (B, C * 8, D, H, W) -> (B, C, 2D, 2H, 2W)."""

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        b, c, d, h, w = x.shape
        x = x.reshape(b, c // 8, 2, 2, 2, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(b, c // 8, d * 2, h * 2, w * 2)


class ResidualBlock(nn.Module):
    """Pre-norm residual block: x + scale * conv(GELU(GN(conv(GELU(GN(x)))))). The second convolution starts at zero."""

    def __init__(self, channels: int, kernel_size: int = 3, norm_groups: int = 8, residual_scale: float = 0.1):
        super().__init__()
        conv1 = nn.Conv3d(channels, channels, kernel_size, padding=kernel_size // 2)
        conv2 = nn.Conv3d(channels, channels, kernel_size, padding=kernel_size // 2)
        nn.init.zeros_(conv2.weight)
        nn.init.zeros_(conv2.bias)
        self.residual_scale = float(residual_scale)
        groups = _num_groups(channels, norm_groups)
        self.net = nn.Sequential(nn.GroupNorm(groups, channels), nn.GELU(), conv1,
                                 nn.GroupNorm(groups, channels), nn.GELU(), nn.Identity(), conv2)

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        return x + self.residual_scale * self.net(x)


class UpsampleStages(nn.Module):
    """Per stage: upsample by 2, convolution to the stage's channels, GroupNorm, GELU, residual blocks."""

    def __init__(self, in_channel: int, channels: list, kernel_size: int = 3, num_res_blocks: int = 2,
                 norm_groups: int = 8, residual_scale: float = 0.1):
        super().__init__()
        layers, c_in = [], in_channel
        for c_out in channels:
            layers += [Upsample(), nn.Conv3d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                       nn.GroupNorm(_num_groups(c_out, norm_groups), c_out), nn.GELU()]
            layers += [ResidualBlock(c_out, kernel_size, norm_groups, residual_scale) for _ in range(num_res_blocks)]
            c_in = c_out
        self.net = nn.Sequential(*layers)

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        return self.net(x)


class FineStage(nn.Module):
    """The last decoder stage, run on each slot's features: residual blocks at the coarse grid, a 1x1 convolution to
    8 x c_out channels and a depth-to-space shuffle to the full grid. No k^3 convolution runs at full resolution."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int = 3, num_res_blocks: int = 2, norm_groups: int = 8,
                 residual_scale: float = 0.1):
        super().__init__()
        layers = [ResidualBlock(c_in, kernel_size, norm_groups, residual_scale) for _ in range(num_res_blocks)]
        layers += [nn.GroupNorm(_num_groups(c_in, norm_groups), c_in), nn.GELU(), nn.Conv3d(c_in, c_out * 8, 1),
                   DepthToSpace(), nn.GELU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x: pt.Tensor) -> pt.Tensor:
        return self.net(x)


def _ndhwc_input(module, inputs):
    """Forward pre-hook: the input of a 3D convolution in channels_last_3d."""
    x = inputs[0]
    return (x.contiguous(memory_format=pt.channels_last_3d),) + tuple(inputs[1:]) if x.dim() == 5 else None


class VoxelDecoder(nn.Module):
    """Slots (B, N, S) -> blended grid (B, C, D, H, W), masks (B, N, 1, D, H, W) and alpha logits (same shape).

    Each slot (times ``slot_scale``) is broadcast onto the coarse grid ``resolution``, a position embedding is added,
    ``backbone`` and ``fine`` upsample it to the full grid, and 1x1 heads read the slot's grid (occupancy logit and
    colour, ``image_head``) and its alpha logit (``alpha_head``). A softmax over the slots of the alpha logits gives
    the masks; the output is sum_k mask_k * grid_k.

    ``chunk_size`` slot grids are decoded at a time (activation checkpointing per chunk in training with
    ``checkpoint_chunks``); ``channels_last`` keeps every 3D convolution in NDHWC, which changes only the speed.
    """

    def __init__(self, resolution, pos_embed: nn.Module, backbone: nn.Module, fine: nn.Module, image_head: nn.Module,
                 alpha_head: nn.Module, output_resolution=None, slot_scale: float = 1.0, chunk_size: int = 0,
                 checkpoint_chunks: bool = False, channels_last: bool = False):
        super().__init__()
        self.resolution = tuple(int(v) for v in resolution)
        self.pos_embed = pos_embed
        self.backbone = backbone
        self.fine = fine
        self.image_head = image_head
        self.alpha_head = alpha_head
        self.output_resolution = tuple(int(v) for v in output_resolution) if output_resolution is not None else None
        self.slot_scale = float(slot_scale)
        self.chunk_size = int(chunk_size)
        self.checkpoint_chunks = bool(checkpoint_chunks)
        self.channels_last = bool(channels_last)
        if self.channels_last:
            for m in self.modules():
                if isinstance(m, nn.Conv3d):
                    m.weight.data = m.weight.data.contiguous(memory_format=pt.channels_last_3d)
                    m.register_forward_pre_hook(_ndhwc_input)

    def feature_module(self) -> nn.Module:
        """The module whose output is the full-resolution per-slot feature grid (read by the image head)."""
        return self.fine

    def match_output_resolution(self, x: pt.Tensor) -> pt.Tensor:
        """Centre-crop to ``output_resolution`` (trilinear resize if the grid is smaller)."""
        target = self.output_resolution
        if target is None or tuple(x.shape[-3:]) == target:
            return x
        if all(s >= t for s, t in zip(x.shape[-3:], target)):
            o = [(s - t) // 2 for s, t in zip(x.shape[-3:], target)]
            return x[..., o[0]:o[0] + target[0], o[1]:o[1] + target[1], o[2]:o[2] + target[2]]
        return F.interpolate(x, size=target, mode="trilinear", align_corners=False)

    def forward(self, slots: pt.Tensor, return_features: bool = False):
        """With ``return_features`` also the per-slot full-resolution features (B * N, C, D, H, W)."""
        b, n, _ = slots.shape
        flat = slots.flatten(0, 1)
        pieces = []
        for part in flat.split(self.chunk_size or flat.shape[0]):
            if self.checkpoint_chunks and self.training and pt.is_grad_enabled():
                pieces.append(checkpoint(self._decode_flat, part, return_features, use_reentrant=False))
            else:
                pieces.append(self._decode_flat(part, return_features))
        grids = pt.cat([p[0] for p in pieces]).unflatten(0, (b, n))
        alpha_logits = pt.cat([p[1] for p in pieces]).unflatten(0, (b, n))
        masks = alpha_logits.softmax(dim=1)
        recon = (masks * grids).sum(dim=1)
        if return_features:
            return recon, masks, alpha_logits, pt.cat([p[2] for p in pieces])
        return recon, masks, alpha_logits

    def _broadcast(self, slots: pt.Tensor) -> pt.Tensor:
        b, d = slots.shape
        x = (slots * self.slot_scale).view(b, 1, 1, 1, d).expand(b, *self.resolution, d).contiguous()
        x = self.pos_embed(x).movedim(-1, 1)
        return x.contiguous(memory_format=pt.channels_last_3d) if self.channels_last else x.contiguous()

    def _decode_flat(self, slots: pt.Tensor, return_features: bool = False):
        x = self.match_output_resolution(self.fine(self.backbone(self._broadcast(slots))))
        return (self.image_head(x), self.alpha_head(x)) + ((x,) if return_features else ())


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class VoxelSA(SA):
    """``SA`` with frame-subsampled decoding in training: ``train_decode_frames`` = K random frames of each clip are
    decoded (drawn per clip at every step; ``recon_frame_idx`` (B, K) says which). The decoder is a per-frame function,
    so the reconstruction loss on K frames is an unbiased estimate of the loss on all of them; encoder, Slot Attention,
    dynamics and the consistency loss see every frame. Evaluation decodes every frame."""

    def __init__(self, *args, train_decode_frames: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.train_decode_frames = int(train_decode_frames)

    def pred_target_times(self, num_frames: int) -> list:
        """The frame each row of ``pred_slots`` predicts (anchor-major, as ``_build_true_slots``)."""
        t0 = self._dynamics_anchor_start()
        return [t + s for t in range(t0, num_frames) for s in range(min(self.dynamics_pred_len, num_frames - t))]

    def forward(self, frames: pt.Tensor, actions: pt.Tensor = None) -> dict:
        tokens = self._encode(frames)
        slots, attn_maps = self._perceive(tokens)
        slots = self._apply_slot_norm(slots)

        recon_frame_idx = None
        k = self.train_decode_frames
        if self.training and 0 < k < slots.size(1):
            b, t, n, d = slots.shape
            recon_frame_idx = pt.rand(b, t, device=slots.device).argsort(dim=1)[:, :k].sort(dim=1).values
            recon, masks, segment = self._decode(slots.gather(1, recon_frame_idx[:, :, None, None].expand(-1, -1, n, d)))
        else:
            recon, masks, segment = self._decode(slots)

        dyn_slots = slots
        if self.training and self.slot_noise_scale > 0:
            dyn_slots = self._apply_slot_norm(slots + pt.randn_like(slots) * self.slot_noise_scale)
        pred_slots = true_slots = None
        if slots.size(1) > 1:
            pred_slots = self._predict(dyn_slots, actions=actions)
            true_slots = self._build_true_slots(slots)
        return dict(recon=recon, recon_frame_idx=recon_frame_idx, masks=masks, segment=segment, slots=slots,
                    attn_maps=attn_maps, pred_slots=pred_slots, true_slots=true_slots)


def build_model(args) -> VoxelSA:
    """The 3D model from recipe arguments (``args``: a namespace with the keys of configs/voxel3d/*.yaml)."""
    slot_dim, token_dim, num_slots = int(args.slot_dim), int(args.token_dim), int(args.num_slots)
    enc_channels = list(args.enc_channels)
    dec_channels = list(args.dec_channels)
    n_enc = len(enc_channels)
    image_channels = int(getattr(args, "image_channels", 4))
    kernel = int(getattr(args, "decoder_kernel_size", 3))
    res_blocks = int(getattr(args, "decoder_res_blocks", 2))
    groups = int(getattr(args, "decoder_norm_groups", 8))
    res_scale = float(getattr(args, "decoder_residual_scale", 0.1))

    # Construction order fixes the random initialisation; it is that of the trained runs.
    encoder = VoxelEncoder(
        backbone=Cnn3d(image_channels, enc_channels, [int(getattr(args, "enc_kernel", 3))] * n_enc, list(args.enc_strides)),
        pos_embed=PositionEmbeddingNd(enc_channels[-1], 3),
        project=MLP(enc_channels[-1], [token_dim * 2], token_dim, norm="pre"),
    )
    slot_attn = SlotAttention(num_iter=args.num_iter, qi_dim=slot_dim, kvi_dim=token_dim, qko_dim=slot_dim,
                              vo_dim=slot_dim, num_head=getattr(args, "slot_attn_heads", 1))
    backbone = UpsampleStages(slot_dim, dec_channels[:-1], kernel, res_blocks, groups, res_scale)
    pos_embed = PositionEmbeddingNd(slot_dim, 3)
    fine = FineStage(dec_channels[-2], dec_channels[-1], kernel, res_blocks, groups, res_scale)
    decoder = VoxelDecoder(
        resolution=args.decoder_broadcast_size,
        pos_embed=pos_embed,
        backbone=backbone,
        fine=fine,
        image_head=nn.Conv3d(dec_channels[-1], image_channels, 1),
        alpha_head=nn.Conv3d(dec_channels[-1], 1, 1),
        output_resolution=args.decoder_output_size,
        slot_scale=getattr(args, "decoder_slot_scale", 1.0),
        chunk_size=getattr(args, "decoder_chunk_size", 0),
        checkpoint_chunks=getattr(args, "decoder_checkpoint_chunks", False),
        channels_last=getattr(args, "decoder_channels_last", False),
    )
    dynamics = SlotDynamicsTransformer(
        slot_dim=slot_dim,
        d_model=args.dynamics_d_model,
        num_layers=args.dynamics_num_layers,
        num_heads=args.dynamics_num_heads,
        ffn_dim=args.dynamics_ffn_dim,
        dropout=getattr(args, "dynamics_dropout", 0.0),
        max_history=args.dynamics_history_len,
        action_dim=args.action_dim,
        num_slots=num_slots,
    )
    return VoxelSA(
        encoder=encoder,
        slot_attn=slot_attn,
        decoder=decoder,
        dynamics=dynamics,
        # Only the learned initializer is used; the other three are built so that the trained checkpoints load
        # strictly and the random initialisation is that of the trained runs (as in main.build_model).
        initializer_bbox=BboxEmbedding(256, slot_dim),
        initializer_gaussian=GaussianSlotInitializer(num_slots, slot_dim),
        initializer_learned=LearnedSlotInitializer(num_slots, slot_dim),
        initializer_seg=SegMaskEmbedding(token_dim, slot_dim),
        dynamics_history_len=args.dynamics_history_len,
        dynamics_min_history_len=getattr(args, "dynamics_min_history_len", 1),
        dynamics_pred_len=args.dynamics_pred_len,
        slot_noise_scale=getattr(args, "slot_noise_scale", 0.0),
        train_decode_frames=getattr(args, "train_decode_frames", 0),
    )


def occupancy_threshold(args) -> float:
    """The occupancy logit above which a voxel is occupied. The cross-entropy weighs occupied voxels
    ``voxel_pos_weight`` times, which moves the even-odds logit from 0 to log(voxel_pos_weight)."""
    return math.log(max(float(getattr(args, "voxel_pos_weight", 8.0)), 1e-6))


# The keys of a recipe's `args` (configs/voxel3d/*.yaml).
RECIPE_ARGS = frozenset("""
    seed data_dir action_dim image_channels enc_channels enc_strides enc_kernel token_dim num_slots slot_dim
    num_iter slot_attn_heads dec_channels decoder_broadcast_size decoder_output_size decoder_slot_scale
    decoder_kernel_size decoder_res_blocks decoder_norm_groups decoder_residual_scale decoder_chunk_size
    decoder_checkpoint_chunks decoder_channels_last dynamics_d_model dynamics_num_layers dynamics_num_heads
    dynamics_ffn_dim dynamics_dropout dynamics_history_len dynamics_min_history_len dynamics_pred_len
    slot_noise_scale train_decode_frames recon_weight consistency_weight voxel_pos_weight voxel_color_weight
    voxel_object_weight voxel_class_dilate render_weight render_depth_weight render_room render_children render_hidden
    render_max_seeds render_pred_fraction render_start_epoch render_joint_epoch lr render_lr render_bg_lr weight_decay
    warmup_steps init_model
""".split())


def check_args(args):
    """Raise if the recipe has an argument this model does not know."""
    unknown = sorted(set(vars(args)) - RECIPE_ARGS)
    if unknown:
        raise ValueError(f"Unknown recipe args: {unknown}")


def load_run(run, ckpt="last.pth", device="cpu", data_dir=None, room=None):
    """Model and recipe of a trained run folder (``recipe.yaml`` and the checkpoint), in eval mode without gradients.

    The image head (``model.render``, a ``voxel3d.render.ImageHead``) is built when the checkpoint has one; it needs
    the voxel data's metadata.json (``data_dir``, default the recipe's) and the room scan (``room``, default the
    recipe's ``render_room``). Returns (model, args, cfg, epochs): ``epochs`` is the number of finished epochs."""
    from voxel3d.render import ImageHead
    run = Path(run)
    rec = yaml.safe_load((run / "recipe.yaml").read_text())
    args = SimpleNamespace(**rec["args"])
    if data_dir:
        args.data_dir = str(data_dir)
    check_args(args)
    ck = pt.load(run / ckpt, map_location="cpu", weights_only=False)
    state = ck["model_state"]
    state = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")} or state
    model = build_model(args)
    if any(k.startswith("render.") for k in state):
        model.render = ImageHead.from_recipe(args, data_meta(args.data_dir), room)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval().requires_grad_(False)
    return model, args, SimpleNamespace(**rec.get("cfg", {})), int(ck.get("epoch", -1)) + 1


def data_meta(data_dir) -> dict:
    """metadata.json of a voxel data folder (grid, workspace bounds, splits, action statistics)."""
    import json
    return json.loads((Path(data_dir).expanduser() / "metadata.json").read_text())
