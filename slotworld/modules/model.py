"""SA: independent per-frame Slot Attention + Latent Dynamics World Model."""

import torch as pt
import torch.nn as nn
import torch.nn.functional as F

from .encoder import FrameEncoder
from .attention import SlotAttention
from .initializer import (
    BboxEmbedding,
    GaussianSlotInitializer,
    LearnedSlotInitializer,
    SegMaskEmbedding,
)
from .dynamics import SlotDynamicsTransformer


class SA(nn.Module):
    """Slot Attention model with a Latent Dynamics World Model.

    Unlike SAVi there is no recurrent predictor that carries slots from
    one frame to the next during perception.  Instead:

    1. Each frame is encoded independently by the convolutional encoder.
    2. Slots are freshly initialised per frame from learned parameters.
    3. Slot Attention refines the slots against the encoded frame tokens.
    4. The decoder reconstructs the frame from slots via spatial broadcast.
    5. A separate dynamics module takes the sequence of past slots and
       predicts next-frame slots, acting as a latent world model.

    Training uses two losses:

    Reconstruction loss     - MSE (optionally + LPIPS) between decoder output
                              and the frame.
    Latent consistency loss - MSE between dynamics predictions and the
                              attention-refined slots at the next timestep.

    Args:
        encoder:              FrameEncoder.
        slot_attn:            SlotAttention.
        decoder:              SpatialBroadcastDecoder.
        dynamics:             SlotDynamicsTransformer.
        initializer_learned:  Learned initial slots shared by every frame.
        initializer_bbox, initializer_gaussian, initializer_seg:
                              Unused; registered only so that the released
                              checkpoints, which contain their parameters,
                              load with ``strict=True``.
        dynamics_history_len: Maximum causal history fed to the dynamics module.
        dynamics_min_history_len:
                              Predict only frames with at least this many
                              observed frames before them.
        dynamics_pred_len:    Number P of future steps predicted autoregressively
                              from every anchor frame (1 = single-step), at most
                              ``dynamics_history_len``.
        slot_noise_scale:     Standard deviation of the noise added to the slot
                              history in training.
    """

    def __init__(
        self,
        encoder: FrameEncoder,
        slot_attn: SlotAttention,
        decoder: nn.Module,  # SpatialBroadcastDecoder
        dynamics: SlotDynamicsTransformer,
        initializer_bbox: BboxEmbedding,
        initializer_gaussian: GaussianSlotInitializer,
        initializer_learned: LearnedSlotInitializer,
        initializer_seg: SegMaskEmbedding,
        dynamics_history_len: int = 4,
        dynamics_min_history_len: int = 1,
        dynamics_pred_len: int = 1,
        slot_noise_scale: float = 0.0,
    ):
        super().__init__()
        if dynamics_history_len < 1:
            raise ValueError(
                f"dynamics_history_len must be positive, got {dynamics_history_len}"
            )
        if not 1 <= dynamics_min_history_len <= dynamics_history_len:
            raise ValueError(
                "dynamics_min_history_len must be in [1, dynamics_history_len], "
                f"got {dynamics_min_history_len} with dynamics_history_len="
                f"{dynamics_history_len}"
            )
        if not 1 <= dynamics_pred_len <= dynamics_history_len:
            raise ValueError(
                "dynamics_pred_len must be in [1, dynamics_history_len], "
                f"got {dynamics_pred_len} with dynamics_history_len={dynamics_history_len}"
            )
        self.dynamics_history_len     = dynamics_history_len
        self.dynamics_min_history_len = dynamics_min_history_len
        self.dynamics_pred_len        = dynamics_pred_len
        self.slot_noise_scale         = slot_noise_scale

        self.encoder   = encoder
        self.slot_attn = slot_attn
        self.decoder   = decoder
        self.dynamics  = dynamics
        self.initializer_bbox     = initializer_bbox
        self.initializer_gaussian = initializer_gaussian
        self.initializer_learned  = initializer_learned
        self.initializer_seg      = initializer_seg

    # ------------------------------------------------------------------
    # Sub-routines
    # ------------------------------------------------------------------

    def _apply_slot_norm(self, slots: pt.Tensor) -> pt.Tensor:
        """Project perception slots onto the unit hypersphere."""
        return F.normalize(slots, dim=-1)

    def _encode(self, frames: pt.Tensor) -> pt.Tensor:
        """Encode all T frames in a single batched call.

        Args:
            frames: (B, T, C, H, W)

        Returns:
            tokens: (B, T, N_TOKENS, D_TOKEN)
        """
        B, T = frames.shape[:2]
        _f = frames.flatten(0, 1)                   # (B*T, C, H, W)
        tok = self.encoder(_f)                      # (B*T, N_TOKENS, D)
        return tok.unflatten(0, (B, T))             # (B, T, N_TOKENS, D)

    def _perceive(self, tokens: pt.Tensor):
        """Independently apply Slot Attention to every frame.

        Slots are freshly initialised for each timestep; there is no
        recurrent carry between frames.  All T frames are processed in a
        single (B*T) batched call.

        Args:
            tokens: (B, T, N_TOKENS, D_TOKEN)

        Returns:
            slots:     (B, T, N_SLOTS, D_SLOT)
            attn_maps: (B, T, N_TOKENS, N_SLOTS)
        """
        B, T = tokens.shape[:2]
        tokens_flat = tokens.flatten(0, 1)                 # (B*T, N_tok, D)
        s0          = self.initializer_learned(tokens_flat[:, :1, :1])  # (B*T, N_slots, D)
        s, a        = self.slot_attn(s0, tokens_flat, return_attn=True)  # (B*T, N_slots, D)
        return s.unflatten(0, (B, T)), a.unflatten(0, (B, T))  # (B,T,N_slots,D), (B,T,Ntok,N)

    def _decode(self, slots: pt.Tensor):
        """Decode all frames' slots in a single batched call.

        Args:
            slots: (B, T, N_SLOTS, D_SLOT)

        Returns:
            recon:   (B, T, C, H, W).
            masks:   (B, T, N_SLOTS, 1, H, W).
            segment: (B, T, H, W).
        """
        B, T, N, D = slots.shape
        recon_f, masks_f, alpha_f = self.decoder(slots.flatten(0, 1))
        recon   = recon_f.unflatten(0, (B, T))
        masks   = masks_f.unflatten(0, (B, T))
        segment = alpha_f.unflatten(0, (B, T)).squeeze(3).argmax(dim=2)   # (B,T,H,W)
        return recon, masks, segment

    def _dynamics_anchor_start(self) -> int:
        """The first predicted frame: an anchor ``t`` has ``t`` observed frames before it."""
        return self.dynamics_min_history_len

    def _predict(self, slots: pt.Tensor, actions: pt.Tensor = None) -> pt.Tensor:
        """Predict the next P frames from every anchor of the clip.

        Every anchor rolls out on its OWN predictions (no teacher forcing).
        Anchors with a full history are batched: step ``j`` of one anchor
        depends only on that anchor's steps ``0..j-1``, so all of them take
        step ``j`` in one dynamics call. The window of anchor ``t`` at step
        ``j`` is ``[slots[t-H+j : t]  ++  its own predictions 0..j-1]``, driven
        by ``actions[t-H+j : t+j]``. Anchors near the end of the clip make only
        ``min(P, T - t)`` steps.

        Args:
            slots: (B, T, N_SLOTS, D_SLOT)  T >= 2.

        Returns:
            pred_slots: (B, N_targets, N_SLOTS, D_SLOT) in anchor-major order,
            ``(t_start, 0), (t_start, 1), (t_start+1, 0), ...``, matching
            ``_build_true_slots``.
        """
        T = slots.size(1)
        P = self.dynamics_pred_len
        H = self.dynamics_history_len
        t_start = self._dynamics_anchor_start()
        B, _, N, D = slots.shape
        out: dict[tuple[int, int], pt.Tensor] = {}

        # (a) short-history anchors (t < H): the history length differs per
        #     anchor, so they cannot share a batch. At most H-1 of them.
        for t in range(t_start, min(H, T)):
            rollout = min(P, T - t)
            act_s = actions[:, :t + rollout - 1] if actions is not None else None
            pred = self.dynamics(slots[:, :t], pred_len=rollout, actions=act_s)
            if rollout == 1:
                out[(t, 0)] = pred                                  # (B, N, D)
            else:
                for s in range(rollout):
                    out[(t, s)] = pred[:, s]

        # (b) full-history anchors: one batched dynamics call per rollout step
        for j in range(P):
            active = [t for t in range(H, T) if j < T - t]
            if not active:
                break
            n_a = len(active)
            windows, acts = [], []
            for t in active:
                gt = slots[:, t - H + j : t]                        # (B, H-j, N, D)
                if j:
                    own = pt.stack([out[(t, s)] for s in range(j)], dim=1)
                    windows.append(pt.cat([gt, own], dim=1))        # (B, H, N, D)
                else:
                    windows.append(gt)
                if actions is not None:
                    acts.append(actions[:, t - H + j : t + j])      # (B, H, A)
            hist_flat = pt.stack(windows, dim=1).reshape(B * n_a, H, N, D)
            act_flat = (
                pt.stack(acts, dim=1).reshape(B * n_a, H, -1)
                if actions is not None else None
            )
            step = self.dynamics(hist_flat, pred_len=1, actions=act_flat)
            step = step.reshape(B, n_a, N, D)
            for i, t in enumerate(active):
                out[(t, j)] = step[:, i]

        # (c) anchor-major order
        return pt.stack([out[(t, s)]
                         for t in range(t_start, T)
                         for s in range(min(P, T - t))], dim=1)     # (B, N_targets, N, D)

    def _build_true_slots(self, slots: pt.Tensor) -> pt.Tensor:
        """Build the ground-truth target tensor matching _predict output shape.

        For each anchor t and each rollout step s (0 ≤ s < min(P, T-t)),
        the target is slots[:, t+s].

        Args:
            slots: (B, T, N_SLOTS, D_SLOT)

        Returns:
            true_slots: (B, N_targets, N_SLOTS, D_SLOT)
        """
        T = slots.size(1)
        P = self.dynamics_pred_len
        t_start = self._dynamics_anchor_start()
        targets = []
        for t in range(t_start, T):
            rollout = min(P, T - t)
            for s in range(rollout):
                targets.append(slots[:, t + s])
        return pt.stack(targets, dim=1)

    def forward(self, frames: pt.Tensor, actions: pt.Tensor = None) -> dict:
        """Full forward pass.

        Args:
            frames:  (B, T, C, H, W)  video frames, channels first.
            actions: (B, T, A)  per-frame actions where actions[:, t] is the
                     action taken at time t causing the transition to t+1.
                     Pass None when no action conditioning is needed.

        Returns:
            recon:      (B, T, C, H, W)  reconstructed frames.
            masks:      (B, T, N_SLOTS, 1, H, W)  per-slot alpha masks.
            segment:    (B, T, H, W)  hard segmentation map.
            slots:      (B, T, N_SLOTS, D_SLOT)  per-frame slot states.
            attn_maps:  (B, T, N_TOKENS, N_SLOTS)  Slot Attention weights.
            pred_slots: (B, N_targets, N_SLOTS, D_SLOT) or None.
                        N_targets = sum_{t=t0}^{T-1} min(P, T-t) where P=dynamics_pred_len.
            true_slots: (B, N_targets, N_SLOTS, D_SLOT) or None.
        """
        # 1. Per-frame independent encoding
        tokens = self._encode(frames)                      # (B, T, N_TOKENS, D)

        # 2. Per-frame independent slot initialisation + attention
        slots, attn_maps = self._perceive(tokens)          # (B,T,N,D), (B,T,N_tok,N)
        slots = self._apply_slot_norm(slots)               # onto the unit hypersphere

        # 3. Per-frame independent decoding
        recon, masks, segment = self._decode(slots)

        # 4. Dynamics: predict future slots from causal history.  During
        #    training, slot_noise_scale perturbs the history slots (then maps
        #    them back onto the sphere) so the dynamics learns to correct
        #    slightly-wrong states, as it must in open-loop rollouts.
        dyn_slots = slots
        if self.training and self.slot_noise_scale > 0:
            noise = pt.randn_like(slots) * self.slot_noise_scale
            dyn_slots = self._apply_slot_norm(slots + noise)

        pred_slots = None
        true_slots = None
        if slots.size(1) > 1:
            pred_slots = self._predict(dyn_slots, actions=actions)
            # No stop-gradient: the consistency loss trains the dynamics and
            # shapes the perceived slots (paper Sec. 3).
            true_slots = self._build_true_slots(slots)

        return {
            "recon"     : recon,
            "masks"     : masks,
            "segment"   : segment,
            "slots"     : slots,
            "attn_maps" : attn_maps,
            "pred_slots": pred_slots,
            "true_slots": true_slots,
        }
