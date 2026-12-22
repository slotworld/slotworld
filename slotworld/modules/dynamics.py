"""SlotDynamicsTransformer: causal latent world model for slot sequences."""

import torch as pt
import torch.nn as nn
import torch.nn.functional as F


class SlotDynamicsTransformer(nn.Module):
    """Predict the next-frame slot states from a window of past slot states.

    Treats the (H, N_SLOTS) token grid as a flat sequence and processes it
    with a block-causal Transformer encoder.  The output tokens at the last
    history step become the predicted next-frame slots.  A residual design is
    used:

        predicted_slots = normalize(normalize(last_history_slot) + delta)

    Slot inputs and outputs are always L2-normalized to the unit sphere.  This
    ensures that autoregressive rollout sees the same distribution as training
    (no covariate shift from teacher-forcing).

    The action enters by per-slot FiLM: an action MLP produces
    ``2 x N x D_MODEL`` values, a distinct ``(scale_n, shift_n)`` pair for
    each slot, applied to the slot tokens before the Transformer.

    Args:
        slot_dim:         Slot feature dimension D_SLOT.
        d_model:          Transformer model dimension D_MODEL.
        num_layers:       Number of Transformer encoder layers.
        num_heads:        Number of attention heads N_HEADS.
        ffn_dim:          Feed-forward hidden dimension D_FFN.
        dropout:          Dropout rate.
        max_history:      Maximum history window; longer inputs are truncated.
        action_dim:       Action vector dimension A (0 = no action conditioning).
        num_slots:        Number of slots N (needed for the per-slot FiLM).
    """

    def __init__(
        self,
        slot_dim: int = 128,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_dim: int = 512,
        dropout: float = 0.0,
        max_history: int = 8,
        action_dim: int = 0,
        num_slots: int = 0,
    ):
        super().__init__()
        if max_history <= 0:
            raise ValueError(f"max_history must be positive, got {max_history}")
        self.slot_dim    = slot_dim
        self.max_history = max_history
        self.action_dim  = int(action_dim)

        self.in_proj = nn.Linear(slot_dim, d_model)

        if action_dim > 0:
            # Per-slot FiLM: output 2 * N * D distinct (scale, shift) values.
            if num_slots <= 0:
                raise ValueError(
                    "film_per_slot requires num_slots > 0 at construction time"
                )
            self._num_slots_film = num_slots
            self.action_encoder = nn.Sequential(
                nn.Linear(action_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 128),
                nn.SiLU(),
                nn.Linear(128, d_model),
            )
            # Output: (B, H, num_slots * 2 * D_MODEL) -> reshape -> (B, H, N, 2D)
            self.film_per_slot_proj = nn.Linear(d_model, num_slots * 2 * d_model)
        else:
            self.action_encoder = None

        # (1, max_history, 1, d_model) broadcasts over (B, H, N, D_MODEL).
        self.temporal_pos = nn.Parameter(pt.zeros(1, max_history, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            norm_first=True,   # pre-norm for stability
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(d_model, slot_dim)

    @staticmethod
    def _causal_mask(h: int, n: int, device) -> pt.Tensor:
        """Block-causal boolean mask for slot-only sequence, shape (H*N, H*N).

        mask[i, j] = True  ->  query i cannot attend to key j
                             (key j belongs to a strictly later timestep).
        """
        L = h * n
        t_idx = pt.arange(L, device=device) // n   # timestep per token
        return t_idx.unsqueeze(1) < t_idx.unsqueeze(0)   # (H*N, H*N) bool

    def _step(self, history: pt.Tensor, h: int, n: int, actions: pt.Tensor = None) -> pt.Tensor:
        """Single forward step given an already-truncated history tensor.

        All slot vectors entering and leaving ``_step`` live on the unit L2
        sphere.  This keeps training distribution == rollout distribution
        regardless of how many autoregressive steps have been unrolled.

        Args:
            history: (B, H, N_SLOTS, D_SLOT)  truncated to <= max_history.
            h:       actual history length (== history.size(1)).
            n:       number of slots (== history.size(2)).
            actions: (B, H, A) or None.

        Returns:
            pred: (B, N_SLOTS, D_SLOT)  unit-norm per slot.
        """
        h_in = F.normalize(history, dim=-1)    # (B, H, N, D_SLOT)

        x = self.in_proj(h_in)                 # (B, H, N, D_MODEL)
        x = x + self.temporal_pos[:, :h]       # temporal position bias

        if self.action_encoder is not None and actions is not None:
            # Per-slot FiLM: each slot n gets its own (scale_n, shift_n).
            act_emb  = self.action_encoder(actions)           # (B, H, D_MODEL)
            film_out = self.film_per_slot_proj(act_emb)       # (B, H, N*2*D)
            B_ = x.shape[0]
            film_out = film_out.view(B_, h, self._num_slots_film, 2, x.shape[-1])
            # film_out: (B, H, N, 2, D) - index 0=scale, 1=shift
            scale = film_out[:, :, :n, 0, :]                  # (B, H, N, D)
            shift = film_out[:, :, :n, 1, :]                  # (B, H, N, D)
            x     = x * (1.0 + scale) + shift

        x_flat = x.flatten(1, 2)                              # (B, H*N, D_MODEL)
        mask   = self._causal_mask(h, n, x.device)
        # is_causal=False skips nn.TransformerEncoder's host-side check of the mask, which
        # would sync with the GPU and block CUDA-graph capture; outputs are unchanged.
        out    = self.transformer(x_flat, mask=mask, is_causal=False)
        delta  = self.out_proj(out[:, -n:])                   # (B, N, D_SLOT)

        # Residual step from the last history slot, then back onto the sphere.
        return F.normalize(h_in[:, -1] + delta, dim=-1)

    def forward(self, history: pt.Tensor, pred_len: int = 1, actions: pt.Tensor = None) -> pt.Tensor:
        """Predict one or more future slot states autoregressively.

        When pred_len > 1 each predicted frame is appended to the rolling
        history window before the next step, so later predictions are
        conditioned on earlier predictions rather than ground truth.

        Args:
            history:  (B, H, N_SLOTS, D_SLOT)  H >= 1.
            pred_len: Number of future steps to predict.  Must be >= 1.
            actions:  (B, H + pred_len - 1, A) or None.  When provided each
                      element actions[:, t] is the action that drives the
                      transition FROM frame t TO frame t+1 in the history
                      (and predicted) window.  actions[:, H-1] is thus the
                      action that causes the first predicted frame;
                      actions[:, H:H+pred_len-1] are future actions used
                      during multi-step autoregressive rollout.

        Returns:
            If pred_len == 1: (B, N_SLOTS, D_SLOT)
            If pred_len >  1: (B, pred_len, N_SLOTS, D_SLOT)
        """
        if history.ndim != 4:
            raise ValueError(
                "history must have shape (B, H, N_SLOTS, D_SLOT), "
                f"got {tuple(history.shape)}"
            )
        if pred_len < 1:
            raise ValueError(f"pred_len must be >= 1, got {pred_len}")
        b, h, n, d = history.shape
        if d != self.slot_dim:
            raise ValueError(
                f"slot_dim mismatch: expected {self.slot_dim}, got {d}"
            )
        if actions is not None and self.action_encoder is not None:
            if actions.ndim != 3:
                raise ValueError(
                    "actions must have shape (B, T, A), "
                    f"got {tuple(actions.shape)}"
                )
            if actions.shape[-1] != self.action_dim:
                raise ValueError(
                    f"The model expects {self.action_dim}-D actions but received "
                    f"{actions.shape[-1]}-D."
                )
        # Truncate to max_history if needed; shift actions accordingly
        if h > self.max_history:
            trunc_offset = h - self.max_history
            history = history[:, -self.max_history:]
            if actions is not None:
                actions = actions[:, trunc_offset:]
            h = self.max_history
        h_eff = h  # effective history length after truncation

        act0 = actions[:, :h_eff] if actions is not None else None
        first = self._step(history, h_eff, n, actions=act0)  # (B, N, D)

        if pred_len == 1:
            return first

        # Autoregressive rollout: append each prediction to the rolling window
        preds = [first]
        rolling = pt.cat([history, first.unsqueeze(1)], dim=1)
        for step in range(1, pred_len):
            rh = min(rolling.size(1), self.max_history)
            rolling = rolling[:, -rh:]       # keep at most max_history steps
            if actions is not None:
                h_total = h_eff + step       # rolling window size before truncation
                act_start = max(0, h_total - rh)
                act_step = actions[:, act_start:h_total]
            else:
                act_step = None
            preds.append(self._step(rolling, rh, n, actions=act_step))
            rolling = pt.cat([rolling, preds[-1].unsqueeze(1)], dim=1)

        return pt.stack(preds, dim=1)        # (B, pred_len, N, D)
