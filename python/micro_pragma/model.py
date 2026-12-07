"""Mini-PRAGMA (PRAGMA-Micro v2) 3-branch hierarchical Transformer backbone, sparse MLMHead, and Rank-4 LoRA."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import PragmaConfig


class ContinuousRoPE(nn.Module):
    """Interleaved-pair continuous Rotary Position Embedding (§4.2).

    Uses non-persistent inv_freq buffer so state_dict() stays strictly at the
    86 backbone parameter tensors.
    """

    inv_freq: Tensor

    def __init__(self, d_head: int, theta: float = 10000.0) -> None:
        super().__init__()
        if d_head % 2 != 0:
            raise ValueError(f"d_head must be even, got {d_head}")
        self.d_head = d_head
        self.theta = float(theta)
        # omega_m = theta^(-2m / d_h) for m = 0 .. d_h/2 - 1
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: Tensor, positions: Tensor) -> Tensor:
        """Apply continuous RoPE to q or k of shape (B, H, S, d_head)."""
        # positions: (B, S) -> angles: (B, S, d_head // 2)
        angles = positions.to(dtype=torch.float32).unsqueeze(-1) * self.inv_freq
        cos = torch.cos(angles).to(dtype=x.dtype).unsqueeze(1)  # (B, 1, S, d_h/2)
        sin = torch.sin(angles).to(dtype=x.dtype).unsqueeze(1)  # (B, 1, S, d_h/2)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class TransformerBlock(nn.Module):
    """Bidirectional Pre-LN Transformer block with optional ContinuousRoPE (§4.2)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ffn: int,
        dropout: float = 0.05,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
        layernorm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.attn_dropout = float(dropout)

        self.norm1 = nn.LayerNorm(d_model, eps=layernorm_eps)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model, eps=layernorm_eps)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn, bias=True),
            nn.GELU(approximate="none"),
            nn.Linear(d_ffn, d_model, bias=True),
        )
        self.ffn_drop = nn.Dropout(dropout)

        self.rope: Optional[ContinuousRoPE] = (
            ContinuousRoPE(self.d_head, theta=rope_theta) if use_rope else None
        )

    def forward(
        self,
        x: Tensor,
        valid_mask: Tensor,
        positions: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass.

        Args:
            x: (B, S, D)
            valid_mask: (B, S) bool, True for valid keys (slot 0 always True)
            positions: (B, S) float32 continuous positions if use_rope=True
        """
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = (
            self.qkv(h)
            .reshape(bsz, seq_len, 3, self.n_heads, self.d_head)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.rope is not None:
            if positions is None:
                raise ValueError("positions must be provided when use_rope=True")
            q = self.rope(q, positions)
            k = self.rope(k, positions)

        # Boolean mask: True = attend, False = mask out
        attn_mask = valid_mask[:, None, None, :]
        drop_p = self.attn_dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_p, scale=self.scale
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + self.resid_drop(self.out_proj(attn_out))
        x = x + self.ffn_drop(self.ffn(self.norm2(x)))
        return x


class CalendarMLP(nn.Module):
    """Projects 6-d cyclical calendar encoding into d_model space (§4.3.2)."""

    def __init__(self, calendar_dim: int = 6, d_model: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(calendar_dim, d_model, bias=True),
            nn.GELU(approximate="none"),
            nn.Linear(d_model, d_model, bias=True),
        )

    def forward(self, c: Tensor) -> Tensor:
        return self.net(c)


class MiniPragmaBackbone(nn.Module):
    """3-branch hierarchical backbone (86 tensors, 1,513,216 parameters at defaults)."""

    def __init__(self, config: Optional[PragmaConfig] = None) -> None:
        super().__init__()
        self.config = config or PragmaConfig()
        cfg = self.config

        # Disentangled slot embeddings (§4.1)
        self.key_emb = nn.Embedding(cfg.key_vocab_size, cfg.d_model, padding_idx=0)
        self.val_emb = nn.Embedding(cfg.value_vocab_size, cfg.d_model, padding_idx=0)
        self.emb_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layernorm_eps)
        self.emb_drop = nn.Dropout(cfg.dropout)

        # Branch 1: ProfileStateEncoder (1 layer, use_rope=True)
        self.profile_layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ffn=cfg.d_ffn,
                    dropout=cfg.dropout,
                    use_rope=True,
                    rope_theta=cfg.rope_theta,
                    layernorm_eps=cfg.layernorm_eps,
                )
                for _ in range(cfg.n_profile_layers)
            ]
        )
        self.profile_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layernorm_eps)

        # Branch 2: EventEncoder (3 layers, use_rope=False) + CalendarMLP
        self.event_layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ffn=cfg.d_ffn,
                    dropout=cfg.dropout,
                    use_rope=False,
                    rope_theta=cfg.rope_theta,
                    layernorm_eps=cfg.layernorm_eps,
                )
                for _ in range(cfg.n_event_layers)
            ]
        )
        self.event_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layernorm_eps)
        self.calendar_mlp = CalendarMLP(cfg.calendar_dim, cfg.d_model)

        # Branch 3: HistoryEncoder (2 layers, use_rope=True)
        self.history_layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ffn=cfg.d_ffn,
                    dropout=cfg.dropout,
                    use_rope=True,
                    rope_theta=cfg.rope_theta,
                    layernorm_eps=cfg.layernorm_eps,
                )
                for _ in range(cfg.n_history_layers)
            ]
        )
        self.history_norm = nn.LayerNorm(cfg.d_model, eps=cfg.layernorm_eps)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def embed_slots(self, key_ids: Tensor, val_ids: Tensor) -> Tensor:
        """Disentangled slot embedding: Dropout(LayerNorm(E_K[k] + E_V[v]))."""
        x = self.key_emb(key_ids) + self.val_emb(val_ids)
        return self.emb_drop(self.emb_norm(x))

    def encode_profile(self, ka: Tensor, va: Tensor, ta: Tensor) -> Tensor:
        """Encode static profile and lifecycle milestones -> za_usr (B, 1, D)."""
        non_pad = (ka != 0).any(dim=0).nonzero(as_tuple=False)
        max_p = int(non_pad[-1].item()) + 1 if non_pad.numel() > 0 else 1
        if max_p < ka.shape[1]:
            ka = ka[:, :max_p]
            va = va[:, :max_p]
            ta = ta[:, :max_p]
        xa = self.embed_slots(ka, va)
        valid_mask = (ka != 0).clone()
        valid_mask[:, 0] = True
        for layer in self.profile_layers:
            xa = layer(xa, valid_mask=valid_mask, positions=ta)
        za = self.profile_norm(xa)
        return za[:, 0:1, :]

    def encode_events(
        self,
        ke: Tensor,
        ve: Tensor,
        ce: Tensor,
        need_token_states: bool = False,
    ) -> tuple[Tensor, Optional[Tensor], Tensor]:
        """Encode active events using compaction (§4.3.2 & §5.3.3).

        Returns:
            ze: (B, max_ne, D) event summaries (0 for inactive/padded events)
            z_evt_tokens: (B, max_ne, L_e, D) if need_token_states else None
            event_valid: (B, max_ne) bool
        """
        bsz, max_ne, seq_e = ke.shape
        dim = self.config.d_model
        device = ke.device
        event_valid = ke[:, :, 0] != 0

        if max_ne == 0:
            ze = torch.zeros((bsz, 0, dim), dtype=torch.float32, device=device)
            z_tokens = (
                torch.zeros((bsz, 0, seq_e, dim), dtype=torch.float32, device=device)
                if need_token_states
                else None
            )
            return ze, z_tokens, event_valid

        flat_valid = event_valid.reshape(-1)
        active_idx = flat_valid.nonzero(as_tuple=False).squeeze(-1)

        if active_idx.numel() == 0:
            ze = torch.zeros((bsz, max_ne, dim), dtype=torch.float32, device=device)
            z_tokens = (
                torch.zeros(
                    (bsz, max_ne, seq_e, dim), dtype=torch.float32, device=device
                )
                if need_token_states
                else None
            )
            return ze, z_tokens, event_valid

        ke_act = ke.reshape(-1, seq_e)[active_idx]
        ve_act = ve.reshape(-1, seq_e)[active_idx]
        ce_act = ce.reshape(-1, self.config.calendar_dim)[active_idx]

        # Trim trailing padded intra-event columns (exact padding invariance; big CPU & RAM win)
        non_pad_e = (ke_act != 0).any(dim=0).nonzero(as_tuple=False)
        max_e = int(non_pad_e[-1].item()) + 1 if non_pad_e.numel() > 0 else 1
        if max_e < seq_e:
            ke_act = ke_act[:, :max_e]
            ve_act = ve_act[:, :max_e]

        xe = self.embed_slots(ke_act, ve_act)
        tok_mask = (ke_act != 0).clone()
        tok_mask[:, 0] = True
        for layer in self.event_layers:
            xe = layer(xe, valid_mask=tok_mask, positions=None)
        z_hat = self.event_norm(xe)

        ze_act = z_hat[:, 0, :] + self.calendar_mlp(ce_act)

        ze_flat = torch.zeros(
            (bsz * max_ne, dim), dtype=ze_act.dtype, device=ze_act.device
        )
        ze_flat = ze_flat.index_copy(0, active_idx, ze_act)
        ze = ze_flat.reshape(bsz, max_ne, dim)

        z_tokens: Optional[Tensor] = None
        if need_token_states:
            zt_flat = torch.zeros(
                (bsz * max_ne, max_e, dim), dtype=z_hat.dtype, device=z_hat.device
            )
            zt_flat = zt_flat.index_copy(0, active_idx, z_hat)
            z_tokens = zt_flat.reshape(bsz, max_ne, max_e, dim)

        return ze, z_tokens, event_valid

    def forward(
        self,
        ka: Tensor,
        va: Tensor,
        ta: Tensor,
        ke: Tensor,
        ve: Tensor,
        te: Tensor,
        ce: Tensor,
        need_token_states: bool = False,
    ) -> tuple[Tensor, Optional[Tensor], Tensor]:
        """Run all 3 hierarchical encoders.

        Returns:
            zh: (B, 1 + max_ne, D) contextualized history states
            z_evt_tokens: (B, max_ne, L_e, D) if need_token_states else None
            event_valid: (B, max_ne) bool
        """
        ka_l = ka.long()
        va_l = va.long()
        ke_l = ke.long()
        ve_l = ve.long()
        ta_f = ta.to(dtype=torch.float32)
        te_f = te.to(dtype=torch.float32)
        ce_f = ce.to(dtype=torch.float32)

        za_usr = self.encode_profile(ka_l, va_l, ta_f)
        ze, z_evt_tokens, event_valid = self.encode_events(
            ke_l, ve_l, ce_f, need_token_states=need_token_states
        )

        bsz = ka_l.shape[0]
        z_in = torch.cat([za_usr, ze], dim=1)
        zero_pos = torch.zeros((bsz, 1), dtype=te_f.dtype, device=te_f.device)
        hist_pos = torch.cat([zero_pos, te_f], dim=1)
        true_col = torch.ones((bsz, 1), dtype=torch.bool, device=event_valid.device)
        hist_mask = torch.cat([true_col, event_valid], dim=1)

        zh = z_in
        for layer in self.history_layers:
            zh = layer(zh, valid_mask=hist_mask, positions=hist_pos)
        zh = self.history_norm(zh)
        return zh, z_evt_tokens, event_valid

    @staticmethod
    def multi_pool(zh: Tensor, event_valid: Tensor, eps: float = 1e-8) -> Tensor:
        """Compute 384-d [L2(usr) || L2(last_evt) || L2(mean_evt)] (§6.1).

        When an entity has 0 valid events (n_obs == 0), last_evt and mean_evt
        are zeros(128) while usr = Z_h[0].
        """
        usr = zh[:, 0, :]
        evt_h = zh[:, 1:, :]
        bsz, max_ne, _ = evt_h.shape

        if max_ne == 0:
            last_evt = torch.zeros_like(usr)
            mean_evt = torch.zeros_like(usr)
        else:
            mask_f = event_valid.unsqueeze(-1).to(dtype=evt_h.dtype)
            denom = mask_f.sum(dim=1).clamp_min(1.0)
            mean_evt = (evt_h * mask_f).sum(dim=1) / denom

            idx = torch.arange(max_ne, device=zh.device).unsqueeze(0)
            last_pos = torch.where(
                event_valid, idx, torch.zeros_like(idx)
            ).max(dim=1).values
            has_evt = event_valid.any(dim=1)
            gathered = evt_h[torch.arange(bsz, device=zh.device), last_pos]
            last_evt = torch.where(
                has_evt.unsqueeze(-1), gathered, torch.zeros_like(usr)
            )

        def _l2(v: Tensor) -> Tensor:
            return v / v.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)

        return torch.cat([_l2(usr), _l2(last_evt), _l2(mean_evt)], dim=-1)

    def encode_pooled(
        self,
        ka: Tensor,
        va: Tensor,
        ta: Tensor,
        ke: Tensor,
        ve: Tensor,
        te: Tensor,
        ce: Tensor,
    ) -> Tensor:
        """Run backbone without allocating token states and return 384-d pooled vector."""
        zh, _, event_valid = self.forward(
            ka, va, ta, ke, ve, te, ce, need_token_states=False
        )
        return self.multi_pool(zh, event_valid)


class SparseMLMHead(nn.Module):
    """Sparse contextual MLM prediction head (§5.2 & §5.3.4)."""

    def __init__(
        self,
        d_model: int,
        active_vocab_size: int,
        layernorm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.active_vocab_size = active_vocab_size
        self.proj_in = nn.Linear(3 * d_model, d_model, bias=True)
        self.act = nn.GELU(approximate="none")
        self.norm = nn.LayerNorm(d_model, eps=layernorm_eps)
        self.proj_out = nn.Linear(d_model, active_vocab_size, bias=True)

    def forward(
        self,
        z_evt_tokens: Tensor,
        zh: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Project only masked coordinates (b, i, j) -> (N_masked, active_vocab_size)."""
        coords = mask.nonzero(as_tuple=False)
        if coords.shape[0] == 0:
            empty = torch.empty(
                (0, self.active_vocab_size), dtype=zh.dtype, device=zh.device
            )
            return empty, coords

        b_idx = coords[:, 0]
        i_idx = coords[:, 1]
        j_idx = coords[:, 2]

        h_tok = z_evt_tokens[b_idx, i_idx, j_idx]
        h_evt = zh[b_idx, i_idx + 1]
        h_usr = zh[b_idx, 0]
        h = torch.cat([h_tok, h_evt, h_usr], dim=-1)
        logits = self.proj_out(self.norm(self.act(self.proj_in(h))))
        return logits, coords


class LoRALinear(nn.Module):
    """Rank-r LoRA adapter wrapping an nn.Linear layer (§6.2)."""

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base = base
        self.r = r
        self.alpha = float(alpha)
        self.scale = self.alpha / float(r)

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.lora_a = nn.Parameter(
            torch.empty((r, base.in_features), dtype=base.weight.dtype, device=base.weight.device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros((base.out_features, r), dtype=base.weight.dtype, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return self.base(x) + delta

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """Fold (alpha / r) * (B @ A) into base.weight and return the plain nn.Linear."""
        self.base.weight.add_((self.lora_b @ self.lora_a) * self.scale)
        return self.base


def attach_history_lora(
    model: MiniPragmaBackbone,
    r: int = 4,
    alpha: float = 8.0,
    freeze_backbone: bool = True,
) -> MiniPragmaBackbone:
    """Attach Rank-r LoRA adapters to history_layers.*.qkv and out_proj (§6.2)."""
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad_(False)

    for layer in model.history_layers:
        if isinstance(layer.qkv, nn.Linear):
            layer.qkv = LoRALinear(layer.qkv, r=r, alpha=alpha)
        if isinstance(layer.out_proj, nn.Linear):
            layer.out_proj = LoRALinear(layer.out_proj, r=r, alpha=alpha)
    return model


def merge_history_lora(model: MiniPragmaBackbone) -> MiniPragmaBackbone:
    """Merge history LoRA adapters back into the exact 86-tensor backbone before export."""
    for layer in model.history_layers:
        if isinstance(layer.qkv, LoRALinear):
            layer.qkv = layer.qkv.merge_to_linear()
        if isinstance(layer.out_proj, LoRALinear):
            layer.out_proj = layer.out_proj.merge_to_linear()
    return model
