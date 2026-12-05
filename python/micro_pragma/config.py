"""Hyperparameters, sequence geometry, and reserved token IDs for Mini-PRAGMA (PRAGMA-Micro v2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Reserved key vocabulary IDs (§3.1)
KEY_PAD: int = 0
KEY_CLS: int = 1
RESERVED_KEY_NAMES: tuple[str, ...] = ("[PAD]", "[CLS]")

# Reserved value vocabulary IDs (§3.1)
VAL_PAD: int = 0
VAL_UNK: int = 1
VAL_MASK: int = 2
VAL_USR: int = 3
VAL_EVT: int = 4
VAL_MILE_ACTIVE: int = 5
VAL_MILE_FUTURE: int = 6
RESERVED_VALUE_TOKENS: tuple[str, ...] = (
    "[PAD]",
    "[UNK]",
    "[MASK]",
    "[USR]",
    "[EVT]",
    "MILE:ACTIVE",
    "MILE:FUTURE",
)

# Expected backbone structure for default PRAGMA-Micro v2
EXPECTED_BACKBONE_TENSORS: int = 86
EXPECTED_BACKBONE_PARAMS: int = 1_513_216


@dataclass(frozen=True)
class PragmaConfig:
    """Locked architectural and sequence geometry hyperparameters (§2)."""

    key_vocab_size: int = 80
    value_vocab_size: int = 2304
    d_model: int = 128
    n_heads: int = 4
    d_ffn: int = 512
    dropout: float = 0.05
    n_profile_layers: int = 1
    n_event_layers: int = 3
    n_history_layers: int = 2
    max_profile_tokens: int = 18
    max_event_tokens: int = 18
    ne_max: int = 48
    future_slots: int = 8
    calendar_dim: int = 6
    rope_theta: float = 10000.0
    rope_log_scale: float = 8.0
    layernorm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(
                f"d_head ({self.d_model // self.n_heads}) must be even for interleaved RoPE"
            )
        if self.future_slots < 0 or self.future_slots > self.ne_max:
            raise ValueError(
                f"future_slots ({self.future_slots}) must be in [0, ne_max={self.ne_max}]"
            )

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize the exact config block required in metadata.json."""
        return {
            "key_vocab_size": self.key_vocab_size,
            "value_vocab_size": self.value_vocab_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_ffn": self.d_ffn,
            "n_profile_layers": self.n_profile_layers,
            "n_event_layers": self.n_event_layers,
            "n_history_layers": self.n_history_layers,
            "max_profile_tokens": self.max_profile_tokens,
            "max_event_tokens": self.max_event_tokens,
            "ne_max": self.ne_max,
            "future_slots": self.future_slots,
            "calendar_dim": self.calendar_dim,
            "rope_theta": self.rope_theta,
            "rope_log_scale": self.rope_log_scale,
            "layernorm_eps": self.layernorm_eps,
        }

    @classmethod
    def from_metadata_dict(cls, data: dict[str, Any], dropout: float = 0.05) -> PragmaConfig:
        """Reconstruct PragmaConfig from a metadata.json config dict."""
        return cls(
            key_vocab_size=int(data["key_vocab_size"]),
            value_vocab_size=int(data["value_vocab_size"]),
            d_model=int(data["d_model"]),
            n_heads=int(data["n_heads"]),
            d_ffn=int(data["d_ffn"]),
            dropout=dropout,
            n_profile_layers=int(data["n_profile_layers"]),
            n_event_layers=int(data["n_event_layers"]),
            n_history_layers=int(data["n_history_layers"]),
            max_profile_tokens=int(data["max_profile_tokens"]),
            max_event_tokens=int(data["max_event_tokens"]),
            ne_max=int(data["ne_max"]),
            future_slots=int(data.get("future_slots", 8)),
            calendar_dim=int(data["calendar_dim"]),
            rope_theta=float(data["rope_theta"]),
            rope_log_scale=float(data["rope_log_scale"]),
            layernorm_eps=float(data["layernorm_eps"]),
        )
