"""Portable PRGM v2 binary weight exporter (FP32 & per-row symmetric INT8) and metadata.json writer (§7)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .config import PragmaConfig
from .model import MiniPragmaBackbone
from .tokenizer import PragmaTokenizer
from .train import HybridHead

PRGM_MAGIC: bytes = b"PRGM"
PRGM_VERSION: int = 2
DTYPE_FP32: int = 0
DTYPE_INT8_PER_ROW: int = 1


def expected_backbone_tensor_names(config: PragmaConfig) -> list[str]:
    """Return the exact ordered state_dict tensor names for MiniPragmaBackbone."""
    names: list[str] = [
        "key_emb.weight",
        "val_emb.weight",
        "emb_norm.weight",
        "emb_norm.bias",
    ]

    def _add_layers(prefix: str, count: int) -> None:
        for i in range(count):
            for sub in ("norm1", "qkv", "out_proj", "norm2", "ffn.0", "ffn.2"):
                names.append(f"{prefix}.{i}.{sub}.weight")
                names.append(f"{prefix}.{i}.{sub}.bias")

    _add_layers("profile_layers", config.n_profile_layers)
    names.extend(["profile_norm.weight", "profile_norm.bias"])

    _add_layers("event_layers", config.n_event_layers)
    names.extend(["event_norm.weight", "event_norm.bias"])

    names.extend(
        [
            "calendar_mlp.net.0.weight",
            "calendar_mlp.net.0.bias",
            "calendar_mlp.net.2.weight",
            "calendar_mlp.net.2.bias",
        ]
    )

    _add_layers("history_layers", config.n_history_layers)
    names.extend(["history_norm.weight", "history_norm.bias"])
    return names


def quantize_per_row_int8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 quantization (§7).

    s_r = max(max_c |W[r, c]|, 1e-8) / 127.0
    Q[r, c] = clip(round(W[r, c] / s_r), -127, 127)
    """
    arr = np.ascontiguousarray(weight, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix for per-row INT8, got ndim={arr.ndim}")
    row_max = np.max(np.abs(arr), axis=1)
    scales = (np.maximum(row_max, 1e-8) / 127.0).astype(np.float32)
    q = np.clip(np.rint(arr / scales[:, None]), -127.0, 127.0).astype(np.int8)
    return scales, q


def should_quantize_int8(arr: np.ndarray, quantize: bool) -> bool:
    """Return True if tensor uses dtype=1 (per-row symmetric INT8) per locked contract."""
    return bool(quantize and arr.ndim == 2 and arr.shape[0] >= 16 and arr.shape[1] >= 16)


def export_rust_weights(
    model: MiniPragmaBackbone,
    path: str | Path,
    quantize: bool = True,
    validate_backbone: bool = True,
) -> dict[str, Any]:
    """Export MiniPragmaBackbone weights in PRGM v2 little-endian binary format (§7).

    Supports both INT8 (quantize=True) and FP32 (quantize=False) bundles.
    """
    state_dict = model.state_dict()
    for name in state_dict:
        if "lora_a" in name or "lora_b" in name or ".base." in name:
            raise ValueError(
                f"Unmerged LoRA parameter detected ({name}). Call merge_history_lora(model) before export."
            )

    if validate_backbone:
        expected = expected_backbone_tensor_names(model.config)
        actual = list(state_dict.keys())
        if actual != expected:
            missing = [k for k in expected if k not in state_dict]
            extra = [k for k in actual if k not in set(expected)]
            raise ValueError(
                f"Backbone state_dict mismatch: expected {len(expected)} tensors, "
                f"got {len(actual)} (missing={missing[:5]}, extra={extra[:5]})"
            )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    num_fp32 = 0
    num_int8 = 0
    total_params = 0

    with out_path.open("wb") as f:
        # 12-byte header: magic "PRGM", version=2 (u32 LE), num_tensors (u32 LE)
        f.write(struct.pack("<4sII", PRGM_MAGIC, PRGM_VERSION, len(state_dict)))

        for name, tensor in state_dict.items():
            arr = np.ascontiguousarray(
                tensor.detach().cpu().to(dtype=torch.float32).numpy(),
                dtype=np.float32,
            )
            name_bytes = name.encode("utf-8")
            use_int8 = should_quantize_int8(arr, quantize=quantize)
            dtype_code = DTYPE_INT8_PER_ROW if use_int8 else DTYPE_FP32

            # Tensor record header: name_len (u16 LE), dtype (u8), ndim (u32 LE)
            f.write(struct.pack("<HBI", len(name_bytes), dtype_code, arr.ndim))
            f.write(name_bytes)
            f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))

            if use_int8:
                scales, q = quantize_per_row_int8(arr)
                f.write(scales.astype("<f4", copy=False).tobytes(order="C"))
                f.write(q.tobytes(order="C"))
                num_int8 += 1
            else:
                f.write(arr.astype("<f4", copy=False).tobytes(order="C"))
                num_fp32 += 1

            total_params += int(arr.size)

    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "num_tensors": len(state_dict),
        "num_fp32": num_fp32,
        "num_int8": num_int8,
        "total_params": total_params,
        "quantize": quantize,
    }


def read_prgm_v2(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read and dequantize a PRGM v2 binary file back into float32 numpy arrays for verification."""
    data = Path(path).read_bytes()
    if len(data) < 12:
        raise ValueError("File too small to contain PRGM v2 header")

    magic, version, num_tensors = struct.unpack_from("<4sII", data, 0)
    if magic != PRGM_MAGIC:
        raise ValueError(f"Invalid magic {magic!r}, expected {PRGM_MAGIC!r}")
    if version != PRGM_VERSION:
        raise ValueError(f"Unsupported version {version}, expected {PRGM_VERSION}")

    offset = 12
    tensors: dict[str, dict[str, Any]] = {}

    for _ in range(num_tensors):
        name_len, dtype_code, ndim = struct.unpack_from("<HBI", data, offset)
        offset += 7
        name = data[offset : offset + name_len].decode("utf-8")
        offset += name_len
        dims = struct.unpack_from(f"<{ndim}I", data, offset)
        offset += 4 * ndim

        numel = 1
        for d in dims:
            numel *= d

        if dtype_code == DTYPE_FP32:
            nbytes = numel * 4
            arr = np.frombuffer(data, dtype="<f4", count=numel, offset=offset).astype(
                np.float32, copy=True
            ).reshape(dims)
            offset += nbytes
        elif dtype_code == DTYPE_INT8_PER_ROW:
            if ndim != 2:
                raise ValueError(f"INT8 tensor {name} must be 2D, got ndim={ndim}")
            rows, cols = dims
            scales = np.frombuffer(data, dtype="<f4", count=rows, offset=offset).astype(
                np.float32, copy=True
            )
            offset += rows * 4
            q = np.frombuffer(data, dtype=np.int8, count=rows * cols, offset=offset).reshape(
                rows, cols
            )
            offset += rows * cols
            arr = q.astype(np.float32) * scales[:, None]
        else:
            raise ValueError(f"Unknown dtype code {dtype_code} for tensor {name}")

        tensors[name] = {
            "dtype": dtype_code,
            "shape": tuple(dims),
            "array": arr,
        }

    if offset != len(data):
        raise ValueError(
            f"Trailing bytes after reading {num_tensors} tensors: offset={offset}, len={len(data)}"
        )
    return tensors


def export_metadata(
    path: str | Path,
    config: PragmaConfig,
    tokenizer: PragmaTokenizer,
    stat_names: Sequence[str],
    heads: Mapping[str, HybridHead | Mapping[str, Any]],
) -> dict[str, Any]:
    """Write metadata.json conforming to the locked cross-track schema (§7)."""
    tok_meta = tokenizer.to_metadata_dict()
    heads_dict: dict[str, Any] = {}
    for name, head in heads.items():
        if isinstance(head, HybridHead):
            heads_dict[name] = head.to_metadata_dict()
        else:
            heads_dict[name] = dict(head)

    payload: dict[str, Any] = {
        "config": config.to_metadata_dict(),
        "key_names": tok_meta["key_names"],
        "numerical_keys": tok_meta["numerical_keys"],
        "text_keys": tok_meta["text_keys"],
        "max_text_words": tok_meta["max_text_words"],
        "quantiles": tok_meta["quantiles"],
        "token_to_id": tok_meta["token_to_id"],
        "temporal_policy": tok_meta["temporal_policy"],
        "stat_names": [str(s) for s in stat_names],
        "heads": heads_dict,
    }

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
