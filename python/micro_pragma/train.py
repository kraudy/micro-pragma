"""CPU-optimized MEM pretraining, embedding extraction, and calibrated hybrid linear heads (§5 & §6.2)."""

from __future__ import annotations

import os

# Optimization 5 (§5.3.5): Pin BLAS/OpenMP threads to P-cores BEFORE importing NumPy/PyTorch.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
from torch import Tensor
import torch.nn.functional as F

from .config import VAL_MASK, VAL_UNK
from .model import MiniPragmaBackbone, SparseMLMHead
from .tokenizer import load_npz_cache


def configure_cpu_threads(num_threads: int = 4) -> None:
    """Pin BLAS/OpenMP and PyTorch intra-op threads to high-frequency P-cores (§5.3.5)."""
    n = str(int(num_threads))
    os.environ["OMP_NUM_THREADS"] = n
    os.environ["MKL_NUM_THREADS"] = n
    os.environ["OPENBLAS_NUM_THREADS"] = n
    os.environ["NUMEXPR_NUM_THREADS"] = n
    torch.set_num_threads(int(num_threads))


class NpzTimelineDataset:
    """In-RAM contiguous dataset supporting jittered length-bucketed batching (§5.3.1–5.3.2)."""

    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        self.ka = np.ascontiguousarray(arrays["ka"], dtype=np.int16)
        self.va = np.ascontiguousarray(arrays["va"], dtype=np.int16)
        self.ta = np.ascontiguousarray(arrays["ta"], dtype=np.float32)
        self.ke = np.ascontiguousarray(arrays["ke"], dtype=np.int16)
        self.ve = np.ascontiguousarray(arrays["ve"], dtype=np.int16)
        self.te = np.ascontiguousarray(arrays["te"], dtype=np.float32)
        self.ce = np.ascontiguousarray(arrays["ce"], dtype=np.float32)
        self.n_obs = np.ascontiguousarray(arrays["n_obs"], dtype=np.int16)
        self.stats = (
            np.ascontiguousarray(arrays["stats"], dtype=np.float32)
            if "stats" in arrays
            else None
        )
        self.labels: dict[str, np.ndarray] = {
            k[len("label_") :]: np.ascontiguousarray(v)
            for k, v in arrays.items()
            if k.startswith("label_")
        }

    @classmethod
    def from_npz(cls, path: str | Path) -> NpzTimelineDataset:
        return cls(load_npz_cache(path))

    def __len__(self) -> int:
        return int(self.ka.shape[0])

    def get_batch(self, indices: np.ndarray) -> dict[str, Tensor]:
        """Slice batch directly from RAM with dynamic max_ne trimming (§5.3.2)."""
        idx = np.asarray(indices, dtype=np.int64)
        max_ne = int(self.n_obs[idx].max()) if idx.size > 0 else 0
        return {
            "ka": torch.from_numpy(self.ka[idx]),
            "va": torch.from_numpy(self.va[idx]),
            "ta": torch.from_numpy(self.ta[idx]),
            "ke": torch.from_numpy(self.ke[idx, :max_ne]),
            "ve": torch.from_numpy(self.ve[idx, :max_ne]),
            "te": torch.from_numpy(self.te[idx, :max_ne]),
            "ce": torch.from_numpy(self.ce[idx, :max_ne]),
            "n_obs": torch.from_numpy(self.n_obs[idx]),
        }

    def iter_bucketed_batches(
        self,
        batch_size: int = 128,
        jitter: float = 1.5,
        rng: np.random.Generator | None = None,
    ) -> Iterator[dict[str, Tensor]]:
        """Jittered length-bucketed batch iterator (§5.3.2)."""
        n = len(self)
        if n == 0:
            return
        gen = rng if rng is not None else np.random.default_rng()
        noisy_len = self.n_obs.astype(np.float32) + gen.uniform(
            -jitter, jitter, size=n
        ).astype(np.float32)
        order = np.argsort(noisy_len, kind="mergesort")
        chunks = [order[i : i + batch_size] for i in range(0, n, batch_size)]
        chunk_perm = gen.permutation(len(chunks))
        for c_idx in chunk_perm:
            yield self.get_batch(chunks[int(c_idx)])


def apply_mem_masking(
    ke: Tensor,
    ve: Tensor,
    key_vocab_size: int,
    p_tok: float = 0.15,
    p_evt: float = 0.10,
    p_key: float = 0.10,
    p_mask_token: float = 0.90,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """3-strategy Masked Event Modeling online corruption (§5.1).

    Applies only to valid event attribute slots (j >= 1 and ke != 0).
    Slot 0 ([EVT]), keys ke, timestamps te, and calendar vectors ce remain unmasked.

    Returns:
        ve_corrupted: same shape/dtype as ve
        mask: (B, max_ne, L_e) bool union mask
    """
    bsz, max_ne, seq_e = ke.shape
    device = ke.device
    if max_ne == 0 or seq_e <= 1:
        return ve.clone(), torch.zeros(ke.shape, dtype=torch.bool, device=device)

    valid_slot = (ke != 0).clone()
    valid_slot[:, :, 0] = False  # [EVT] slot 0 is never masked
    valid_evt = ke[:, :, 0] != 0

    # 1. Random token masking (p = 0.15)
    m_tok = (torch.rand(ke.shape, device=device, generator=generator) < p_tok) & valid_slot

    # 2. Whole-event masking (p = 0.10)
    evt_sel = (
        torch.rand((bsz, max_ne), device=device, generator=generator) < p_evt
    ) & valid_evt
    m_evt = evt_sel.unsqueeze(-1) & valid_slot

    # 3. Cross-event key masking (p = 0.10 per entity across timeline)
    key_drop = torch.rand(
        (bsz, key_vocab_size), device=device, generator=generator
    ) < p_key
    key_drop[:, 0] = False  # [PAD]
    if key_vocab_size > 1:
        key_drop[:, 1] = False  # [CLS]
    ke_flat = ke.long().clamp(0, key_vocab_size - 1).reshape(bsz, -1)
    m_key = key_drop.gather(1, ke_flat).reshape(bsz, max_ne, seq_e) & valid_slot

    mask = m_tok | m_evt | m_key

    # 4. Value corruption: 90% [MASK], 10% [UNK]
    u = torch.rand(ke.shape, device=device, generator=generator)
    mask_val = torch.full_like(ve, VAL_MASK)
    unk_val = torch.full_like(ve, VAL_UNK)
    corrupt_val = torch.where(u < p_mask_token, mask_val, unk_val)
    ve_corrupted = torch.where(mask, corrupt_val, ve)
    return ve_corrupted, mask


@dataclass
class PretrainConfig:
    """Default pretraining hyperparameters (§5.2)."""

    epochs: int = 12
    batch_size: int = 128
    lr: float = 2.5e-3
    betas: tuple[float, float] = (0.9, 0.98)
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_frac: float = 0.08
    min_lr_ratio: float = 0.05
    label_smoothing: float = 0.10
    p_tok: float = 0.15
    p_evt: float = 0.10
    p_key: float = 0.10
    p_mask_token: float = 0.90
    bucket_jitter: float = 1.5
    max_events_per_step: int = 1024
    num_threads: int = 4
    seed: int = 42


def _lr_multiplier(
    step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float
) -> float:
    if total_steps <= 0:
        return 1.0
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


@torch.no_grad()
def _evaluate_mem_loss(
    model: MiniPragmaBackbone,
    head: SparseMLMHead,
    dataset: NpzTimelineDataset,
    active_vocab_size: int,
    cfg: PretrainConfig,
    device: torch.device,
) -> float:
    """Compute deterministic validation MEM cross-entropy loss without updating weights."""
    was_model_train = model.training
    was_head_train = head.training
    model.eval()
    head.eval()

    np_rng = np.random.default_rng(cfg.seed + 10_000)
    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(cfg.seed + 10_000)

    loss_sum = 0.0
    masked_total = 0
    for batch in dataset.iter_bucketed_batches(
        batch_size=cfg.batch_size, jitter=0.0, rng=np_rng
    ):
        ka = batch["ka"].to(device)
        va = batch["va"].to(device)
        ta = batch["ta"].to(device)
        ke = batch["ke"].to(device)
        ve = batch["ve"].to(device)
        te = batch["te"].to(device)
        ce = batch["ce"].to(device)

        ve_corrupt, mask = apply_mem_masking(
            ke=ke,
            ve=ve,
            key_vocab_size=model.config.key_vocab_size,
            p_tok=cfg.p_tok,
            p_evt=cfg.p_evt,
            p_key=cfg.p_key,
            p_mask_token=cfg.p_mask_token,
            generator=torch_gen,
        )
        if not bool(mask.any().item()):
            continue

        zh, z_evt_tokens, _ = model(
            ka, va, ta, ke, ve_corrupt, te, ce, need_token_states=True
        )
        assert z_evt_tokens is not None
        logits, coords = head(z_evt_tokens, zh, mask)
        targets = ve[coords[:, 0], coords[:, 1], coords[:, 2]].long()

        valid_tgt = targets < active_vocab_size
        if not bool(valid_tgt.all().item()):
            logits = logits[valid_tgt]
            targets = targets[valid_tgt]
            if targets.numel() == 0:
                continue

        loss = F.cross_entropy(logits, targets, label_smoothing=cfg.label_smoothing)
        n_m = int(targets.numel())
        loss_sum += float(loss.item()) * n_m
        masked_total += n_m

    if was_model_train:
        model.train()
    if was_head_train:
        head.train()
    return loss_sum / max(1, masked_total)


def pretrain_backbone(
    model: MiniPragmaBackbone,
    dataset: NpzTimelineDataset,
    active_vocab_size: int,
    train_cfg: PretrainConfig | None = None,
    val_dataset: NpzTimelineDataset | None = None,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
    log_progress: bool = False,
    checkpoint_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run CPU-optimized self-supervised MEM pretraining with optional validation & checkpointing."""
    cfg = train_cfg or PretrainConfig()
    configure_cpu_threads(cfg.num_threads)

    device = next(model.parameters()).device
    head = SparseMLMHead(
        d_model=model.config.d_model,
        active_vocab_size=active_vocab_size,
        layernorm_eps=model.config.layernorm_eps,
    ).to(device)

    params = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(
        params,
        lr=cfg.lr,
        betas=cfg.betas,
        weight_decay=cfg.weight_decay,
    )

    batches_per_epoch = max(1, math.ceil(len(dataset) / cfg.batch_size))
    total_steps = cfg.epochs * batches_per_epoch
    warmup_steps = max(1, int(round(cfg.warmup_frac * total_steps)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _lr_multiplier(
            s, total_steps, warmup_steps, cfg.min_lr_ratio
        ),
    )

    epoch_losses: list[float] = []
    val_losses: list[float] = []
    global_step = 0
    start_epoch = 0

    np_rng = np.random.default_rng(cfg.seed)
    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(cfg.seed)

    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    expected_meta = dict(checkpoint_meta) if checkpoint_meta is not None else None
    if resume and ckpt_file is not None and ckpt_file.exists():
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
        saved_meta = ckpt.get("checkpoint_meta")
        if expected_meta is not None and saved_meta != expected_meta:
            raise ValueError(
                f"Checkpoint {ckpt_file} does not match current tokenizer/schema/config "
                f"(saved={saved_meta}, current={expected_meta}). Remove the checkpoint or use a new output directory."
            )
        model.load_state_dict(ckpt["model_state_dict"])
        head.load_state_dict(ckpt["head_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "np_rng_state" in ckpt:
            np_rng.bit_generator.state = ckpt["np_rng_state"]
        if "torch_gen_state" in ckpt:
            torch_gen.set_state(ckpt["torch_gen_state"])
        if "torch_global_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_global_rng_state"])
        epoch_losses = [float(x) for x in ckpt.get("epoch_losses", [])]
        val_losses = [float(x) for x in ckpt.get("val_losses", [])]
        global_step = int(ckpt.get("global_step", 0))
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        if log_progress:
            print(
                f"[resume] Loaded checkpoint {ckpt_file} at epoch {start_epoch}/{cfg.epochs} "
                f"(steps={global_step})",
                flush=True,
            )

    model.train()
    head.train()
    t0 = time.perf_counter()

    for epoch in range(start_epoch, cfg.epochs):
        ep_t0 = time.perf_counter()
        loss_sum = 0.0
        masked_total = 0

        for batch in dataset.iter_bucketed_batches(
            batch_size=cfg.batch_size, jitter=cfg.bucket_jitter, rng=np_rng
        ):
            ka = batch["ka"].to(device)
            va = batch["va"].to(device)
            ta = batch["ta"].to(device)
            ke = batch["ke"].to(device)
            ve = batch["ve"].to(device)
            te = batch["te"].to(device)
            ce = batch["ce"].to(device)

            ve_corrupt, mask = apply_mem_masking(
                ke=ke,
                ve=ve,
                key_vocab_size=model.config.key_vocab_size,
                p_tok=cfg.p_tok,
                p_evt=cfg.p_evt,
                p_key=cfg.p_key,
                p_mask_token=cfg.p_mask_token,
                generator=torch_gen,
            )
            valid_mask = mask & (ve.long() < active_vocab_size)
            total_masked = int(valid_mask.sum().item())
            if total_masked == 0:
                continue

            optimizer.zero_grad(set_to_none=True)

            # Adaptive micro-batching caps cumulative active events per backward pass to
            # prevent multi-GB autograd spikes on long-history CPU buckets (equivalent loss
            # weighting; dropout draws differ across micro-batch shapes).
            bsz = int(ka.shape[0])
            evt_counts = (
                (ke[:, :, 0] != 0).sum(dim=1).tolist() if ke.shape[1] > 0 else [0] * bsz
            )
            chunks: list[tuple[int, int]] = []
            if cfg.max_events_per_step > 0 and sum(evt_counts) > cfg.max_events_per_step and bsz > 1:
                s0 = 0
                acc_evts = 0
                for i, c_evts in enumerate(evt_counts):
                    if i > s0 and acc_evts + c_evts > cfg.max_events_per_step:
                        chunks.append((s0, i))
                        s0 = i
                        acc_evts = c_evts
                    else:
                        acc_evts += c_evts
                chunks.append((s0, bsz))
            else:
                chunks.append((0, bsz))

            batch_loss_sum = 0.0
            for s0, s1 in chunks:
                m_sub = valid_mask[s0:s1]
                if not bool(m_sub.any().item()):
                    continue

                ke_sub = ke[s0:s1]
                ve_sub = ve[s0:s1]
                vc_sub = ve_corrupt[s0:s1]
                te_sub = te[s0:s1]
                ce_sub = ce[s0:s1]

                zh, z_evt_tokens, _ = model(
                    ka[s0:s1],
                    va[s0:s1],
                    ta[s0:s1],
                    ke_sub,
                    vc_sub,
                    te_sub,
                    ce_sub,
                    need_token_states=True,
                )
                assert z_evt_tokens is not None
                logits, coords = head(z_evt_tokens, zh, m_sub)
                targets = ve_sub[coords[:, 0], coords[:, 1], coords[:, 2]].long()

                loss_sum_sub = F.cross_entropy(
                    logits,
                    targets,
                    reduction="sum",
                    label_smoothing=cfg.label_smoothing,
                )
                (loss_sum_sub / float(total_masked)).backward()
                batch_loss_sum += float(loss_sum_sub.item())

            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            loss_sum += batch_loss_sum
            masked_total += total_masked
            global_step += 1

        train_loss = loss_sum / max(1, masked_total)
        epoch_losses.append(train_loss)

        val_loss: float | None = None
        if val_dataset is not None and len(val_dataset) > 0:
            val_loss = _evaluate_mem_loss(
                model, head, val_dataset, active_vocab_size, cfg, device
            )
            val_losses.append(val_loss)

        if ckpt_file is not None:
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = ckpt_file.with_suffix(ckpt_file.suffix + ".tmp")
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model_state_dict": model.state_dict(),
                    "head_state_dict": head.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "np_rng_state": np_rng.bit_generator.state,
                    "torch_gen_state": torch_gen.get_state(),
                    "torch_global_rng_state": torch.get_rng_state(),
                    "checkpoint_meta": expected_meta,
                    "epoch_losses": epoch_losses,
                    "val_losses": val_losses,
                },
                tmp_path,
            )
            os.replace(tmp_path, ckpt_file)

        if log_progress:
            ep_sec = time.perf_counter() - ep_t0
            cur_lr = optimizer.param_groups[0]["lr"]
            val_msg = f" val_loss={val_loss:.4f}" if val_loss is not None else ""
            print(
                f"[epoch {epoch + 1:02d}/{cfg.epochs:02d}] "
                f"train_loss={train_loss:.4f}{val_msg} lr={cur_lr:.2e} ({ep_sec:.1f}s)",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return {
        "epoch_losses": epoch_losses,
        "val_losses": val_losses,
        "steps": global_step,
        "elapsed_sec": elapsed,
    }


@torch.no_grad()
def extract_embeddings(
    model: MiniPragmaBackbone,
    dataset: NpzTimelineDataset,
    batch_size: int = 128,
) -> np.ndarray:
    """Extract 384-d pooled embeddings with length-sorted dynamic max_ne trimming."""
    n = len(dataset)
    out = np.zeros((n, 3 * model.config.d_model), dtype=np.float32)
    if n == 0:
        return out

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    order = np.argsort(dataset.n_obs, kind="mergesort")
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        batch = dataset.get_batch(idx)
        p_vec = model.encode_pooled(
            batch["ka"].to(device),
            batch["va"].to(device),
            batch["ta"].to(device),
            batch["ke"].to(device),
            batch["ve"].to(device),
            batch["te"].to(device),
            batch["ce"].to(device),
        )
        out[idx] = p_vec.cpu().numpy()

    if was_training:
        model.train()
    return out


@dataclass
class HybridHead:
    """Calibrated hybrid linear head combining continuous stats and 384-d PRAGMA embedding (§6.2)."""

    sql_mean: np.ndarray  # (F,) float64
    sql_scale: np.ndarray  # (F,) float64
    w_sql: np.ndarray  # (F,) float64
    w_pragma: np.ndarray  # (384,) float64 (alpha already folded in)
    bias: float
    best_c: float = 1.0
    best_alpha: float = 0.35
    val_logloss: float = 0.0

    def predict_proba(self, x_stat: np.ndarray, p_vec: np.ndarray) -> np.ndarray:
        """Compute calibrated probabilities matching §6.2 formula identically."""
        x = np.asarray(x_stat, dtype=np.float64)
        p = np.asarray(p_vec, dtype=np.float64)
        single = x.ndim == 1 and p.ndim == 1
        if x.ndim == 1:
            x = x[None, :]
        if p.ndim == 1:
            p = p[None, :]

        if x.shape[1] > 0:
            z_stat = np.clip((x - self.sql_mean) / self.sql_scale, -8.0, 8.0)
            stat_term = z_stat @ self.w_sql
        else:
            stat_term = np.zeros(p.shape[0], dtype=np.float64)

        logits = np.clip(
            self.bias + stat_term + (p @ self.w_pragma), -30.0, 30.0
        )
        probs = 1.0 / (1.0 + np.exp(-logits))
        return float(probs[0]) if single else probs

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize into the exact metadata.json head schema (§6.2 & §7)."""
        return {
            "sql_mean": [float(v) for v in self.sql_mean.tolist()],
            "sql_scale": [float(v) for v in self.sql_scale.tolist()],
            "w_sql": [float(v) for v in self.w_sql.tolist()],
            "w_pragma": [float(v) for v in self.w_pragma.tolist()],
            "bias": float(self.bias),
        }

    @classmethod
    def from_metadata_dict(cls, data: Mapping[str, Any]) -> HybridHead:
        return cls(
            sql_mean=np.asarray(data["sql_mean"], dtype=np.float64),
            sql_scale=np.asarray(data["sql_scale"], dtype=np.float64),
            w_sql=np.asarray(data["w_sql"], dtype=np.float64),
            w_pragma=np.asarray(data["w_pragma"], dtype=np.float64),
            bias=float(data["bias"]),
        )


def _standardize_stats(
    x: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    if x.shape[1] == 0:
        return np.zeros((x.shape[0], 0), dtype=np.float64)
    return np.clip((x - mean) / scale, -8.0, 8.0)


def fit_hybrid_head(
    x_stat_train: np.ndarray,
    p_vec_train: np.ndarray,
    y_train: np.ndarray,
    x_stat_val: np.ndarray | None = None,
    p_vec_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    c_grid: Sequence[float] = (0.15, 0.40, 1.0, 2.5),
    alpha_grid: Sequence[float] = (0.0, 0.15, 0.35, 0.75, 1.25),
    cv_folds: int = 3,
    seed: int = 42,
) -> HybridHead:
    """Grid-search L2-regularized L-BFGS binary logistic regression over (C, alpha).

    Folds alpha directly into w_pragma = alpha * w_clf_pragma at export time.
    For temporal or multi-snapshot entity data, pass explicit time/entity-aware
    validation arrays (x_stat_val, p_vec_val, y_val); the fallback CV uses shuffled
    StratifiedKFold when no validation split is provided.
    """
    x_tr = np.asarray(x_stat_train, dtype=np.float64)
    p_tr = np.asarray(p_vec_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)

    if x_tr.ndim == 1:
        x_tr = x_tr[:, None]
    n_stat = x_tr.shape[1]

    if n_stat > 0:
        sql_mean = x_tr.mean(axis=0)
        raw_std = x_tr.std(axis=0)
        sql_scale = np.where(raw_std < 1e-8, 1.0, raw_std)
    else:
        sql_mean = np.zeros(0, dtype=np.float64)
        sql_scale = np.ones(0, dtype=np.float64)

    z_tr = _standardize_stats(x_tr, sql_mean, sql_scale)

    use_val = (
        x_stat_val is not None and p_vec_val is not None and y_val is not None
    )
    if use_val:
        x_va = np.asarray(x_stat_val, dtype=np.float64)
        if x_va.ndim == 1:
            x_va = x_va[:, None]
        z_va = _standardize_stats(x_va, sql_mean, sql_scale)
        p_va = np.asarray(p_vec_val, dtype=np.float64)
        y_va = np.asarray(y_val, dtype=np.int64)
        splits = None
    else:
        min_class = int(min(np.sum(y_tr == 0), np.sum(y_tr == 1)))
        n_splits = min(cv_folds, min_class)
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            splits = list(skf.split(z_tr, y_tr))
        else:
            splits = None

    best_loss = float("inf")
    best_c = float(c_grid[0])
    best_alpha = float(alpha_grid[0])

    for c_val in c_grid:
        for alpha in alpha_grid:
            if n_stat == 0 and alpha == 0.0:
                continue
            if use_val:
                feat_tr = np.concatenate([z_tr, alpha * p_tr], axis=1)
                feat_va = np.concatenate([z_va, alpha * p_va], axis=1)
                clf = LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=500)
                clf.fit(feat_tr, y_tr)
                probs = clf.predict_proba(feat_va)[:, 1]
                score = float(log_loss(y_va, probs, labels=[0, 1]))
            elif splits is not None:
                fold_losses: list[float] = []
                for tr_idx, va_idx in splits:
                    # Standardize within each fold to prevent leakage during CV
                    if n_stat > 0:
                        f_mean = x_tr[tr_idx].mean(axis=0)
                        f_std = x_tr[tr_idx].std(axis=0)
                        f_scale = np.where(f_std < 1e-8, 1.0, f_std)
                        fz_tr = _standardize_stats(x_tr[tr_idx], f_mean, f_scale)
                        fz_va = _standardize_stats(x_tr[va_idx], f_mean, f_scale)
                    else:
                        fz_tr = np.zeros((len(tr_idx), 0), dtype=np.float64)
                        fz_va = np.zeros((len(va_idx), 0), dtype=np.float64)
                    feat_tr = np.concatenate([fz_tr, alpha * p_tr[tr_idx]], axis=1)
                    feat_va = np.concatenate([fz_va, alpha * p_tr[va_idx]], axis=1)
                    clf = LogisticRegression(
                        C=float(c_val), solver="lbfgs", max_iter=500
                    )
                    clf.fit(feat_tr, y_tr[tr_idx])
                    probs = clf.predict_proba(feat_va)[:, 1]
                    fold_losses.append(float(log_loss(y_tr[va_idx], probs, labels=[0, 1])))
                score = float(np.mean(fold_losses))
            else:
                feat_tr = np.concatenate([z_tr, alpha * p_tr], axis=1)
                clf = LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=500)
                clf.fit(feat_tr, y_tr)
                probs = clf.predict_proba(feat_tr)[:, 1]
                score = float(log_loss(y_tr, probs, labels=[0, 1]))

            if score < best_loss:
                best_loss = score
                best_c = float(c_val)
                best_alpha = float(alpha)

    # Fit final calibrated head on full training split using best (C, alpha)
    feat_final = np.concatenate([z_tr, best_alpha * p_tr], axis=1)
    final_clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=500)
    final_clf.fit(feat_final, y_tr)

    coef = final_clf.coef_[0].astype(np.float64)
    w_sql = coef[:n_stat].copy()
    w_pragma = (best_alpha * coef[n_stat:]).copy()
    bias = float(final_clf.intercept_[0])

    return HybridHead(
        sql_mean=sql_mean,
        sql_scale=sql_scale,
        w_sql=w_sql,
        w_pragma=w_pragma,
        bias=bias,
        best_c=best_c,
        best_alpha=best_alpha,
        val_logloss=best_loss,
    )


def evaluate_binary_head(
    head: HybridHead,
    x_stat: np.ndarray,
    p_vec: np.ndarray,
    y: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a binary HybridHead with logloss, Brier score, ROC-AUC, and PR-AUC."""
    x = np.asarray(x_stat, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    p = np.asarray(p_vec, dtype=np.float64)
    y_true = np.asarray(y, dtype=np.int64)
    probs = np.asarray(head.predict_proba(x, p), dtype=np.float64)

    has_both = bool(np.any(y_true == 0) and np.any(y_true == 1))
    return {
        "n_samples": int(y_true.shape[0]),
        "pos_rate": float(y_true.mean()) if y_true.size > 0 else 0.0,
        "logloss": float(log_loss(y_true, probs, labels=[0, 1])) if y_true.size > 0 else 0.0,
        "brier": float(brier_score_loss(y_true, probs)) if y_true.size > 0 else 0.0,
        "roc_auc": float(roc_auc_score(y_true, probs)) if has_both else None,
        "pr_auc": float(average_precision_score(y_true, probs)) if has_both else None,
    }
