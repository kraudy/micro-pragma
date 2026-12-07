#!/usr/bin/env python3
"""End-to-end verification suite (§9 checks 1-4) for Mini-PRAGMA (PRAGMA-Micro v2)."""

from __future__ import annotations

import os

# Pin CPU threads before importing NumPy / PyTorch (§5.3.5)
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import torch

# Allow running directly as `python verify.py` without installing the package first
_PYTHON_ROOT = Path(__file__).resolve().parent
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

from micro_pragma import (
    ContinuousRoPE,
    EXPECTED_BACKBONE_PARAMS,
    EXPECTED_BACKBONE_TENSORS,
    EntityTimeline,
    EventRecord,
    KEY_CLS,
    MiniPragmaBackbone,
    NpzTimelineDataset,
    PragmaConfig,
    PragmaTokenizer,
    PretrainConfig,
    ProfileAttr,
    VAL_EVT,
    VAL_USR,
    apply_point_in_time_filter,
    attach_history_lora,
    configure_cpu_threads,
    expected_backbone_tensor_names,
    export_metadata,
    export_rust_weights,
    extract_embeddings,
    fit_hybrid_head,
    merge_history_lora,
    pretrain_backbone,
    read_prgm_v2,
    save_npz_cache,
    soft_log_time,
)

STAT_NAMES: list[str] = [
    "n_past_events",
    "total_amount",
    "mean_amount",
    "max_amount",
    "days_since_last",
    "future_scheduled_count",
]
NUMERICAL_KEYS: list[str] = ["credit_limit", "amount", "fee"]
TEXT_KEYS: list[str] = ["notes", "memo"]
OUTCOME_KEYS: tuple[str, ...] = ("settlement_status", "paid_amount")
EXCLUDED_KEYS: tuple[str, ...] = ("target_leak_flag",)
UNSETTLED_MARKER: tuple[str, str] = ("status", "UNSETTLED")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def check_1_rope_sign_symmetry(config: PragmaConfig) -> None:
    """§9.1: Verify soft_log_time symmetry and ContinuousRoPE identity at 0.0."""
    pos_val = soft_log_time(+3600.0, config.rope_log_scale)
    neg_val = soft_log_time(-3600.0, config.rope_log_scale)
    assert pos_val == -neg_val, f"soft_log_time asymmetry: {pos_val} vs {-neg_val}"
    assert soft_log_time(0.0, config.rope_log_scale) == 0.0
    assert pos_val > 0.0 and neg_val < 0.0

    rope = ContinuousRoPE(config.d_head, theta=config.rope_theta)
    gen = torch.Generator().manual_seed(123)
    q = torch.randn((2, config.n_heads, 7, config.d_head), generator=gen)
    k = torch.randn((2, config.n_heads, 7, config.d_head), generator=gen)
    zero_pos = torch.zeros((2, 7), dtype=torch.float32)

    q0 = rope(q, zero_pos)
    k0 = rope(k, zero_pos)
    max_q = float((q0 - q).abs().max().item())
    max_k = float((k0 - k).abs().max().item())
    assert max_q == 0.0 and max_k == 0.0, (
        f"ContinuousRoPE at 0.0 is not exact identity: max_q={max_q}, max_k={max_k}"
    )

    # Opposite rotation recovers original vector
    t_pos = torch.full((2, 7), pos_val, dtype=torch.float32)
    t_neg = torch.full((2, 7), neg_val, dtype=torch.float32)
    q_roundtrip = rope(rope(q, t_pos), t_neg)
    rt_err = float((q_roundtrip - q).abs().max().item())
    assert rt_err < 1e-5, f"RoPE +t/-t inverse error too large: {rt_err}"
    print(f"[PASS] §9.1 RoPE sign symmetry & identity (zero_err=0.0, rt_err={rt_err:.2e})")


def check_2_intra_event_permutation_invariance(
    model: MiniPragmaBackbone, config: PragmaConfig
) -> None:
    """§9.2: Permuting event attribute slots 1..L_e-1 must preserve ze summary."""
    model.eval()
    seq_e = config.max_event_tokens
    ke = torch.zeros((1, 1, seq_e), dtype=torch.long)
    ve = torch.zeros((1, 1, seq_e), dtype=torch.long)
    ce = torch.tensor([[[0.5, -0.5, 0.25, 0.75, -0.1, 0.9]]], dtype=torch.float32)

    ke[0, 0, 0] = KEY_CLS
    ve[0, 0, 0] = VAL_EVT
    # Populate 8 attribute slots (1..8)
    for j in range(1, 9):
        ke[0, 0, j] = 2 + j
        ve[0, 0, j] = 10 + j * 7

    # Permute slots 1..seq_e-1 (including mixing valid attrs with pads)
    perm = torch.tensor(
        [0, 12, 4, 1, 17, 8, 2, 15, 6, 3, 10, 5, 14, 7, 11, 9, 16, 13],
        dtype=torch.long,
    )
    ke_perm = ke[:, :, perm]
    ve_perm = ve[:, :, perm]

    with torch.no_grad():
        ze_orig, _, _ = model.encode_events(ke, ve, ce, need_token_states=False)
        ze_perm, _, _ = model.encode_events(ke_perm, ve_perm, ce, need_token_states=False)

    max_diff = float((ze_orig - ze_perm).abs().max().item())
    assert max_diff < 1e-6, f"Intra-event permutation invariance failed: max_diff={max_diff}"
    print(f"[PASS] §9.2 Intra-event permutation invariance (max_diff={max_diff:.2e})")


def check_3_padding_invariance(
    model: MiniPragmaBackbone, config: PragmaConfig
) -> None:
    """§9.3: Appending [PAD] tokens in profile, event attrs, or trailing events leaves pooling unchanged."""
    model.eval()
    n_prof = 5
    n_evt_tok = 6
    n_evts = 4

    ka_tight = torch.zeros((1, n_prof), dtype=torch.long)
    va_tight = torch.zeros((1, n_prof), dtype=torch.long)
    ta_tight = torch.zeros((1, n_prof), dtype=torch.float32)
    ka_tight[0, 0], va_tight[0, 0], ta_tight[0, 0] = KEY_CLS, VAL_USR, 0.0
    for j in range(1, n_prof):
        ka_tight[0, j] = 2 + j
        va_tight[0, j] = 20 + j * 5
        ta_tight[0, j] = 0.0 if j < 3 else soft_log_time((j - 3.5) * 86400.0)

    ke_tight = torch.zeros((1, n_evts, n_evt_tok), dtype=torch.long)
    ve_tight = torch.zeros((1, n_evts, n_evt_tok), dtype=torch.long)
    te_tight = torch.zeros((1, n_evts), dtype=torch.float32)
    ce_tight = torch.zeros((1, n_evts, config.calendar_dim), dtype=torch.float32)
    for i in range(n_evts):
        ke_tight[0, i, 0] = KEY_CLS
        ve_tight[0, i, 0] = VAL_EVT
        te_tight[0, i] = soft_log_time((3 - i) * 7200.0 - 1800.0)
        ce_tight[0, i] = torch.linspace(-0.8, 0.8, config.calendar_dim) * (0.2 * (i + 1))
        for j in range(1, n_evt_tok):
            ke_tight[0, i, j] = 10 + j
            ve_tight[0, i, j] = 50 + i * 11 + j * 3

    # Full padded version (L_a=18, N_e=48, L_e=18)
    ka_pad = torch.zeros((1, config.max_profile_tokens), dtype=torch.long)
    va_pad = torch.zeros((1, config.max_profile_tokens), dtype=torch.long)
    ta_pad = torch.zeros((1, config.max_profile_tokens), dtype=torch.float32)
    ka_pad[:, :n_prof] = ka_tight
    va_pad[:, :n_prof] = va_tight
    ta_pad[:, :n_prof] = ta_tight

    ke_pad = torch.zeros((1, config.ne_max, config.max_event_tokens), dtype=torch.long)
    ve_pad = torch.zeros((1, config.ne_max, config.max_event_tokens), dtype=torch.long)
    te_pad = torch.zeros((1, config.ne_max), dtype=torch.float32)
    ce_pad = torch.zeros((1, config.ne_max, config.calendar_dim), dtype=torch.float32)
    ke_pad[:, :n_evts, :n_evt_tok] = ke_tight
    ve_pad[:, :n_evts, :n_evt_tok] = ve_tight
    te_pad[:, :n_evts] = te_tight
    ce_pad[:, :n_evts] = ce_tight

    with torch.no_grad():
        p_tight = model.encode_pooled(
            ka_tight, va_tight, ta_tight, ke_tight, ve_tight, te_tight, ce_tight
        )
        p_pad = model.encode_pooled(
            ka_pad, va_pad, ta_pad, ke_pad, ve_pad, te_pad, ce_pad
        )

    max_diff = float((p_tight - p_pad).abs().max().item())
    assert max_diff < 1e-6, f"Padding invariance failed: max_diff={max_diff}"

    # Check n_obs == 0 contract: last_evt and mean_evt slices are zeros, usr has unit norm
    ke_zero = torch.zeros((1, config.ne_max, config.max_event_tokens), dtype=torch.long)
    ve_zero = torch.zeros((1, config.ne_max, config.max_event_tokens), dtype=torch.long)
    te_zero = torch.zeros((1, config.ne_max), dtype=torch.float32)
    ce_zero = torch.zeros((1, config.ne_max, config.calendar_dim), dtype=torch.float32)
    with torch.no_grad():
        p_zero = model.encode_pooled(
            ka_pad, va_pad, ta_pad, ke_zero, ve_zero, te_zero, ce_zero
        )[0]
    usr_norm = float(p_zero[: config.d_model].norm().item())
    evt_tail_max = float(p_zero[config.d_model :].abs().max().item())
    assert abs(usr_norm - 1.0) < 1e-5, f"n_obs=0 usr norm != 1: {usr_norm}"
    assert evt_tail_max == 0.0, f"n_obs=0 event slices non-zero: {evt_tail_max}"
    print(
        f"[PASS] §9.3 Padding invariance (max_diff={max_diff:.2e}, "
        f"n_obs=0 usr_norm={usr_norm:.6f}, evt_tail=0.0)"
    )


def check_backbone_contract_and_lora(config: PragmaConfig) -> None:
    """Verify exact 86 tensors, 1,513,216 params, padding_idx=0 zeros, and Rank-4 LoRA merge."""
    model = MiniPragmaBackbone(config)
    sd = model.state_dict()
    n_tensors = len(sd)
    n_params = sum(int(p.numel()) for p in model.parameters())
    expected_names = expected_backbone_tensor_names(config)

    assert n_tensors == EXPECTED_BACKBONE_TENSORS, (
        f"Expected {EXPECTED_BACKBONE_TENSORS} tensors, got {n_tensors}"
    )
    assert n_params == EXPECTED_BACKBONE_PARAMS, (
        f"Expected {EXPECTED_BACKBONE_PARAMS} params, got {n_params}"
    )
    assert list(sd.keys()) == expected_names, "state_dict keys do not match locked contract"
    assert float(model.key_emb.weight[0].abs().max().item()) == 0.0
    assert float(model.val_emb.weight[0].abs().max().item()) == 0.0

    # Test Rank-4 LoRA attach + non-zero adapter + merge back into 86 tensors
    lora_model = copy.deepcopy(model)
    attach_history_lora(lora_model, r=4, alpha=8.0, freeze_backbone=True)
    trainable = [n for n, p in lora_model.named_parameters() if p.requires_grad]
    assert len(trainable) == 2 * 2 * config.n_history_layers, (
        f"Unexpected LoRA trainable tensor count: {len(trainable)}"
    )
    with torch.no_grad():
        for name, param in lora_model.named_parameters():
            if "lora_b" in name:
                param.fill_(0.05)

    lora_model.eval()
    ka = torch.tensor([[KEY_CLS, 2, 0, 0]], dtype=torch.long)
    va = torch.tensor([[VAL_USR, 10, 0, 0]], dtype=torch.long)
    ta = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    ke = torch.tensor([[[KEY_CLS, 3, 0, 0]]], dtype=torch.long)
    ve = torch.tensor([[[VAL_EVT, 12, 0, 0]]], dtype=torch.long)
    te = torch.tensor([[10.0]], dtype=torch.float32)
    ce = torch.zeros((1, 1, config.calendar_dim), dtype=torch.float32)

    with torch.no_grad():
        out_lora = lora_model.encode_pooled(ka, va, ta, ke, ve, te, ce)
    merge_history_lora(lora_model)
    assert list(lora_model.state_dict().keys()) == expected_names
    with torch.no_grad():
        out_merged = lora_model.encode_pooled(ka, va, ta, ke, ve, te, ce)
    lora_err = float((out_lora - out_merged).abs().max().item())
    assert lora_err < 1e-5, f"LoRA merge mismatch: {lora_err}"
    print(
        f"[PASS] Backbone contract ({n_tensors} tensors, {n_params:,} params) & "
        f"Rank-4 LoRA merge (err={lora_err:.2e})"
    )


def build_synthetic_timelines(
    num_entities: int, seed: int = 42
) -> list[EntityTimeline]:
    """Generate realistic synthetic timelines exercising every tokenizer & anti-leakage path."""
    rng = np.random.default_rng(seed)
    base_t_eval = 1_760_000_000.0  # Fixed UTC reference epoch
    segments = ["RETAIL", "SME", "CORP", "VIP"]
    regions = ["MANAGUA", "LEON", "GRANADA", "ESTELI"]
    evt_types = ["PAYMENT", "INVOICE", "TRANSFER", "FEE", "ADJUSTMENT"]
    channels = ["APP", "WEB", "BRANCH", "AUTO"]
    memos = [
        "WIRE TRANSFER REF 987654321",
        "MONTHLY PAYMENT 123456 OK",
        "CARD FEE AUTO DEBIT",
        "INVOICE SETTLEMENT 5551234",
        "MANUAL ADJUSTMENT BRANCH",
        "LOAN INSTALLMENT DUE 202601",
    ]
    prof_notes = [
        "GOLD CLIENT ACCT 88442211",
        "NEW ONBOARDING RETAIL",
        "VERIFIED PAYROLL DIRECT",
        "SEASONAL MERCHANT STORE",
    ]

    timelines: list[EntityTimeline] = []
    for idx in range(num_entities):
        t_eval = base_t_eval + float(rng.integers(0, 30 * 86400))
        seg = str(segments[int(rng.integers(0, len(segments)))])
        reg = str(regions[int(rng.integers(0, len(regions)))])
        risk_latent = float(rng.normal(0.0, 1.0))

        # Include exact 0.0 credit limits to exercise NUM:<key>:ZERO
        credit_limit = 0.0 if (idx % 11 == 0) else float(round(rng.lognormal(7.5, 0.8), 2))
        onboard_ts = t_eval - float(rng.integers(30, 900)) * 86400.0
        maturity_ts = t_eval + float(rng.integers(-60, 365)) * 86400.0

        profile = [
            ProfileAttr(key="segment", value=seg),
            ProfileAttr(key="region", value=reg),
            ProfileAttr(key="credit_limit", value=credit_limit),
            ProfileAttr(key="notes", value=str(prof_notes[idx % len(prof_notes)])),
            ProfileAttr(key="onboarding_date", value=None, timestamp=onboard_ts, is_milestone=True),
            ProfileAttr(key="maturity_date", value=None, timestamp=maturity_ts, is_milestone=True),
            # Target-adjacent leaky attribute that MUST be stripped by anti-leakage filter
            ProfileAttr(key="target_leak_flag", value="LEAK"),
        ]

        # Include some 0-event timelines and some long timelines (>48)
        if idx % 25 == 0:
            n_past = 0
            n_fut = 0
        elif idx % 31 == 0:
            n_past = 52
            n_fut = 4
        else:
            n_past = int(rng.integers(2, 22))
            n_fut = int(rng.integers(0, 5))

        events: list[EventRecord] = []
        past_amounts: list[float] = []
        last_past_ts: float | None = None

        for p_i in range(n_past):
            dt_sec = float(rng.integers(300, 180 * 86400))
            ts = t_eval - dt_sec
            amt = 0.0 if (p_i % 7 == 0) else float(round(rng.lognormal(4.8 + 0.3 * risk_latent, 0.7), 2))
            fee = 0.0 if (p_i % 3 == 0) else float(round(rng.uniform(1.0, 25.0), 2))
            # Occasionally create a right-censored obligation (due <= t_eval, settled > t_eval)
            settled_at = (
                t_eval + float(rng.integers(3600, 10 * 86400))
                if (p_i == 0 and idx % 4 == 0)
                else ts + 300.0
            )
            ev_type = str(evt_types[int(rng.integers(0, len(evt_types)))])
            ch = str(channels[int(rng.integers(0, len(channels)))])
            memo = str(memos[int(rng.integers(0, len(memos)))])
            events.append(
                EventRecord(
                    timestamp=ts,
                    settled_at=settled_at,
                    attrs={
                        "event_type": ev_type,
                        "channel": ch,
                        "amount": amt,
                        "fee": fee,
                        "memo": memo,
                        "settlement_status": "PAID",
                        "paid_amount": amt,
                        "target_leak_flag": "LEAK",
                    },
                )
            )
            past_amounts.append(amt)
            if last_past_ts is None or ts > last_past_ts:
                last_past_ts = ts

        for f_i in range(n_fut):
            ts = t_eval + float(rng.integers(3600, 60 * 86400))
            amt = float(round(rng.lognormal(5.0, 0.5), 2))
            events.append(
                EventRecord(
                    timestamp=ts,
                    scheduled_future=True,
                    known_at=t_eval - 3600.0,
                    attrs={
                        "event_type": "SCHEDULED_DUE",
                        "channel": "AUTO",
                        "amount": amt,
                        "fee": 0.0,
                        "memo": "SCHEDULED INSTALLMENT 999888",
                        "settlement_status": "FUTURE_LEAK",
                        "paid_amount": amt,
                    },
                )
            )
        # Include an unmarked post-T_eval observed event that MUST be dropped by anti-leakage
        if idx % 3 == 0:
            events.append(
                EventRecord(
                    timestamp=t_eval + 7200.0,
                    scheduled_future=False,
                    attrs={
                        "event_type": "PAYMENT",
                        "channel": "APP",
                        "amount": 999.99,
                    },
                )
            )

        total_amt = float(sum(past_amounts))
        mean_amt = float(total_amt / len(past_amounts)) if past_amounts else 0.0
        max_amt = float(max(past_amounts)) if past_amounts else 0.0
        days_since = (
            float((t_eval - last_past_ts) / 86400.0)
            if last_past_ts is not None
            else 365.0
        )
        stats = [
            float(n_past),
            total_amt,
            mean_amt,
            max_amt,
            days_since,
            float(n_fut),
        ]

        # Correlated binary targets for two calibrated heads
        p_def = 1.0 / (
            1.0
            + math.exp(
                -(
                    -0.4
                    + 0.9 * risk_latent
                    + 0.002 * (mean_amt - 150.0)
                    - 0.05 * n_past
                    + (0.5 if seg == "RETAIL" else -0.3)
                )
            )
        )
        p_churn = 1.0 / (
            1.0
            + math.exp(
                -(
                    -0.2
                    - 0.6 * risk_latent
                    + 0.015 * (days_since - 30.0)
                    - 0.35 * n_fut
                )
            )
        )
        labels = {
            "default_30d": int(rng.random() < p_def),
            "churn_60d": int(rng.random() < p_churn),
        }

        timelines.append(
            EntityTimeline(
                entity_id=f"ENT_{idx:05d}",
                t_eval=t_eval,
                profile=profile,
                events=events,
                stats=stats,
                labels=labels,
            )
        )
    return timelines


def make_canonical_test_cases(
    tokenizer: PragmaTokenizer,
    model: MiniPragmaBackbone,
    heads: dict[str, Any],
    val_timelines: list[EntityTimeline],
) -> list[dict[str, Any]]:
    """Build 4 representative test cases with both tokenized and raw inputs + PyTorch reference."""
    model.eval()
    cfg = tokenizer.config

    # Select diverse test timelines
    rich_tl = next(
        tl
        for tl in val_timelines
        if any(e.timestamp <= tl.t_eval for e in tl.events)
        and any(e.timestamp > tl.t_eval for e in tl.events)
    )
    zero_tl = EntityTimeline(
        entity_id="TEST_ZERO_EVENTS",
        t_eval=rich_tl.t_eval,
        profile=list(rich_tl.profile),
        events=[],
        stats=[0.0, 0.0, 0.0, 0.0, 365.0, 0.0],
    )
    censored_tl = EntityTimeline(
        entity_id="TEST_RIGHT_CENSORED",
        t_eval=rich_tl.t_eval,
        profile=[
            ProfileAttr(key="segment", value="SME"),
            ProfileAttr(key="credit_limit", value=0.0),
            ProfileAttr(key="notes", value="GOLD CLIENT REF 99887766"),
            ProfileAttr(
                key="onboarding_date",
                value=None,
                timestamp=rich_tl.t_eval - 120 * 86400.0,
                is_milestone=True,
            ),
            ProfileAttr(
                key="maturity_date",
                value=None,
                timestamp=rich_tl.t_eval + 90 * 86400.0,
                is_milestone=True,
            ),
        ],
        events=[
            EventRecord(
                timestamp=rich_tl.t_eval - 5 * 86400.0,
                settled_at=rich_tl.t_eval + 3 * 86400.0,
                is_obligation=True,
                attrs={
                    "event_type": "INVOICE",
                    "channel": "WEB",
                    "amount": 0.0,
                    "fee": 12.5,
                    "memo": "WIRE TRANSFER 12345678",
                    "settlement_status": "PAID",
                    "paid_amount": 500.0,
                },
            ),
            EventRecord(
                timestamp=rich_tl.t_eval - 2 * 86400.0,
                settled_at=None,
                is_obligation=True,
                attrs={
                    "event_type": "INVOICE",
                    "channel": "WEB",
                    "amount": 75.0,
                    "fee": 0.0,
                    "memo": "OPEN OBLIGATION 554433",
                    "settlement_status": "SHOULD_STRIP",
                    "paid_amount": 75.0,
                },
            ),
            EventRecord(
                timestamp=rich_tl.t_eval + 14 * 86400.0,
                attrs={
                    "event_type": "SCHEDULED_DUE",
                    "channel": "AUTO",
                    "amount": 250.0,
                    "fee": 0.0,
                    "memo": "LOAN INSTALLMENT DUE 202601",
                    "settlement_status": "FUTURE_LEAK",
                },
            ),
        ],
        stats=[1.0, 0.0, 0.0, 0.0, 5.0, 1.0],
    )
    long_tl = next(
        (tl for tl in val_timelines if len(tl.events) > cfg.ne_max),
        rich_tl,
    )

    selected = [
        ("rich_past_and_future", rich_tl),
        ("right_censored_and_zero_num", censored_tl),
        ("long_history_capped", long_tl),
        ("zero_events", zero_tl),
    ]

    cases: list[dict[str, Any]] = []
    for name, tl in selected:
        enc = tokenizer.encode_timeline(tl)
        # Keep UNFILTERED raw timeline (including right-censored settled_at > t_eval, excluded keys,
        # unmarked future events, and padded whitespace) so --mode raw gates Rust anti-leakage too!
        raw_dict = tl.to_raw_dict()
        if raw_dict["profile"]:
            p0 = raw_dict["profile"][0]
            if isinstance(p0.get("value"), str):
                p0["value"] = f"  {p0['value']}  "

        with torch.no_grad():
            emb = (
                model.encode_pooled(
                    torch.from_numpy(enc.ka[None, :]),
                    torch.from_numpy(enc.va[None, :]),
                    torch.from_numpy(enc.ta[None, :]),
                    torch.from_numpy(enc.ke[None, :, :]),
                    torch.from_numpy(enc.ve[None, :, :]),
                    torch.from_numpy(enc.te[None, :]),
                    torch.from_numpy(enc.ce[None, :, :]),
                )[0]
                .cpu()
                .numpy()
            )

        stats_arr = np.asarray(tl.stats or [0.0] * len(STAT_NAMES), dtype=np.float64)
        scores = {
            head_name: float(head.predict_proba(stats_arr, emb))
            for head_name, head in heads.items()
        }

        cases.append(
            {
                "name": name,
                "tokenized": {
                    "ka": [int(x) for x in enc.ka.tolist()],
                    "va": [int(x) for x in enc.va.tolist()],
                    "ta": [float(x) for x in enc.ta.tolist()],
                    "ke": [[int(x) for x in row] for row in enc.ke.tolist()],
                    "ve": [[int(x) for x in row] for row in enc.ve.tolist()],
                    "te": [float(x) for x in enc.te.tolist()],
                    "ce": [[float(x) for x in row] for row in enc.ce.tolist()],
                    "n_obs": int(enc.n_obs),
                    "stats": [float(x) for x in stats_arr.tolist()],
                },
                "raw": raw_dict,
                "reference": {
                    "embedding": [float(x) for x in emb.tolist()],
                    "scores": scores,
                },
            }
        )
    return cases


def verify_prgm_roundtrip_and_int8_quality(
    model: MiniPragmaBackbone,
    fp32_path: Path,
    int8_path: Path,
    test_cases: list[dict[str, Any]],
) -> None:
    """Read back both FP32 and INT8 PRGM v2 bundles and verify PyTorch dequantized parity."""
    fp32_read = read_prgm_v2(fp32_path)
    int8_read = read_prgm_v2(int8_path)
    orig_sd = model.state_dict()

    assert len(fp32_read) == EXPECTED_BACKBONE_TENSORS
    assert len(int8_read) == EXPECTED_BACKBONE_TENSORS

    # Verify FP32 bundle is exact bitwise match
    for name, tensor in orig_sd.items():
        ref = tensor.detach().cpu().numpy().astype(np.float32)
        got = fp32_read[name]["array"]
        assert fp32_read[name]["dtype"] == 0
        assert np.array_equal(ref, got), f"FP32 round-trip mismatch in {name}"

    # Verify calendar_mlp.net.0.weight [128, 6] stays dtype=0 in INT8 bundle
    assert int8_read["calendar_mlp.net.0.weight"]["dtype"] == 0, (
        "calendar_mlp.net.0.weight [128, 6] must stay FP32 (dtype=0) in INT8 bundle"
    )
    assert int8_read["key_emb.weight"]["dtype"] == 1
    assert int8_read["val_emb.weight"]["dtype"] == 1

    # Load dequantized INT8 weights into a cloned backbone and compare 384-d embeddings
    deq_model = MiniPragmaBackbone(model.config)
    deq_sd = {
        name: torch.from_numpy(rec["array"].copy()) for name, rec in int8_read.items()
    }
    deq_model.load_state_dict(deq_sd, strict=True)
    deq_model.eval()

    min_cos = 1.0
    max_abs = 0.0
    for case in test_cases:
        tok = case["tokenized"]
        ref_emb = np.asarray(case["reference"]["embedding"], dtype=np.float32)
        with torch.no_grad():
            got_emb = (
                deq_model.encode_pooled(
                    torch.tensor([tok["ka"]], dtype=torch.long),
                    torch.tensor([tok["va"]], dtype=torch.long),
                    torch.tensor([tok["ta"]], dtype=torch.float32),
                    torch.tensor([tok["ke"]], dtype=torch.long),
                    torch.tensor([tok["ve"]], dtype=torch.long),
                    torch.tensor([tok["te"]], dtype=torch.float32),
                    torch.tensor([tok["ce"]], dtype=torch.float32),
                )[0]
                .cpu()
                .numpy()
            )
        cos = cosine_similarity(ref_emb, got_emb)
        diff = float(np.max(np.abs(ref_emb - got_emb)))
        min_cos = min(min_cos, cos)
        max_abs = max(max_abs, diff)

    assert min_cos >= 0.99995, (
        f"INT8 dequantized embedding cosine similarity too low: {min_cos:.7f}"
    )
    print(
        f"[PASS] PRGM v2 round-trip (FP32 exact, INT8 min_cos={min_cos:.7f}, "
        f"max_abs={max_abs:.2e})"
    )


def run_rust_parity_gate(
    rust_cli: Path,
    metadata_path: Path,
    weights_path: Path,
    test_cases_path: Path,
    test_cases: list[dict[str, Any]],
    min_cosine: float,
    label: str,
    mode: str = "tokenized",
) -> None:
    """§9.4: Invoke Rust pragma-cli binary and assert embedding & head parity gates."""
    cmd = [
        str(rust_cli),
        "--metadata",
        str(metadata_path),
        "--weights",
        str(weights_path),
        "--input",
        str(test_cases_path),
        "--mode",
        mode,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    parsed = json.loads(proc.stdout)
    results = parsed["cases"] if isinstance(parsed, dict) and "cases" in parsed else parsed
    if len(results) != len(test_cases):
        raise AssertionError(
            f"Rust CLI returned {len(results)} cases, expected {len(test_cases)}"
        )

    min_cos = 1.0
    max_prob_diff = 0.0
    for ref_case, rs_case in zip(test_cases, results):
        ref_emb = np.asarray(ref_case["reference"]["embedding"], dtype=np.float64)
        rs_emb = np.asarray(rs_case["embedding"], dtype=np.float64)
        cos = cosine_similarity(ref_emb, rs_emb)
        min_cos = min(min_cos, cos)
        assert cos >= min_cosine, (
            f"[{label}] case={ref_case['name']} cosine={cos:.8f} < {min_cosine}"
        )

        ref_scores = ref_case["reference"]["scores"]
        rs_scores = rs_case["scores"]
        for head_name, ref_prob in ref_scores.items():
            diff = abs(float(ref_prob) - float(rs_scores[head_name]))
            max_prob_diff = max(max_prob_diff, diff)
            assert diff < 5e-4, (
                f"[{label}] case={ref_case['name']} head={head_name} "
                f"prob_diff={diff:.6e} >= 5e-4"
            )

    print(
        f"[PASS] §9.4 PyTorch <-> Rust {label} parity "
        f"(min_cos={min_cos:.8f}, max_prob_diff={max_prob_diff:.2e})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mini-PRAGMA (PRAGMA-Micro v2) verification & reference export"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PYTHON_ROOT.parent / "artifacts" / "verify",
        help="Directory for exported PRGM v2 weights, metadata.json, and test_cases.json",
    )
    parser.add_argument(
        "--rust-cli",
        type=Path,
        default=None,
        help="Optional path to Rust pragma-cli binary to run §9.4 parity gate",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Synthetic pretrain epochs")
    parser.add_argument("--num-entities", type=int, default=240, help="Synthetic entity count")
    parser.add_argument("--batch-size", type=int, default=64, help="Pretrain batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    configure_cpu_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    config = PragmaConfig()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Architectural & mathematical checks (§9.1–9.3 + contract + LoRA)
    check_1_rope_sign_symmetry(config)
    check_backbone_contract_and_lora(config)

    model = MiniPragmaBackbone(config)
    check_2_intra_event_permutation_invariance(model, config)
    check_3_padding_invariance(model, config)

    # 2. Synthetic timeline generation, point-in-time tokenization & .npz cache
    timelines = build_synthetic_timelines(args.num_entities, seed=args.seed)
    split = int(0.75 * len(timelines))
    train_tls, val_tls = timelines[:split], timelines[split:]

    tokenizer = PragmaTokenizer(
        config=config,
        numerical_keys=NUMERICAL_KEYS,
        text_keys=TEXT_KEYS,
        outcome_keys=OUTCOME_KEYS,
        excluded_keys=EXCLUDED_KEYS,
        unsettled_marker=UNSETTLED_MARKER,
    ).fit(train_tls)

    assert "target_leak_flag" not in tokenizer.key_to_id, "Excluded key leaked into vocab!"

    train_arrays = tokenizer.encode_dataset(train_tls)
    val_arrays = tokenizer.encode_dataset(val_tls)
    cache_path = save_npz_cache(out_dir / "train_cache.npz", train_arrays)
    train_ds = NpzTimelineDataset.from_npz(cache_path)
    val_ds = NpzTimelineDataset(val_arrays)

    # 3. Fast CPU MEM pretraining
    pretrain_stats = pretrain_backbone(
        model=model,
        dataset=train_ds,
        active_vocab_size=tokenizer.active_vocab_size,
        train_cfg=PretrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        ),
    )
    print(
        f"[PASS] Synthetic MEM pretrain ({args.epochs} epochs, "
        f"vocab={tokenizer.active_vocab_size}, "
        f"losses={[round(x, 4) for x in pretrain_stats['epoch_losses']]}, "
        f"elapsed={pretrain_stats['elapsed_sec']:.2f}s)"
    )

    # Re-run permutation & padding invariance on trained weights
    check_2_intra_event_permutation_invariance(model, config)
    check_3_padding_invariance(model, config)

    # 4. Extract 384-d embeddings & fit calibrated hybrid linear heads (§6.2)
    p_train = extract_embeddings(model, train_ds, batch_size=args.batch_size)
    p_val = extract_embeddings(model, val_ds, batch_size=args.batch_size)
    assert train_ds.stats is not None and val_ds.stats is not None

    heads = {}
    for head_name in ("default_30d", "churn_60d"):
        head = fit_hybrid_head(
            x_stat_train=train_ds.stats,
            p_vec_train=p_train,
            y_train=train_ds.labels[head_name],
            x_stat_val=val_ds.stats,
            p_vec_val=p_val,
            y_val=val_ds.labels[head_name],
            seed=args.seed,
        )
        heads[head_name] = head
        print(
            f"[PASS] Hybrid head '{head_name}' fitted "
            f"(C={head.best_c}, alpha={head.best_alpha}, val_logloss={head.val_logloss:.4f})"
        )

    # 5. Export FP32 & INT8 PRGM v2 bundles + metadata.json + test_cases.json
    fp32_path = out_dir / "pragma_micro_v2_fp32.bin"
    int8_path = out_dir / "pragma_micro_v2_int8.bin"
    metadata_path = out_dir / "metadata.json"
    test_cases_path = out_dir / "test_cases.json"

    fp32_info = export_rust_weights(model, fp32_path, quantize=False)
    int8_info = export_rust_weights(model, int8_path, quantize=True)
    meta_payload = export_metadata(metadata_path, config, tokenizer, STAT_NAMES, heads)
    assert meta_payload["max_text_words"] == tokenizer.max_text_words
    restored_tok = PragmaTokenizer.from_metadata_dict(meta_payload)
    assert restored_tok.max_text_words == tokenizer.max_text_words

    test_cases = make_canonical_test_cases(tokenizer, model, heads, val_tls)
    test_cases_path.write_text(json.dumps({"cases": test_cases}, indent=2) + "\n", encoding="utf-8")

    print(
        f"[PASS] Exported artifacts to {out_dir}\n"
        f"       FP32: {fp32_info['bytes'] / (1024 * 1024):.2f} MB "
        f"({fp32_info['num_tensors']} tensors, {fp32_info['num_fp32']} fp32)\n"
        f"       INT8: {int8_info['bytes'] / (1024 * 1024):.2f} MB "
        f"({int8_info['num_tensors']} tensors, {int8_info['num_int8']} int8, {int8_info['num_fp32']} fp32)\n"
        f"       Metadata: {metadata_path.stat().st_size / 1024:.1f} KB, "
        f"Test cases: {len(test_cases)}"
    )

    verify_prgm_roundtrip_and_int8_quality(model, fp32_path, int8_path, test_cases)

    # 6. Optional §9.4 Rust parity gate (both pre-tokenized AND unfiltered raw timeline modes)
    if args.rust_cli is not None:
        for mode in ("tokenized", "raw"):
            run_rust_parity_gate(
                rust_cli=args.rust_cli,
                metadata_path=metadata_path,
                weights_path=fp32_path,
                test_cases_path=test_cases_path,
                test_cases=test_cases,
                min_cosine=0.9999999,
                label=f"FP32/{mode}",
                mode=mode,
            )
            run_rust_parity_gate(
                rust_cli=args.rust_cli,
                metadata_path=metadata_path,
                weights_path=int8_path,
                test_cases_path=test_cases_path,
                test_cases=test_cases,
                min_cosine=0.99995,
                label=f"INT8/{mode}",
                mode=mode,
            )


if __name__ == "__main__":
    main()
