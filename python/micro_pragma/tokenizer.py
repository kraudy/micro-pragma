"""Point-in-time anti-leakage timeline protocol, schema-agnostic KV tokenizer, and .npz cache."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .config import (
    KEY_CLS,
    KEY_PAD,
    PragmaConfig,
    RESERVED_KEY_NAMES,
    RESERVED_VALUE_TOKENS,
    VAL_EVT,
    VAL_MILE_ACTIVE,
    VAL_MILE_FUTURE,
    VAL_PAD,
    VAL_UNK,
    VAL_USR,
)

_TEXT_TOKEN_RE = re.compile(r"[A-Z0-9]{2,}")


def soft_log_time(delta_t: float, scale: float = 8.0) -> float:
    """Signed continuous log-seconds transform (§3.3).

    t'(delta_t) = sign(delta_t) * scale * ln(1 + |delta_t| / scale)
    where delta_t = T_eval - t (positive for past, negative for future).
    """
    dt = float(delta_t)
    if dt == 0.0:
        return 0.0
    sign = 1.0 if dt > 0.0 else -1.0
    return sign * scale * math.log1p(abs(dt) / scale)


def utc_calendar_components(timestamp: float) -> tuple[int, int, int]:
    """Return UTC (hour [0..23], dow [0..6 Mon=0..Sun=6], dom [1..31]) from Unix seconds."""
    dt = datetime.fromtimestamp(float(timestamp), tz=timezone.utc)
    return dt.hour, dt.weekday(), dt.day


def calendar_sincos(
    hour: int, dow: int, dom: int
) -> tuple[float, float, float, float, float, float]:
    """Cyclical 6-d calendar encoding (§3.4)."""
    two_pi = 2.0 * math.pi
    h_angle = two_pi * ((int(hour) % 24) / 24.0)
    d_angle = two_pi * ((int(dow) % 7) / 7.0)
    m_angle = two_pi * (((max(int(dom), 1) - 1) % 31) / 31.0)
    return (
        math.sin(h_angle),
        math.cos(h_angle),
        math.sin(d_angle),
        math.cos(d_angle),
        math.sin(m_angle),
        math.cos(m_angle),
    )


def extract_text_words(text: str, max_words: int = 2) -> list[str]:
    """Tokenize short free-text attributes (§3.2.3).

    - Uppercase ASCII alphanumeric regex [A-Z0-9]{2,}
    - Drop pure-digit strings of length >= 4 (reference/serial numbers)
    - Truncate remaining tokens to 12 characters
    - Keep up to max_words (default 2) tokens
    """
    if max_words <= 0:
        return []
    words: list[str] = []
    for raw in _TEXT_TOKEN_RE.findall(str(text).upper()):
        if raw.isdigit() and len(raw) >= 4:
            continue
        words.append(raw[:12])
        if len(words) >= max_words:
            break
    return words


def canonical_cat_str(value: Any) -> str:
    """Canonical categorical string shared bit-for-bit between Python and Rust."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return str(value)
    return str(value).strip()


@dataclass
class ProfileAttr:
    """Static profile attribute or dated lifecycle milestone (§1)."""

    key: str
    value: Any = None
    timestamp: float | None = None
    is_milestone: bool = False
    known_at: float | None = None

    def to_raw_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"key": self.key}
        if self.value is not None:
            out["value"] = self.value
        if self.timestamp is not None:
            out["timestamp"] = float(self.timestamp)
        if self.is_milestone:
            out["is_milestone"] = True
        if self.known_at is not None:
            out["known_at"] = float(self.known_at)
        return out

    @classmethod
    def from_raw_dict(cls, data: Mapping[str, Any]) -> ProfileAttr:
        return cls(
            key=str(data["key"]),
            value=data.get("value"),
            timestamp=(
                float(data["timestamp"]) if data.get("timestamp") is not None else None
            ),
            is_milestone=bool(data.get("is_milestone", False)),
            known_at=(
                float(data["known_at"]) if data.get("known_at") is not None else None
            ),
        )


@dataclass
class EventRecord:
    """Single heterogeneous event in an entity timeline (§1)."""

    timestamp: float
    attrs: dict[str, Any] = field(default_factory=dict)
    settled_at: float | None = None
    known_at: float | None = None
    scheduled_future: bool = False
    is_obligation: bool = False
    hour: int | None = None
    dow: int | None = None
    dom: int | None = None

    def calendar_tuple(self) -> tuple[int, int, int]:
        if self.hour is not None and self.dow is not None and self.dom is not None:
            return int(self.hour), int(self.dow), int(self.dom)
        h, d, m = utc_calendar_components(self.timestamp)
        return (
            h if self.hour is None else int(self.hour),
            d if self.dow is None else int(self.dow),
            m if self.dom is None else int(self.dom),
        )

    def to_raw_dict(self) -> dict[str, Any]:
        h, d, m = self.calendar_tuple()
        out: dict[str, Any] = {
            "timestamp": float(self.timestamp),
            "hour": h,
            "dow": d,
            "dom": m,
            "attrs": dict(self.attrs),
        }
        if self.settled_at is not None:
            out["settled_at"] = float(self.settled_at)
        if self.known_at is not None:
            out["known_at"] = float(self.known_at)
        if self.scheduled_future:
            out["scheduled_future"] = True
        if self.is_obligation:
            out["is_obligation"] = True
        return out

    @classmethod
    def from_raw_dict(cls, data: Mapping[str, Any]) -> EventRecord:
        return cls(
            timestamp=float(data["timestamp"]),
            attrs=dict(data.get("attrs", {})),
            settled_at=(
                float(data["settled_at"])
                if data.get("settled_at") is not None
                else None
            ),
            known_at=(
                float(data["known_at"]) if data.get("known_at") is not None else None
            ),
            scheduled_future=bool(data.get("scheduled_future", False)),
            is_obligation=bool(data.get("is_obligation", False)),
            hour=int(data["hour"]) if data.get("hour") is not None else None,
            dow=int(data["dow"]) if data.get("dow") is not None else None,
            dom=int(data["dom"]) if data.get("dom") is not None else None,
        )


@dataclass
class EntityTimeline:
    """Point-in-time entity timeline evaluated at strict reference timestamp T_eval."""

    entity_id: str
    t_eval: float
    profile: list[ProfileAttr] = field(default_factory=list)
    events: list[EventRecord] = field(default_factory=list)
    stats: list[float] | None = None
    labels: dict[str, int] | None = None

    def to_raw_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "entity_id": self.entity_id,
            "t_eval": float(self.t_eval),
            "profile": [p.to_raw_dict() for p in self.profile],
            "events": [e.to_raw_dict() for e in self.events],
        }
        if self.stats is not None:
            out["stats"] = [float(x) for x in self.stats]
        if self.labels is not None:
            out["labels"] = {str(k): int(v) for k, v in self.labels.items()}
        return out


@dataclass
class EncodedTimeline:
    """Pre-tokenized fixed-shape arrays for one entity timeline."""

    ka: np.ndarray  # (L_a,) int16
    va: np.ndarray  # (L_a,) int16
    ta: np.ndarray  # (L_a,) float32
    ke: np.ndarray  # (N_e, L_e) int16
    ve: np.ndarray  # (N_e, L_e) int16
    te: np.ndarray  # (N_e,) float32
    ce: np.ndarray  # (N_e, 6) float32
    n_obs: int


def apply_point_in_time_filter(
    timeline: EntityTimeline,
    ne_max: int,
    future_slots: int = 8,
    outcome_keys: Iterable[str] = (),
    excluded_keys: Iterable[str] = (),
    unsettled_marker: tuple[str, str] | None = None,
) -> tuple[list[ProfileAttr], list[EventRecord]]:
    """Enforce §1 point-in-time anti-leakage protocol on a timeline.

    - Target-adjacent excluded_keys are stripped from both profile and events.
    - Observed past events (t_i <= T_eval): if settled_at > T_eval, right-censor
      by removing outcome_keys and optionally injecting unsettled_marker.
    - Ex-ante scheduled future events (t_i > T_eval): keep up to future_slots
      nearest future entries at the tail with all outcome_keys stripped.
    - Total events capped at ne_max, preserving up to future_slots tail slots
      and the most recent past events in the remaining slots.
    """
    outcome_set = set(outcome_keys)
    excluded_set = set(excluded_keys)
    t_eval = float(timeline.t_eval)

    filtered_profile = [
        attr
        for attr in timeline.profile
        if attr.key not in excluded_set
        and (attr.known_at is None or attr.known_at <= t_eval)
    ]

    past: list[EventRecord] = []
    future: list[EventRecord] = []

    for evt in timeline.events:
        if evt.known_at is not None and evt.known_at > t_eval:
            continue
        if evt.timestamp <= t_eval:
            right_censored = (
                evt.settled_at is not None and evt.settled_at > t_eval
            ) or (evt.is_obligation and evt.settled_at is None)
            cleaned: dict[str, Any] = {}
            for k, v in evt.attrs.items():
                if k in excluded_set:
                    continue
                if right_censored and k in outcome_set:
                    continue
                cleaned[k] = v
            if right_censored and unsettled_marker is not None:
                mk, mv = unsettled_marker
                if mk not in excluded_set:
                    cleaned[mk] = mv
            past.append(
                EventRecord(
                    timestamp=evt.timestamp,
                    attrs=cleaned,
                    settled_at=evt.settled_at if not right_censored else None,
                    known_at=evt.known_at,
                    scheduled_future=False,
                    is_obligation=evt.is_obligation,
                    hour=evt.hour,
                    dow=evt.dow,
                    dom=evt.dom,
                )
            )
        elif evt.scheduled_future:
            cleaned = {
                k: v
                for k, v in evt.attrs.items()
                if k not in excluded_set and k not in outcome_set
            }
            future.append(
                EventRecord(
                    timestamp=evt.timestamp,
                    attrs=cleaned,
                    settled_at=None,
                    known_at=evt.known_at,
                    scheduled_future=True,
                    hour=evt.hour,
                    dow=evt.dow,
                    dom=evt.dom,
                )
            )

    past.sort(key=lambda e: e.timestamp)
    future.sort(key=lambda e: e.timestamp)

    kept_future = future[: min(future_slots, ne_max)]
    past_budget = ne_max - len(kept_future)
    kept_past = past[-past_budget:] if past_budget > 0 else []

    return filtered_profile, kept_past + kept_future


class PragmaTokenizer:
    """Schema-agnostic KV tokenizer for Mini-PRAGMA (§3)."""

    def __init__(
        self,
        config: PragmaConfig,
        numerical_keys: Iterable[str] = (),
        text_keys: Iterable[str] = (),
        outcome_keys: Iterable[str] = (),
        excluded_keys: Iterable[str] = (),
        unsettled_marker: tuple[str, str] | None = None,
        num_quantiles: int = 48,
        cat_max_slots: int = 1150,
        cat_min_freq: int = 2,
        txt_min_freq: int = 3,
        max_text_words: int = 2,
    ) -> None:
        if max_text_words < 1:
            raise ValueError(f"max_text_words must be >= 1, got {max_text_words}")
        self.config = config
        self.numerical_keys: list[str] = list(dict.fromkeys(numerical_keys))
        self.text_keys: list[str] = list(dict.fromkeys(text_keys))
        self._num_set: set[str] = set(self.numerical_keys)
        self._txt_set: set[str] = set(self.text_keys)
        self.outcome_keys: set[str] = set(outcome_keys)
        self.excluded_keys: set[str] = set(excluded_keys)
        self.unsettled_marker = unsettled_marker
        self.num_quantiles = num_quantiles
        self.cat_max_slots = cat_max_slots
        self.cat_min_freq = cat_min_freq
        self.txt_min_freq = txt_min_freq
        self.max_text_words = max_text_words

        self.key_names: list[str] = list(RESERVED_KEY_NAMES)
        self.key_to_id: dict[str, int] = {
            name: idx for idx, name in enumerate(self.key_names)
        }
        self.quantiles: dict[str, list[float]] = {}
        self.token_to_id: dict[str, int] = {
            tok: idx for idx, tok in enumerate(RESERVED_VALUE_TOKENS)
        }

    @property
    def active_vocab_size(self) -> int:
        return len(self.token_to_id)

    def _add_value_token(self, token: str) -> int | None:
        if token in self.token_to_id:
            return self.token_to_id[token]
        if len(self.token_to_id) >= self.config.value_vocab_size:
            return None
        tid = len(self.token_to_id)
        self.token_to_id[token] = tid
        return tid

    def _register_key(self, key: str) -> int | None:
        if key in self.key_to_id:
            return self.key_to_id[key]
        if len(self.key_names) >= self.config.key_vocab_size:
            return None
        kid = len(self.key_names)
        self.key_names.append(key)
        self.key_to_id[key] = kid
        return kid

    def fit(self, train_timelines: Sequence[EntityTimeline]) -> PragmaTokenizer:
        """Fit key vocabulary, quantile split edges, and value vocabulary on training split only (§3.2)."""
        self.key_names = list(RESERVED_KEY_NAMES)
        self.key_to_id = {name: idx for idx, name in enumerate(self.key_names)}
        self.quantiles = {}
        self.token_to_id = {
            tok: idx for idx, tok in enumerate(RESERVED_VALUE_TOKENS)
        }

        seen_keys: set[str] = set()
        num_values: dict[str, list[float]] = {k: [] for k in self.numerical_keys}
        cat_counts: Counter[tuple[str, str]] = Counter()
        txt_counts: Counter[str] = Counter()

        for tl in train_timelines:
            profile, events = apply_point_in_time_filter(
                tl,
                ne_max=self.config.ne_max,
                future_slots=self.config.future_slots,
                outcome_keys=self.outcome_keys,
                excluded_keys=self.excluded_keys,
                unsettled_marker=self.unsettled_marker,
            )

            for attr in profile:
                seen_keys.add(attr.key)
                is_mile = attr.timestamp is not None and (
                    attr.is_milestone or attr.value is None
                )
                if is_mile or attr.value is None:
                    continue
                self._accumulate_fit_value(
                    attr.key, attr.value, num_values, cat_counts, txt_counts
                )

            for evt in events:
                for k, v in evt.attrs.items():
                    seen_keys.add(k)
                    if v is None:
                        continue
                    self._accumulate_fit_value(
                        k, v, num_values, cat_counts, txt_counts
                    )

        # Register keys deterministically (explicit numerical/text keys first, then sorted others)
        ordered_keys = (
            [k for k in self.numerical_keys if k in seen_keys]
            + [k for k in self.text_keys if k in seen_keys]
            + sorted(seen_keys - self._num_set - self._txt_set)
        )
        for key in ordered_keys:
            self._register_key(key)

        # 1. Numerical keys: NUM:<key>:ZERO and NUM:<key>:B{b}
        q_grid = np.linspace(0.0, 1.0, self.num_quantiles + 1)[1:-1]
        for key in self.numerical_keys:
            self._add_value_token(f"NUM:{key}:ZERO")
            vals = num_values.get(key, [])
            if vals:
                raw_edges = np.quantile(np.asarray(vals, dtype=np.float64), q_grid)
                dedup_edges: list[float] = []
                for edge in raw_edges.tolist():
                    if not dedup_edges or edge > dedup_edges[-1]:
                        dedup_edges.append(float(edge))
                self.quantiles[key] = dedup_edges
            else:
                self.quantiles[key] = []
            for b in range(len(self.quantiles[key]) + 1):
                self._add_value_token(f"NUM:{key}:B{b}")

        # 2. Categorical keys: CAT:<key>=<val> (freq >= 2, capped at cat_max_slots)
        cat_added = 0
        for (key, val), freq in sorted(
            cat_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
        ):
            if freq < self.cat_min_freq:
                break
            if cat_added >= self.cat_max_slots:
                break
            if self._add_value_token(f"CAT:{key}={val}") is None:
                break
            cat_added += 1

        # 3. Short free-text keys: TXT:<word> (freq >= 3, fill remaining budget up to V_V)
        for word, freq in sorted(
            txt_counts.items(), key=lambda kv: (-kv[1], kv[0])
        ):
            if freq < self.txt_min_freq:
                break
            if self._add_value_token(f"TXT:{word}") is None:
                break

        return self

    def _accumulate_fit_value(
        self,
        key: str,
        value: Any,
        num_values: dict[str, list[float]],
        cat_counts: Counter[tuple[str, str]],
        txt_counts: Counter[str],
    ) -> None:
        if key in self._num_set:
            try:
                fval = float(value)
            except (TypeError, ValueError):
                return
            if math.isfinite(fval) and fval != 0.0:
                num_values.setdefault(key, []).append(fval)
        elif key in self._txt_set:
            for word in extract_text_words(str(value), max_words=self.max_text_words):
                txt_counts[word] += 1
        else:
            sval = canonical_cat_str(value)
            if sval:
                cat_counts[(key, sval)] += 1

    def encode_numerical_value(self, key: str, value: Any) -> int:
        """Encode numerical value via exact ZERO token or lower_bound quantile bucket."""
        try:
            x = float(value)
        except (TypeError, ValueError):
            return VAL_UNK
        if not math.isfinite(x):
            return VAL_UNK
        if x == 0.0:
            return self.token_to_id.get(f"NUM:{key}:ZERO", VAL_UNK)
        edges = self.quantiles.get(key)
        if edges is None:
            return VAL_UNK
        bucket = bisect_left(edges, x)
        return self.token_to_id.get(f"NUM:{key}:B{bucket}", VAL_UNK)

    def encode_attr_tokens(self, key: str, value: Any) -> list[int]:
        """Encode one non-milestone attribute into 1 (or up to max_text_words) value token IDs."""
        if key in self._num_set:
            return [self.encode_numerical_value(key, value)]
        if key in self._txt_set:
            words = extract_text_words(str(value), max_words=self.max_text_words)
            return [
                self.token_to_id.get(f"TXT:{w}", VAL_UNK) for w in words
            ]
        sval = canonical_cat_str(value)
        if not sval:
            return []
        return [self.token_to_id.get(f"CAT:{key}={sval}", VAL_UNK)]

    def encode_timeline(self, timeline: EntityTimeline) -> EncodedTimeline:
        """Encode a single entity timeline into fixed-shape arrays."""
        cfg = self.config
        profile, events = apply_point_in_time_filter(
            timeline,
            ne_max=cfg.ne_max,
            future_slots=cfg.future_slots,
            outcome_keys=self.outcome_keys,
            excluded_keys=self.excluded_keys,
            unsettled_marker=self.unsettled_marker,
        )

        ka = np.zeros(cfg.max_profile_tokens, dtype=np.int16)
        va = np.zeros(cfg.max_profile_tokens, dtype=np.int16)
        ta = np.zeros(cfg.max_profile_tokens, dtype=np.float32)

        ke = np.zeros((cfg.ne_max, cfg.max_event_tokens), dtype=np.int16)
        ve = np.zeros((cfg.ne_max, cfg.max_event_tokens), dtype=np.int16)
        te = np.zeros(cfg.ne_max, dtype=np.float32)
        ce = np.zeros((cfg.ne_max, cfg.calendar_dim), dtype=np.float32)

        # Profile slot 0: ([CLS], [USR], 0.0)
        ka[0] = KEY_CLS
        va[0] = VAL_USR
        ta[0] = 0.0

        t_eval = float(timeline.t_eval)
        p_slot = 1
        for attr in profile:
            if p_slot >= cfg.max_profile_tokens:
                break
            k_id = self.key_to_id.get(attr.key)
            if k_id is None or k_id == KEY_PAD:
                continue

            is_mile = attr.timestamp is not None and (
                attr.is_milestone or attr.value is None
            )
            if is_mile:
                delta_t = t_eval - float(attr.timestamp)
                ka[p_slot] = k_id
                va[p_slot] = VAL_MILE_ACTIVE if delta_t >= 0.0 else VAL_MILE_FUTURE
                ta[p_slot] = soft_log_time(delta_t, cfg.rope_log_scale)
                p_slot += 1
            elif attr.value is not None:
                t_prime = (
                    0.0
                    if attr.timestamp is None
                    else soft_log_time(
                        t_eval - float(attr.timestamp), cfg.rope_log_scale
                    )
                )
                for val_id in self.encode_attr_tokens(attr.key, attr.value):
                    if p_slot >= cfg.max_profile_tokens:
                        break
                    ka[p_slot] = k_id
                    va[p_slot] = val_id
                    ta[p_slot] = t_prime
                    p_slot += 1

        # Events 0 .. n_obs - 1
        n_obs = len(events)
        for i, evt in enumerate(events):
            ke[i, 0] = KEY_CLS
            ve[i, 0] = VAL_EVT
            te[i] = soft_log_time(t_eval - float(evt.timestamp), cfg.rope_log_scale)
            h, d, m = evt.calendar_tuple()
            ce[i] = np.asarray(calendar_sincos(h, d, m), dtype=np.float32)

            e_slot = 1
            for k, v in evt.attrs.items():
                if e_slot >= cfg.max_event_tokens:
                    break
                if v is None:
                    continue
                k_id = self.key_to_id.get(k)
                if k_id is None or k_id == KEY_PAD:
                    continue
                for val_id in self.encode_attr_tokens(k, v):
                    if e_slot >= cfg.max_event_tokens:
                        break
                    ke[i, e_slot] = k_id
                    ve[i, e_slot] = val_id
                    e_slot += 1

        return EncodedTimeline(
            ka=ka, va=va, ta=ta, ke=ke, ve=ve, te=te, ce=ce, n_obs=n_obs
        )

    def encode_dataset(
        self, timelines: Sequence[EntityTimeline]
    ) -> dict[str, np.ndarray]:
        """Encode a list of timelines into contiguous int16/float32 NumPy arrays (§5.3.1)."""
        cfg = self.config
        n = len(timelines)
        ka = np.zeros((n, cfg.max_profile_tokens), dtype=np.int16)
        va = np.zeros((n, cfg.max_profile_tokens), dtype=np.int16)
        ta = np.zeros((n, cfg.max_profile_tokens), dtype=np.float32)
        ke = np.zeros((n, cfg.ne_max, cfg.max_event_tokens), dtype=np.int16)
        ve = np.zeros((n, cfg.ne_max, cfg.max_event_tokens), dtype=np.int16)
        te = np.zeros((n, cfg.ne_max), dtype=np.float32)
        ce = np.zeros((n, cfg.ne_max, cfg.calendar_dim), dtype=np.float32)
        n_obs = np.zeros(n, dtype=np.int16)

        has_stats = n > 0 and all(tl.stats is not None for tl in timelines)
        stats: np.ndarray | None = None
        if has_stats:
            stat_dim = len(timelines[0].stats or [])
            stats = np.zeros((n, stat_dim), dtype=np.float32)

        label_names: list[str] = []
        if n > 0 and all(tl.labels is not None for tl in timelines):
            label_names = sorted(timelines[0].labels.keys())  # type: ignore[union-attr]
        labels_map: dict[str, np.ndarray] = {
            name: np.zeros(n, dtype=np.int8) for name in label_names
        }

        for idx, tl in enumerate(timelines):
            enc = self.encode_timeline(tl)
            ka[idx] = enc.ka
            va[idx] = enc.va
            ta[idx] = enc.ta
            ke[idx] = enc.ke
            ve[idx] = enc.ve
            te[idx] = enc.te
            ce[idx] = enc.ce
            n_obs[idx] = enc.n_obs
            if stats is not None and tl.stats is not None:
                stats[idx] = np.asarray(tl.stats, dtype=np.float32)
            if tl.labels is not None:
                for name in label_names:
                    labels_map[name][idx] = int(tl.labels[name])

        arrays: dict[str, np.ndarray] = {
            "ka": ka,
            "va": va,
            "ta": ta,
            "ke": ke,
            "ve": ve,
            "te": te,
            "ce": ce,
            "n_obs": n_obs,
        }
        if stats is not None:
            arrays["stats"] = stats
        for name, arr in labels_map.items():
            arrays[f"label_{name}"] = arr
        return arrays

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize vocabulary, quantiles, and temporal anti-leakage policy for metadata.json."""
        return {
            "key_names": list(self.key_names),
            "numerical_keys": list(self.numerical_keys),
            "text_keys": list(self.text_keys),
            "max_text_words": int(self.max_text_words),
            "quantiles": {
                k: [float(e) for e in edges] for k, edges in self.quantiles.items()
            },
            "token_to_id": {k: int(v) for k, v in self.token_to_id.items()},
            "temporal_policy": {
                "outcome_keys": sorted(self.outcome_keys),
                "excluded_keys": sorted(self.excluded_keys),
                "unsettled_marker": (
                    [self.unsettled_marker[0], self.unsettled_marker[1]]
                    if self.unsettled_marker is not None
                    else None
                ),
            },
        }

    @classmethod
    def from_metadata_dict(
        cls,
        meta: Mapping[str, Any],
        outcome_keys: Iterable[str] | None = None,
        excluded_keys: Iterable[str] | None = None,
        unsettled_marker: tuple[str, str] | None = None,
    ) -> PragmaTokenizer:
        """Reconstruct a fitted PragmaTokenizer from metadata.json contents."""
        config = PragmaConfig.from_metadata_dict(meta["config"])
        policy = meta.get("temporal_policy") or {}
        resolved_outcomes = (
            outcome_keys if outcome_keys is not None else policy.get("outcome_keys", ())
        )
        resolved_excluded = (
            excluded_keys if excluded_keys is not None else policy.get("excluded_keys", ())
        )
        if unsettled_marker is not None:
            resolved_marker: tuple[str, str] | None = unsettled_marker
        else:
            raw_marker = policy.get("unsettled_marker")
            resolved_marker = (
                (str(raw_marker[0]), str(raw_marker[1]))
                if isinstance(raw_marker, (list, tuple)) and len(raw_marker) == 2
                else None
            )
        tok = cls(
            config=config,
            numerical_keys=meta.get("numerical_keys", []),
            text_keys=meta.get("text_keys", []),
            outcome_keys=resolved_outcomes,
            excluded_keys=resolved_excluded,
            unsettled_marker=resolved_marker,
            max_text_words=int(meta.get("max_text_words", 2)),
        )
        tok.key_names = [str(k) for k in meta["key_names"]]
        tok.key_to_id = {name: idx for idx, name in enumerate(tok.key_names)}
        tok.quantiles = {
            str(k): [float(e) for e in edges]
            for k, edges in meta.get("quantiles", {}).items()
        }
        tok.token_to_id = {
            str(k): int(v) for k, v in meta["token_to_id"].items()
        }
        return tok


def save_npz_cache(path: str | Path, arrays: Mapping[str, np.ndarray]) -> Path:
    """Save contiguous pre-tokenized dataset arrays to a compressed .npz cache (§5.3.1)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return out


def load_npz_cache(path: str | Path) -> dict[str, np.ndarray]:
    """Load contiguous pre-tokenized dataset arrays into RAM from .npz."""
    with np.load(path, allow_pickle=False) as data:
        return {key: np.ascontiguousarray(data[key]) for key in data.files}
