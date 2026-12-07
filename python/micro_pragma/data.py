"""CSV dataset loader matching IBM i Db2 PRG_PROFILE / PRG_EVENT / PRG_STAT exports + labels.csv."""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Mapping, Sequence

from .tokenizer import EntityTimeline, EventRecord, ProfileAttr

_DB2_TS_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})-(\d{2})\.(\d{2})\.(\d{2})(?:\.(\d{1,6}))?$"
)


def parse_unix_ts(raw: str | None) -> float | None:
    """Parse Unix seconds, ISO-8601, or IBM i Db2 timestamp string into UTC Unix seconds."""
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.upper() == "NULL":
        return None
    try:
        return float(s)
    except ValueError:
        pass

    # IBM i Db2 TIMESTAMP export format: YYYY-MM-DD-HH.MM.SS[.ffffff]
    m = _DB2_TS_RE.match(s)
    if m:
        date_part, hh, mm, ss, frac = m.groups()
        iso = f"{date_part}T{hh}:{mm}:{ss}"
        if frac:
            iso += f".{frac.ljust(6, '0')}"
        dt = datetime.fromisoformat(iso).replace(tzinfo=timezone.utc)
        return dt.timestamp()

    iso = s[:-1] + "+00:00" if s.endswith("Z") else s
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _clean_opt_str(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.upper() == "NULL":
        return None
    return s


def _parse_flag(raw: str | None) -> bool:
    s = _clean_opt_str(raw)
    if s is None:
        return False
    return s.lower() in ("1", "true", "t", "y", "yes")


def _parse_opt_int(raw: str | None) -> int | None:
    s = _clean_opt_str(raw)
    if s is None:
        return None
    return int(s)


def _norm_row(row: Mapping[str, str | None]) -> dict[str, str]:
    return {
        k.strip().upper(): (v if v is not None else "")
        for k, v in row.items()
        if k is not None
    }


@dataclass(frozen=True)
class LoadedCsvDataset:
    """Loaded point-in-time timelines, optional explicit splits, stat names, head names, and outcome keys."""

    timelines: list[EntityTimeline]
    explicit_splits: list[str] | None
    stat_names: list[str]
    head_names: list[str]
    csv_outcome_keys: list[str]


def load_db2_csv_timelines(
    data_dir: str | Path,
    stat_names: Sequence[str] | None = None,
) -> LoadedCsvDataset:
    """Load point-in-time EntityTimelines from Db2 CSV exports in `data_dir`.

    Expected files in `data_dir`:
      - `labels.csv` (required): CLIENT_ID, T_EVAL[, SPLIT], <label_1>[, <label_2>...]
      - `prg_event.csv` (required): CLIENT_ID, EVENT_ID, EVENT_TS[, KNOWN_AT, IS_SCHEDULED,
        IS_OBLIGATION, SETTLED_AT], ATTR_KEY, ATTR_VAL[, IS_OUTCOME]
      - `prg_profile.csv` (optional): CLIENT_ID, ATTR_KEY, ATTR_VAL, MILESTONE_TS, KNOWN_AT
      - `prg_stat.csv` (optional): CLIENT_ID, AS_OF_TS, KNOWN_AT, STAT_KEY, STAT_VAL

    Applies the same bitemporal latest-revision deduplication as `pragma-server`'s Db2 query
    (`KNOWN_AT <= T_EVAL`, latest `(KNOWN_AT, row_order)` wins per key/event).
    """
    root = Path(data_dir)
    labels_path = root / "labels.csv"
    events_path = root / "prg_event.csv"
    profile_path = root / "prg_profile.csv"
    stat_path = root / "prg_stat.csv"

    if not labels_path.exists():
        raise FileNotFoundError(f"Missing required labels file: {labels_path}")
    if not events_path.exists():
        raise FileNotFoundError(f"Missing required events file: {events_path}")

    # 1. Read labels.csv (defines snapshot rows: (client_id, t_eval, optional split, binary labels))
    snapshots: list[tuple[str, float, str | None, dict[str, int]]] = []
    head_names: list[str] = []
    has_split_col = False
    target_clients: set[str] = set()

    with labels_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{labels_path} has no header row")
        orig_fields = [c.strip() for c in reader.fieldnames if c is not None]
        upper_to_orig = {c.upper(): c for c in orig_fields}
        if "CLIENT_ID" not in upper_to_orig or "T_EVAL" not in upper_to_orig:
            raise ValueError(
                f"{labels_path} must contain CLIENT_ID and T_EVAL columns (got {orig_fields})"
            )
        has_split_col = "SPLIT" in upper_to_orig
        reserved = {"CLIENT_ID", "T_EVAL", "SPLIT"}
        head_cols = [(c.upper(), c) for c in orig_fields if c.upper() not in reserved]
        head_names = [orig for _, orig in head_cols]

        for line_no, raw_row in enumerate(reader, start=2):
            row = _norm_row(raw_row)
            cid = _clean_opt_str(row.get("CLIENT_ID"))
            t_eval = parse_unix_ts(row.get("T_EVAL"))
            if cid is None or t_eval is None:
                raise ValueError(
                    f"{labels_path}:{line_no}: missing CLIENT_ID or T_EVAL"
                )
            split_val = _clean_opt_str(row.get("SPLIT")) if has_split_col else None
            if has_split_col:
                if split_val is None:
                    raise ValueError(
                        f"{labels_path}:{line_no}: blank SPLIT value (either populate every row or omit the SPLIT column)"
                    )
                split_val = split_val.lower()
                if split_val not in ("train", "val", "test"):
                    raise ValueError(
                        f"{labels_path}:{line_no}: SPLIT must be train/val/test, got {split_val!r}"
                    )
            labels: dict[str, int] = {}
            for upper_col, orig_col in head_cols:
                val_s = _clean_opt_str(row.get(upper_col))
                if val_s is None:
                    raise ValueError(
                        f"{labels_path}:{line_no}: blank label in column {orig_col!r}"
                    )
                try:
                    fv = float(val_s)
                except ValueError as exc:
                    raise ValueError(
                        f"{labels_path}:{line_no}: label {orig_col!r} must be 0 or 1, got {val_s!r}"
                    ) from exc
                if fv not in (0.0, 1.0):
                    raise ValueError(
                        f"{labels_path}:{line_no}: label {orig_col!r} must be 0 or 1, got {val_s!r}"
                    )
                labels[orig_col] = int(fv)
            snapshots.append((cid, t_eval, split_val, labels))
            target_clients.add(cid)

    if not snapshots:
        raise ValueError(f"{labels_path} contains 0 rows")

    # 2. Index profile rows by CLIENT_ID
    # tuple: (db_id_or_row, row_idx, attr_key, attr_val, milestone_ts, known_at)
    profile_by_client: dict[str, list[tuple[int, int, str, str | None, float | None, float]]] = defaultdict(list)
    if profile_path.exists():
        with profile_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row_idx, raw_row in enumerate(csv.DictReader(f)):
                row = _norm_row(raw_row)
                cid = _clean_opt_str(row.get("CLIENT_ID"))
                if cid is None or cid not in target_clients:
                    continue
                key = _clean_opt_str(row.get("ATTR_KEY"))
                if key is None:
                    continue
                val = _clean_opt_str(row.get("ATTR_VAL"))
                mile_ts = parse_unix_ts(row.get("MILESTONE_TS"))
                known_at = parse_unix_ts(row.get("KNOWN_AT"))
                if known_at is None:
                    known_at = 0.0
                db_id = _parse_opt_int(row.get("ID"))
                tie_id = db_id if db_id is not None else row_idx
                profile_by_client[cid].append((tie_id, row_idx, key, val, mile_ts, known_at))

    # 3. Index event rows by CLIENT_ID
    # tuple: (tie_id, row_idx, event_id, event_ts, known_at, is_sched, is_obl, settled_at, attr_key, attr_val)
    events_by_client: dict[
        str,
        list[tuple[int, int, str, float, float, bool, bool, float | None, str, str | None]],
    ] = defaultdict(list)
    csv_outcome_keys: set[str] = set()
    with events_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row_idx, raw_row in enumerate(csv.DictReader(f)):
            row = _norm_row(raw_row)
            cid = _clean_opt_str(row.get("CLIENT_ID"))
            if cid is None or cid not in target_clients:
                continue
            eid = _clean_opt_str(row.get("EVENT_ID"))
            event_ts = parse_unix_ts(row.get("EVENT_TS"))
            key = _clean_opt_str(row.get("ATTR_KEY"))
            if eid is None or event_ts is None or key is None:
                continue
            known_at = parse_unix_ts(row.get("KNOWN_AT"))
            if known_at is None:
                known_at = event_ts
            is_sched = _parse_flag(row.get("IS_SCHEDULED"))
            is_obl = _parse_flag(row.get("IS_OBLIGATION"))
            if _parse_flag(row.get("IS_OUTCOME")):
                csv_outcome_keys.add(key)
            settled_at = parse_unix_ts(row.get("SETTLED_AT"))
            val = _clean_opt_str(row.get("ATTR_VAL"))
            db_id = _parse_opt_int(row.get("ID"))
            tie_id = db_id if db_id is not None else row_idx
            events_by_client[cid].append(
                (tie_id, row_idx, eid, event_ts, known_at, is_sched, is_obl, settled_at, key, val)
            )

    # 4. Index stat rows by CLIENT_ID
    # tuple: (tie_id, row_idx, as_of_ts, known_at, stat_key, stat_val)
    stats_by_client: dict[str, list[tuple[int, int, float, float, str, float]]] = defaultdict(list)
    seen_stat_keys: set[str] = set()
    if stat_path.exists():
        with stat_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row_idx, raw_row in enumerate(csv.DictReader(f)):
                row = _norm_row(raw_row)
                cid = _clean_opt_str(row.get("CLIENT_ID"))
                if cid is None or cid not in target_clients:
                    continue
                skey = _clean_opt_str(row.get("STAT_KEY"))
                sval_s = _clean_opt_str(row.get("STAT_VAL"))
                as_of = parse_unix_ts(row.get("AS_OF_TS"))
                if skey is None or sval_s is None or as_of is None:
                    continue
                known_at = parse_unix_ts(row.get("KNOWN_AT"))
                if known_at is None:
                    known_at = as_of
                db_id = _parse_opt_int(row.get("ID"))
                tie_id = db_id if db_id is not None else row_idx
                stats_by_client[cid].append(
                    (tie_id, row_idx, as_of, known_at, skey, float(sval_s))
                )
                seen_stat_keys.add(skey)

    resolved_stat_names = (
        [str(s) for s in stat_names]
        if stat_names is not None
        else sorted(seen_stat_keys)
    )

    # 5. Materialize point-in-time bitemporal EntityTimelines
    timelines: list[EntityTimeline] = []
    explicit_splits_raw: list[str | None] = []

    for cid, t_eval, split_val, labels in snapshots:
        # Profile latest-revision dedup (KNOWN_AT <= t_eval, order by KNOWN_AT DESC, ID/row DESC)
        best_prof: dict[str, tuple[float, int, int, str | None, float | None]] = {}
        for tie_id, row_idx, key, val, mile_ts, known_at in profile_by_client.get(cid, ()):
            if known_at > t_eval:
                continue
            prev = best_prof.get(key)
            if prev is None or (known_at, tie_id, row_idx) > (prev[0], prev[1], prev[2]):
                best_prof[key] = (known_at, tie_id, row_idx, val, mile_ts)

        profile = [
            ProfileAttr(
                key=key,
                value=val,
                timestamp=mile_ts,
                is_milestone=(mile_ts is not None and val is None),
            )
            for key, (_, _, _, val, mile_ts) in sorted(best_prof.items())
        ]

        # Event header & attribute latest-revision dedup (KNOWN_AT <= t_eval, ID/row DESC)
        evt_heads: dict[str, tuple[float, int, int, float, bool, bool, float | None]] = {}
        evt_attrs: dict[tuple[str, str], tuple[float, int, int, str | None]] = {}
        for (
            tie_id,
            row_idx,
            eid,
            event_ts,
            known_at,
            is_sched,
            is_obl,
            settled_at,
            key,
            val,
        ) in events_by_client.get(cid, ()):
            if known_at > t_eval:
                continue
            prev_h = evt_heads.get(eid)
            if prev_h is None or (known_at, tie_id, row_idx) > (prev_h[0], prev_h[1], prev_h[2]):
                evt_heads[eid] = (
                    known_at,
                    tie_id,
                    row_idx,
                    event_ts,
                    is_sched,
                    is_obl,
                    settled_at,
                )
            ak = (eid, key)
            prev_a = evt_attrs.get(ak)
            if prev_a is None or (known_at, tie_id, row_idx) > (prev_a[0], prev_a[1], prev_a[2]):
                evt_attrs[ak] = (known_at, tie_id, row_idx, val)

        attrs_by_eid: dict[str, dict[str, str]] = defaultdict(dict)
        for (eid, key), (_, _, _, val) in sorted(evt_attrs.items()):
            if val is not None:
                attrs_by_eid[eid][key] = val

        events: list[EventRecord] = []
        for eid, (_, _, _, event_ts, is_sched, is_obl, settled_at) in sorted(
            evt_heads.items(), key=lambda kv: (kv[1][3], kv[0])
        ):
            e_attrs = dict(attrs_by_eid.get(eid, {}))
            events.append(
                EventRecord(
                    timestamp=event_ts,
                    attrs=e_attrs,
                    settled_at=settled_at,
                    scheduled_future=is_sched,
                    is_obligation=is_obl,
                )
            )

        # Stats latest snapshot dedup (AS_OF_TS <= t_eval and KNOWN_AT <= t_eval, ID/row DESC)
        stat_vec: list[float] | None = None
        if resolved_stat_names:
            best_stat: dict[str, tuple[float, float, int, int, float]] = {}
            for tie_id, row_idx, as_of, known_at, skey, sval in stats_by_client.get(cid, ()):
                if as_of > t_eval or known_at > t_eval:
                    continue
                prev_s = best_stat.get(skey)
                if prev_s is None or (as_of, known_at, tie_id, row_idx) > (
                    prev_s[0],
                    prev_s[1],
                    prev_s[2],
                    prev_s[3],
                ):
                    best_stat[skey] = (as_of, known_at, tie_id, row_idx, sval)
            stat_vec = [
                best_stat[s][4] if s in best_stat else 0.0 for s in resolved_stat_names
            ]

        timelines.append(
            EntityTimeline(
                entity_id=cid,
                t_eval=t_eval,
                profile=profile,
                events=events,
                stats=stat_vec,
                labels=labels if head_names else None,
            )
        )
        explicit_splits_raw.append(split_val)

    explicit_splits: list[str] | None = None
    if has_split_col and all(s is not None for s in explicit_splits_raw):
        explicit_splits = [s for s in explicit_splits_raw if s is not None]

    return LoadedCsvDataset(
        timelines=timelines,
        explicit_splits=explicit_splits,
        stat_names=resolved_stat_names,
        head_names=head_names,
        csv_outcome_keys=sorted(csv_outcome_keys),
    )


def split_timelines_by_entity_time(
    timelines: Sequence[EntityTimeline],
    explicit_splits: Sequence[str] | None = None,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> tuple[list[EntityTimeline], list[EntityTimeline], list[EntityTimeline], list[str]]:
    """Split timelines into (train, val, test) without entity or temporal leakage.

    - If `explicit_splits` is supplied (`train`/`val`/`test` per row), uses it directly
      and emits a warning message if any entity_id spans multiple splits.
    - Otherwise groups all snapshots by `entity_id`, orders entities by their earliest
      `t_eval` chronologically, and assigns whole entities to train / val / test.
    """
    warnings: list[str] = []
    if explicit_splits is not None:
        if len(explicit_splits) != len(timelines):
            raise ValueError("explicit_splits length mismatch")
        train_tls: list[EntityTimeline] = []
        val_tls: list[EntityTimeline] = []
        test_tls: list[EntityTimeline] = []
        seen_splits: dict[str, set[str]] = defaultdict(set)
        for tl, sp in zip(timelines, explicit_splits):
            seen_splits[tl.entity_id].add(sp)
            if sp == "train":
                train_tls.append(tl)
            elif sp == "val":
                val_tls.append(tl)
            elif sp == "test":
                test_tls.append(tl)
            else:
                raise ValueError(f"Unknown split value: {sp!r}")
        overlapping = [eid for eid, sps in seen_splits.items() if len(sps) > 1]
        if overlapping:
            warnings.append(
                f"Explicit SPLIT places {len(overlapping)} entities in multiple splits "
                f"(e.g. {overlapping[:3]}); verify this is intentional for your evaluation."
            )
        return train_tls, val_tls, test_tls, warnings

    if not (0.0 <= val_frac < 1.0 and 0.0 <= test_frac < 1.0 and val_frac + test_frac < 1.0):
        raise ValueError(f"Invalid val_frac={val_frac}, test_frac={test_frac}")

    by_entity: dict[str, list[EntityTimeline]] = defaultdict(list)
    for tl in timelines:
        by_entity[tl.entity_id].append(tl)

    ordered_entities = sorted(
        by_entity.keys(),
        key=lambda eid: (max(t.t_eval for t in by_entity[eid]), eid),
    )
    n_ent = len(ordered_entities)
    if n_ent < 3:
        raise ValueError(f"Need at least 3 distinct entities to split train/val/test, got {n_ent}")

    n_test = max(1, int(round(n_ent * test_frac))) if test_frac > 0.0 else 0
    n_val = max(1, int(round(n_ent * val_frac))) if val_frac > 0.0 else 0
    if n_val + n_test >= n_ent:
        n_test = 1 if test_frac > 0.0 else 0
        n_val = 1 if val_frac > 0.0 and n_ent - n_test > 1 else 0
    n_train = n_ent - n_val - n_test

    train_eids = set(ordered_entities[:n_train])
    val_eids = set(ordered_entities[n_train : n_train + n_val])
    test_eids = set(ordered_entities[n_train + n_val :])

    train_tls = [tl for tl in timelines if tl.entity_id in train_eids]
    val_tls = [tl for tl in timelines if tl.entity_id in val_eids]
    test_tls = [tl for tl in timelines if tl.entity_id in test_eids]

    if train_tls and val_tls and max(t.t_eval for t in train_tls) > min(t.t_eval for t in val_tls):
        warnings.append(
            "Entity-disjoint split has overlapping train/val T_EVAL ranges (multi-snapshot entities); "
            "provide an explicit SPLIT column with label-horizon embargo for strict temporal isolation."
        )
    if val_tls and test_tls and max(t.t_eval for t in val_tls) > min(t.t_eval for t in test_tls):
        warnings.append(
            "Entity-disjoint split has overlapping val/test T_EVAL ranges (multi-snapshot entities); "
            "provide an explicit SPLIT column with label-horizon embargo for strict temporal isolation."
        )
    return train_tls, val_tls, test_tls, warnings
