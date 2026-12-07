#!/usr/bin/env python3
"""Reproducible low-RAM CPU benchmark on UCI Online Retail II (CC BY 4.0).

Streams the official UCI Online Retail II archive directly into compact
PRG_PROFILE / PRG_EVENT / PRG_STAT / labels CSVs inside a temporary directory
(zero pandas/openpyxl dependencies, zero raw data retained on disk), runs
`micro-pragma-train`, verifies PyTorch <-> Rust INT8 parity, benchmarks
single-entity INT8 inference speed with `pragma-cli bench`, and cleans up.

Usage:
    .venv/bin/python examples/online_retail/benchmark.py \
        --rust-cli target/release/pragma-cli
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

# Allow running directly without installing the package
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_ROOT = _REPO_ROOT / "python"
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
EXCEL_EPOCH = datetime(1899, 12, 30, tzinfo=timezone.utc)

# Strict chronological, entity-disjoint cutoffs with 90-day label horizon & full embargo:
#   Dataset spans 2009-12-01 .. 2011-12-09.
#   Train cutoffs: 2010-06-01, 2010-09-01, 2010-12-01 (label windows finish by 2011-03-01)
#   Val cutoff:    2011-03-01 (label window 2011-03-01 .. 2011-05-30)
#   Test cutoff:   2011-06-01 (label window 2011-06-01 .. 2011-08-30)
HORIZON_SEC = 90 * 86400
TRAIN_CUTOFFS = (
    datetime(2010, 6, 1, tzinfo=timezone.utc).timestamp(),
    datetime(2010, 9, 1, tzinfo=timezone.utc).timestamp(),
    datetime(2010, 12, 1, tzinfo=timezone.utc).timestamp(),
)
VAL_CUTOFF = datetime(2011, 3, 1, tzinfo=timezone.utc).timestamp()
TEST_CUTOFF = datetime(2011, 6, 1, tzinfo=timezone.utc).timestamp()


@dataclass
class InvoiceAgg:
    """Compact invoice-level aggregate built while streaming raw Excel line items."""

    customer_id: str
    invoice_no: str
    ts: float
    country: str
    is_cancel: bool = False
    n_lines: int = 0
    total_qty: float = 0.0
    net_amount: float = 0.0
    abs_amount: float = 0.0
    top_line_val: float = -1.0
    top_stock: str = ""
    top_desc: str = ""


def _rss_mb() -> float:
    # Linux ru_maxrss is KiB; macOS is bytes
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def _excel_serial_to_unix(serial: float) -> float:
    return (EXCEL_EPOCH + timedelta(days=serial)).timestamp()


def _clean_customer_id(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None
    if s.endswith(".0"):
        s = s[:-2]
    return f"C{s}"


def _entity_split(customer_id: str) -> str:
    """Deterministic entity-disjoint 70/15/15 split by hash of customer_id."""
    bucket = int(hashlib.blake2b(customer_id.encode("utf-8"), digest_size=4).hexdigest(), 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def _stream_download(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "micro-pragma-benchmark/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)


def _stream_parse_xlsx_invoices(xlsx_path: Path) -> tuple[dict[str, list[InvoiceAgg]], int]:
    """Stream-parse Online Retail II .xlsx directly using stdlib zipfile + ElementTree.iterparse.

    Keeps RAM low (~25 MB) by clearing XML elements after each row and collapsing ~1.07M
    raw line items into ~45k invoice-level records on the fly.
    """
    invoices_by_key: dict[tuple[str, str], InvoiceAgg] = {}
    seen_sheet0_keys: set[tuple[str, str]] = set()
    raw_rows = 0

    with zipfile.ZipFile(xlsx_path) as xz:
        # 1. Load sharedStrings (~15k short strings -> ~2 MB RAM), clearing parent to stay O(1) XML memory
        shared_strings: list[str] = []
        with xz.open("xl/sharedStrings.xml") as sf:
            sst_root = None
            for event, elem in ET.iterparse(sf, events=("start", "end")):
                if event == "start":
                    if sst_root is None:
                        sst_root = elem
                    continue
                if elem.tag.endswith("}si"):
                    shared_strings.append("".join(elem.itertext()))
                    elem.clear()
                    if sst_root is not None:
                        sst_root.clear()

        sheet_names = sorted(
            n for n in xz.namelist()
            if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )

        # 2. Stream each worksheet row-by-row, detaching rows from sheetData for bounded O(1) XML memory
        for sheet_idx, sheet_name in enumerate(sheet_names):
            with xz.open(sheet_name) as sf:
                row_tag = ""
                val_tag = ""
                sheet_data = None
                for event, elem in ET.iterparse(sf, events=("start", "end")):
                    tag = elem.tag
                    if event == "start":
                        if sheet_data is None and tag.endswith("}sheetData"):
                            sheet_data = elem
                            ns_prefix = tag[:-9]
                            row_tag = ns_prefix + "row"
                            val_tag = ns_prefix + "v"
                        continue
                    if not row_tag or tag != row_tag:
                        continue

                    if elem.attrib.get("r") == "1":
                        elem.clear()
                        if sheet_data is not None:
                            sheet_data.clear()
                        continue

                    raw_rows += 1
                    inv_no = stock = desc = qty_s = date_s = price_s = cid_s = country = ""
                    for cell in elem:
                        ref = cell.attrib.get("r")
                        if not ref:
                            continue
                        col = ref[0]
                        ctype = cell.attrib.get("t", "")
                        if ctype == "inlineStr":
                            val = "".join(cell.itertext())
                        else:
                            v_el = cell.find(val_tag)
                            if v_el is None or v_el.text is None:
                                continue
                            val = shared_strings[int(v_el.text)] if ctype == "s" else v_el.text
                        if col == "A":
                            inv_no = val
                        elif col == "B":
                            stock = val
                        elif col == "C":
                            desc = val
                        elif col == "D":
                            qty_s = val
                        elif col == "E":
                            date_s = val
                        elif col == "F":
                            price_s = val
                        elif col == "G":
                            cid_s = val
                        elif col == "H":
                            country = val
                    elem.clear()
                    if sheet_data is not None:
                        sheet_data.clear()

                    cid = _clean_customer_id(cid_s)
                    inv_no = inv_no.strip()
                    if not cid or not inv_no or not date_s or not qty_s or not price_s:
                        continue

                    try:
                        ts = _excel_serial_to_unix(float(date_s))
                        qty = float(qty_s)
                        price = float(price_s)
                    except ValueError:
                        continue

                    # Sheet 1 and Sheet 2 overlap in Dec 2010; avoid double-counting duplicates
                    key = (cid, inv_no)
                    if sheet_idx > 0 and key in seen_sheet0_keys:
                        continue

                    line_net = qty * price
                    line_abs = abs(line_net)
                    stock = stock.strip().upper()
                    desc = desc.strip()
                    country = country.strip() or "UNKNOWN"

                    agg = invoices_by_key.get(key)
                    if agg is None:
                        agg = InvoiceAgg(
                            customer_id=cid,
                            invoice_no=inv_no,
                            ts=ts,
                            country=country,
                            is_cancel=inv_no.upper().startswith("C"),
                        )
                        invoices_by_key[key] = agg
                        if sheet_idx == 0:
                            seen_sheet0_keys.add(key)

                    agg.n_lines += 1
                    agg.total_qty += abs(qty)
                    agg.net_amount += line_net
                    agg.abs_amount += line_abs
                    if line_abs > agg.top_line_val:
                        agg.top_line_val = line_abs
                        agg.top_stock = stock
                        agg.top_desc = desc

    by_customer: dict[str, list[InvoiceAgg]] = defaultdict(list)
    for agg in invoices_by_key.values():
        if agg.net_amount < 0.0:
            agg.is_cancel = True
        by_customer[agg.customer_id].append(agg)
    for invs in by_customer.values():
        invs.sort(key=lambda x: (x.ts, x.invoice_no))
    return by_customer, raw_rows


def _write_prg_csvs(
    by_customer: dict[str, list[InvoiceAgg]],
    data_dir: Path,
) -> dict[str, int]:
    """Emit standard PRG_PROFILE / PRG_EVENT / PRG_STAT / labels CSVs + schema.json."""
    data_dir.mkdir(parents=True, exist_ok=True)

    n_labels = 0
    n_events = 0
    n_profiles = 0
    n_stats = 0
    split_counts = {"train": 0, "val": 0, "test": 0}

    with (
        (data_dir / "prg_profile.csv").open("w", encoding="utf-8", newline="") as f_prof,
        (data_dir / "prg_event.csv").open("w", encoding="utf-8", newline="") as f_evt,
        (data_dir / "prg_stat.csv").open("w", encoding="utf-8", newline="") as f_stat,
        (data_dir / "labels.csv").open("w", encoding="utf-8", newline="") as f_lbl,
    ):
        w_prof = csv.writer(f_prof)
        w_evt = csv.writer(f_evt)
        w_stat = csv.writer(f_stat)
        w_lbl = csv.writer(f_lbl)

        w_prof.writerow(["ID", "CLIENT_ID", "ATTR_KEY", "ATTR_VAL", "MILESTONE_TS", "KNOWN_AT"])
        w_evt.writerow([
            "ID", "CLIENT_ID", "EVENT_ID", "EVENT_TS", "KNOWN_AT",
            "IS_SCHEDULED", "IS_OBLIGATION", "SETTLED_AT", "ATTR_KEY", "ATTR_VAL", "IS_OUTCOME",
        ])
        w_stat.writerow(["ID", "CLIENT_ID", "AS_OF_TS", "KNOWN_AT", "STAT_KEY", "STAT_VAL"])
        w_lbl.writerow(["CLIENT_ID", "T_EVAL", "SPLIT", "repeat_90d"])

        prof_id = 0
        evt_row_id = 0
        stat_id = 0

        for cid in sorted(by_customer.keys()):
            invs = by_customer[cid]
            split = _entity_split(cid)
            cutoffs = TRAIN_CUTOFFS if split == "train" else ((VAL_CUTOFF,) if split == "val" else (TEST_CUTOFF,))

            # Determine which cutoffs have >= 1 prior invoice
            valid_cutoffs: list[float] = []
            for t_eval in cutoffs:
                if invs[0].ts <= t_eval:
                    valid_cutoffs.append(t_eval)
            if not valid_cutoffs:
                continue

            # Profile: country + first_purchase_date milestone (known at first invoice)
            first_ts = int(invs[0].ts)
            prof_id += 1
            w_prof.writerow([prof_id, cid, "country", invs[0].country, "", first_ts])
            prof_id += 1
            w_prof.writerow([prof_id, cid, "first_purchase_date", "", first_ts, first_ts])
            n_profiles += 2

            # Emit invoice events up to the customer's latest cutoff
            max_t_eval = max(valid_cutoffs)
            for inv in invs:
                if inv.ts > max_t_eval:
                    break
                ts_i = int(inv.ts)
                ev_type = "CREDIT_NOTE" if inv.is_cancel else "INVOICE"
                attrs = (
                    ("event_type", ev_type),
                    ("amount", f"{inv.abs_amount:.2f}"),
                    ("total_qty", f"{inv.total_qty:.0f}"),
                    ("n_lines", str(inv.n_lines)),
                    ("top_stock", inv.top_stock),
                    ("description", inv.top_desc),
                )
                for k, v in attrs:
                    if not v:
                        continue
                    evt_row_id += 1
                    w_evt.writerow([evt_row_id, cid, inv.invoice_no, ts_i, ts_i, 0, 0, "", k, v, 0])
                n_events += 1

            # Emit RFM summary stats & repeat_90d label per cutoff (strictly <= t_eval)
            for t_eval in valid_cutoffs:
                t_i = int(t_eval)
                t_90_ago = t_eval - HORIZON_SEC
                n_inv = 0
                n_cn = 0
                total_spend = 0.0
                max_spend = 0.0
                total_qty = 0.0
                spend_90d = 0.0
                inv_90d = 0
                last_ts = invs[0].ts
                has_future_purchase = 0

                for inv in invs:
                    if inv.ts <= t_eval:
                        if inv.is_cancel:
                            n_cn += 1
                        else:
                            n_inv += 1
                            total_spend += inv.abs_amount
                            if inv.abs_amount > max_spend:
                                max_spend = inv.abs_amount
                            total_qty += inv.total_qty
                            if inv.ts >= t_90_ago:
                                spend_90d += inv.abs_amount
                                inv_90d += 1
                        last_ts = inv.ts
                    elif inv.ts <= t_eval + HORIZON_SEC:
                        if not inv.is_cancel and inv.net_amount > 0.0:
                            has_future_purchase = 1
                            break
                    else:
                        break

                mean_spend = total_spend / n_inv if n_inv > 0 else 0.0
                days_since_last = max(0.0, (t_eval - last_ts) / 86400.0)
                tenure_days = max(0.0, (t_eval - invs[0].ts) / 86400.0)
                stats_pairs = (
                    ("n_invoices", float(n_inv)),
                    ("n_credit_notes", float(n_cn)),
                    ("total_spend", total_spend),
                    ("mean_spend", mean_spend),
                    ("max_spend", max_spend),
                    ("total_qty", total_qty),
                    ("days_since_last", days_since_last),
                    ("tenure_days", tenure_days),
                    ("spend_last_90d", spend_90d),
                    ("invoices_last_90d", float(inv_90d)),
                )
                for sk, sv in stats_pairs:
                    stat_id += 1
                    w_stat.writerow([stat_id, cid, t_i, t_i, sk, f"{sv:.6f}"])
                n_stats += len(stats_pairs)

                w_lbl.writerow([cid, t_i, split, has_future_purchase])
                n_labels += 1
                split_counts[split] += 1

    schema = {
        "numerical_keys": ["amount", "total_qty", "n_lines"],
        "text_keys": ["description"],
        "outcome_keys": [],
        "excluded_keys": [],
        "max_text_words": 2,
        "stat_names": [
            "n_invoices",
            "n_credit_notes",
            "total_spend",
            "mean_spend",
            "max_spend",
            "total_qty",
            "days_since_last",
            "tenure_days",
            "spend_last_90d",
            "invoices_last_90d",
        ],
    }
    (data_dir / "schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")

    return {
        "labels": n_labels,
        "events": n_events,
        "profiles": n_profiles,
        "stat_rows": n_stats,
        **split_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Streaming low-RAM CPU benchmark on UCI Online Retail II (zero disk residue by default)"
    )
    parser.add_argument("--input-zip", type=Path, default=None, help="Optional local online+retail+ii.zip to avoid re-downloading")
    parser.add_argument("--keep-dir", type=Path, default=None, help="Optional directory to keep CSVs/artifacts instead of auto-cleaning")
    parser.add_argument("--rust-cli", type=Path, default=_REPO_ROOT / "target" / "release" / "pragma-cli", help="Path to pragma-cli binary")
    parser.add_argument("--epochs", type=int, default=6, help="MEM pretraining epochs (default: 6)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (default: 4)")
    parser.add_argument("--bench-iters", type=int, default=200, help="pragma-cli bench iterations (default: 200)")
    args = parser.parse_args()

    tmp_ctx = None
    if args.keep_dir is not None:
        work_dir = args.keep_dir
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="micro_pragma_retail_")
        work_dir = Path(tmp_ctx.name)

    try:
        data_dir = work_dir / "data"
        out_dir = work_dir / "out"
        t_start = time.perf_counter()

        # 1. Stream-download (if needed) & extract xlsx to temp, then immediately remove raw archive
        if args.input_zip is not None:
            zip_path = args.input_zip
            cleanup_zip = False
        else:
            zip_path = work_dir / "online_retail_ii.zip"
            cleanup_zip = True
            print(f"[1/4] Downloading UCI Online Retail II -> {zip_path} ...", flush=True)
            t_dl = time.perf_counter()
            _stream_download(UCI_URL, zip_path)
            print(f"      Downloaded {zip_path.stat().st_size / (1024*1024):.1f} MB in {time.perf_counter() - t_dl:.1f}s", flush=True)

        xlsx_path = work_dir / "online_retail_II.xlsx"
        with zipfile.ZipFile(zip_path) as oz:
            xlsx_member = next(n for n in oz.namelist() if n.endswith(".xlsx"))
            with oz.open(xlsx_member) as src, xlsx_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
        if cleanup_zip and zip_path.exists():
            zip_path.unlink()

        # 2. Stream-parse xlsx -> compact PRG_* CSVs and immediately delete raw xlsx
        print("[2/4] Stream-parsing .xlsx into invoice-level PRG_* CSVs ...", flush=True)
        t_conv = time.perf_counter()
        by_customer, raw_rows = _stream_parse_xlsx_invoices(xlsx_path)
        xlsx_path.unlink(missing_ok=True)
        counts = _write_prg_csvs(by_customer, data_dir)
        by_customer.clear()
        conv_sec = time.perf_counter() - t_conv
        csv_mb = sum(p.stat().st_size for p in data_dir.glob("*.csv")) / (1024 * 1024)
        print(
            f"      Parsed {raw_rows:,} raw lines -> {counts['events']:,} invoice events, "
            f"{counts['labels']:,} labeled snapshots (train={counts['train']}, val={counts['val']}, test={counts['test']}), "
            f"CSV footprint={csv_mb:.1f} MB in {conv_sec:.1f}s (peak RSS={_rss_mb():.0f} MB)",
            flush=True,
        )

        # 3. Train & export via standard micro-pragma-train CLI (deferred import keeps conversion RSS tiny)
        from micro_pragma import cli as pragma_cli

        print(f"[3/4] Training Mini-PRAGMA on CPU ({args.epochs} epochs, threads={args.threads}) ...", flush=True)
        cli_args = [
            "--data-dir", str(data_dir),
            "--output-dir", str(out_dir),
            "--schema", str(data_dir / "schema.json"),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--threads", str(args.threads),
        ]
        has_rust = args.rust_cli is not None and args.rust_cli.exists()
        if has_rust:
            cli_args.extend(["--rust-cli", str(args.rust_cli)])

        t_train = time.perf_counter()
        pragma_cli.main(cli_args)
        train_sec = time.perf_counter() - t_train
        print(f"      Train + eval + export finished in {train_sec:.1f}s (peak RSS={_rss_mb():.0f} MB)", flush=True)

        # 4. Benchmark Rust INT8 & FP32 latency on real customer timelines
        if has_rust:
            print(f"[4/4] Benchmarking Rust inference ({args.bench_iters} iters, raw mode) ...", flush=True)
            for label, wname in (("INT8", "pragma_micro_v2_int8.bin"), ("FP32", "pragma_micro_v2_fp32.bin")):
                out = subprocess.check_output(
                    [
                        str(args.rust_cli),
                        "bench",
                        "--metadata", str(out_dir / "metadata.json"),
                        "--weights", str(out_dir / wname),
                        "--input", str(out_dir / "parity_samples.json"),
                        "--mode", "raw",
                        "--iters", str(args.bench_iters),
                    ],
                    text=True,
                )
                b = json.loads(out)
                print(
                    f"      Rust {label} (n_events={b['n_events']}): "
                    f"p50={b['p50_us'] / 1000:.3f} ms, p95={b['p95_us'] / 1000:.3f} ms, "
                    f"mean={b['mean_us'] / 1000:.3f} ms",
                    flush=True,
                )
        else:
            print("[4/4] Skipping Rust bench (build target/release/pragma-cli first)", flush=True)

        total_sec = time.perf_counter() - t_start
        print(
            f"\nDone in {total_sec:.1f}s total (peak RSS={_rss_mb():.0f} MB). "
            f"{'Kept outputs in ' + str(work_dir) if args.keep_dir else 'All temporary data cleaned up (0 bytes left on disk).'}",
            flush=True,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
