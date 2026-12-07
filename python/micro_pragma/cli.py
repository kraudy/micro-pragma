"""Command-line training & export workflow for Db2 CSV exports (`micro-pragma-train`)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import torch

from .config import PragmaConfig
from .data import load_db2_csv_timelines, split_timelines_by_entity_time
from .export import export_metadata, export_rust_weights
from .model import MiniPragmaBackbone
from .tokenizer import PragmaTokenizer, save_npz_cache
from .train import (
    HybridHead,
    NpzTimelineDataset,
    PretrainConfig,
    configure_cpu_threads,
    evaluate_binary_head,
    extract_embeddings,
    fit_hybrid_head,
    pretrain_backbone,
)


def _parse_csv_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_marker(raw: str | None) -> tuple[str, str] | None:
    if not raw:
        return None
    if "=" not in raw:
        raise ValueError(f"--unsettled-marker must be KEY=VAL, got {raw!r}")
    k, v = raw.split("=", 1)
    return k.strip(), v.strip()


def _fmt_metric(v: float | None) -> str:
    return f"{v:.4f}" if v is not None else "n/a"


def _run_rust_parity_smoke(
    rust_cli: Path,
    metadata_path: Path,
    weights_path: Path,
    model: MiniPragmaBackbone,
    tokenizer: PragmaTokenizer,
    heads: dict[str, HybridHead],
    sample_timelines: list[Any],
    stat_names: list[str],
    out_dir: Path,
) -> dict[str, float]:
    """Cross-check exported Rust artifacts against PyTorch on up to 4 held-out timelines."""
    model.eval()
    cases = []
    for idx, tl in enumerate(sample_timelines[:4]):
        enc = tokenizer.encode_timeline(tl)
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
        stats_arr = np.asarray(
            tl.stats if tl.stats is not None else [0.0] * len(stat_names),
            dtype=np.float64,
        )
        scores = {
            name: float(head.predict_proba(stats_arr, emb))
            for name, head in heads.items()
        }
        cases.append(
            {
                "name": f"sample_{idx}_{tl.entity_id}",
                "raw": tl.to_raw_dict(),
                "reference": {
                    "embedding": [float(x) for x in emb.tolist()],
                    "scores": scores,
                },
            }
        )

    cases_path = out_dir / "parity_samples.json"
    cases_path.write_text(json.dumps({"cases": cases}, indent=2) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            str(rust_cli),
            "--metadata",
            str(metadata_path),
            "--weights",
            str(weights_path),
            "--input",
            str(cases_path),
            "--mode",
            "raw",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rs_cases = json.loads(proc.stdout)["cases"]
    if len(rs_cases) != len(cases):
        raise AssertionError(
            f"Rust CLI returned {len(rs_cases)} parity cases, expected {len(cases)}"
        )

    min_cos = 1.0
    max_prob_diff = 0.0
    for ref_c, rs_c in zip(cases, rs_cases):
        a = np.asarray(ref_c["reference"]["embedding"], dtype=np.float64)
        b = np.asarray(rs_c["embedding"], dtype=np.float64)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        cos = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0
        min_cos = min(min_cos, cos)
        for h_name, ref_p in ref_c["reference"]["scores"].items():
            max_prob_diff = max(max_prob_diff, abs(ref_p - float(rs_c["scores"][h_name])))

    if min_cos < 0.9999 or max_prob_diff >= 5e-4:
        raise AssertionError(
            f"Rust INT8 parity check failed: min_cos={min_cos:.8f} (< 0.9999) "
            f"or max_prob_diff={max_prob_diff:.2e} (>= 5e-4)"
        )
    return {"min_cos": min_cos, "max_prob_diff": max_prob_diff}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="micro-pragma-train",
        description="Train Mini-PRAGMA on CPU from IBM i Db2 CSV exports and export Rust artifacts.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory with labels.csv, prg_event.csv, and optional prg_profile.csv / prg_stat.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for metadata.json, PRGM v2 weights, metrics.json, and checkpoint.pt",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=None,
        help="Optional JSON schema defining numerical_keys, text_keys, outcome_keys, excluded_keys, unsettled_marker, max_text_words, stat_names, config",
    )
    parser.add_argument("--numerical-keys", type=str, default=None, help="Comma-separated numerical attribute keys")
    parser.add_argument("--text-keys", type=str, default=None, help="Comma-separated free-text attribute keys")
    parser.add_argument("--outcome-keys", type=str, default=None, help="Comma-separated right-censored outcome keys")
    parser.add_argument("--excluded-keys", type=str, default=None, help="Comma-separated excluded/leaky keys")
    parser.add_argument("--unsettled-marker", type=str, default=None, help="Right-censored marker as KEY=VAL")
    parser.add_argument("--max-text-words", type=int, default=None, help="Max words per text attribute (default: 2)")
    parser.add_argument("--epochs", type=int, default=12, help="MEM pretraining epochs (default: 12)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=2.5e-3, help="Peak learning rate (default: 2.5e-3)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for PyTorch/BLAS (default: 4)")
    parser.add_argument("--val-frac", type=float, default=0.15, help="Entity-time validation fraction if no SPLIT column")
    parser.add_argument("--test-frac", type=float, default=0.15, help="Entity-time test fraction if no SPLIT column")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--resume", action="store_true", help="Resume pretraining from output-dir/checkpoint.pt if present")
    parser.add_argument("--rust-cli", type=Path, default=None, help="Optional pragma-cli binary to run post-export parity check")
    args = parser.parse_args(argv)

    schema: dict[str, Any] = {}
    if args.schema is not None:
        schema = json.loads(args.schema.read_text(encoding="utf-8"))

    numerical_keys = (
        _parse_csv_list(args.numerical_keys)
        if args.numerical_keys is not None
        else list(schema.get("numerical_keys", []))
    )
    text_keys = (
        _parse_csv_list(args.text_keys)
        if args.text_keys is not None
        else list(schema.get("text_keys", []))
    )
    outcome_keys = (
        _parse_csv_list(args.outcome_keys)
        if args.outcome_keys is not None
        else list(schema.get("outcome_keys", []))
    )
    excluded_keys = (
        _parse_csv_list(args.excluded_keys)
        if args.excluded_keys is not None
        else list(schema.get("excluded_keys", []))
    )
    if args.unsettled_marker is not None:
        unsettled_marker = _parse_marker(args.unsettled_marker)
    else:
        raw_m = schema.get("unsettled_marker")
        unsettled_marker = (
            (str(raw_m[0]), str(raw_m[1]))
            if isinstance(raw_m, (list, tuple)) and len(raw_m) == 2
            else None
        )
    max_text_words = (
        int(args.max_text_words)
        if args.max_text_words is not None
        else int(schema.get("max_text_words", 2))
    )
    if max_text_words < 1:
        parser.error(f"--max-text-words must be >= 1, got {max_text_words}")
    stat_names_override = schema.get("stat_names")
    cfg_overrides = schema.get("config") or {}
    config = PragmaConfig(**cfg_overrides)

    configure_cpu_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    loaded = load_db2_csv_timelines(args.data_dir, stat_names=stat_names_override)
    merged_outcome_keys = sorted(set(outcome_keys) | set(loaded.csv_outcome_keys))
    train_tls, val_tls, test_tls, split_warnings = split_timelines_by_entity_time(
        loaded.timelines,
        explicit_splits=loaded.explicit_splits,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
    )
    for w in split_warnings:
        print(f"[WARN] {w}", flush=True)

    print(
        f"Loaded {len(loaded.timelines)} timelines "
        f"(train={len(train_tls)}, val={len(val_tls)}, test={len(test_tls)}, "
        f"stats={len(loaded.stat_names)}, heads={loaded.head_names})",
        flush=True,
    )

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fit tokenizer strictly on training split only
    tokenizer = PragmaTokenizer(
        config=config,
        numerical_keys=numerical_keys,
        text_keys=text_keys,
        outcome_keys=merged_outcome_keys,
        excluded_keys=excluded_keys,
        unsettled_marker=unsettled_marker,
        max_text_words=max_text_words,
    ).fit(train_tls)

    train_cache = save_npz_cache(out_dir / "train_cache.npz", tokenizer.encode_dataset(train_tls))
    train_ds = NpzTimelineDataset.from_npz(train_cache)
    val_ds = NpzTimelineDataset(tokenizer.encode_dataset(val_tls)) if val_tls else None
    test_ds = NpzTimelineDataset(tokenizer.encode_dataset(test_tls)) if test_tls else None

    # Keep up to 4 diverse held-out timelines for Rust parity check, then free Python timeline lists
    parity_pool = test_tls or val_tls
    parity_samples = (
        sorted(parity_pool, key=lambda t: (-len(t.events), t.entity_id))[:4]
        if parity_pool
        else []
    )

    n_train_count = len(train_tls)
    n_val_count = len(val_tls)
    n_test_count = len(test_tls)
    stat_names = list(loaded.stat_names)
    head_names = list(loaded.head_names)
    del loaded, train_tls, val_tls, test_tls, parity_pool

    tokenizer_fp = hashlib.sha256(
        json.dumps(
            {
                "config": config.to_metadata_dict(),
                "tokenizer": tokenizer.to_metadata_dict(),
                "train_count": n_train_count,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    model = MiniPragmaBackbone(config)
    ckpt_path = out_dir / "checkpoint.pt"
    pretrain_stats = pretrain_backbone(
        model=model,
        dataset=train_ds,
        active_vocab_size=tokenizer.active_vocab_size,
        train_cfg=PretrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            num_threads=args.threads,
            seed=args.seed,
        ),
        val_dataset=val_ds,
        checkpoint_path=ckpt_path,
        resume=args.resume,
        log_progress=True,
        checkpoint_meta={"tokenizer_fingerprint": tokenizer_fp},
    )

    p_train = extract_embeddings(model, train_ds, batch_size=args.batch_size)
    p_val = extract_embeddings(model, val_ds, batch_size=args.batch_size) if val_ds is not None else None
    p_test = extract_embeddings(model, test_ds, batch_size=args.batch_size) if test_ds is not None else None

    n_stat = len(stat_names)
    x_train = train_ds.stats if train_ds.stats is not None else np.zeros((len(train_ds), 0), dtype=np.float32)
    x_val = (
        val_ds.stats
        if (val_ds is not None and val_ds.stats is not None)
        else (np.zeros((len(val_ds), 0), dtype=np.float32) if val_ds is not None else None)
    )
    x_test = (
        test_ds.stats
        if (test_ds is not None and test_ds.stats is not None)
        else (np.zeros((len(test_ds), 0), dtype=np.float32) if test_ds is not None else None)
    )

    heads: dict[str, HybridHead] = {}
    head_metrics: dict[str, Any] = {}

    for head_name in head_names:
        y_tr = train_ds.labels[head_name]
        y_va = val_ds.labels[head_name] if val_ds is not None else None
        y_te = test_ds.labels[head_name] if test_ds is not None else None

        head = fit_hybrid_head(
            x_stat_train=x_train,
            p_vec_train=p_train,
            y_train=y_tr,
            x_stat_val=x_val,
            p_vec_val=p_val,
            y_val=y_va,
            seed=args.seed,
        )
        heads[head_name] = head

        report: dict[str, Any] = {
            "best_c": head.best_c,
            "best_alpha": head.best_alpha,
            "val_logloss_grid": head.val_logloss,
        }
        if val_ds is not None and x_val is not None and p_val is not None and y_va is not None:
            report["val"] = evaluate_binary_head(head, x_val, p_val, y_va)
        if test_ds is not None and x_test is not None and p_test is not None and y_te is not None:
            report["test"] = evaluate_binary_head(head, x_test, p_test, y_te)

        # Stats-only baseline (alpha=0.0) so users can verify whether embeddings add real lift
        if n_stat > 0:
            stats_only = fit_hybrid_head(
                x_stat_train=x_train,
                p_vec_train=p_train,
                y_train=y_tr,
                x_stat_val=x_val,
                p_vec_val=p_val,
                y_val=y_va,
                alpha_grid=(0.0,),
                seed=args.seed,
            )
            if val_ds is not None and x_val is not None and p_val is not None and y_va is not None:
                report["val_stats_only"] = evaluate_binary_head(stats_only, x_val, p_val, y_va)
            if test_ds is not None and x_test is not None and p_test is not None and y_te is not None:
                report["test_stats_only"] = evaluate_binary_head(stats_only, x_test, p_test, y_te)

        head_metrics[head_name] = report
        if "test" in report:
            tm = report["test"]
            base_msg = ""
            if "test_stats_only" in report:
                bm = report["test_stats_only"]
                base_msg = (
                    f" | stats-only test logloss={bm['logloss']:.4f} "
                    f"auc={_fmt_metric(bm['roc_auc'])} pr_auc={_fmt_metric(bm['pr_auc'])} "
                    f"brier={bm['brier']:.4f}"
                )
            print(
                f"[head {head_name}] C={head.best_c} alpha={head.best_alpha} | "
                f"hybrid test logloss={tm['logloss']:.4f} auc={_fmt_metric(tm['roc_auc'])} "
                f"pr_auc={_fmt_metric(tm['pr_auc'])} brier={tm['brier']:.4f}{base_msg}",
                flush=True,
            )

    fp32_path = out_dir / "pragma_micro_v2_fp32.bin"
    int8_path = out_dir / "pragma_micro_v2_int8.bin"
    metadata_path = out_dir / "metadata.json"

    fp32_info = export_rust_weights(model, fp32_path, quantize=False)
    int8_info = export_rust_weights(model, int8_path, quantize=True)
    export_metadata(metadata_path, config, tokenizer, stat_names, heads)

    metrics_payload: dict[str, Any] = {
        "counts": {
            "train": n_train_count,
            "val": n_val_count,
            "test": n_test_count,
        },
        "vocab": {
            "keys": len(tokenizer.key_names),
            "active_values": tokenizer.active_vocab_size,
            "max_text_words": tokenizer.max_text_words,
        },
        "pretrain": pretrain_stats,
        "heads": head_metrics,
        "artifacts": {
            "fp32_bytes": fp32_info["bytes"],
            "int8_bytes": int8_info["bytes"],
        },
    }

    if args.rust_cli is not None and parity_samples:
        parity = _run_rust_parity_smoke(
            rust_cli=args.rust_cli,
            metadata_path=metadata_path,
            weights_path=int8_path,
            model=model,
            tokenizer=tokenizer,
            heads=heads,
            sample_timelines=parity_samples,
            stat_names=stat_names,
            out_dir=out_dir,
        )
        metrics_payload["rust_int8_parity"] = parity
        print(
            f"[parity] PyTorch <-> Rust INT8 raw: min_cos={parity['min_cos']:.8f}, "
            f"max_prob_diff={parity['max_prob_diff']:.2e}",
            flush=True,
        )

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Exported INT8 ({int8_info['bytes'] / (1024 * 1024):.2f} MB), "
        f"FP32 ({fp32_info['bytes'] / (1024 * 1024):.2f} MB), "
        f"metadata.json, and metrics.json to {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
