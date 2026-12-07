# micro-pragma

Complete implementation of **Mini-PRAGMA (PRAGMA-Micro v2)** — a 1.51M-parameter (5.78 MB FP32 / 1.52 MB per-row symmetric INT8) hierarchical structured-event Transformer designed for CPU-only pretraining on a laptop/workstation and fast pure-Rust inference on Linux (`x86_64`/`aarch64`) and IBM i PASE (`powerpc64-ibm-aix` big-endian).

The typical IBM i workflow:

1. **Pull data** from your IBM i Db2 tables onto a laptop/workstation (using [MasterCompiler](https://github.com/kraudy/MasterCompiler), ACS, or `CPYTOIMPF`/SQL).
2. **Preprocess & train on CPU** in Python (`micro-pragma-train`), evaluating binary probability heads on a leak-free time/entity split against a stats-only baseline.
3. **Export** `metadata.json` + `pragma_micro_v2_int8.bin` (1.52 MB).
4. **Serve on IBM i PASE** with pure Rust (`pragma-server`), reusing [rust-pase](https://github.com/kraudy/rust-pase) for PASE HTTP serving and Db2 for i SQL CLI access.

## Repository Layout

- **`python/`** — CPU-only PyTorch package (`micro_pragma`): point-in-time anti-leakage tokenizer, `.npz` dataset cache, 3-strategy Masked Event Modeling (MEM) pretraining with checkpointing/resume, 384-d L2-normalized multi-pooling, hybrid binary logistic heads (stats + PRAGMA embedding), optional Rank-4 history LoRA attach/merge, PRGM v2 binary/JSON export (86 tensors / 1,513,216 parameters), CSV training CLI (`micro-pragma-train`), and end-to-end verification suite (`python/verify.py`).
- **`src/`** — Pure `std` + `serde`/`serde_json` Rust inference crate (`micro_pragma`) with explicit little-endian PRGM v2 loading, weight-stationary SIMD `Mat2D` (`FP32` / per-row symmetric `INT8`), exact `f64` erf GELU, pre-indexed zero-allocation `Tokenizer`, and reusable `InferWorkspace`.
  - **`pragma-cli`** (default, zero Tokio/Axum/`rust-pase` deps) — `parity` and `bench` CLI for Linux & IBM i PASE.
  - **`pragma-server`** (`--features server`, uses public [rust-pase](https://github.com/kraudy/rust-pase)) — HTTP inference server for Linux & IBM i PASE (`GET /health`, `POST /score`, `GET /clients/{client_id}/score`) with Db2 for i SQL CLI point-in-time queries, bounded concurrent `spawn_blocking` + thread-local `InferWorkspace`, explicit CORS, uniform `{status, message}` errors, and graceful `SIGTERM` drain.
- **`ibmi/` + `build.yaml`** — Bitemporal point-in-time Db2 for i DDL (`PRGPROFILE.table.sql` → `PRG_PROFILE`, `PRGEVENT.table.sql` → `PRG_EVENT`, `PRGSTAT.table.sql` → `PRG_STAT`), usable via [MasterCompiler](https://github.com/kraudy/MasterCompiler), `RUNSQLSTM`, or ACS Run SQL Scripts.
- **`pase/live-test.sh`** — End-to-end IBM i PASE native link, POWER64 big-endian parity gate, latency benchmark, and live HTTP + Db2 anti-leakage verification script.

## Quickstart: Build & Verify (Linux)

```bash
# 1. Pure-Rust core unit tests & release CLI (works standalone)
cargo test
cargo build --release --bin pragma-cli

# 2. HTTP server build (fetches public rust-pase automatically via Cargo)
cargo test --features server
cargo build --release --features server --bin pragma-server

# 3. Python CPU-only venv + verification & PyTorch <-> Rust FP32/INT8 parity gate
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  torch numpy scikit-learn
uv pip install --python .venv/bin/python --no-deps -e python
.venv/bin/python python/verify.py --rust-cli target/release/pragma-cli

# 4. Single-entity INT8 latency benchmark
target/release/pragma-cli bench \
  --metadata artifacts/verify/metadata.json \
  --weights artifacts/verify/pragma_micro_v2_int8.bin \
  --input artifacts/verify/test_cases.json --mode raw --iters 200
```

## Train on Your Own IBM i Db2 Data

### 1. Export CSVs from Db2 for i to your laptop

Export point-in-time data from your existing Db2 tables (either directly from SQL views shaped like `ibmi/PRG_*.table.sql` or from populated `PRG_*` tables) using [MasterCompiler](https://github.com/kraudy/MasterCompiler), ACS Data Transfer, or `CPYTOIMPF` into a folder (e.g. `data/`):

| File | Required | Columns |
|---|---|---|
| `labels.csv` | Yes | `CLIENT_ID,T_EVAL[,SPLIT],<head_1>[,<head_2>...]` (`0`/`1` binary targets; `SPLIT` optional: `train`/`val`/`test`) |
| `prg_event.csv` | Yes | `[ID,]CLIENT_ID,EVENT_ID,EVENT_TS[,KNOWN_AT,IS_SCHEDULED,IS_OBLIGATION,SETTLED_AT],ATTR_KEY,ATTR_VAL[,IS_OUTCOME]` |
| `prg_profile.csv` | Optional | `[ID,]CLIENT_ID,ATTR_KEY,ATTR_VAL,MILESTONE_TS,KNOWN_AT` |
| `prg_stat.csv` | Optional | `[ID,]CLIENT_ID,AS_OF_TS,KNOWN_AT,STAT_KEY,STAT_VAL` |

Timestamps accept Unix seconds, ISO-8601 (`2026-01-15T14:30:00Z`), or IBM i Db2 format (`2026-01-15-14.30.00.000000`, interpreted as UTC). Include the `ID` column when exporting Db2 tables so equal-`KNOWN_AT` ties break identically to Db2's `ORDER BY KNOWN_AT DESC, ID DESC`.

**Point-in-time & open-obligation contract (identical in Db2 SQL, Python, and Rust):**
- Rows with `KNOWN_AT > T_EVAL` are excluded; latest `(KNOWN_AT, row_order)` wins per key/event.
- Events with `EVENT_TS > T_EVAL` are dropped unless `IS_SCHEDULED = 1` (ex-ante future schedules, capped at `future_slots = 8`, with outcome attributes stripped).
- For past events (`EVENT_TS <= T_EVAL`), an event is right-censored if `SETTLED_AT > T_EVAL` **or** (`IS_OBLIGATION = 1` and `SETTLED_AT IS NULL`). Right-censoring strips `IS_OUTCOME = 1` / `outcome_keys` and injects `unsettled_marker` (if configured). Ordinary events with `IS_OBLIGATION = 0` and `SETTLED_AT IS NULL` are left untouched.

### 2. Run CPU training & export artifacts

```bash
.venv/bin/micro-pragma-train \
  --data-dir ./data \
  --output-dir ./out/my_model \
  --numerical-keys credit_limit,amount,fee \
  --text-keys notes,memo \
  --outcome-keys settlement_status,paid_amount \
  --unsettled-marker status=UNSETTLED \
  --epochs 12 --batch-size 128 --threads 4 \
  --rust-cli target/release/pragma-cli
```

You can also put key/config settings in a `--schema schema.json` file and pass `--resume` to continue from `out/my_model/checkpoint.pt`.

What `micro-pragma-train` does automatically:
- Splits timelines into entity-disjoint `train`/`val`/`test` cohorts ordered by each entity's latest `T_EVAL` (and warns if multi-snapshot entities have overlapping `T_EVAL` ranges — for multi-snapshot panel data with label horizons, supply an explicit `SPLIT` column with an embargo gap).
- Fits the vocabulary and quantile edges strictly on `train`.
- Logs per-epoch train & validation MEM loss and saves resumable checkpoints.
- Fits binary hybrid logistic heads (`stats + 384-d PRAGMA embedding`) using the validation split (never shuffled CV) and reports held-out `test` **logloss, Brier score, ROC-AUC, and PR-AUC** side-by-side against a **stats-only baseline (`alpha=0.0`)** in stdout and `metrics.json`.
- Exports `metadata.json`, `pragma_micro_v2_int8.bin`, and `pragma_micro_v2_fp32.bin`, and (if `--rust-cli` is passed) runs a PyTorch ↔ Rust INT8 raw-mode parity check.

> Note: Heads are L2-regularized binary logistic models. Always inspect held-out `test` logloss, Brier score, ROC-AUC, and PR-AUC vs. the stats-only baseline on your real data before deploying.

## Reproducible Public Benchmark (UCI Online Retail II, Zero Disk Residue)

Anyone can test end-to-end conversion, CPU training speed, memory footprint, held-out real-data lift, and Rust INT8 parity/latency without keeping any dataset files on disk:

```bash
.venv/bin/python examples/online_retail/benchmark.py \
  --rust-cli target/release/pragma-cli --epochs 6 --threads 4
```

The script streams the public CC BY 4.0 [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) archive (`1,067,371` raw `.xlsx` lines) using only Python stdlib (`zipfile` + `xml.etree.ElementTree.iterparse`, no `pandas`/`openpyxl`) into temporary invoice-level `PRG_*` CSVs (`15.5 MB`), runs `micro-pragma-train` on strictly entity-disjoint + 90-day-embargoed future cutoffs (`repeat_90d`), benchmarks `pragma-cli`, and automatically deletes all temporary files on exit.

Verified CPU benchmark (`threads=4`, 6 epochs, `train=7,426`, `val=668`, `test=724` unseen future customers):

- **Streaming conversion:** `27.3s`, peak RSS `106 MB` (0 bytes left on disk)
- **CPU training + eval + export:** `130.7s` (`~19s/epoch`), peak RSS `1.14 GB`
- **Held-out `test` (`repeat_90d`):** Hybrid Mini-PRAGMA logloss **`0.4808`** / ROC-AUC **`0.8268`** / PR-AUC **`0.7473`** / Brier **`0.1564`** vs. 10-feature RFM stats-only baseline (`0.5039` / `0.8214` / `0.7373` / `0.1651`)
- **PyTorch ↔ Rust INT8 raw parity:** `min_cos = 0.99999891`, `max_prob_diff = 2.60e-07`
- **Rust worst-case latency (`n_events = 48`):** INT8 `p50 = 72.1 ms`, FP32 `p50 = 60.8 ms` (`1.5–1.8 ms` at `n_events = 1`)

## Cross-Compile & Serve on IBM i PASE (via `rust-pase`)

Clone [rust-pase](https://github.com/kraudy/rust-pase) alongside `micro-pragma` (for its cross-compile and PASE linker scripts):

```bash
git clone https://github.com/kraudy/rust-pase ../rust-pase

# Pure-std PASE CLI (no Db2 required; pass -C target-cpu=pwr8 to match target POWER hardware)
../rust-pase/cross/build-bundle.sh \
  --project-dir . --bin pragma-cli --link-db400 0 \
  --out target/pragma-cli-bundle.tar.gz

# PASE HTTP inference API (with Db2 for i SQL CLI)
../rust-pase/cross/build-bundle.sh \
  --project-dir . --bin pragma-server --features server --link-db400 1 \
  --out target/pragma-server-bundle.tar.gz
```

On IBM i PASE, link with `rust-pase`'s `pase/link-on-ibmi.sh` (shipped inside the bundle) and start `pragma-server`:

```sh
/QOpenSys/usr/bin/sh $HOME/link-on-ibmi.sh $HOME/pragma-server-bundle.tar.gz
export QIBM_MULTI_THREADED=Y QIBM_USE_DESCRIPTOR_STDIO=Y XPG_SUS_ENV=ON PASE_STDIO_ISATTY=N
export MODEL_META=$HOME/pragma-server/model/metadata.json
export MODEL_WEIGHTS=$HOME/pragma-server/model/pragma_micro_v2_int8.bin
export BIND_ADDR=127.0.0.1:10023
# Optional: enable GET /clients/{client_id}/score backed by Db2 tables/views in MYLIB
export APP_LIB=MYLIB
# Optional for browser frontends:
# export CORS_ALLOW_ORIGIN=https://your-frontend.example.com
$HOME/pragma-server/pragma-server
```

### Two IBM i Integration Patterns

- **Option A — Zero new Db2 tables (`POST /score`):** Omit `APP_LIB` and send the entity timeline JSON directly from RPG/SQL (`SYSTOOLS.HTTPPOSTCLOB`) or a service. Works identically on Linux and IBM i PASE.
- **Option B — Db2-backed scoring (`GET /clients/{client_id}/score`):** Set `APP_LIB=MYLIB` and create `PRG_PROFILE`, `PRG_EVENT`, and `PRG_STAT` (as tables via [MasterCompiler](https://github.com/kraudy/MasterCompiler) using `build.yaml`, or via `RUNSQLSTM` / ACS Run SQL Scripts on `ibmi/*.table.sql`, or as SQL `VIEW`s over your existing ERP tables).

### HTTP API

- `GET /health` — Loaded model dtype, heads, PID, CCSIDs, and Db2 status.
- `POST /score[?include_embedding=true]` — Direct JSON `EntityTimeline` scoring (works on Linux & PASE without Db2).
- `GET /clients/{client_id}/score[?t_eval=<unix_sec>&include_embedding=true]` — Single-query bitemporal Db2 lookup (`KNOWN_AT <= t_eval`, latest-revision dedup, right-censored & open-obligation handling, ex-ante scheduled future slots) + in-memory Mini-PRAGMA scoring. Note: `Db2Pool` uses `SQL_COMMIT_NONE`, so writers should publish immutable `KNOWN_AT` cutoffs across all 3 tables before advancing `t_eval`.
- Security note: `pragma-server` binds `127.0.0.1:10023` by default and has **no built-in authentication**; front it with an authenticated reverse proxy before exposing it beyond loopback.

## Verified IBM i PASE Benchmarks

Tested live on `pub400.com` (IBM i 7.5, `powerpc64` big-endian, CCSID 273) via `APP_LIB=<MYLIB> /QOpenSys/usr/bin/sh pase/live-test.sh`:

- **POWER64 Big-Endian PyTorch ↔ Rust Parity Gate (`pragma-cli`):**
  - `FP32/tokenized`: `min_cos = 1.00000000`, `max_prob_diff = 1.01e-08`
  - `INT8/tokenized`: `min_cos = 0.99999716`, `max_prob_diff = 1.07e-05`
  - `FP32/raw`: `min_cos = 1.00000000`, `max_prob_diff = 1.05e-08`
  - `INT8/raw`: `min_cos = 0.99999716`, `max_prob_diff = 1.07e-05`
- **POWER INT8 latency (`pwr7` default target):** `p50 = 17.7 ms` (`n_events = 4`, 50 iters via `pragma-cli bench`); live `GET /clients/PRG_TEST_01/score` (`n_events = 3`) scored in `9.0 ms`.
- **Live HTTP + Db2 anti-leakage:** Verified `/health` (`job_ccsid=273`, `pase_ccsid=1208`), CORS preflight, `POST /score` parity, `GET /clients/{id}/score` exact match against clean `POST /score`, `{status, message}` errors, and graceful `SIGTERM` exit `0`.

## License

MIT License — see [LICENSE](LICENSE).
