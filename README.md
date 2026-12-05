# micro-pragma

Complete implementation of **Mini-PRAGMA (PRAGMA-Micro v2)** — a 1.51M-parameter (5.78 MB FP32 / 1.52 MB per-row symmetric INT8) hierarchical structured-event Transformer for CPU-only pretraining and fast pure-Rust inference across Linux (x86_64/aarch64) and IBM i PASE (`powerpc64-ibm-aix` big-endian).

## Structure

- **`python/`** — PyTorch CPU-only training, point-in-time anti-leakage tokenization, `.npz` cache, 3-strategy MEM pretraining (with all 6 CPU optimizations), 384-d L2-normalized multi-pooling, calibrated hybrid linear heads, optional Rank-4 LoRA, PRGM v2 binary/JSON export (86 tensors / 1,513,216 parameters), and §9 verification suite (`python/verify.py`).
- **`src/`** — Pure `std` + `serde`/`serde_json` Rust inference library (`micro_pragma`) with explicit little-endian PRGM v2 loading, weight-stationary SIMD `Mat2D` (`FP32` / per-row symmetric `INT8`), exact `f64` erf GELU, pre-indexed zero-allocation `Tokenizer`, and reusable `InferWorkspace`.
  - **`pragma-cli`** (default, zero Tokio/Axum/`rust-pase` deps) — `parity` and `bench` CLI for Linux & IBM i PASE.
  - **`pragma-server`** (`--features server`, reuses `../rust-pase`) — Fast HTTP inference API directly on IBM i PASE (`GET /health`, `POST /score`, `GET /clients/{client_id}/score`) with Db2 for i SQL CLI point-in-time queries, bounded concurrent `spawn_blocking` + thread-local `InferWorkspace`, explicit CORS, uniform `{status, message}` errors, and graceful `SIGTERM` drain.
- **`ibmi/` + `build.yaml`** — MasterCompiler targets for the bitemporal point-in-time Db2 for i schema (`PRGPROFILE.table.sql` → `PRG_PROFILE`, `PRGEVENT.table.sql` → `PRG_EVENT`, `PRGSTAT.table.sql` → `PRG_STAT`).
- **`pase/live-test.sh`** — End-to-end IBM i PASE native link, POWER64 big-endian parity gate, latency benchmark, and live HTTP + Db2 anti-leakage verification script.

## Build & Verify (Linux)

```bash
# 1. Pure-Rust core unit tests & release CLI
cargo test
cargo build --release --bin pragma-cli

# 2. HTTP server build (requires sibling ../rust-pase)
cargo test --features server
cargo build --release --features server --bin pragma-server

# 3. Python CPU-only venv + §9 verification & PyTorch <-> Rust FP32/INT8 parity gate
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match torch numpy scikit-learn
.venv/bin/python python/verify.py --rust-cli target/release/pragma-cli

# 4. Single-entity INT8 latency benchmark
target/release/pragma-cli bench \
  --metadata artifacts/verify/metadata.json \
  --weights artifacts/verify/pragma_micro_v2_int8.bin \
  --input artifacts/verify/test_cases.json --mode raw --iters 200
```

## Cross-Compile & Run on IBM i PASE (via `../rust-pase`)

```bash
# Pure-std PASE CLI (no Db2 required, pass -C target-cpu=pwr8 if matching target POWER hardware)
../rust-pase/cross/build-bundle.sh \
  --project-dir . --bin pragma-cli --link-db400 0 \
  --out target/pragma-cli-bundle.tar.gz

# Fast PASE HTTP inference API (with Db2 for i SQL CLI)
../rust-pase/cross/build-bundle.sh \
  --project-dir . --bin pragma-server --features server --link-db400 1 \
  --out target/pragma-server-bundle.tar.gz
```

On IBM i PASE, link with `rust-pase`'s `pase/link-on-ibmi.sh` (reads `link.env` from the bundle automatically):

```sh
/QOpenSys/usr/bin/sh $HOME/link-on-ibmi.sh $HOME/pragma-server-bundle.tar.gz
export QIBM_MULTI_THREADED=Y QIBM_USE_DESCRIPTOR_STDIO=Y XPG_SUS_ENV=ON PASE_STDIO_ISATTY=N
export MODEL_META=$HOME/pragma-server/model/metadata.json
export MODEL_WEIGHTS=$HOME/pragma-server/model/pragma_micro_v2_int8.bin
export APP_LIB=ROBKRAUDY1 BIND_ADDR=127.0.0.1:10023
# Optional for browser frontends behind a reverse proxy or direct origin:
# export CORS_ALLOW_ORIGIN=https://your-frontend.example.com
$HOME/pragma-server/pragma-server
```

### Verified Live Results (`pub400.com`, IBM i 7.5, `powerpc64` Big-Endian, CCSID 273, MasterCompiler v0.3.58)

- **Db2 schema (`ROBKRAUDY1`):** `PRG_PROFILE` (`PRGPROFILE`), `PRG_EVENT`, `PRG_STAT` compiled cleanly via MasterCompiler v0.3.58 (`built 3, failed 0`).
- **Native PASE links (`link-on-ibmi.sh`):** `pragma-cli` (`db400=0`, no `libdb400.a` import) and `pragma-server` (`db400=1`, imports `libdb400.a`) linked cleanly on IBM i 7.5.
- **POWER64 Big-Endian PyTorch ↔ Rust Parity Gate (`pragma-cli`):**
  - `FP32/tokenized`: `min_cos = 1.00000000`, `max_prob_diff = 1.01e-08` — **PASS**
  - `INT8/tokenized`: `min_cos = 0.99999716`, `max_prob_diff = 1.07e-05` — **PASS**
  - `FP32/raw`: `min_cos = 1.00000000`, `max_prob_diff = 1.05e-08` — **PASS**
  - `INT8/raw`: `min_cos = 0.99999716`, `max_prob_diff = 1.07e-05` — **PASS**
- **Real POWER INT8 latency (default `pwr7` target):** `p50 = 17.7 ms` (`n_events = 4`, 50 iters via `pragma-cli bench`); live `GET /clients/PRG_TEST_01/score` (`n_events = 3`) scored in `9.0 ms`.
- **Live `pragma-server` HTTP + Db2 anti-leakage (`127.0.0.1:18123`):** `GET /health` (`job_ccsid=273`, `pase_ccsid=1208`, `db_enabled=true`), `OPTIONS /score` CORS preflight, `POST /score` parity, `GET /clients/PRG_TEST_01/score` exact match against clean `POST /score` (verifying revision dedup, `SETTLED_AT > t_eval` right-censoring, `IS_SCHEDULED=1` future slots, and `KNOWN_AT > t_eval` filtering on profile/events/stats), `404`/`400` `{status, message}` errors, and graceful `SIGTERM` exit `0` — **PASS**.

### HTTP API

- `GET /health` — Loaded model dtype, heads, PID, CCSIDs, and Db2 status.
- `POST /score[?include_embedding=true]` — Direct JSON `EntityTimeline` scoring (works on Linux & PASE without Db2).
- `GET /clients/{client_id}/score[?t_eval=<unix_sec>&include_embedding=true]` — Single-query bitemporal Db2 lookup (`KNOWN_AT <= t_eval`, latest-revision dedup, right-censored outcomes, ex-ante scheduled future slots) + in-memory Mini-PRAGMA scoring. Note: `Db2Pool` uses `SQL_COMMIT_NONE`, so writers should publish immutable `KNOWN_AT` cutoffs across all 3 tables before advancing `t_eval`.
- Security note: `pragma-server` binds `127.0.0.1:10023` by default and has **no built-in authentication**; front it with an authenticated reverse proxy before exposing it beyond loopback.

## License

MIT License — see [LICENSE](LICENSE).
