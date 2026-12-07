#!/QOpenSys/usr/bin/sh
set -e
export PATH=/QOpenSys/pkgs/bin:/QOpenSys/usr/bin:$PATH

WORK_DIR=${WORK_DIR:-$HOME/micro-pragma}
APP_LIB=${APP_LIB:?APP_LIB must be set to your IBM i library (e.g. APP_LIB=MYLIB)}
PORT=${PORT:-18123}
BASE_URL="http://127.0.0.1:$PORT"
LOG_FILE="$WORK_DIR/live-test.log"

CLI_HOME="$WORK_DIR/cli-app"
SRV_HOME="$WORK_DIR/server-app"
CLI_BIN="$CLI_HOME/pragma-cli"
SRV_BIN="$SRV_HOME/pragma-server"
META_FILE="$WORK_DIR/metadata.json"
FP32_FILE="$WORK_DIR/pragma_micro_v2_fp32.bin"
INT8_FILE="$WORK_DIR/pragma_micro_v2_int8.bin"
CASES_FILE="$WORK_DIR/test_cases.json"

echo "=== 0. IBM i PASE Environment ==="
uname -a
prtconf 2>/dev/null | head -n 8 || true

# Extract link-on-ibmi.sh shipped inside the rust-pase cross-compile bundle
gzip -dc "$WORK_DIR/pragma-cli-bundle.tar.gz" | tar xf - -C "$WORK_DIR" ./pase/link-on-ibmi.sh
LINK_SCRIPT="$WORK_DIR/pase/link-on-ibmi.sh"

echo "=== 1. Native PASE Link: pragma-cli (db400=0) ==="
APP_HOME="$CLI_HOME" /QOpenSys/usr/bin/sh "$LINK_SCRIPT" "$WORK_DIR/pragma-cli-bundle.tar.gz"

echo "=== 2. Native PASE Link: pragma-server (db400=1) ==="
APP_HOME="$SRV_HOME" /QOpenSys/usr/bin/sh "$LINK_SCRIPT" "$WORK_DIR/pragma-server-bundle.tar.gz"

echo "=== 3. Big-Endian POWER PyTorch <-> Rust Parity Gate (FP32 & INT8, tokenized & raw) ==="
python3 - "$CLI_BIN" "$META_FILE" "$FP32_FILE" "$INT8_FILE" "$CASES_FILE" <<'PY'
import json, math, subprocess, sys

cli, meta, fp32_w, int8_w, cases_path = sys.argv[1:6]
ref_cases = json.load(open(cases_path))["cases"]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)

for mode in ("tokenized", "raw"):
    for label, weights, min_cos in (("FP32", fp32_w, 0.9999999), ("INT8", int8_w, 0.99995)):
        out = json.loads(subprocess.check_output(
            [cli, "--metadata", meta, "--weights", weights, "--input", cases_path, "--mode", mode],
            text=True,
        ))["cases"]
        assert len(out) == len(ref_cases)
        mcos = 1.0
        mpd = 0.0
        for r, g in zip(ref_cases, out):
            c = cosine(r["reference"]["embedding"], g["embedding"])
            mcos = min(mcos, c)
            for h, rp in r["reference"]["scores"].items():
                mpd = max(mpd, abs(rp - g["scores"][h]))
        assert mcos >= min_cos and mpd < 5e-4, f"{label}/{mode} FAIL: min_cos={mcos} max_prob_diff={mpd}"
        print(f"[PASS] POWER64-BE {label}/{mode}: min_cos={mcos:.8f}, max_prob_diff={mpd:.2e}")
PY

echo "=== 4. Real POWER INT8 Latency Benchmark (50 iters, raw mode) ==="
"$CLI_BIN" bench --metadata "$META_FILE" --weights "$INT8_FILE" --input "$CASES_FILE" --mode raw --iters 50

echo "=== 5. Seed Bitemporal Db2 Test Rows in $APP_LIB.PRG_{PROFILE,EVENT,STAT} ==="
T_EVAL=1760500000
# QShell db2 exits 2 on SQL0100 (0 rows deleted), which is expected when clean
qsh -c "db2 \"DELETE FROM $APP_LIB.PRG_PROFILE WHERE CLIENT_ID = 'PRG_TEST_01'\"" >/dev/null || true
qsh -c "db2 \"DELETE FROM $APP_LIB.PRG_EVENT   WHERE CLIENT_ID = 'PRG_TEST_01'\"" >/dev/null || true
qsh -c "db2 \"DELETE FROM $APP_LIB.PRG_STAT    WHERE CLIENT_ID = 'PRG_TEST_01'\"" >/dev/null || true

# Profile: segment (revised), region, credit_limit, notes, onboarding_date (revised milestone -> newer KNOWN_AT wins),
# maturity_date (future milestone), plus a post-T_eval KNOWN_AT row that MUST be ignored.
qsh -c "db2 \"INSERT INTO $APP_LIB.PRG_PROFILE (CLIENT_ID, ATTR_KEY, ATTR_VAL, MILESTONE_TS, KNOWN_AT) VALUES \
  ('PRG_TEST_01', 'segment', 'SME', NULL, 1750000000), \
  ('PRG_TEST_01', 'segment', 'RETAIL', NULL, 1755000000), \
  ('PRG_TEST_01', 'segment', 'CORP', NULL, 1760999999), \
  ('PRG_TEST_01', 'region', 'MANAGUA', NULL, 1750000000), \
  ('PRG_TEST_01', 'credit_limit', '1500.00', NULL, 1750000000), \
  ('PRG_TEST_01', 'notes', 'GOLD CLIENT ACCT 88442211', NULL, 1750000000), \
  ('PRG_TEST_01', 'onboarding_date', NULL, 1710000000, 1750000000), \
  ('PRG_TEST_01', 'onboarding_date', NULL, 1720000000, 1755000000), \
  ('PRG_TEST_01', 'maturity_date', NULL, 1785000000, 1755000000)\"" >/dev/null

# Events:
#  - E1 (past settled <= T_eval): amount revised (100 -> 150 at newer KNOWN_AT <= T_eval), settlement_status=PAID
#  - E2 (past right-censored: due <= T_eval, settled > T_eval): outcome attrs MUST be stripped & unsettled_marker injected
#  - E2B (live open obligation: IS_OBLIGATION=1, SETTLED_AT IS NULL): outcome attrs stripped & unsettled_marker injected
#  - E3 (ex-ante scheduled future: IS_SCHEDULED=1, EVENT_TS > T_eval, KNOWN_AT <= T_eval): outcome attr MUST be stripped
#  - E4 (post-T_eval observed event: IS_SCHEDULED=0, EVENT_TS > T_eval): MUST NOT appear
#  - E5 (retrospective knowledge leak: EVENT_TS <= T_eval, KNOWN_AT > T_eval): MUST NOT appear
qsh -c "db2 \"INSERT INTO $APP_LIB.PRG_EVENT (CLIENT_ID, EVENT_ID, EVENT_TS, KNOWN_AT, IS_SCHEDULED, IS_OBLIGATION, SETTLED_AT, ATTR_KEY, ATTR_VAL, IS_OUTCOME) VALUES \
  ('PRG_TEST_01', 'E1',  1759000000, 1759000000, 0, 1, 1759000300, 'event_type', 'PAYMENT', 0), \
  ('PRG_TEST_01', 'E1',  1759000000, 1759000000, 0, 1, 1759000300, 'channel', 'APP', 0), \
  ('PRG_TEST_01', 'E1',  1759000000, 1759000000, 0, 1, 1759000300, 'amount', '100.00', 0), \
  ('PRG_TEST_01', 'E1',  1759000000, 1759001000, 0, 1, 1759000300, 'amount', '150.00', 0), \
  ('PRG_TEST_01', 'E1',  1759000000, 1759000300, 0, 1, 1759000300, 'settlement_status', 'PAID', 1), \
  ('PRG_TEST_01', 'E2',  1760400000, 1760400000, 0, 1, 1760600000, 'event_type', 'INVOICE', 0), \
  ('PRG_TEST_01', 'E2',  1760400000, 1760400000, 0, 1, 1760600000, 'amount', '220.00', 0), \
  ('PRG_TEST_01', 'E2',  1760400000, 1760400000, 0, 1, 1760600000, 'settlement_status', 'PAID', 1), \
  ('PRG_TEST_01', 'E2B', 1760450000, 1760450000, 0, 1, NULL,       'event_type', 'INVOICE', 0), \
  ('PRG_TEST_01', 'E2B', 1760450000, 1760450000, 0, 1, NULL,       'amount', '180.00', 0), \
  ('PRG_TEST_01', 'E2B', 1760450000, 1760450000, 0, 1, NULL,       'settlement_status', 'SHOULD_STRIP', 1), \
  ('PRG_TEST_01', 'E3',  1762000000, 1758000000, 1, 1, NULL,       'event_type', 'SCHEDULED_DUE', 0), \
  ('PRG_TEST_01', 'E3',  1762000000, 1758000000, 1, 1, NULL,       'amount', '300.00', 0), \
  ('PRG_TEST_01', 'E3',  1762000000, 1758000000, 1, 1, NULL,       'settlement_status', 'FUTURE_LEAK', 1), \
  ('PRG_TEST_01', 'E4',  1760600000, 1760600000, 0, 0, 1760600300, 'event_type', 'PAYMENT', 0), \
  ('PRG_TEST_01', 'E5',  1760100000, 1760900000, 0, 0, 1760100300, 'event_type', 'FEE', 0)\"" >/dev/null

# Stats: valid snapshot as of T_eval + retrospective restatement (AS_OF_TS <= T_eval, KNOWN_AT > T_eval) that MUST NOT leak!
qsh -c "db2 \"INSERT INTO $APP_LIB.PRG_STAT (CLIENT_ID, AS_OF_TS, KNOWN_AT, STAT_KEY, STAT_VAL) VALUES \
  ('PRG_TEST_01', 1760450000, 1760450000, 'n_past_events', 2.0), \
  ('PRG_TEST_01', 1760450000, 1760450000, 'total_amount', 370.0), \
  ('PRG_TEST_01', 1760450000, 1760450000, 'mean_amount', 185.0), \
  ('PRG_TEST_01', 1760450000, 1760450000, 'max_amount', 220.0), \
  ('PRG_TEST_01', 1760450000, 1760450000, 'days_since_last', 1.1574074074), \
  ('PRG_TEST_01', 1760450000, 1760450000, 'future_scheduled_count', 1.0), \
  ('PRG_TEST_01', 1760490000, 1760999999, 'total_amount', 999999.0)\"" >/dev/null

echo "=== 6. Live pragma-server HTTP + Db2 Anti-Leakage Test ==="
rm -f "$LOG_FILE"
touch "$LOG_FILE"
setccsid 1208 "$LOG_FILE" 2>/dev/null || true

export QIBM_MULTI_THREADED=Y
export QIBM_USE_DESCRIPTOR_STDIO=Y
export XPG_SUS_ENV=ON
export PASE_STDIO_ISATTY=N
export MODEL_META="$META_FILE"
export MODEL_WEIGHTS="$INT8_FILE"
export APP_LIB="$APP_LIB"
export BIND_ADDR="127.0.0.1:$PORT"
export CORS_ALLOW_ORIGIN="https://frontend.example.com"

"$SRV_BIN" >> "$LOG_FILE" 2>&1 &
SRV_PID=$!

cleanup() {
  if kill -0 "$SRV_PID" 2>/dev/null; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    i=0
    while [ "$i" -lt 15 ] && kill -0 "$SRV_PID" 2>/dev/null; do
      sleep 1
      i=$((i + 1))
    done
    kill -KILL "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

python3 - "$BASE_URL" "$CASES_FILE" "$T_EVAL" <<'PY'
import json, sys, time, urllib.error, urllib.request

base, cases_path, t_eval = sys.argv[1], sys.argv[2], int(sys.argv[3])

# Wait for /health
for _ in range(30):
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
            health = json.loads(r.read().decode())
            assert r.status == 200 and health["status"] == "ok"
            assert health["db_enabled"] is True and health["weight_dtype"] == "int8"
            print("[PASS] GET /health:", health)
            break
    except Exception:
        time.sleep(0.5)
else:
    raise RuntimeError("pragma-server did not answer /health")

# CORS preflight
req = urllib.request.Request(f"{base}/score", method="OPTIONS", headers={"Origin": "https://frontend.example.com"})
with urllib.request.urlopen(req, timeout=5) as r:
    assert r.status == 204
    assert r.headers.get("Access-Control-Allow-Origin") == "https://frontend.example.com"
    print("[PASS] OPTIONS /score CORS preflight")

# POST /score direct timeline parity against Python reference
case0 = json.load(open(cases_path))["cases"][0]
req = urllib.request.Request(
    f"{base}/score",
    data=json.dumps(case0["raw"]).encode(),
    method="POST",
    headers={"Content-Type": "application/json", "Origin": "https://frontend.example.com"},
)
with urllib.request.urlopen(req, timeout=10) as r:
    res = json.loads(r.read().decode())
    assert r.status == 200
    for h, ref_p in case0["reference"]["scores"].items():
        diff = abs(res["scores"][h] - ref_p)
        assert diff < 5e-4, f"POST /score head {h} diff {diff}"
    print(f"[PASS] POST /score direct parity: n_events={res['n_events']}, latency_us={res['latency_us']}, scores={res['scores']}")

# GET /clients/PRG_TEST_01/score?t_eval=...&include_embedding=true from live Db2 for i
with urllib.request.urlopen(f"{base}/clients/PRG_TEST_01/score?t_eval={t_eval}&include_embedding=true", timeout=10) as r:
    db_res = json.loads(r.read().decode())
    assert r.status == 200
    assert db_res["client_id"] == "PRG_TEST_01"
    assert db_res["n_events"] == 4, f"expected 4 events (E1, E2, E2B, E3), got {db_res['n_events']}"
    assert len(db_res["embedding"]) == 384
    print(f"[PASS] GET /clients/PRG_TEST_01/score: n_events={db_res['n_events']}, latency_us={db_res['latency_us']}, scores={db_res['scores']}")

# Cross-check Db2 result (scores + 384-d embedding) against exact clean timeline sent via POST /score
expected_tl = {
    "t_eval": float(t_eval),
    "profile": [
        {"key": "credit_limit", "value": "1500.00"},
        {"key": "maturity_date", "timestamp": 1785000000.0, "is_milestone": True},
        {"key": "notes", "value": "GOLD CLIENT ACCT 88442211"},
        {"key": "onboarding_date", "timestamp": 1720000000.0, "is_milestone": True},
        {"key": "region", "value": "MANAGUA"},
        {"key": "segment", "value": "RETAIL"},
    ],
    "events": [
        {"timestamp": 1759000000.0, "is_obligation": True, "settled_at": 1759000300.0, "attrs": {"event_type": "PAYMENT", "channel": "APP", "amount": "150.00", "settlement_status": "PAID"}},
        {"timestamp": 1760400000.0, "is_obligation": True, "settled_at": 1760600000.0, "attrs": {"event_type": "INVOICE", "amount": "220.00", "settlement_status": "PAID"}},
        {"timestamp": 1760450000.0, "is_obligation": True, "attrs": {"event_type": "INVOICE", "amount": "180.00", "settlement_status": "SHOULD_STRIP"}},
        {"timestamp": 1762000000.0, "scheduled_future": True, "is_obligation": True, "attrs": {"event_type": "SCHEDULED_DUE", "amount": "300.00", "settlement_status": "FUTURE_LEAK"}},
    ],
    "stats": {
        "n_past_events": 2.0,
        "total_amount": 370.0,
        "mean_amount": 185.0,
        "max_amount": 220.0,
        "days_since_last": 1.1574074074,
        "future_scheduled_count": 1.0,
    },
}
req = urllib.request.Request(
    f"{base}/score?include_embedding=true",
    data=json.dumps(expected_tl).encode(),
    method="POST",
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=10) as r:
    direct_res = json.loads(r.read().decode())
    for h in db_res["scores"]:
        diff = abs(db_res["scores"][h] - direct_res["scores"][h])
        assert diff < 1e-6, f"Db2 vs direct anti-leakage mismatch on {h}: db={db_res['scores'][h]} direct={direct_res['scores'][h]}"
    emb_diff = max(abs(a - b) for a, b in zip(db_res["embedding"], direct_res["embedding"]))
    assert emb_diff < 1e-6, f"Db2 vs direct embedding mismatch: {emb_diff}"
    print(f"[PASS] Db2 GET /clients/PRG_TEST_01/score == clean POST /score (emb_diff={emb_diff:.2e}, anti-leakage + revisions verified!)")

# 404 unknown client
try:
    urllib.request.urlopen(f"{base}/clients/PRG_NO_SUCH_CLIENT/score", timeout=5)
    raise AssertionError("expected 404")
except urllib.error.HTTPError as e:
    err = json.loads(e.read().decode())
    assert e.code == 404 and err["status"] == 404
    print("[PASS] GET /clients/PRG_NO_SUCH_CLIENT/score -> 404 {status, message}")

# 400 invalid JSON
req = urllib.request.Request(f"{base}/score", data=b"{bad", method="POST", headers={"Content-Type": "application/json"})
try:
    urllib.request.urlopen(req, timeout=5)
    raise AssertionError("expected 400")
except urllib.error.HTTPError as e:
    err = json.loads(e.read().decode())
    assert e.code == 400 and err["status"] == 400
    print("[PASS] POST /score invalid JSON -> 400 {status, message}")
PY

echo "=== 7. Graceful SIGTERM Shutdown ==="
kill -TERM "$SRV_PID"
i=0
while [ "$i" -lt 10 ] && kill -0 "$SRV_PID" 2>/dev/null; do
  sleep 1
  i=$((i + 1))
done
if kill -0 "$SRV_PID" 2>/dev/null; then
  echo "FATAL: pragma-server did not exit within 10s after SIGTERM" >&2
  cat "$LOG_FILE"
  exit 1
fi
wait "$SRV_PID"
EXIT_RC=$?
if [ "$EXIT_RC" -ne 0 ]; then
  echo "FATAL: pragma-server exited with status $EXIT_RC" >&2
  cat "$LOG_FILE"
  exit 1
fi

# Clean up test rows
qsh -c "db2 \"DELETE FROM $APP_LIB.PRG_PROFILE WHERE CLIENT_ID = 'PRG_TEST_01'\"" >/dev/null || true
qsh -c "db2 \"DELETE FROM $APP_LIB.PRG_EVENT   WHERE CLIENT_ID = 'PRG_TEST_01'\"" >/dev/null || true
qsh -c "db2 \"DELETE FROM $APP_LIB.PRG_STAT    WHERE CLIENT_ID = 'PRG_TEST_01'\"" >/dev/null || true

echo "--- pragma-server log ---"
cat "$LOG_FILE"
echo "=== ALL IBM i PASE LIVE TESTS PASSED ==="
