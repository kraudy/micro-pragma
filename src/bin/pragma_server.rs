use axum::{
    extract::{
        rejection::JsonRejection, DefaultBodyLimit, FromRequest, Path, Query, Request, State,
    },
    http::{header, HeaderName, HeaderValue, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use micro_pragma::{
    AttrValue, EntityTimeline, EventAttr, InferWorkspace, PragmaEngine, ProfileAttr, StatsInput,
    TimelineEvent,
};
use rust_pase::db::{Db2Param, Db2Pool};
use rust_pase::pase;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Semaphore;

const MAX_BODY_BYTES: usize = 256 * 1024;
const MAX_PAYLOAD_PROFILE: usize = 128;
const MAX_PAYLOAD_EVENTS: usize = 512;
const MAX_PAYLOAD_ATTRS_PER_EVENT: usize = 64;
const DEFAULT_MAX_CONCURRENT_INFERENCE: usize = 4;
const INFERENCE_QUEUE_WAIT: Duration = Duration::from_millis(250);

thread_local! {
    static THREAD_WORKSPACE: RefCell<Option<InferWorkspace>> = const { RefCell::new(None) };
}

/// Uniform JSON error body `{ "status": ..., "message": ... }` (no internal SQL/stack leaks).
#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        #[derive(Serialize)]
        struct ErrBody {
            status: u16,
            message: String,
        }
        let body = ErrBody {
            status: self.status.as_u16(),
            message: self.message,
        };
        (self.status, Json(body)).into_response()
    }
}

/// Custom JSON extractor that maps Axum `JsonRejection` to `{ "status", "message" }`.
struct AppJson<T>(T);

impl<S, T> FromRequest<S> for AppJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(v)) => Ok(AppJson(v)),
            Err(rejection) => {
                let status = match &rejection {
                    JsonRejection::BytesRejection(_) => StatusCode::PAYLOAD_TOO_LARGE,
                    JsonRejection::MissingJsonContentType(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    _ => StatusCode::BAD_REQUEST,
                };
                Err(ApiError::new(status, rejection.body_text()))
            }
        }
    }
}

#[derive(Clone)]
struct CorsConfig {
    allow_all: bool,
    allowed_origins: Vec<String>,
}

impl CorsConfig {
    fn from_env() -> Self {
        let raw = std::env::var("CORS_ALLOW_ORIGIN").unwrap_or_default();
        let trimmed = raw.trim();
        if trimmed == "*" {
            return Self {
                allow_all: true,
                allowed_origins: Vec::new(),
            };
        }
        let allowed_origins = trimmed
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        Self {
            allow_all: false,
            allowed_origins,
        }
    }

    fn resolve_origin(&self, req_origin: Option<&str>) -> Option<HeaderValue> {
        if self.allow_all {
            return Some(HeaderValue::from_static("*"));
        }
        let origin = req_origin?;
        if self.allowed_origins.iter().any(|o| o == origin) {
            return HeaderValue::from_str(origin).ok();
        }
        None
    }
}

/// Pre-built single-statement point-in-time Db2 SQL query for `<lib>.PRG_{PROFILE,EVENT,STAT}`.
/// Executes in ONE `Db2Pool::query` round-trip on ONE connection so profile, events, and stats
/// share a single bitemporal `KNOWN_AT <= t_eval` read with exact recent-past + future-slot selection
/// and latest-revision deduplication.
struct ClientStore {
    pool: Arc<Db2Pool>,
    lib: String,
    snapshot_sql: String,
}

impl ClientStore {
    #[cfg_attr(not(target_os = "aix"), allow(dead_code))]
    fn new(pool: Arc<Db2Pool>, lib: &str, ne_max: usize, future_slots: usize) -> Result<Self, String> {
        let clean = lib.trim().to_ascii_uppercase();
        if clean.is_empty()
            || clean.len() > 10
            || !clean
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'@' | b'#' | b'$'))
        {
            return Err(format!("invalid IBM i library name: '{lib}'"));
        }
        let n_past = ne_max.clamp(1, 256);
        let n_fut = future_slots.clamp(0, 64);

        // Parameter order (10 params):
        //   1: client_id (profile), 2: t_eval (profile KNOWN_AT)
        //   3: client_id (events),  4: t_eval (events KNOWN_AT)
        //   5: t_eval (past EVENT_TS <= ?), 6: t_eval (future EVENT_TS > ?)
        //   7: client_id (stats),   8: t_eval (stats AS_OF_TS <= ?), 9: t_eval (stats KNOWN_AT <= ?)
        //  10: t_eval (settled_at right-censor <= ?)
        let snapshot_sql = format!(
            "WITH \
             PROF_DEDUP AS ( \
               SELECT ATTR_KEY, ATTR_VAL, MILESTONE_TS, \
                      ROW_NUMBER() OVER (PARTITION BY ATTR_KEY ORDER BY KNOWN_AT DESC, ID DESC) AS RN \
               FROM {clean}.PRG_PROFILE \
               WHERE CLIENT_ID = ? AND KNOWN_AT <= ? \
             ), \
             EVT_VISIBLE AS ( \
               SELECT ID, EVENT_ID, EVENT_TS, KNOWN_AT, IS_SCHEDULED, IS_OBLIGATION, SETTLED_AT, ATTR_KEY, ATTR_VAL, IS_OUTCOME \
               FROM {clean}.PRG_EVENT \
               WHERE CLIENT_ID = ? AND KNOWN_AT <= ? \
             ), \
             EVT_HEAD AS ( \
               SELECT EVENT_ID, EVENT_TS, IS_SCHEDULED, IS_OBLIGATION, SETTLED_AT \
               FROM ( \
                 SELECT EVENT_ID, EVENT_TS, IS_SCHEDULED, IS_OBLIGATION, SETTLED_AT, \
                        ROW_NUMBER() OVER (PARTITION BY EVENT_ID ORDER BY KNOWN_AT DESC, ID DESC) AS RN \
                 FROM EVT_VISIBLE \
               ) H \
               WHERE RN = 1 \
             ), \
             PAST_IDS AS ( \
               SELECT EVENT_ID, EVENT_TS, 0 AS IS_FUT, IS_OBLIGATION, SETTLED_AT \
               FROM EVT_HEAD \
               WHERE EVENT_TS <= ? \
               ORDER BY EVENT_TS DESC, EVENT_ID DESC \
               FETCH FIRST {n_past} ROWS ONLY \
             ), \
             FUT_IDS AS ( \
               SELECT EVENT_ID, EVENT_TS, 1 AS IS_FUT, IS_OBLIGATION, CAST(NULL AS BIGINT) AS SETTLED_AT \
               FROM EVT_HEAD \
               WHERE IS_SCHEDULED = 1 AND EVENT_TS > ? \
               ORDER BY EVENT_TS ASC, EVENT_ID ASC \
               FETCH FIRST {n_fut} ROWS ONLY \
             ), \
             SEL_EVTS AS ( \
               SELECT EVENT_ID, EVENT_TS, IS_FUT, IS_OBLIGATION, SETTLED_AT FROM PAST_IDS \
               UNION ALL \
               SELECT EVENT_ID, EVENT_TS, IS_FUT, IS_OBLIGATION, SETTLED_AT FROM FUT_IDS \
             ), \
             EVT_ATTRS AS ( \
               SELECT E.EVENT_ID, E.ATTR_KEY, E.ATTR_VAL, E.IS_OUTCOME, \
                      ROW_NUMBER() OVER (PARTITION BY E.EVENT_ID, E.ATTR_KEY ORDER BY E.KNOWN_AT DESC, E.ID DESC) AS RN \
               FROM EVT_VISIBLE E \
               INNER JOIN SEL_EVTS S ON S.EVENT_ID = E.EVENT_ID \
             ), \
             STAT_DEDUP AS ( \
               SELECT STAT_KEY, STAT_VAL, \
                      ROW_NUMBER() OVER (PARTITION BY STAT_KEY ORDER BY AS_OF_TS DESC, KNOWN_AT DESC, ID DESC) AS RN \
               FROM {clean}.PRG_STAT \
               WHERE CLIENT_ID = ? AND AS_OF_TS <= ? AND KNOWN_AT <= ? \
             ) \
             SELECT 'P' AS KIND, CAST('' AS VARCHAR(64)) AS EVENT_ID, COALESCE(MILESTONE_TS, 0) AS TS_VAL, \
                    CASE WHEN MILESTONE_TS IS NULL THEN 0 ELSE 1 END AS FLAG_A, \
                    0 AS FLAG_B, \
                    CAST(NULL AS BIGINT) AS SETTLED_VAL, \
                    ATTR_KEY AS KEY_COL, ATTR_VAL AS VAL_COL \
             FROM PROF_DEDUP WHERE RN = 1 \
             UNION ALL \
             SELECT 'E' AS KIND, S.EVENT_ID, S.EVENT_TS AS TS_VAL, S.IS_FUT AS FLAG_A, \
                    S.IS_OBLIGATION AS FLAG_B, \
                    S.SETTLED_AT AS SETTLED_VAL, \
                    A.ATTR_KEY AS KEY_COL, A.ATTR_VAL AS VAL_COL \
             FROM SEL_EVTS S \
             LEFT JOIN EVT_ATTRS A ON A.EVENT_ID = S.EVENT_ID AND A.RN = 1 \
               AND ( \
                 (S.IS_FUT = 0 AND (A.IS_OUTCOME = 0 OR (S.IS_OBLIGATION = 0 AND S.SETTLED_AT IS NULL) OR (S.SETTLED_AT IS NOT NULL AND S.SETTLED_AT <= ?))) \
                 OR (S.IS_FUT = 1 AND A.IS_OUTCOME = 0) \
               ) \
             UNION ALL \
             SELECT 'S' AS KIND, CAST('' AS VARCHAR(64)) AS EVENT_ID, CAST(0 AS BIGINT) AS TS_VAL, \
                    0 AS FLAG_A, 0 AS FLAG_B, CAST(NULL AS BIGINT) AS SETTLED_VAL, \
                    STAT_KEY AS KEY_COL, VARCHAR(STAT_VAL) AS VAL_COL \
             FROM STAT_DEDUP WHERE RN = 1 \
             ORDER BY KIND ASC, TS_VAL ASC, EVENT_ID ASC, KEY_COL ASC"
        );

        Ok(Self {
            pool,
            lib: clean,
            snapshot_sql,
        })
    }

    async fn load_timeline(&self, client_id: &str, t_eval: i64) -> Result<Option<EntityTimeline>, String> {
        let res = self
            .pool
            .query(
                &self.snapshot_sql,
                vec![
                    Db2Param::Text(client_id.to_string()),
                    Db2Param::BigInt(t_eval),
                    Db2Param::Text(client_id.to_string()),
                    Db2Param::BigInt(t_eval),
                    Db2Param::BigInt(t_eval),
                    Db2Param::BigInt(t_eval),
                    Db2Param::Text(client_id.to_string()),
                    Db2Param::BigInt(t_eval),
                    Db2Param::BigInt(t_eval),
                    Db2Param::BigInt(t_eval),
                ],
            )
            .await?;

        if res.rows.is_empty() {
            return Ok(None);
        }

        let mut profile = Vec::new();
        let mut events: Vec<TimelineEvent> = Vec::new();
        let mut event_index: HashMap<String, usize> = HashMap::new();
        let mut stats = HashMap::new();

        for idx in 0..res.rows.len() {
            let kind = res
                .get(idx, "KIND")
                .and_then(|v| v.as_deref())
                .unwrap_or("")
                .trim();
            let key = res
                .get(idx, "KEY_COL")
                .and_then(|v| v.as_deref())
                .unwrap_or("")
                .trim()
                .to_string();
            let val_opt = res
                .get(idx, "VAL_COL")
                .and_then(|v| v.as_deref())
                .map(|s| s.trim().to_string());

            match kind {
                "P" => {
                    if key.is_empty() {
                        continue;
                    }
                    let has_ts = res
                        .get(idx, "FLAG_A")
                        .and_then(|v| v.as_deref())
                        .map(|s| s.trim() == "1")
                        .unwrap_or(false);
                    let milestone_ts = if has_ts {
                        res.get(idx, "TS_VAL")
                            .and_then(|v| v.as_deref())
                            .and_then(|s| s.trim().parse::<f64>().ok())
                    } else {
                        None
                    };
                    let value = match val_opt {
                        Some(s) if !s.is_empty() => AttrValue::Text(s),
                        _ => AttrValue::Null,
                    };
                    let is_milestone = milestone_ts.is_some() && matches!(value, AttrValue::Null);
                    profile.push(ProfileAttr {
                        key,
                        value,
                        timestamp: milestone_ts,
                        is_milestone,
                        known_at: None,
                    });
                }
                "E" => {
                    let event_id = res
                        .get(idx, "EVENT_ID")
                        .and_then(|v| v.as_deref())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let Some(ts) = res
                        .get(idx, "TS_VAL")
                        .and_then(|v| v.as_deref())
                        .and_then(|s| s.trim().parse::<f64>().ok())
                    else {
                        continue;
                    };
                    let is_fut = res
                        .get(idx, "FLAG_A")
                        .and_then(|v| v.as_deref())
                        .map(|s| s.trim() == "1")
                        .unwrap_or(false);
                    let is_obligation = res
                        .get(idx, "FLAG_B")
                        .and_then(|v| v.as_deref())
                        .map(|s| s.trim() == "1")
                        .unwrap_or(false);
                    let settled_at = res
                        .get(idx, "SETTLED_VAL")
                        .and_then(|v| v.as_deref())
                        .and_then(|s| s.trim().parse::<f64>().ok());

                    let pos = if let Some(&existing) = event_index.get(&event_id) {
                        existing
                    } else {
                        let p = events.len();
                        event_index.insert(event_id, p);
                        events.push(TimelineEvent {
                            timestamp: ts,
                            hour: None,
                            dow: None,
                            dom: None,
                            attrs: Vec::new(),
                            settled_at,
                            known_at: None,
                            scheduled_future: is_fut,
                            is_obligation,
                        });
                        p
                    };
                    if !key.is_empty() {
                        if let Some(s) = val_opt {
                            if !s.is_empty() {
                                events[pos].attrs.push(EventAttr {
                                    key,
                                    value: AttrValue::Text(s),
                                });
                            }
                        }
                    }
                }
                "S" => {
                    if !key.is_empty() {
                        if let Some(v) = val_opt.and_then(|s| s.parse::<f64>().ok()) {
                            stats.insert(key, v);
                        }
                    }
                }
                _ => {}
            }
        }

        Ok(Some(EntityTimeline {
            t_eval: t_eval as f64,
            profile,
            events,
            stats: StatsInput::Map(stats),
        }))
    }
}

#[derive(Clone)]
struct AppState {
    engine: Arc<PragmaEngine>,
    store: Option<Arc<ClientStore>>,
    infer_sem: Arc<Semaphore>,
    cors: Arc<CorsConfig>,
}

#[derive(Serialize)]
struct HealthResp {
    status: &'static str,
    model_version: u32,
    weight_dtype: &'static str,
    heads: Vec<String>,
    pid: u32,
    job_ccsid: i32,
    pase_ccsid: i32,
    db_enabled: bool,
    db_lib: Option<String>,
}

#[derive(Deserialize)]
struct ScoreQuery {
    #[serde(default)]
    include_embedding: bool,
}

#[derive(Deserialize)]
struct ClientScoreQuery {
    #[serde(default)]
    t_eval: Option<i64>,
    #[serde(default)]
    include_embedding: bool,
}

#[derive(Serialize)]
struct ScoreResp {
    #[serde(skip_serializing_if = "Option::is_none")]
    client_id: Option<String>,
    t_eval: f64,
    n_events: usize,
    latency_us: u128,
    scores: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    embedding: Option<Vec<f32>>,
}

fn now_unix_sec() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn validate_client_id(id: &str) -> Result<&str, ApiError> {
    let trimmed = id.trim();
    if trimmed.is_empty()
        || trimmed.len() > 64
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid client_id (allowed: 1..=64 ASCII alphanumeric, '-', '_', '.')",
        ));
    }
    Ok(trimmed)
}

fn validate_timeline(tl: &EntityTimeline) -> Result<(), ApiError> {
    if !tl.t_eval.is_finite() {
        return Err(ApiError::new(StatusCode::BAD_REQUEST, "t_eval must be finite"));
    }
    if tl.profile.len() > MAX_PAYLOAD_PROFILE {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            format!("profile exceeds limit ({MAX_PAYLOAD_PROFILE})"),
        ));
    }
    if tl.events.len() > MAX_PAYLOAD_EVENTS {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            format!("events exceed limit ({MAX_PAYLOAD_EVENTS})"),
        ));
    }
    for ev in &tl.events {
        if ev.attrs.len() > MAX_PAYLOAD_ATTRS_PER_EVENT {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                format!("event attrs exceed limit ({MAX_PAYLOAD_ATTRS_PER_EVENT})"),
            ));
        }
    }
    Ok(())
}

async fn run_inference_bounded(
    state: &AppState,
    timeline: EntityTimeline,
) -> Result<(micro_pragma::ScoreOutput, u128), ApiError> {
    let permit = tokio::time::timeout(
        INFERENCE_QUEUE_WAIT,
        Arc::clone(&state.infer_sem).acquire_owned(),
    )
    .await
    .map_err(|_| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "inference queue saturated"))?
    .map_err(|_| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "inference shutting down"))?;

    let engine = Arc::clone(&state.engine);
    tokio::task::spawn_blocking(move || {
        // Hold permit until CPU computation actually finishes (even if caller disconnects)
        let _permit = permit;
        let t0 = Instant::now();
        let out = THREAD_WORKSPACE.with(|cell| {
            let mut opt = cell.borrow_mut();
            let ws = opt.get_or_insert_with(|| engine.new_workspace());
            engine.score_timeline_with(&timeline, ws)
        })?;
        Ok::<_, String>((out, t0.elapsed().as_micros()))
    })
    .await
    .map_err(|_| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "inference worker failed"))?
    .map_err(|e| {
        eprintln!("inference error: {e}");
        ApiError::new(StatusCode::BAD_REQUEST, "invalid timeline payload")
    })
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResp> {
    Json(HealthResp {
        status: "ok",
        model_version: 2,
        weight_dtype: state.engine.weight_dtype(),
        heads: state.engine.head_names(),
        pid: std::process::id(),
        job_ccsid: pase::job_ccsid(),
        pase_ccsid: pase::pase_ccsid(),
        db_enabled: state.store.is_some(),
        db_lib: state.store.as_ref().map(|s| s.lib.clone()),
    })
}

async fn score_direct_handler(
    State(state): State<AppState>,
    Query(q): Query<ScoreQuery>,
    AppJson(timeline): AppJson<EntityTimeline>,
) -> Result<Json<ScoreResp>, ApiError> {
    validate_timeline(&timeline)?;
    let t_eval = timeline.t_eval;
    let (out, latency_us) = run_inference_bounded(&state, timeline).await?;
    Ok(Json(ScoreResp {
        client_id: None,
        t_eval,
        n_events: out.n_events,
        latency_us,
        scores: out.scores,
        embedding: if q.include_embedding {
            Some(out.embedding)
        } else {
            None
        },
    }))
}

async fn score_client_handler(
    State(state): State<AppState>,
    Path(client_id): Path<String>,
    Query(q): Query<ClientScoreQuery>,
) -> Result<Json<ScoreResp>, ApiError> {
    let cid = validate_client_id(&client_id)?.to_string();
    let Some(ref store) = state.store else {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Db2 client store is not configured (set APP_LIB on IBM i PASE)",
        ));
    };

    let t_eval = q.t_eval.unwrap_or_else(now_unix_sec);
    let timeline = store
        .load_timeline(&cid, t_eval)
        .await
        .map_err(|e| {
            eprintln!("db2 error loading client '{cid}': {e}");
            ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "database error")
        })?
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, format!("client '{cid}' not found")))?;

    let (out, latency_us) = run_inference_bounded(&state, timeline).await?;
    Ok(Json(ScoreResp {
        client_id: Some(cid),
        t_eval: t_eval as f64,
        n_events: out.n_events,
        latency_us,
        scores: out.scores,
        embedding: if q.include_embedding {
            Some(out.embedding)
        } else {
            None
        },
    }))
}

async fn cors_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let origin_hdr = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let allowed = state.cors.resolve_origin(origin_hdr.as_deref());

    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        apply_cors_headers(resp.headers_mut(), allowed, !state.cors.allow_all);
        return resp;
    }

    let mut resp = next.run(req).await;
    apply_cors_headers(resp.headers_mut(), allowed, !state.cors.allow_all);
    resp
}

fn apply_cors_headers(
    headers: &mut header::HeaderMap,
    allowed_origin: Option<HeaderValue>,
    vary_origin: bool,
) {
    if let Some(origin) = allowed_origin {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, OPTIONS"),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("Content-Type, Authorization"),
        );
        headers.insert(
            HeaderName::from_static("access-control-max-age"),
            HeaderValue::from_static("600"),
        );
        if vary_origin {
            headers.insert(header::VARY, HeaderValue::from_static("Origin"));
        }
    }
}

fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/score", post(score_direct_handler))
        .route("/clients/{client_id}/score", get(score_client_handler))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(middleware::from_fn_with_state(state.clone(), cors_middleware))
        .with_state(state)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

async fn run_server() {
    let meta_path =
        std::env::var("MODEL_META").unwrap_or_else(|_| "model/metadata.json".to_string());
    let weights_path = std::env::var("MODEL_WEIGHTS")
        .unwrap_or_else(|_| "model/pragma_micro_v2_int8.bin".to_string());

    let engine = Arc::new(
        PragmaEngine::load(&meta_path, &weights_path).unwrap_or_else(|e| {
            eprintln!("FATAL: failed to load Mini-PRAGMA model ({meta_path}, {weights_path}): {e}");
            std::process::exit(1);
        }),
    );

    let max_conc = std::env::var("MAX_CONCURRENT_INFERENCE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1 && n <= 64)
        .unwrap_or(DEFAULT_MAX_CONCURRENT_INFERENCE);

    let store = match std::env::var("APP_LIB") {
        Ok(lib) if !lib.trim().is_empty() => {
            #[cfg(target_os = "aix")]
            {
                let db_workers = std::env::var("DB_WORKERS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(2);
                match Db2Pool::new(db_workers) {
                    Ok(pool) => {
                        let cfg = &engine.metadata().config;
                        match ClientStore::new(Arc::new(pool), &lib, cfg.ne_max, cfg.future_slots) {
                            Ok(s) => Some(Arc::new(s)),
                            Err(e) => {
                                eprintln!("FATAL: invalid APP_LIB '{lib}': {e}");
                                std::process::exit(1);
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("FATAL: failed to initialize Db2Pool: {e}");
                        std::process::exit(1);
                    }
                }
            }
            #[cfg(not(target_os = "aix"))]
            {
                eprintln!(
                    "WARN: APP_LIB='{lib}' ignored on non-AIX host; Db2 client endpoint disabled (POST /score remains active)"
                );
                None
            }
        }
        _ => None,
    };

    let bind_addr = std::env::var("BIND_ADDR").unwrap_or_else(|_| {
        let port = std::env::var("PORT").unwrap_or_else(|_| "10023".to_string());
        format!("127.0.0.1:{port}")
    });

    let infer_sem = Arc::new(Semaphore::new(max_conc));
    let state = AppState {
        engine: Arc::clone(&engine),
        store,
        infer_sem: Arc::clone(&infer_sem),
        cors: Arc::new(CorsConfig::from_env()),
    };

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .unwrap_or_else(|e| panic!("failed to bind {bind_addr}: {e}"));

    println!(
        "pragma-server listening on {} (pid={}, dtype={}, heads={:?}, db={}, max_conc={})",
        listener.local_addr().unwrap(),
        std::process::id(),
        engine.weight_dtype(),
        engine.head_names(),
        std::env::var("APP_LIB").unwrap_or_else(|_| "disabled".into()),
        max_conc
    );

    let drain_sem = Arc::clone(&infer_sem);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            println!("Shutting down pragma-server gracefully...");
            // Wait for any in-flight spawn_blocking inferences to finish before exiting
            let _ = tokio::time::timeout(
                Duration::from_secs(10),
                drain_sem.acquire_many(max_conc as u32),
            )
            .await;
        })
        .await
        .expect("axum serve error");
}

fn main() {
    // MUST run before Tokio or any worker threads start!
    rust_pase::init_or_run_worker();

    let worker_threads = std::env::var("TOKIO_WORKERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1 && n <= 16)
        .unwrap_or(2);

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(worker_threads)
        .enable_all()
        .build()
        .expect("failed to build Tokio runtime");

    rt.block_on(run_server());
}
