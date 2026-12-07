use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;
use std::fs;
use std::path::Path;

pub const KEY_PAD: u16 = 0;
pub const KEY_CLS: u16 = 1;

pub const VAL_PAD: u16 = 0;
pub const VAL_UNK: u16 = 1;
pub const VAL_MASK: u16 = 2;
pub const VAL_USR: u16 = 3;
pub const VAL_EVT: u16 = 4;
pub const VAL_MILE_ACTIVE: u16 = 5;
pub const VAL_MILE_FUTURE: u16 = 6;

fn default_future_slots() -> usize {
    8
}

fn default_max_text_words() -> usize {
    2
}

fn default_calendar_dim() -> usize {
    6
}

fn default_rope_theta() -> f32 {
    10_000.0
}

fn default_rope_log_scale() -> f64 {
    8.0
}

fn default_layernorm_eps() -> f32 {
    1e-5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub key_vocab_size: usize,
    pub value_vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ffn: usize,
    pub n_profile_layers: usize,
    pub n_event_layers: usize,
    pub n_history_layers: usize,
    pub max_profile_tokens: usize,
    pub max_event_tokens: usize,
    pub ne_max: usize,
    #[serde(default = "default_future_slots")]
    pub future_slots: usize,
    #[serde(default = "default_calendar_dim")]
    pub calendar_dim: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rope_log_scale")]
    pub rope_log_scale: f64,
    #[serde(default = "default_layernorm_eps")]
    pub layernorm_eps: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridHead {
    pub sql_mean: Vec<f64>,
    pub sql_scale: Vec<f64>,
    pub w_sql: Vec<f64>,
    pub w_pragma: Vec<f64>,
    pub bias: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TemporalPolicy {
    #[serde(default)]
    pub outcome_keys: Vec<String>,
    #[serde(default)]
    pub excluded_keys: Vec<String>,
    #[serde(default)]
    pub unsettled_marker: Option<(String, String)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metadata {
    pub config: ModelConfig,
    pub key_names: Vec<String>,
    #[serde(default)]
    pub numerical_keys: Vec<String>,
    #[serde(default)]
    pub text_keys: Vec<String>,
    #[serde(default = "default_max_text_words")]
    pub max_text_words: usize,
    #[serde(default)]
    pub quantiles: HashMap<String, Vec<f64>>,
    pub token_to_id: HashMap<String, u16>,
    #[serde(default)]
    pub temporal_policy: TemporalPolicy,
    #[serde(default)]
    pub stat_names: Vec<String>,
    #[serde(default)]
    pub heads: HashMap<String, HybridHead>,
}

impl Metadata {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read metadata '{}': {e}", path.as_ref().display()))?;
        let meta: Self = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse metadata JSON: {e}"))?;
        meta.validate()?;
        Ok(meta)
    }

    pub fn validate(&self) -> Result<(), String> {
        let c = &self.config;
        if c.d_model == 0 || c.n_heads == 0 || c.d_model % c.n_heads != 0 {
            return Err(format!(
                "invalid d_model={} / n_heads={}",
                c.d_model, c.n_heads
            ));
        }
        let d_head = c.d_model / c.n_heads;
        if d_head % 2 != 0 {
            return Err(format!("d_head={d_head} must be even for RoPE"));
        }
        if c.key_vocab_size < 2 || c.value_vocab_size < 7 {
            return Err("vocab sizes too small for reserved IDs".into());
        }
        if c.max_profile_tokens < 1 || c.max_event_tokens < 1 || c.ne_max < 1 {
            return Err("sequence geometry bounds must be >= 1".into());
        }
        if self.max_text_words < 1 {
            return Err("max_text_words must be >= 1".into());
        }
        let pool_dim = c.d_model * 3;
        for (name, h) in &self.heads {
            if h.w_pragma.len() != pool_dim {
                return Err(format!(
                    "head '{name}' w_pragma len {} != expected {pool_dim}",
                    h.w_pragma.len()
                ));
            }
            let n_stat = h.w_sql.len();
            if h.sql_mean.len() != n_stat || h.sql_scale.len() != n_stat {
                return Err(format!(
                    "head '{name}' stat parameter length mismatch (mean={}, scale={}, w_sql={})",
                    h.sql_mean.len(),
                    h.sql_scale.len(),
                    n_stat
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AttrValue {
    Number(f64),
    Text(String),
    Bool(bool),
    Null,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileAttr {
    pub key: String,
    #[serde(default = "default_null")]
    pub value: AttrValue,
    #[serde(default)]
    pub timestamp: Option<f64>,
    #[serde(default)]
    pub is_milestone: bool,
    #[serde(default)]
    pub known_at: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventAttr {
    pub key: String,
    #[serde(default = "default_null")]
    pub value: AttrValue,
}

fn default_null() -> AttrValue {
    AttrValue::Null
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StatsInput {
    Vec(Vec<f64>),
    Map(HashMap<String, f64>),
}

impl Default for StatsInput {
    fn default() -> Self {
        Self::Map(HashMap::new())
    }
}

fn deserialize_event_attrs<'de, D>(deserializer: D) -> Result<Vec<EventAttr>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum AttrsRepr {
        List(Vec<EventAttr>),
        Map(serde_json::Map<String, serde_json::Value>),
    }
    match AttrsRepr::deserialize(deserializer)? {
        AttrsRepr::List(v) => Ok(v),
        AttrsRepr::Map(m) => {
            let mut out = Vec::with_capacity(m.len());
            for (key, val) in m {
                let av: AttrValue = serde_json::from_value(val).map_err(serde::de::Error::custom)?;
                out.push(EventAttr { key, value: av });
            }
            Ok(out)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineEvent {
    pub timestamp: f64,
    #[serde(default)]
    pub hour: Option<i32>,
    #[serde(default)]
    pub dow: Option<i32>,
    #[serde(default)]
    pub dom: Option<i32>,
    #[serde(default, deserialize_with = "deserialize_event_attrs")]
    pub attrs: Vec<EventAttr>,
    /// Settlement timestamp for observed obligations: if `settled_at > t_eval`, outcome keys
    /// are right-censored and `temporal_policy.unsettled_marker` is injected (§1).
    #[serde(default)]
    pub settled_at: Option<f64>,
    /// Point-in-time knowledge timestamp: events with `known_at > t_eval` are dropped.
    #[serde(default)]
    pub known_at: Option<f64>,
    /// Explicit ex-ante schedule flag required to include events with `timestamp > t_eval`.
    /// Defaults to `false` so unmarked post-`t_eval` observations never leak as future schedules.
    #[serde(default)]
    pub scheduled_future: bool,
    /// Marks an event with a settlement lifecycle (e.g. invoice/installment). When `true` and
    /// `settled_at` is `None`, the obligation is still open as of `t_eval`, so outcome keys are
    /// stripped and `unsettled_marker` is injected (matching historical `settled_at > t_eval`).
    #[serde(default)]
    pub is_obligation: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityTimeline {
    pub t_eval: f64,
    #[serde(default)]
    pub profile: Vec<ProfileAttr>,
    #[serde(default)]
    pub events: Vec<TimelineEvent>,
    /// Statistical features: either an ordered `Vec<f64>` or a named `Map<String, f64>` mapped onto `metadata.stat_names`.
    #[serde(default)]
    pub stats: StatsInput,
}

/// Compact unpadded single-entity tokenized timeline ready for zero-padding forward pass.
#[derive(Debug, Clone)]
pub struct TokenizedEntity {
    pub profile_keys: Vec<u16>,
    pub profile_vals: Vec<u16>,
    pub profile_times: Vec<f32>,
    pub events: Vec<TokenizedEvent>,
}

#[derive(Debug, Clone)]
pub struct TokenizedEvent {
    pub keys: Vec<u16>,
    pub vals: Vec<u16>,
    pub rel_time: f32,
    pub calendar: [f32; 6],
}

/// Signed continuous log-seconds transform (§3.3):
/// `sign(dt) * tau_0 * ln(1 + |dt| / tau_0)` where `dt = t_eval - t`.
#[inline]
pub fn soft_log_time(dt: f64, tau_0: f64) -> f32 {
    if dt == 0.0 || !dt.is_finite() {
        return 0.0;
    }
    let sign = if dt > 0.0 { 1.0 } else { -1.0 };
    (sign * tau_0 * (1.0 + dt.abs() / tau_0).ln()) as f32
}

/// Cyclical calendar encoding (§3.4): `[sin/cos(hour/24), sin/cos(dow/7), sin/cos((max(dom,1)-1)/31)]`.
#[inline]
pub fn calendar_sincos(hour: i32, dow: i32, dom: i32) -> [f32; 6] {
    let h = hour.rem_euclid(24) as f64;
    let dw = dow.rem_euclid(7) as f64;
    let dm = (dom.max(1) - 1).rem_euclid(31) as f64;

    let ah = TAU * h / 24.0;
    let adw = TAU * dw / 7.0;
    let adm = TAU * dm / 31.0;

    [
        ah.sin() as f32,
        ah.cos() as f32,
        adw.sin() as f32,
        adw.cos() as f32,
        adm.sin() as f32,
        adm.cos() as f32,
    ]
}

/// Pure-std UTC `(hour [0..23], dow [0=Mon..6=Sun], dom [1..31])` from Unix seconds.
/// Uses Howard Hinnant's civil-from-days algorithm (matches Python `datetime.fromtimestamp(ts, UTC)`).
pub fn unix_to_utc_calendar(unix_sec: f64) -> (i32, i32, i32) {
    let secs = unix_sec.floor() as i64;
    let days = secs.div_euclid(86_400);
    let sec_of_day = secs.rem_euclid(86_400);
    let hour = (sec_of_day / 3600) as i32;
    // 1970-01-01 was Thursday (dow=3 in Python Monday=0..Sunday=6 convention)
    let dow = (days + 3).rem_euclid(7) as i32;

    // Howard Hinnant civil_from_days
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let dom = (doy - (153 * mp + 2) / 5 + 1) as i32; // [1, 31]
    (hour, dow, dom)
}

/// Visit up to `max_words` short free-text tokens matching `[A-Z0-9]{2,}`,
/// discarding pure-digit runs of length >= 4, truncated to 12 ASCII bytes (§3.2 item 3).
/// Zero heap allocations (uses a stack `[u8; 12]` buffer).
#[inline]
pub fn for_each_text_word<F: FnMut(&str)>(raw: &str, max_words: usize, mut visit: F) {
    let mut buf = [0u8; 12];
    let mut len = 0usize;
    let mut full_len = 0usize;
    let mut all_digits = true;
    let mut emitted = 0usize;

    let flush = |buf: &[u8; 12],
                 len: &mut usize,
                 full_len: &mut usize,
                 all_digits: &mut bool,
                 emitted: &mut usize,
                 visit: &mut F| {
        if *full_len >= 2 && *emitted < max_words {
            if !(*all_digits && *full_len >= 4) {
                // SAFETY: `buf[..*len]` only receives ASCII alphanumeric bytes.
                let word = unsafe { std::str::from_utf8_unchecked(&buf[..*len]) };
                visit(word);
                *emitted += 1;
            }
        }
        *len = 0;
        *full_len = 0;
        *all_digits = true;
    };

    for ch in raw.chars() {
        let up = ch.to_ascii_uppercase();
        if up.is_ascii_alphanumeric() {
            let b = up as u8;
            if !b.is_ascii_digit() {
                all_digits = false;
            }
            if len < buf.len() {
                buf[len] = b;
                len += 1;
            }
            full_len += 1;
        } else {
            flush(&buf, &mut len, &mut full_len, &mut all_digits, &mut emitted, &mut visit);
            if emitted >= max_words {
                return;
            }
        }
    }
    if emitted < max_words {
        flush(&buf, &mut len, &mut full_len, &mut all_digits, &mut emitted, &mut visit);
    }
}

/// Convenience wrapper returning extracted words as `Vec<String>` (used in tests/debug).
pub fn extract_text_words(raw: &str, max_words: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(max_words);
    for_each_text_word(raw, max_words, |w| out.push(w.to_string()));
    out
}

enum KeyKind {
    Numerical {
        edges: Vec<f64>,
        zero_id: u16,
        bucket_ids: Vec<u16>,
    },
    Categorical {
        values: HashMap<String, u16>,
    },
    Text,
}

struct CompiledKey {
    id: u16,
    is_outcome: bool,
    kind: KeyKind,
}

/// Pre-indexed zero-allocation online tokenizer compiled once from `Metadata`.
pub struct Tokenizer {
    keys: HashMap<String, CompiledKey>,
    word_to_id: HashMap<String, u16>,
    unsettled_marker: Option<(u16, u16)>,
    stat_names: Vec<String>,
    max_text_words: usize,
    max_profile_tokens: usize,
    max_event_tokens: usize,
    ne_max: usize,
    future_slots: usize,
    tau_0: f64,
}

impl Tokenizer {
    pub fn from_metadata(meta: &Metadata) -> Self {
        let num_set: HashSet<&str> = meta.numerical_keys.iter().map(String::as_str).collect();
        let txt_set: HashSet<&str> = meta.text_keys.iter().map(String::as_str).collect();
        let excluded_set: HashSet<&str> = meta
            .temporal_policy
            .excluded_keys
            .iter()
            .map(String::as_str)
            .collect();
        let outcome_set: HashSet<&str> = meta
            .temporal_policy
            .outcome_keys
            .iter()
            .map(String::as_str)
            .collect();

        // Pre-index TXT:<word> -> id once at startup
        let mut word_to_id = HashMap::new();
        // Pre-index CAT:<key>=<val> -> (key -> (val -> id)) once at startup
        let mut cat_tables: HashMap<String, HashMap<String, u16>> = HashMap::new();
        for (tok, &id) in &meta.token_to_id {
            if let Some(word) = tok.strip_prefix("TXT:") {
                word_to_id.insert(word.to_string(), id);
            } else if let Some(rest) = tok.strip_prefix("CAT:") {
                if let Some((k, v)) = rest.split_once('=') {
                    cat_tables
                        .entry(k.to_string())
                        .or_default()
                        .insert(v.to_string(), id);
                }
            }
        }

        // Pre-compile every registered (non-excluded) attribute key into an O(1) lookup table
        let mut keys = HashMap::with_capacity(meta.key_names.len());
        for (idx, name) in meta.key_names.iter().enumerate() {
            let id = idx as u16;
            if id < 2 || excluded_set.contains(name.as_str()) {
                continue;
            }
            let kind = if txt_set.contains(name.as_str()) {
                KeyKind::Text
            } else if num_set.contains(name.as_str()) {
                let edges = meta.quantiles.get(name).cloned().unwrap_or_default();
                let zero_id = meta
                    .token_to_id
                    .get(&format!("NUM:{name}:ZERO"))
                    .copied()
                    .unwrap_or(VAL_UNK);
                let bucket_ids = (0..=edges.len())
                    .map(|b| {
                        meta.token_to_id
                            .get(&format!("NUM:{name}:B{b}"))
                            .copied()
                            .unwrap_or(VAL_UNK)
                    })
                    .collect();
                KeyKind::Numerical {
                    edges,
                    zero_id,
                    bucket_ids,
                }
            } else {
                let values = cat_tables.remove(name).unwrap_or_default();
                KeyKind::Categorical { values }
            };
            keys.insert(
                name.clone(),
                CompiledKey {
                    id,
                    is_outcome: outcome_set.contains(name.as_str()),
                    kind,
                },
            );
        }

        // Pre-compile right-censoring unsettled_marker -> (key_id, val_id)
        let unsettled_marker = meta
            .temporal_policy
            .unsettled_marker
            .as_ref()
            .and_then(|(mk, mv)| {
                let compiled = keys.get(mk)?;
                let trimmed = mv.trim();
                let vid = match &compiled.kind {
                    KeyKind::Categorical { values } => {
                        values.get(trimmed).copied().unwrap_or(VAL_UNK)
                    }
                    _ => VAL_UNK,
                };
                Some((compiled.id, vid))
            });

        Self {
            keys,
            word_to_id,
            unsettled_marker,
            stat_names: meta.stat_names.clone(),
            max_text_words: meta.max_text_words,
            max_profile_tokens: meta.config.max_profile_tokens,
            max_event_tokens: meta.config.max_event_tokens,
            ne_max: meta.config.ne_max,
            future_slots: meta.config.future_slots,
            tau_0: meta.config.rope_log_scale,
        }
    }

    pub fn resolve_stats(&self, timeline: &EntityTimeline) -> Vec<f64> {
        match &timeline.stats {
            StatsInput::Vec(v) => v.clone(),
            StatsInput::Map(m) => self
                .stat_names
                .iter()
                .map(|name| m.get(name).copied().unwrap_or(0.0))
                .collect(),
        }
    }

    #[inline]
    fn encode_compiled_into(
        &self,
        compiled: &CompiledKey,
        value: &AttrValue,
        rel_time: f32,
        keys_out: &mut Vec<u16>,
        vals_out: &mut Vec<u16>,
        mut times_out: Option<&mut Vec<f32>>,
        max_len: usize,
    ) {
        if keys_out.len() >= max_len {
            return;
        }
        match &compiled.kind {
            KeyKind::Text => {
                let AttrValue::Text(text) = value else {
                    return;
                };
                for_each_text_word(text, self.max_text_words, |w| {
                    if keys_out.len() < max_len {
                        let vid = self.word_to_id.get(w).copied().unwrap_or(VAL_UNK);
                        keys_out.push(compiled.id);
                        vals_out.push(vid);
                        if let Some(ref mut t) = times_out {
                            t.push(rel_time);
                        }
                    }
                });
            }
            KeyKind::Numerical {
                edges,
                zero_id,
                bucket_ids,
            } => {
                let num = match value {
                    AttrValue::Number(x) => Some(*x),
                    AttrValue::Text(s) => s.trim().parse::<f64>().ok(),
                    _ => None,
                };
                let Some(x) = num else {
                    return;
                };
                let vid = if !x.is_finite() {
                    VAL_UNK
                } else if x == 0.0 {
                    *zero_id
                } else {
                    let b = edges.partition_point(|&e| e < x);
                    bucket_ids.get(b).copied().unwrap_or(VAL_UNK)
                };
                keys_out.push(compiled.id);
                vals_out.push(vid);
                if let Some(t) = times_out {
                    t.push(rel_time);
                }
            }
            KeyKind::Categorical { values } => {
                let vid = match value {
                    AttrValue::Text(s) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            return;
                        }
                        values.get(trimmed).copied().unwrap_or(VAL_UNK)
                    }
                    AttrValue::Bool(b) => values
                        .get(if *b { "true" } else { "false" })
                        .copied()
                        .unwrap_or(VAL_UNK),
                    AttrValue::Number(x) => {
                        let s = if x.is_finite() && x.fract() == 0.0 && x.abs() < 1e15 {
                            format!("{}", *x as i64)
                        } else {
                            format!("{x}")
                        };
                        values.get(s.as_str()).copied().unwrap_or(VAL_UNK)
                    }
                    AttrValue::Null => return,
                };
                keys_out.push(compiled.id);
                vals_out.push(vid);
                if let Some(t) = times_out {
                    t.push(rel_time);
                }
            }
        }
    }

    pub fn tokenize(&self, timeline: &EntityTimeline) -> TokenizedEntity {
        // 1. Profile + milestones (slot 0 = [CLS], [USR], 0.0)
        let mut profile_keys = Vec::with_capacity(self.max_profile_tokens);
        let mut profile_vals = Vec::with_capacity(self.max_profile_tokens);
        let mut profile_times = Vec::with_capacity(self.max_profile_tokens);
        profile_keys.push(KEY_CLS);
        profile_vals.push(VAL_USR);
        profile_times.push(0.0);

        for attr in &timeline.profile {
            if profile_keys.len() >= self.max_profile_tokens {
                break;
            }
            if let Some(ka) = attr.known_at {
                if !ka.is_finite() || ka > timeline.t_eval {
                    continue;
                }
            }
            let Some(compiled) = self.keys.get(&attr.key) else {
                continue;
            };
            let is_mile = attr.timestamp.is_some()
                && (attr.is_milestone || matches!(attr.value, AttrValue::Null));
            if is_mile {
                let ts = attr.timestamp.unwrap();
                let dt = timeline.t_eval - ts;
                let vid = if dt >= 0.0 {
                    VAL_MILE_ACTIVE
                } else {
                    VAL_MILE_FUTURE
                };
                profile_keys.push(compiled.id);
                profile_vals.push(vid);
                profile_times.push(soft_log_time(dt, self.tau_0));
            } else if !matches!(attr.value, AttrValue::Null) {
                let t_prime = match attr.timestamp {
                    Some(ts) => soft_log_time(timeline.t_eval - ts, self.tau_0),
                    None => 0.0,
                };
                self.encode_compiled_into(
                    compiled,
                    &attr.value,
                    t_prime,
                    &mut profile_keys,
                    &mut profile_vals,
                    Some(&mut profile_times),
                    self.max_profile_tokens,
                );
            }
        }

        // 2. Strict point-in-time event partitioning (§1)
        let mut past: Vec<(usize, &TimelineEvent)> = Vec::new();
        let mut future: Vec<(usize, &TimelineEvent)> = Vec::new();
        for (idx, ev) in timeline.events.iter().enumerate() {
            if !ev.timestamp.is_finite() {
                continue;
            }
            if let Some(ka) = ev.known_at {
                if !ka.is_finite() || ka > timeline.t_eval {
                    continue;
                }
            }
            if ev.timestamp <= timeline.t_eval {
                past.push((idx, ev));
            } else if ev.scheduled_future {
                future.push((idx, ev));
            }
        }

        // Stable chronological order (timestamp ascending, tie-break by original index)
        past.sort_by(|a, b| {
            a.1.timestamp
                .total_cmp(&b.1.timestamp)
                .then_with(|| a.0.cmp(&b.0))
        });
        future.sort_by(|a, b| {
            a.1.timestamp
                .total_cmp(&b.1.timestamp)
                .then_with(|| a.0.cmp(&b.0))
        });

        let k_future = future.len().min(self.future_slots).min(self.ne_max);
        let k_past = self.ne_max.saturating_sub(k_future);
        let past_start = past.len().saturating_sub(k_past);
        let selected_past = &past[past_start..];
        let selected_future = &future[..k_future];

        let mut events = Vec::with_capacity(selected_past.len() + selected_future.len());
        for (_, ev) in selected_past.iter().chain(selected_future.iter()) {
            let is_future = ev.timestamp > timeline.t_eval;
            let right_censored = !is_future
                && (ev
                    .settled_at
                    .map(|sa| sa.is_finite() && sa > timeline.t_eval)
                    .unwrap_or(false)
                    || (ev.is_obligation && ev.settled_at.is_none()));
            let strip_outcomes = is_future || right_censored;

            let marker_key_id = if right_censored {
                self.unsettled_marker.map(|(mk_id, _)| mk_id)
            } else {
                None
            };

            let mut keys = Vec::with_capacity(self.max_event_tokens);
            let mut vals = Vec::with_capacity(self.max_event_tokens);
            keys.push(KEY_CLS);
            vals.push(VAL_EVT);

            for attr in &ev.attrs {
                if keys.len() >= self.max_event_tokens {
                    break;
                }
                let Some(compiled) = self.keys.get(&attr.key) else {
                    continue;
                };
                if strip_outcomes && compiled.is_outcome {
                    continue;
                }
                // Match Python `cleaned[mk] = mv` overwrite semantics when right-censored
                if marker_key_id == Some(compiled.id) {
                    continue;
                }
                self.encode_compiled_into(
                    compiled,
                    &attr.value,
                    0.0,
                    &mut keys,
                    &mut vals,
                    None,
                    self.max_event_tokens,
                );
            }

            if right_censored && keys.len() < self.max_event_tokens {
                if let Some((mk_id, mv_id)) = self.unsettled_marker {
                    keys.push(mk_id);
                    vals.push(mv_id);
                }
            }

            let (hour, dow, dom) = match (ev.hour, ev.dow, ev.dom) {
                (Some(h), Some(dw), Some(dm)) => (h, dw, dm),
                (h, dw, dm) => {
                    let (uh, udw, udm) = unix_to_utc_calendar(ev.timestamp);
                    (h.unwrap_or(uh), dw.unwrap_or(udw), dm.unwrap_or(udm))
                }
            };
            events.push(TokenizedEvent {
                keys,
                vals,
                rel_time: soft_log_time(timeline.t_eval - ev.timestamp, self.tau_0),
                calendar: calendar_sincos(hour, dow, dom),
            });
        }

        TokenizedEntity {
            profile_keys,
            profile_vals,
            profile_times,
            events,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_log_time_symmetry_and_zero() {
        assert_eq!(soft_log_time(0.0, 8.0), 0.0);
        let pos = soft_log_time(3600.0, 8.0);
        let neg = soft_log_time(-3600.0, 8.0);
        assert_eq!(pos, -neg);
        assert!(pos > 0.0);
    }

    #[test]
    fn text_word_extraction_rules() {
        let words = extract_text_words("pay ref 12345678 abc_defghijklmnop 99", 2);
        // "PAY", "REF" (2 words cap; "12345678" would be dropped anyway)
        assert_eq!(words, vec!["PAY", "REF"]);

        let words2 = extract_text_words("12345 superlongwordhere 999 x", 2);
        assert_eq!(words2, vec!["SUPERLONGWOR", "999"]);
    }

    #[test]
    fn utc_calendar_matches_known_timestamps() {
        // 1970-01-01 00:00:00 UTC -> hour=0, dow=3 (Thu), dom=1
        assert_eq!(unix_to_utc_calendar(0.0), (0, 3, 1));
        // 2026-12-03 15:30:00 UTC -> Thursday (dow=3), dom=3, hour=15
        assert_eq!(unix_to_utc_calendar(1_796_311_800.0), (15, 3, 3));
    }

    #[test]
    fn max_text_words_and_open_obligation_behavior() {
        let mut token_to_id = HashMap::new();
        token_to_id.insert("TXT:ALPHA".into(), 10);
        token_to_id.insert("TXT:BETA".into(), 11);
        token_to_id.insert("TXT:GAMMA".into(), 12);
        token_to_id.insert("CAT:settlement_status=PAID".into(), 13);
        token_to_id.insert("CAT:status=UNSETTLED".into(), 14);
        token_to_id.insert("CAT:event_type=INVOICE".into(), 15);

        let meta = Metadata {
            config: ModelConfig {
                key_vocab_size: 16,
                value_vocab_size: 32,
                d_model: 16,
                n_heads: 2,
                d_ffn: 32,
                n_profile_layers: 1,
                n_event_layers: 1,
                n_history_layers: 1,
                max_profile_tokens: 8,
                max_event_tokens: 10,
                ne_max: 8,
                future_slots: 8,
                calendar_dim: 6,
                rope_theta: 10_000.0,
                rope_log_scale: 8.0,
                layernorm_eps: 1e-5,
            },
            key_names: vec![
                "[PAD]".into(),
                "[CLS]".into(),
                "memo".into(),
                "event_type".into(),
                "settlement_status".into(),
                "status".into(),
            ],
            numerical_keys: vec![],
            text_keys: vec!["memo".into()],
            max_text_words: 3,
            quantiles: HashMap::new(),
            token_to_id,
            temporal_policy: TemporalPolicy {
                outcome_keys: vec!["settlement_status".into()],
                excluded_keys: vec![],
                unsettled_marker: Some(("status".into(), "UNSETTLED".into())),
            },
            stat_names: vec![],
            heads: HashMap::new(),
        };

        let tok = Tokenizer::from_metadata(&meta);
        let tl = EntityTimeline {
            t_eval: 1000.0,
            profile: vec![],
            events: vec![
                // Open obligation: is_obligation=true, settled_at=None -> strips outcome & injects marker
                TimelineEvent {
                    timestamp: 900.0,
                    hour: None,
                    dow: None,
                    dom: None,
                    attrs: vec![
                        EventAttr {
                            key: "event_type".into(),
                            value: AttrValue::Text("INVOICE".into()),
                        },
                        EventAttr {
                            key: "memo".into(),
                            value: AttrValue::Text("alpha beta gamma delta".into()),
                        },
                        EventAttr {
                            key: "settlement_status".into(),
                            value: AttrValue::Text("PAID".into()),
                        },
                    ],
                    settled_at: None,
                    known_at: None,
                    scheduled_future: false,
                    is_obligation: true,
                },
                // Ordinary non-obligation event with settled_at=None -> keeps attrs, no marker
                TimelineEvent {
                    timestamp: 950.0,
                    hour: None,
                    dow: None,
                    dom: None,
                    attrs: vec![
                        EventAttr {
                            key: "event_type".into(),
                            value: AttrValue::Text("INVOICE".into()),
                        },
                        EventAttr {
                            key: "settlement_status".into(),
                            value: AttrValue::Text("PAID".into()),
                        },
                    ],
                    settled_at: None,
                    known_at: None,
                    scheduled_future: false,
                    is_obligation: false,
                },
            ],
            stats: StatsInput::default(),
        };

        let enc = tok.tokenize(&tl);
        assert_eq!(enc.events.len(), 2);
        // Event 0: [EVT], INVOICE(15), ALPHA(10), BETA(11), GAMMA(12), UNSETTLED(14) — PAID(13) stripped
        assert_eq!(enc.events[0].vals, vec![VAL_EVT, 15, 10, 11, 12, 14]);
        // Event 1: [EVT], INVOICE(15), PAID(13) — no UNSETTLED(14)
        assert_eq!(enc.events[1].vals, vec![VAL_EVT, 15, 13]);
    }
}
