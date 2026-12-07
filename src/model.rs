use crate::prgm::{Mat2D, PrgmBundle};
use crate::tokenizer::{
    EntityTimeline, Metadata, TokenizedEntity, TokenizedEvent, Tokenizer, KEY_PAD,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Exact Abramowitz & Stegun Formula 7.1.26 erf in `f64` (§8.1 item 3).
#[inline]
pub fn exact_erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Exact erf-based GELU matching PyTorch `nn.GELU(approximate='none')` to < 1.5e-7.
#[inline]
pub fn exact_gelu(x: f32) -> f32 {
    let xf = x as f64;
    let cdf = 0.5 * (1.0 + exact_erf_f64(xf * std::f64::consts::FRAC_1_SQRT_2));
    (xf * cdf) as f32
}

#[derive(Debug, Clone)]
struct LayerNormWeights {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNormWeights {
    fn load(bundle: &mut PrgmBundle, prefix: &str, dim: usize) -> Result<Self, String> {
        let weight = bundle.take_vec1d(&format!("{prefix}.weight"), dim)?;
        let bias = bundle.take_vec1d(&format!("{prefix}.bias"), dim)?;
        Ok(Self { weight, bias })
    }

    #[inline]
    fn apply(&self, x: &[f32], out: &mut [f32], eps: f32) {
        let n = x.len();
        debug_assert_eq!(n, self.weight.len());
        debug_assert_eq!(n, out.len());
        let inv_n = 1.0 / (n as f64);
        let mut mean = 0.0f64;
        for &v in x {
            mean += v as f64;
        }
        mean *= inv_n;

        let mut var = 0.0f64;
        for &v in x {
            let d = (v as f64) - mean;
            var += d * d;
        }
        var *= inv_n;

        let inv_std = (1.0 / (var + (eps as f64)).sqrt()) as f32;
        let mean_f32 = mean as f32;
        for i in 0..n {
            out[i] = ((x[i] - mean_f32) * inv_std) * self.weight[i] + self.bias[i];
        }
    }

    #[inline]
    fn apply_in_place(&self, x: &mut [f32], eps: f32) {
        let n = x.len();
        let inv_n = 1.0 / (n as f64);
        let mut mean = 0.0f64;
        for &v in x.iter() {
            mean += v as f64;
        }
        mean *= inv_n;

        let mut var = 0.0f64;
        for &v in x.iter() {
            let d = (v as f64) - mean;
            var += d * d;
        }
        var *= inv_n;

        let inv_std = (1.0 / (var + (eps as f64)).sqrt()) as f32;
        let mean_f32 = mean as f32;
        for i in 0..n {
            x[i] = ((x[i] - mean_f32) * inv_std) * self.weight[i] + self.bias[i];
        }
    }
}

struct TransformerBlock {
    norm1: LayerNormWeights,
    qkv_w: Mat2D,
    qkv_b: Vec<f32>,
    out_w: Mat2D,
    out_b: Vec<f32>,
    norm2: LayerNormWeights,
    ffn1_w: Mat2D,
    ffn1_b: Vec<f32>,
    ffn2_w: Mat2D,
    ffn2_b: Vec<f32>,
}

impl TransformerBlock {
    fn load(
        bundle: &mut PrgmBundle,
        prefix: &str,
        d_model: usize,
        d_ffn: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            norm1: LayerNormWeights::load(bundle, &format!("{prefix}.norm1"), d_model)?,
            qkv_w: bundle.take_mat2d(&format!("{prefix}.qkv.weight"), 3 * d_model, d_model)?,
            qkv_b: bundle.take_vec1d(&format!("{prefix}.qkv.bias"), 3 * d_model)?,
            out_w: bundle.take_mat2d(&format!("{prefix}.out_proj.weight"), d_model, d_model)?,
            out_b: bundle.take_vec1d(&format!("{prefix}.out_proj.bias"), d_model)?,
            norm2: LayerNormWeights::load(bundle, &format!("{prefix}.norm2"), d_model)?,
            ffn1_w: bundle.take_mat2d(&format!("{prefix}.ffn.0.weight"), d_ffn, d_model)?,
            ffn1_b: bundle.take_vec1d(&format!("{prefix}.ffn.0.bias"), d_ffn)?,
            ffn2_w: bundle.take_mat2d(&format!("{prefix}.ffn.2.weight"), d_model, d_ffn)?,
            ffn2_b: bundle.take_vec1d(&format!("{prefix}.ffn.2.bias"), d_model)?,
        })
    }

    fn forward(
        &self,
        x: &mut [f32],
        seq_len: usize,
        d_model: usize,
        n_heads: usize,
        d_ffn: usize,
        eps: f32,
        use_rope: bool,
        ws: &mut InferWorkspace,
    ) {
        let d_head = d_model / n_heads;
        let half = d_head / 2;
        let attn_scale = 1.0 / (d_head as f32).sqrt();

        // 1. Pre-LN + weight-stationary batched QKV projection + optional precomputed Continuous RoPE
        for s in 0..seq_len {
            let x_s = &x[s * d_model..(s + 1) * d_model];
            self.norm1
                .apply(x_s, &mut ws.normed[s * d_model..(s + 1) * d_model], eps);
        }
        self.qkv_w.linear_batch(
            &ws.normed[..seq_len * d_model],
            seq_len,
            &self.qkv_b,
            &mut ws.qkv_tmp[..seq_len * 3 * d_model],
            3 * d_model,
        );
        for s in 0..seq_len {
            let src = &ws.qkv_tmp[s * 3 * d_model..(s + 1) * 3 * d_model];
            let q_dst = &mut ws.q[s * d_model..(s + 1) * d_model];
            let k_dst = &mut ws.k[s * d_model..(s + 1) * d_model];
            let v_dst = &mut ws.v[s * d_model..(s + 1) * d_model];
            q_dst.copy_from_slice(&src[0..d_model]);
            k_dst.copy_from_slice(&src[d_model..2 * d_model]);
            v_dst.copy_from_slice(&src[2 * d_model..3 * d_model]);

            if use_rope {
                let cos_row = &ws.rope_cos[s * half..(s + 1) * half];
                let sin_row = &ws.rope_sin[s * half..(s + 1) * half];
                for m in 0..half {
                    let cos_p = cos_row[m];
                    let sin_p = sin_row[m];
                    for h in 0..n_heads {
                        let idx = h * d_head + 2 * m;
                        let q0 = q_dst[idx];
                        let q1 = q_dst[idx + 1];
                        q_dst[idx] = q0 * cos_p - q1 * sin_p;
                        q_dst[idx + 1] = q0 * sin_p + q1 * cos_p;

                        let k0 = k_dst[idx];
                        let k1 = k_dst[idx + 1];
                        k_dst[idx] = k0 * cos_p - k1 * sin_p;
                        k_dst[idx + 1] = k0 * sin_p + k1 * cos_p;
                    }
                }
            }
        }

        // 2. Bidirectional multi-head scaled dot-product attention over exact 0..seq_len
        for s in 0..seq_len {
            let attn_row = &mut ws.attn_out[s * d_model..(s + 1) * d_model];
            attn_row.fill(0.0);

            for h in 0..n_heads {
                let h_off = h * d_head;
                let q_vec = &ws.q[s * d_model + h_off..s * d_model + h_off + d_head];

                let mut max_score = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let k_vec = &ws.k[t * d_model + h_off..t * d_model + h_off + d_head];
                    let mut dot = 0.0f32;
                    for d in 0..d_head {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let sc = dot * attn_scale;
                    ws.scores[t] = sc;
                    if sc > max_score {
                        max_score = sc;
                    }
                }

                let mut sum_exp = 0.0f32;
                for t in 0..seq_len {
                    let e = (ws.scores[t] - max_score).exp();
                    ws.scores[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp;

                let out_h = &mut attn_row[h_off..h_off + d_head];
                for t in 0..seq_len {
                    let w = ws.scores[t] * inv_sum;
                    let v_vec = &ws.v[t * d_model + h_off..t * d_model + h_off + d_head];
                    for d in 0..d_head {
                        out_h[d] += w * v_vec[d];
                    }
                }
            }
        }

        self.out_w.linear_batch(
            &ws.attn_out[..seq_len * d_model],
            seq_len,
            &self.out_b,
            &mut ws.proj_out[..seq_len * d_model],
            d_model,
        );
        for i in 0..seq_len * d_model {
            x[i] += ws.proj_out[i];
        }

        // 3. Pre-LN + weight-stationary batched FFN (exact erf GELU) + residual
        for s in 0..seq_len {
            let x_s = &x[s * d_model..(s + 1) * d_model];
            self.norm2
                .apply(x_s, &mut ws.normed[s * d_model..(s + 1) * d_model], eps);
        }
        self.ffn1_w.linear_batch(
            &ws.normed[..seq_len * d_model],
            seq_len,
            &self.ffn1_b,
            &mut ws.ffn_hid[..seq_len * d_ffn],
            d_ffn,
        );
        for v in &mut ws.ffn_hid[..seq_len * d_ffn] {
            *v = exact_gelu(*v);
        }
        self.ffn2_w.linear_batch(
            &ws.ffn_hid[..seq_len * d_ffn],
            seq_len,
            &self.ffn2_b,
            &mut ws.proj_out[..seq_len * d_model],
            d_model,
        );
        for i in 0..seq_len * d_model {
            x[i] += ws.proj_out[i];
        }
    }
}

/// Reusable flat inference scratch workspace (~220 KB for default Mini-PRAGMA geometry).
/// Keep one per worker thread or batch runner for zero heap allocations per inference.
pub struct InferWorkspace {
    xa: Vec<f32>,
    evt_buf: Vec<f32>,
    hist: Vec<f32>,
    hist_pos: Vec<f32>,
    cal_hid: Vec<f32>,
    cal_out: Vec<f32>,
    mean_evt: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    normed: Vec<f32>,
    qkv_tmp: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    scores: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    ffn_hid: Vec<f32>,
}

impl InferWorkspace {
    fn new(max_prof: usize, max_evt: usize, ne_max: usize, d_model: usize, n_heads: usize, d_ffn: usize) -> Self {
        let max_seq = max_prof.max(max_evt).max(1 + ne_max);
        let half = (d_model / n_heads) / 2;
        Self {
            xa: vec![0.0; max_prof * d_model],
            evt_buf: vec![0.0; max_evt * d_model],
            hist: vec![0.0; (1 + ne_max) * d_model],
            hist_pos: Vec::with_capacity(1 + ne_max),
            cal_hid: vec![0.0; d_model],
            cal_out: vec![0.0; d_model],
            mean_evt: vec![0.0; d_model],
            rope_cos: vec![0.0; max_seq * half],
            rope_sin: vec![0.0; max_seq * half],
            normed: vec![0.0; max_seq * d_model],
            qkv_tmp: vec![0.0; max_seq * 3 * d_model],
            q: vec![0.0; max_seq * d_model],
            k: vec![0.0; max_seq * d_model],
            v: vec![0.0; max_seq * d_model],
            scores: vec![0.0; max_seq],
            attn_out: vec![0.0; max_seq * d_model],
            proj_out: vec![0.0; max_seq * d_model],
            ffn_hid: vec![0.0; max_seq * d_ffn],
        }
    }

    fn ensure(&mut self, s_prof: usize, s_evt_max: usize, s_hist: usize, d_model: usize, half: usize, d_ffn: usize) {
        let max_seq = s_prof.max(s_evt_max).max(s_hist);
        if self.xa.len() < s_prof * d_model {
            self.xa.resize(s_prof * d_model, 0.0);
        }
        if self.evt_buf.len() < s_evt_max * d_model {
            self.evt_buf.resize(s_evt_max * d_model, 0.0);
        }
        if self.hist.len() < s_hist * d_model {
            self.hist.resize(s_hist * d_model, 0.0);
        }
        if self.normed.len() < max_seq * d_model {
            self.normed.resize(max_seq * d_model, 0.0);
            self.attn_out.resize(max_seq * d_model, 0.0);
            self.proj_out.resize(max_seq * d_model, 0.0);
        }
        if self.qkv_tmp.len() < max_seq * 3 * d_model {
            self.qkv_tmp.resize(max_seq * 3 * d_model, 0.0);
        }
        if self.q.len() < max_seq * d_model {
            self.q.resize(max_seq * d_model, 0.0);
            self.k.resize(max_seq * d_model, 0.0);
            self.v.resize(max_seq * d_model, 0.0);
        }
        if self.scores.len() < max_seq {
            self.scores.resize(max_seq, 0.0);
        }
        if self.rope_cos.len() < max_seq * half {
            self.rope_cos.resize(max_seq * half, 0.0);
            self.rope_sin.resize(max_seq * half, 0.0);
        }
        if self.ffn_hid.len() < max_seq * d_ffn {
            self.ffn_hid.resize(max_seq * d_ffn, 0.0);
        }
    }

    /// Precompute RoPE `(cos, sin)` once for a sequence so stacked layers reuse it.
    #[inline]
    fn fill_rope(&mut self, positions: &[f32], inv_freq: &[f32]) {
        let half = inv_freq.len();
        for (s, &p) in positions.iter().enumerate() {
            let cos_row = &mut self.rope_cos[s * half..(s + 1) * half];
            let sin_row = &mut self.rope_sin[s * half..(s + 1) * half];
            if p == 0.0 {
                cos_row.fill(1.0);
                sin_row.fill(0.0);
            } else {
                let pf = p as f64;
                for m in 0..half {
                    let (sv, cv) = (pf * (inv_freq[m] as f64)).sin_cos();
                    sin_row[m] = sv as f32;
                    cos_row[m] = cv as f32;
                }
            }
        }
    }
}

struct CalendarMlp {
    w1: Mat2D,
    b1: Vec<f32>,
    w2: Mat2D,
    b2: Vec<f32>,
}

impl CalendarMlp {
    fn load(bundle: &mut PrgmBundle, cal_dim: usize, d_model: usize) -> Result<Self, String> {
        Ok(Self {
            w1: bundle.take_mat2d("calendar_mlp.net.0.weight", d_model, cal_dim)?,
            b1: bundle.take_vec1d("calendar_mlp.net.0.bias", d_model)?,
            w2: bundle.take_mat2d("calendar_mlp.net.2.weight", d_model, d_model)?,
            b2: bundle.take_vec1d("calendar_mlp.net.2.bias", d_model)?,
        })
    }

    fn add_to(&self, cal: &[f32], dst: &mut [f32], hid: &mut [f32], out: &mut [f32]) {
        self.w1.linear_row(cal, &self.b1, hid);
        for v in hid.iter_mut() {
            *v = exact_gelu(*v);
        }
        self.w2.linear_row(hid, &self.b2, out);
        for (d, &v) in dst.iter_mut().zip(out.iter()) {
            *d += v;
        }
    }
}

/// Pre-tokenized padded tensor input (matches Python `(ka, va, ta, ke, ve, te, ce, n_obs)` for §9.4 parity).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreTokenizedInput {
    pub ka: Vec<u16>,
    pub va: Vec<u16>,
    pub ta: Vec<f32>,
    pub ke: Vec<Vec<u16>>,
    pub ve: Vec<Vec<u16>>,
    pub te: Vec<f32>,
    pub ce: Vec<[f32; 6]>,
    pub n_obs: usize,
    #[serde(default)]
    pub stats: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreOutput {
    pub scores: BTreeMap<String, f64>,
    pub embedding: Vec<f32>,
    pub n_events: usize,
}

/// Immutable, thread-safe Mini-PRAGMA v2 inference engine.
/// Share across threads via `Arc<PragmaEngine>` with zero locks; every call allocates only tiny per-call scratch buffers.
pub struct PragmaEngine {
    metadata: Metadata,
    tokenizer: Tokenizer,
    weight_dtype: &'static str,
    key_emb: Mat2D,
    val_emb: Mat2D,
    emb_norm: LayerNormWeights,
    profile_layers: Vec<TransformerBlock>,
    profile_norm: LayerNormWeights,
    event_layers: Vec<TransformerBlock>,
    event_norm: LayerNormWeights,
    calendar_mlp: CalendarMlp,
    history_layers: Vec<TransformerBlock>,
    history_norm: LayerNormWeights,
    inv_freq: Vec<f32>,
}

impl PragmaEngine {
    pub fn load(meta_path: impl AsRef<Path>, weights_path: impl AsRef<Path>) -> Result<Self, String> {
        let metadata = Metadata::from_file(meta_path)?;
        let bundle = PrgmBundle::from_file(weights_path)?;
        Self::from_parts(metadata, bundle)
    }

    pub fn from_parts(metadata: Metadata, mut bundle: PrgmBundle) -> Result<Self, String> {
        metadata.validate()?;
        let c = &metadata.config;
        let d = c.d_model;
        let d_ffn = c.d_ffn;

        let key_emb = bundle.take_mat2d("key_emb.weight", c.key_vocab_size, d)?;
        let val_emb = bundle.take_mat2d("val_emb.weight", c.value_vocab_size, d)?;
        let emb_norm = LayerNormWeights::load(&mut bundle, "emb_norm", d)?;

        let mut profile_layers = Vec::with_capacity(c.n_profile_layers);
        for i in 0..c.n_profile_layers {
            profile_layers.push(TransformerBlock::load(
                &mut bundle,
                &format!("profile_layers.{i}"),
                d,
                d_ffn,
            )?);
        }
        let profile_norm = LayerNormWeights::load(&mut bundle, "profile_norm", d)?;

        let mut event_layers = Vec::with_capacity(c.n_event_layers);
        for i in 0..c.n_event_layers {
            event_layers.push(TransformerBlock::load(
                &mut bundle,
                &format!("event_layers.{i}"),
                d,
                d_ffn,
            )?);
        }
        let event_norm = LayerNormWeights::load(&mut bundle, "event_norm", d)?;
        let calendar_mlp = CalendarMlp::load(&mut bundle, c.calendar_dim, d)?;

        let mut history_layers = Vec::with_capacity(c.n_history_layers);
        for i in 0..c.n_history_layers {
            history_layers.push(TransformerBlock::load(
                &mut bundle,
                &format!("history_layers.{i}"),
                d,
                d_ffn,
            )?);
        }
        let history_norm = LayerNormWeights::load(&mut bundle, "history_norm", d)?;

        if !bundle.tensors.is_empty() {
            let mut extra: Vec<String> = bundle.tensors.keys().cloned().collect();
            extra.sort();
            return Err(format!("unexpected extra tensors in PRGM bundle: {extra:?}"));
        }

        let d_head = d / c.n_heads;
        let half = d_head / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for m in 0..half {
            let exponent = -2.0 * (m as f64) / (d_head as f64);
            inv_freq.push((c.rope_theta as f64).powf(exponent) as f32);
        }

        let weight_dtype = if val_emb.is_int8() { "int8" } else { "fp32" };
        let tokenizer = Tokenizer::from_metadata(&metadata);

        Ok(Self {
            metadata,
            tokenizer,
            weight_dtype,
            key_emb,
            val_emb,
            emb_norm,
            profile_layers,
            profile_norm,
            event_layers,
            event_norm,
            calendar_mlp,
            history_layers,
            history_norm,
            inv_freq,
        })
    }

    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    pub fn weight_dtype(&self) -> &'static str {
        self.weight_dtype
    }

    pub fn head_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.metadata.heads.keys().cloned().collect();
        names.sort();
        names
    }

    /// Convert a padded pre-tokenized sample into compact unpadded form (dropping `[PAD]` slots).
    pub fn compact_pretokenized(&self, input: &PreTokenizedInput) -> Result<TokenizedEntity, String> {
        if input.ka.len() != input.va.len() || input.ka.len() != input.ta.len() {
            return Err("profile ka/va/ta length mismatch".into());
        }
        if input.ka.is_empty() {
            return Err("profile must have at least slot 0 ([CLS]/[USR])".into());
        }

        let mut profile_keys = Vec::with_capacity(input.ka.len());
        let mut profile_vals = Vec::with_capacity(input.va.len());
        let mut profile_times = Vec::with_capacity(input.ta.len());
        for i in 0..input.ka.len() {
            if i == 0 || input.ka[i] != KEY_PAD {
                profile_keys.push(input.ka[i]);
                profile_vals.push(input.va[i]);
                profile_times.push(input.ta[i]);
            }
        }

        let limit = input
            .n_obs
            .min(input.ke.len())
            .min(input.ve.len())
            .min(input.te.len())
            .min(input.ce.len());
        let mut events = Vec::with_capacity(limit);
        for i in 0..limit {
            if input.ke[i].is_empty() || input.ke[i][0] == KEY_PAD {
                continue;
            }
            if input.ke[i].len() != input.ve[i].len() {
                return Err(format!("event {i} ke/ve length mismatch"));
            }
            let mut keys = Vec::with_capacity(input.ke[i].len());
            let mut vals = Vec::with_capacity(input.ve[i].len());
            for j in 0..input.ke[i].len() {
                if j == 0 || input.ke[i][j] != KEY_PAD {
                    keys.push(input.ke[i][j]);
                    vals.push(input.ve[i][j]);
                }
            }
            events.push(TokenizedEvent {
                keys,
                vals,
                rel_time: input.te[i],
                calendar: input.ce[i],
            });
        }

        Ok(TokenizedEntity {
            profile_keys,
            profile_vals,
            profile_times,
            events,
        })
    }

    /// Allocate a reusable flat scratch workspace sized for this engine's geometry.
    pub fn new_workspace(&self) -> InferWorkspace {
        let c = &self.metadata.config;
        InferWorkspace::new(
            c.max_profile_tokens,
            c.max_event_tokens,
            c.ne_max,
            c.d_model,
            c.n_heads,
            c.d_ffn,
        )
    }

    /// Run zero-padding single-entity forward pass into a reusable `InferWorkspace`.
    pub fn embed_tokenized_with(
        &self,
        entity: &TokenizedEntity,
        ws: &mut InferWorkspace,
    ) -> Result<Vec<f32>, String> {
        let c = &self.metadata.config;
        let d = c.d_model;
        let n_heads = c.n_heads;
        let d_ffn = c.d_ffn;
        let eps = c.layernorm_eps;
        let half = self.inv_freq.len();

        let s_prof = entity.profile_keys.len();
        if s_prof == 0 {
            return Err("tokenized profile is empty".into());
        }
        let n_evts = entity.events.len().min(c.ne_max);
        ws.ensure(s_prof, c.max_event_tokens, 1 + n_evts, d, half, d_ffn);

        // --- Branch 1: ProfileStateEncoder (use_rope = true) ---
        let mut xa = std::mem::take(&mut ws.xa);
        for s in 0..s_prof {
            let dst = &mut xa[s * d..(s + 1) * d];
            self.key_emb.row_to_f32(entity.profile_keys[s] as usize, dst);
            self.val_emb.add_row_to_f32(entity.profile_vals[s] as usize, dst);
            self.emb_norm.apply_in_place(dst, eps);
        }
        ws.fill_rope(&entity.profile_times[..s_prof], &self.inv_freq);
        for layer in &self.profile_layers {
            layer.forward(&mut xa[..s_prof * d], s_prof, d, n_heads, d_ffn, eps, true, ws);
        }
        let mut hist = std::mem::take(&mut ws.hist);
        self.profile_norm.apply(&xa[0..d], &mut hist[0..d], eps);
        ws.xa = xa;

        // --- Branch 2: EventEncoder (use_rope = false) + CalendarMLP ---
        let mut evt_buf = std::mem::take(&mut ws.evt_buf);
        let mut cal_hid = std::mem::take(&mut ws.cal_hid);
        let mut cal_out = std::mem::take(&mut ws.cal_out);
        ws.hist_pos.clear();
        ws.hist_pos.push(0.0f32);

        let mut active_idx = 0usize;
        for ev in entity.events.iter().take(n_evts) {
            let s_evt = ev.keys.len().min(c.max_event_tokens);
            if s_evt == 0 {
                continue;
            }
            for s in 0..s_evt {
                let dst = &mut evt_buf[s * d..(s + 1) * d];
                self.key_emb.row_to_f32(ev.keys[s] as usize, dst);
                self.val_emb.add_row_to_f32(ev.vals[s] as usize, dst);
                self.emb_norm.apply_in_place(dst, eps);
            }
            for layer in &self.event_layers {
                layer.forward(
                    &mut evt_buf[..s_evt * d],
                    s_evt,
                    d,
                    n_heads,
                    d_ffn,
                    eps,
                    false,
                    ws,
                );
            }
            active_idx += 1;
            let z_dst = &mut hist[active_idx * d..(active_idx + 1) * d];
            self.event_norm.apply(&evt_buf[0..d], z_dst, eps);
            self.calendar_mlp
                .add_to(&ev.calendar, z_dst, &mut cal_hid[..d], &mut cal_out[..d]);
            ws.hist_pos.push(ev.rel_time);
        }
        ws.evt_buf = evt_buf;
        ws.cal_hid = cal_hid;
        ws.cal_out = cal_out;

        // --- Branch 3: HistoryEncoder (use_rope = true; RoPE cos/sin computed once for all layers) ---
        let s_hist = ws.hist_pos.len();
        let hist_pos = std::mem::take(&mut ws.hist_pos);
        ws.fill_rope(&hist_pos, &self.inv_freq);
        ws.hist_pos = hist_pos;
        for layer in &self.history_layers {
            layer.forward(&mut hist[..s_hist * d], s_hist, d, n_heads, d_ffn, eps, true, ws);
        }
        for s in 0..s_hist {
            self.history_norm
                .apply_in_place(&mut hist[s * d..(s + 1) * d], eps);
        }

        // --- §6.1 Multi-Pooling (384-d): [L2(usr) || L2(last_evt) || L2(mean_evt)] ---
        let mut out = vec![0.0f32; 3 * d];
        l2_normalize_into(&hist[0..d], &mut out[0..d]);

        if s_hist > 1 {
            let n_valid = s_hist - 1;
            let last_slice = &hist[n_valid * d..(n_valid + 1) * d];
            l2_normalize_into(last_slice, &mut out[d..2 * d]);

            let mean_evt = &mut ws.mean_evt[..d];
            mean_evt.fill(0.0);
            let inv_n = 1.0 / (n_valid as f32);
            for i in 1..=n_valid {
                let row = &hist[i * d..(i + 1) * d];
                for j in 0..d {
                    mean_evt[j] += row[j];
                }
            }
            for v in mean_evt.iter_mut() {
                *v *= inv_n;
            }
            l2_normalize_into(mean_evt, &mut out[2 * d..3 * d]);
        }

        ws.hist = hist;
        Ok(out)
    }

    /// Run zero-padding single-entity forward pass (allocates a temporary workspace).
    pub fn embed_tokenized(&self, entity: &TokenizedEntity) -> Result<Vec<f32>, String> {
        let mut ws = self.new_workspace();
        self.embed_tokenized_with(entity, &mut ws)
    }

    /// Score all calibrated hybrid linear heads (§6.2).
    pub fn score_heads(&self, embedding: &[f32], stats: &[f64]) -> BTreeMap<String, f64> {
        let mut scores = BTreeMap::new();
        for (name, head) in &self.metadata.heads {
            let mut logit = head.bias;
            for i in 0..head.w_sql.len() {
                let raw = stats.get(i).copied().unwrap_or(0.0);
                let scale = if head.sql_scale[i].abs() > 1e-12 {
                    head.sql_scale[i]
                } else {
                    1.0
                };
                let z = ((raw - head.sql_mean[i]) / scale).clamp(-8.0, 8.0);
                logit += z * head.w_sql[i];
            }
            for (p, w) in embedding.iter().zip(head.w_pragma.iter()) {
                logit += (*p as f64) * (*w);
            }
            let clipped = logit.clamp(-30.0, 30.0);
            let prob = 1.0 / (1.0 + (-clipped).exp());
            scores.insert(name.clone(), prob);
        }
        scores
    }

    pub fn score_pretokenized_with(
        &self,
        input: &PreTokenizedInput,
        ws: &mut InferWorkspace,
    ) -> Result<ScoreOutput, String> {
        let entity = self.compact_pretokenized(input)?;
        let n_events = entity.events.len();
        let embedding = self.embed_tokenized_with(&entity, ws)?;
        let scores = self.score_heads(&embedding, &input.stats);
        Ok(ScoreOutput {
            scores,
            embedding,
            n_events,
        })
    }

    pub fn score_pretokenized(&self, input: &PreTokenizedInput) -> Result<ScoreOutput, String> {
        let mut ws = self.new_workspace();
        self.score_pretokenized_with(input, &mut ws)
    }

    pub fn score_timeline_with(
        &self,
        timeline: &EntityTimeline,
        ws: &mut InferWorkspace,
    ) -> Result<ScoreOutput, String> {
        let entity = self.tokenizer.tokenize(timeline);
        let n_events = entity.events.len();
        let stats = self.tokenizer.resolve_stats(timeline);
        let embedding = self.embed_tokenized_with(&entity, ws)?;
        let scores = self.score_heads(&embedding, &stats);
        Ok(ScoreOutput {
            scores,
            embedding,
            n_events,
        })
    }

    pub fn score_timeline(&self, timeline: &EntityTimeline) -> Result<ScoreOutput, String> {
        let mut ws = self.new_workspace();
        self.score_timeline_with(timeline, &mut ws)
    }
}

#[inline]
fn l2_normalize_into(src: &[f32], dst: &mut [f32]) {
    let mut sq = 0.0f64;
    for &v in src {
        let vf = v as f64;
        sq += vf * vf;
    }
    let norm = sq.sqrt().max(1e-8) as f32;
    let inv = 1.0 / norm;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s * inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prgm::{Mat2D, MatStorage, PrgmBundle, TensorData};
    use crate::tokenizer::{ModelConfig, TemporalPolicy, KEY_CLS, VAL_EVT, VAL_USR};
    use std::collections::HashMap;

    fn make_synthetic_engine() -> PragmaEngine {
        let cfg = ModelConfig {
            key_vocab_size: 16,
            value_vocab_size: 32,
            d_model: 16,
            n_heads: 2,
            d_ffn: 32,
            n_profile_layers: 1,
            n_event_layers: 1,
            n_history_layers: 1,
            max_profile_tokens: 8,
            max_event_tokens: 8,
            ne_max: 8,
            future_slots: 2,
            calendar_dim: 6,
            rope_theta: 10_000.0,
            rope_log_scale: 8.0,
            layernorm_eps: 1e-5,
        };
        struct Builder {
            tensors: HashMap<String, TensorData>,
            seed: u64,
        }
        impl Builder {
            fn next_f32(&mut self) -> f32 {
                self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let bits = ((self.seed >> 33) as f32) / (u32::MAX as f32) - 0.5;
                bits * 0.1
            }
            fn add_mat(&mut self, name: &str, r: usize, c: usize, zero_row0: bool) {
                let mut v = vec![0.0f32; r * c];
                for i in 0..r {
                    if zero_row0 && i == 0 {
                        continue;
                    }
                    for j in 0..c {
                        v[i * c + j] = self.next_f32();
                    }
                }
                self.tensors.insert(
                    name.to_string(),
                    TensorData::Mat2D(Mat2D {
                        rows: r,
                        cols: c,
                        storage: MatStorage::Fp32(v),
                    }),
                );
            }
            fn add_vec(&mut self, name: &str, n: usize, val: Option<f32>) {
                let v: Vec<f32> = match val {
                    Some(x) => vec![x; n],
                    None => (0..n).map(|_| self.next_f32()).collect(),
                };
                self.tensors.insert(name.to_string(), TensorData::Vec1D(v));
            }
        }

        let mut b = Builder {
            tensors: HashMap::new(),
            seed: 42,
        };

        b.add_mat("key_emb.weight", 16, 16, true);
        b.add_mat("val_emb.weight", 32, 16, true);
        b.add_vec("emb_norm.weight", 16, Some(1.0));
        b.add_vec("emb_norm.bias", 16, Some(0.0));

        for prefix in ["profile_layers.0", "event_layers.0", "history_layers.0"] {
            b.add_vec(&format!("{prefix}.norm1.weight"), 16, Some(1.0));
            b.add_vec(&format!("{prefix}.norm1.bias"), 16, Some(0.0));
            b.add_mat(&format!("{prefix}.qkv.weight"), 48, 16, false);
            b.add_vec(&format!("{prefix}.qkv.bias"), 48, None);
            b.add_mat(&format!("{prefix}.out_proj.weight"), 16, 16, false);
            b.add_vec(&format!("{prefix}.out_proj.bias"), 16, None);
            b.add_vec(&format!("{prefix}.norm2.weight"), 16, Some(1.0));
            b.add_vec(&format!("{prefix}.norm2.bias"), 16, Some(0.0));
            b.add_mat(&format!("{prefix}.ffn.0.weight"), 32, 16, false);
            b.add_vec(&format!("{prefix}.ffn.0.bias"), 32, None);
            b.add_mat(&format!("{prefix}.ffn.2.weight"), 16, 32, false);
            b.add_vec(&format!("{prefix}.ffn.2.bias"), 16, None);
        }

        for norm in ["profile_norm", "event_norm", "history_norm"] {
            b.add_vec(&format!("{norm}.weight"), 16, Some(1.0));
            b.add_vec(&format!("{norm}.bias"), 16, Some(0.0));
        }

        b.add_mat("calendar_mlp.net.0.weight", 16, 6, false);
        b.add_vec("calendar_mlp.net.0.bias", 16, None);
        b.add_mat("calendar_mlp.net.2.weight", 16, 16, false);
        b.add_vec("calendar_mlp.net.2.bias", 16, None);
        let tensors = b.tensors;

        let meta = Metadata {
            config: cfg,
            key_names: vec!["[PAD]".into(), "[CLS]".into()],
            numerical_keys: vec![],
            text_keys: vec![],
            max_text_words: 2,
            quantiles: HashMap::new(),
            token_to_id: HashMap::new(),
            temporal_policy: TemporalPolicy::default(),
            stat_names: vec![],
            heads: HashMap::new(),
        };

        PragmaEngine::from_parts(meta, PrgmBundle { tensors }).unwrap()
    }

    #[test]
    fn exact_gelu_matches_reference_values() {
        assert!((exact_gelu(0.0) - 0.0).abs() < 1e-7);
        // GELU(1.0) = 0.841344746...
        assert!((exact_gelu(1.0) - 0.8413447).abs() < 1e-6);
        // GELU(-1.0) = -0.158655253...
        assert!((exact_gelu(-1.0) - (-0.15865525)).abs() < 1e-6);
    }

    #[test]
    fn intra_event_permutation_and_padding_invariance() {
        let engine = make_synthetic_engine();

        let base = PreTokenizedInput {
            ka: vec![KEY_CLS, 2, 3, 0, 0],
            va: vec![VAL_USR, 8, 9, 0, 0],
            ta: vec![0.0, 0.0, 12.5, 0.0, 0.0],
            ke: vec![
                vec![KEY_CLS, 4, 5, 6, 0],
                vec![KEY_CLS, 7, 8, 0, 0],
                vec![0, 0, 0, 0, 0],
            ],
            ve: vec![
                vec![VAL_EVT, 10, 11, 12, 0],
                vec![VAL_EVT, 13, 14, 0, 0],
                vec![0, 0, 0, 0, 0],
            ],
            te: vec![5.0, -2.0, 0.0],
            ce: vec![[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.6, 0.5, 0.4, 0.3, 0.2, 0.1], [0.0; 6]],
            n_obs: 2,
            stats: vec![],
        };

        // Permute attributes inside event 0 (holding slot 0 [EVT] fixed) and drop trailing padding
        let permuted = PreTokenizedInput {
            ka: vec![KEY_CLS, 2, 3],
            va: vec![VAL_USR, 8, 9],
            ta: vec![0.0, 0.0, 12.5],
            ke: vec![vec![KEY_CLS, 6, 4, 5], vec![KEY_CLS, 8, 7]],
            ve: vec![vec![VAL_EVT, 12, 10, 11], vec![VAL_EVT, 14, 13]],
            te: vec![5.0, -2.0],
            ce: vec![[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]],
            n_obs: 2,
            stats: vec![],
        };

        let out_a = engine.score_pretokenized(&base).unwrap();
        let out_b = engine.score_pretokenized(&permuted).unwrap();
        let max_diff = out_a
            .embedding
            .iter()
            .zip(out_b.embedding.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "max_diff={max_diff}");
    }

    #[test]
    fn zero_events_entity_produces_valid_embedding() {
        let engine = make_synthetic_engine();
        let zero_evt = PreTokenizedInput {
            ka: vec![KEY_CLS, 2],
            va: vec![VAL_USR, 8],
            ta: vec![0.0, 0.0],
            ke: vec![],
            ve: vec![],
            te: vec![],
            ce: vec![],
            n_obs: 0,
            stats: vec![],
        };
        let out = engine.score_pretokenized(&zero_evt).unwrap();
        assert_eq!(out.n_events, 0);
        // usr slice normalized (~1.0), last_evt & mean_evt slices are zeros
        let usr_norm: f32 = out.embedding[0..16].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((usr_norm - 1.0).abs() < 1e-5);
        assert!(out.embedding[16..48].iter().all(|&v| v == 0.0));
    }
}
