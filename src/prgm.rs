use std::collections::HashMap;
use std::fs;
use std::path::Path;

const PRGM_MAGIC: &[u8; 4] = b"PRGM";
const PRGM_VERSION: u32 = 2;

#[derive(Debug, Clone)]
pub enum MatStorage {
    Fp32(Vec<f32>),
    Int8 { scales: Vec<f32>, data: Vec<i8> },
}

#[derive(Debug, Clone)]
pub struct Mat2D {
    pub rows: usize,
    pub cols: usize,
    pub storage: MatStorage,
}

impl Mat2D {
    pub fn is_int8(&self) -> bool {
        matches!(self.storage, MatStorage::Int8 { .. })
    }

    /// Decode row `row` into `out` (length == `self.cols`).
    /// Row 0 is reserved for `[PAD]` and always returns zeros.
    #[inline]
    pub fn row_to_f32(&self, row: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.cols);
        if row == 0 || row >= self.rows {
            out.fill(0.0);
            return;
        }
        let offset = row * self.cols;
        match &self.storage {
            MatStorage::Fp32(data) => {
                out.copy_from_slice(&data[offset..offset + self.cols]);
            }
            MatStorage::Int8 { scales, data } => {
                let s = scales[row];
                let src = &data[offset..offset + self.cols];
                for (dst, &q) in out.iter_mut().zip(src.iter()) {
                    *dst = (q as f32) * s;
                }
            }
        }
    }

    /// Accumulate row `row` into `out` (`out[c] += W[row, c]`).
    /// Row 0 is `[PAD]` (no-op).
    #[inline]
    pub fn add_row_to_f32(&self, row: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.cols);
        if row == 0 || row >= self.rows {
            return;
        }
        let offset = row * self.cols;
        match &self.storage {
            MatStorage::Fp32(data) => {
                let src = &data[offset..offset + self.cols];
                for (dst, &v) in out.iter_mut().zip(src.iter()) {
                    *dst += v;
                }
            }
            MatStorage::Int8 { scales, data } => {
                let s = scales[row];
                let src = &data[offset..offset + self.cols];
                for (dst, &q) in out.iter_mut().zip(src.iter()) {
                    *dst += (q as f32) * s;
                }
            }
        }
    }

    /// Compute `out = W * x + bias` where `x` has length `self.cols` and `out`/`bias` have length `self.rows`.
    #[inline]
    pub fn linear_row(&self, x: &[f32], bias: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(bias.len(), self.rows);
        debug_assert_eq!(out.len(), self.rows);
        let cols = self.cols;
        match &self.storage {
            MatStorage::Fp32(data) => {
                for r in 0..self.rows {
                    let row = &data[r * cols..(r + 1) * cols];
                    out[r] = bias[r] + dot_f32_simd(row, x);
                }
            }
            MatStorage::Int8 { scales, data } => {
                for r in 0..self.rows {
                    let row = &data[r * cols..(r + 1) * cols];
                    out[r] = bias[r] + scales[r] * dot_i8_f32_simd(row, x);
                }
            }
        }
    }

    /// Weight-stationary batched linear projection: computes `Y[s] = W * X[s] + bias`
    /// for `s in 0..seq_len` (row-major `x[seq_len * cols]` -> `out[seq_len * rows]`).
    /// Keeps each weight row hot in L1/registers across 4 tokens at a time and uses
    /// 8-lane associative-free SIMD accumulators (portable to SSE2/AVX2/NEON/VSX).
    pub fn linear_batch(
        &self,
        x: &[f32],
        seq_len: usize,
        bias: &[f32],
        out: &mut [f32],
        out_stride: usize,
    ) {
        let cols = self.cols;
        let rows = self.rows;
        debug_assert!(x.len() >= seq_len * cols);
        debug_assert_eq!(bias.len(), rows);
        debug_assert!(out_stride >= rows);
        debug_assert!(out.len() >= seq_len * out_stride);

        match &self.storage {
            MatStorage::Fp32(data) => {
                for r in 0..rows {
                    let row = &data[r * cols..(r + 1) * cols];
                    let b = bias[r];
                    let mut s = 0;
                    while s + 4 <= seq_len {
                        let (a0, a1, a2, a3) = dot4_f32_simd(
                            row,
                            &x[s * cols..(s + 1) * cols],
                            &x[(s + 1) * cols..(s + 2) * cols],
                            &x[(s + 2) * cols..(s + 3) * cols],
                            &x[(s + 3) * cols..(s + 4) * cols],
                        );
                        out[s * out_stride + r] = b + a0;
                        out[(s + 1) * out_stride + r] = b + a1;
                        out[(s + 2) * out_stride + r] = b + a2;
                        out[(s + 3) * out_stride + r] = b + a3;
                        s += 4;
                    }
                    while s < seq_len {
                        out[s * out_stride + r] = b + dot_f32_simd(row, &x[s * cols..(s + 1) * cols]);
                        s += 1;
                    }
                }
            }
            MatStorage::Int8 { scales, data } => {
                for r in 0..rows {
                    let row = &data[r * cols..(r + 1) * cols];
                    let scale = scales[r];
                    let b = bias[r];
                    let mut s = 0;
                    while s + 4 <= seq_len {
                        let (a0, a1, a2, a3) = dot4_i8_f32_simd(
                            row,
                            &x[s * cols..(s + 1) * cols],
                            &x[(s + 1) * cols..(s + 2) * cols],
                            &x[(s + 2) * cols..(s + 3) * cols],
                            &x[(s + 3) * cols..(s + 4) * cols],
                        );
                        out[s * out_stride + r] = b + scale * a0;
                        out[(s + 1) * out_stride + r] = b + scale * a1;
                        out[(s + 2) * out_stride + r] = b + scale * a2;
                        out[(s + 3) * out_stride + r] = b + scale * a3;
                        s += 4;
                    }
                    while s < seq_len {
                        out[s * out_stride + r] =
                            b + scale * dot_i8_f32_simd(row, &x[s * cols..(s + 1) * cols]);
                        s += 1;
                    }
                }
            }
        }
    }
}

#[inline]
fn dot_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let ac = a.chunks_exact(8);
    let bc = b.chunks_exact(8);
    let ar = ac.remainder();
    let br = bc.remainder();
    for (x, y) in ac.zip(bc) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&x, &y) in ar.iter().zip(br.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn dot_i8_f32_simd(q: &[i8], x: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let qc = q.chunks_exact(8);
    let xc = x.chunks_exact(8);
    let qr = qc.remainder();
    let xr = xc.remainder();
    for (qv, xv) in qc.zip(xc) {
        for k in 0..8 {
            acc[k] += (qv[k] as f32) * xv[k];
        }
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&qv, &xv) in qr.iter().zip(xr.iter()) {
        sum += (qv as f32) * xv;
    }
    sum
}

#[inline]
fn dot4_f32_simd(w: &[f32], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> (f32, f32, f32, f32) {
    let mut a0 = [0.0f32; 8];
    let mut a1 = [0.0f32; 8];
    let mut a2 = [0.0f32; 8];
    let mut a3 = [0.0f32; 8];
    let chunks = w.len() / 8;
    for blk in 0..chunks {
        let base = blk * 8;
        let wb = &w[base..base + 8];
        let b0 = &x0[base..base + 8];
        let b1 = &x1[base..base + 8];
        let b2 = &x2[base..base + 8];
        let b3 = &x3[base..base + 8];
        for k in 0..8 {
            let wv = wb[k];
            a0[k] += wv * b0[k];
            a1[k] += wv * b1[k];
            a2[k] += wv * b2[k];
            a3[k] += wv * b3[k];
        }
    }
    let mut s0 = ((a0[0] + a0[1]) + (a0[2] + a0[3])) + ((a0[4] + a0[5]) + (a0[6] + a0[7]));
    let mut s1 = ((a1[0] + a1[1]) + (a1[2] + a1[3])) + ((a1[4] + a1[5]) + (a1[6] + a1[7]));
    let mut s2 = ((a2[0] + a2[1]) + (a2[2] + a2[3])) + ((a2[4] + a2[5]) + (a2[6] + a2[7]));
    let mut s3 = ((a3[0] + a3[1]) + (a3[2] + a3[3])) + ((a3[4] + a3[5]) + (a3[6] + a3[7]));
    for i in (chunks * 8)..w.len() {
        let wv = w[i];
        s0 += wv * x0[i];
        s1 += wv * x1[i];
        s2 += wv * x2[i];
        s3 += wv * x3[i];
    }
    (s0, s1, s2, s3)
}

#[inline]
fn dot4_i8_f32_simd(q: &[i8], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> (f32, f32, f32, f32) {
    let mut a0 = [0.0f32; 8];
    let mut a1 = [0.0f32; 8];
    let mut a2 = [0.0f32; 8];
    let mut a3 = [0.0f32; 8];
    let chunks = q.len() / 8;
    for blk in 0..chunks {
        let base = blk * 8;
        let qb = &q[base..base + 8];
        let b0 = &x0[base..base + 8];
        let b1 = &x1[base..base + 8];
        let b2 = &x2[base..base + 8];
        let b3 = &x3[base..base + 8];
        for k in 0..8 {
            let wv = qb[k] as f32;
            a0[k] += wv * b0[k];
            a1[k] += wv * b1[k];
            a2[k] += wv * b2[k];
            a3[k] += wv * b3[k];
        }
    }
    let mut s0 = ((a0[0] + a0[1]) + (a0[2] + a0[3])) + ((a0[4] + a0[5]) + (a0[6] + a0[7]));
    let mut s1 = ((a1[0] + a1[1]) + (a1[2] + a1[3])) + ((a1[4] + a1[5]) + (a1[6] + a1[7]));
    let mut s2 = ((a2[0] + a2[1]) + (a2[2] + a2[3])) + ((a2[4] + a2[5]) + (a2[6] + a2[7]));
    let mut s3 = ((a3[0] + a3[1]) + (a3[2] + a3[3])) + ((a3[4] + a3[5]) + (a3[6] + a3[7]));
    for i in (chunks * 8)..q.len() {
        let wv = q[i] as f32;
        s0 += wv * x0[i];
        s1 += wv * x1[i];
        s2 += wv * x2[i];
        s3 += wv * x3[i];
    }
    (s0, s1, s2, s3)
}

#[derive(Debug, Clone)]
pub enum TensorData {
    Vec1D(Vec<f32>),
    Mat2D(Mat2D),
}

pub struct PrgmBundle {
    pub tensors: HashMap<String, TensorData>,
}

struct LeReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> LeReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "PRGM offset overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!(
                "unexpected EOF in PRGM bundle at byte {} (needed {n} bytes, len {})",
                self.pos,
                self.buf.len()
            ));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn read_u16_le(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32_le(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec_le(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| "f32 tensor size overflow".to_string())?;
        let raw = self.take(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn read_i8_vec(&mut self, count: usize) -> Result<Vec<i8>, String> {
        let raw = self.take(count)?;
        Ok(raw.iter().map(|&b| b as i8).collect())
    }
}

impl PrgmBundle {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read PRGM bundle '{}': {e}", path.as_ref().display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = LeReader::new(bytes);
        let magic = r.take(4)?;
        if magic != PRGM_MAGIC {
            return Err(format!("invalid PRGM magic: {:?}", magic));
        }
        let version = r.read_u32_le()?;
        if version != PRGM_VERSION {
            return Err(format!(
                "unsupported PRGM version {version} (expected {PRGM_VERSION})"
            ));
        }
        let num_tensors = r.read_u32_le()? as usize;
        if num_tensors == 0 || num_tensors > 4096 {
            return Err(format!("invalid PRGM num_tensors={num_tensors}"));
        }

        let mut tensors = HashMap::with_capacity(num_tensors);
        for idx in 0..num_tensors {
            let name_len = r.read_u16_le()? as usize;
            let dtype = r.read_u8()?;
            let ndim = r.read_u32_le()? as usize;
            if ndim != 1 && ndim != 2 {
                return Err(format!("tensor #{idx} has unsupported ndim={ndim}"));
            }
            let name_bytes = r.take(name_len)?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|e| format!("tensor #{idx} invalid UTF-8 name: {e}"))?
                .to_string();

            let mut dims = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                dims.push(r.read_u32_le()? as usize);
            }

            let data = match (dtype, ndim) {
                (0, 1) => {
                    let vals = r.read_f32_vec_le(dims[0])?;
                    TensorData::Vec1D(vals)
                }
                (0, 2) => {
                    let numel = dims[0]
                        .checked_mul(dims[1])
                        .ok_or_else(|| format!("tensor '{name}' shape overflow"))?;
                    let vals = r.read_f32_vec_le(numel)?;
                    TensorData::Mat2D(Mat2D {
                        rows: dims[0],
                        cols: dims[1],
                        storage: MatStorage::Fp32(vals),
                    })
                }
                (1, 2) => {
                    let rows = dims[0];
                    let cols = dims[1];
                    let numel = rows
                        .checked_mul(cols)
                        .ok_or_else(|| format!("tensor '{name}' shape overflow"))?;
                    let scales = r.read_f32_vec_le(rows)?;
                    let qdata = r.read_i8_vec(numel)?;
                    TensorData::Mat2D(Mat2D {
                        rows,
                        cols,
                        storage: MatStorage::Int8 {
                            scales,
                            data: qdata,
                        },
                    })
                }
                _ => {
                    return Err(format!(
                        "tensor '{name}' has invalid dtype={dtype} for ndim={ndim}"
                    ));
                }
            };

            if tensors.insert(name.clone(), data).is_some() {
                return Err(format!("duplicate tensor '{name}' in PRGM bundle"));
            }
        }

        if r.pos != bytes.len() {
            return Err(format!(
                "trailing {} bytes after {num_tensors} PRGM tensors",
                bytes.len() - r.pos
            ));
        }

        Ok(Self { tensors })
    }

    pub fn take_vec1d(&mut self, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        match self.tensors.remove(name) {
            Some(TensorData::Vec1D(v)) => {
                if v.len() != expected_len {
                    return Err(format!(
                        "tensor '{name}' len {} != expected {expected_len}",
                        v.len()
                    ));
                }
                Ok(v)
            }
            Some(TensorData::Mat2D(_)) => Err(format!("tensor '{name}' is 2D, expected 1D")),
            None => Err(format!("missing required tensor '{name}' in PRGM bundle")),
        }
    }

    pub fn take_mat2d(
        &mut self,
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Mat2D, String> {
        match self.tensors.remove(name) {
            Some(TensorData::Mat2D(m)) => {
                if m.rows != expected_rows || m.cols != expected_cols {
                    return Err(format!(
                        "tensor '{name}' shape [{}, {}] != expected [{expected_rows}, {expected_cols}]",
                        m.rows, m.cols
                    ));
                }
                Ok(m)
            }
            Some(TensorData::Vec1D(_)) => Err(format!("tensor '{name}' is 1D, expected 2D")),
            None => Err(format!("missing required tensor '{name}' in PRGM bundle")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_le_fp32_and_int8() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"PRGM");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());

        // Tensor 0: 1D f32
        let n0 = b"bias";
        buf.extend_from_slice(&(n0.len() as u16).to_le_bytes());
        buf.push(0u8);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(n0);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&0.5f32.to_le_bytes());
        buf.extend_from_slice(&(-1.25f32).to_le_bytes());

        // Tensor 1: 2D int8 [2, 3]
        let n1 = b"weight";
        buf.extend_from_slice(&(n1.len() as u16).to_le_bytes());
        buf.push(1u8);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(n1);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0.1f32.to_le_bytes());
        buf.extend_from_slice(&0.2f32.to_le_bytes());
        let q: [i8; 6] = [10, -20, 30, 5, 0, -10];
        for v in q {
            buf.push(v as u8);
        }

        let mut bundle = PrgmBundle::from_bytes(&buf).unwrap();
        let bias = bundle.take_vec1d("bias", 2).unwrap();
        let w = bundle.take_mat2d("weight", 2, 3).unwrap();
        let mut y = [0.0f32; 2];
        w.linear_row(&[1.0, 2.0, 3.0], &bias, &mut y);
        // row 0: 0.5 + 0.1 * (10 - 40 + 90) = 6.5
        // row 1: -1.25 + 0.2 * (5 + 0 - 30) = -6.25
        assert!((y[0] - 6.5).abs() < 1e-5);
        assert!((y[1] - (-6.25)).abs() < 1e-5);
    }
}
