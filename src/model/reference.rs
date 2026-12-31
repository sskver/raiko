//! The slow, plain version: float activations, one token at a time. GPU kernels are checked against this.

use std::cmp::Ordering;

use anyhow::Result;
use rayon::prelude::*;

use crate::model::*;
use crate::model::gguf::Tensor;
use crate::model::image::{Site, Views, turns};

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    const W: usize = 32;
    let mut acc = [0.0f32; W];
    let (ca, cb) = (a.chunks_exact(W), b.chunks_exact(W));
    let rest: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(a, b)| a * b).sum();
    for (a, b) in ca.zip(cb) {
        for i in 0..W {
            acc[i] = a[i].mul_add(b[i], acc[i]);
        }
    }
    acc.iter().sum::<f32>() + rest
}

fn in_halves(v: &mut [f32]) {
    v.iter_mut().for_each(|v| *v = half::f16::from_f32(*v).to_f32());
}

pub fn inv_rms(x: &[f32], eps: f32) -> f32 {
    1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt()
}

/// Indices of the `k` largest values, largest first; the lower index wins a tie.
pub fn top(v: &[f32], k: usize) -> Vec<usize> {
    let mut id: Vec<usize> = (0..v.len()).collect();
    let by = |&a: &usize, &b: &usize| v[b].partial_cmp(&v[a]).unwrap_or(Ordering::Equal).then(a.cmp(&b));
    if k < id.len() {
        id.select_nth_unstable_by(k, by);
        id.truncate(k);
    }
    id.sort_unstable_by(by);
    id
}

#[derive(Default, Clone)]
struct State {
    // recurrent: [NVH][HS key][HS value], and the convolution's last three inputs [3][NCH]
    s: Vec<f32>,
    hist: Vec<f32>,
    // attention: one row a token (pooled: one a block)
    k: Vec<f32>,
    v: Vec<f32>,
    raw: Vec<f32>,
    pooled: Vec<f32>,
}

/// A head's values as int8 with an f16 scale, and back.
fn rounded(v: &mut [f32]) {
    let most = v.iter().fold(0f32, |m, v| m.max(v.abs()));
    let scale = half::f16::from_f32(most / 127.0).to_f32();
    v.iter_mut().for_each(|v| *v = if scale > 0.0 { (*v / scale).round_ties_even().clamp(-127.0, 127.0) * scale } else { 0.0 });
}

/// Sees every intermediate result a kernel can be compared with: name, layer, values.
pub type Tap<'a> = Box<dyn FnMut(&str, usize, &[f32]) + 'a>;

pub type From<'a> = Box<dyn Fn(usize, usize) -> Vec<f32> + 'a>;

pub struct Reference<'a> {
    m: &'a Model,
    tokens: Vec<usize>,
    places: Vec<Site>,
    /// the images among the tokens
    pub views: Views,
    streams: Vec<f32>,
    layers: Vec<State>,
    ple_hist: Vec<f32>,
    pub tap: Option<Tap<'a>>,
    /// index blocks attention looks at; the model wants KEEP
    pub keep: usize,
    /// keys and values are rounded to int8, as kernels/cells.rs does
    pub small: bool,
    /// the mixers' first and last matrices are taken in 6 bits, as Engine::new packs them with `six`. Those already made, by name
    pub six: Option<std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<Vec<f32>>>>>,
    /// pre-packed 6-bit mixer planes (from `--mixers-file`), used by `mixers()` instead of `through_q6` when present
    pub mixers_file: Option<std::rc::Rc<crate::model::tensors::Tensors>>,
    /// inputs of matrices, and the weights that src/engine/flash.rs packs anew, are rounded to int8 where the GPU does it: what is left of the
    /// difference is not from rounding
    pub rounds: bool,
    /// only these layers are done, for which `from` has to say what they start from
    pub only: Option<Vec<usize>>,
    /// what a layer starts from, by layer and token, instead of what the one before left
    pub from: Option<From<'a>>,
    /// every layer's results are made wrong by about this part of them, to see what small errors grow into
    pub noise: f32,
    random: u32,
}

impl<'a> Reference<'a> {
    pub fn new(m: &'a Model) -> Self {
        let layers = m.layers.iter().map(|kind| match kind {
            Kind::Attention => State::default(),
            Kind::Recurrent => State { s: vec![0.0; NVH * HS * HS], hist: vec![0.0; 3 * NCH], ..State::default() },
        });
        Self { m, tokens: vec![], places: vec![], views: Views::default(), streams: vec![0.0; D], layers: layers.collect(), ple_hist: vec![0.0; 9 * D], tap: None, keep: KEEP, small: false, six: None, mixers_file: None, rounds: false, only: None, from: None, noise: 0.0, random: 1 }
    }

    /// The logits after one more token.
    pub fn step(&mut self, token: usize) -> Result<Vec<f32>> {
        self.views.check(token)?;
        let before = self.tokens.last().copied().zip(self.places.last().copied());
        self.places.push(self.views.place(before, token)?);
        self.tokens.push(token);
        let g = &self.m.gguf;
        for s in self.streams.chunks_exact_mut(N) {
            self.views.embed(self.m, g.tensor("token_embd.weight")?, token, s);
        }
        for l in 0..self.m.layers.len() {
            if self.only.as_ref().is_some_and(|o| !o.contains(&l)) {
                continue;
            }
            if let Some(from) = &self.from {
                self.streams = from(l, self.tokens.len() - 1);
            }
            if l == self.m.ngram_layer {
                self.ngram()?;
            }
            for (half, input, output) in [("attn", "mixer_in", "mixer_out"), ("ffn", "ffn_in", "ffn_out")] {
                let t = |name: &str| self.m.layer(l, &format!("hc_{half}_{name}.weight"));
                let down = self.m.joined(l, &format!("hc_{half}_down_inject.weight"))?;
                let (x, inject) = self.mix(&self.streams, t("norm")?, &down, t("up")?);
                self.see(input, l, &x);
                let mut y = match half {
                    "ffn" => self.experts(l, &x)?,
                    _ if self.m.layers[l] == Kind::Attention => self.attention(l, &x)?,
                    _ => self.recurrent(l, &x)?,
                };
                if self.noise > 0.0 {
                    for y in &mut y {
                        self.random ^= self.random << 13;
                        self.random ^= self.random >> 17;
                        self.random ^= self.random << 5;
                        // evenly spread, with a deviation of 1
                        *y *= 1.0 + self.noise * (self.random as f32 / u32::MAX as f32 - 0.5) * 12f32.sqrt();
                    }
                }
                self.see(output, l, &y);
                for (s, inject) in self.streams.chunks_exact_mut(N).zip(inject) {
                    let k = 2.0 * sigmoid(inject / HC as f32);
                    s.iter_mut().zip(&y).for_each(|(s, y)| *s += y * k);
                }
            }
            if let Some(tap) = &mut self.tap {
                tap("streams", l, &self.streams);
            }
        }
        let (x, _) = self.mix(&self.streams, g.tensor("output_hc_norm.weight")?, &[g.tensor("output_hc_down.weight")?], g.tensor("output_hc_up.weight")?);
        self.see("final", self.m.layers.len(), &x);
        Ok(self.matvec(g.tensor("output.weight")?, &x))
    }

    fn see(&mut self, name: &str, layer: usize, v: &[f32]) {
        if let Some(tap) = &mut self.tap {
            tap(name, layer, v);
        }
    }

    pub fn matvec_rows(&self, t: &Tensor, first: usize, rows: usize, x: &[f32]) -> Vec<f32> {
        let row = |w: &mut Vec<f32>, r: usize| {
            self.m.gguf.row(t, first + r, w);
            dot(w, x)
        };
        (0..rows).into_par_iter().with_min_len(16).map_init(|| vec![0.0; t.ne[0]], row).collect()
    }
    pub fn matvec(&self, t: &Tensor, x: &[f32]) -> Vec<f32> {
        self.matvec_rows(t, 0, t.rows(), x)
    }
    /// The same as the GPU does it with int8 on both sides. `packed`: the weights are used as the file has them.
    fn rounded_rows(&self, t: &Tensor, first: usize, rows: usize, x: &[f32], packed: bool) -> Vec<f32> {
        if !self.rounds {
            return self.matvec_rows(t, first, rows, x);
        }
        let x: Vec<f32> = x.chunks(32).flat_map(|x| {
            let s = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            x.iter().map(move |v| if s > 0.0 { (v / s).round_ties_even() * s } else { 0.0 })
        }).collect();
        if packed {
            return self.matvec_rows(t, first, rows, &x);
        }
        self.packed_rows(t, first, rows, &x)
    }
    fn rounded(&self, t: &Tensor, x: &[f32]) -> Vec<f32> {
        self.rounded_rows(t, 0, t.rows(), x, false)
    }
    /// `rounded`, or what `six` says (from `mixers_file` if given, else `through_q6` on the GGUF's Q8_0).
    fn mixers(&self, t: &Tensor, x: &[f32]) -> Vec<f32> {
        let Some(six) = &self.six else { return self.rounded(t, x) };
        let width = t.ne[0];
        let w = six.lock().unwrap().entry(t.name.clone()).or_insert_with(|| {
            if let Some(file) = &self.mixers_file {
                let (layer, suffix) = t.name.strip_prefix("blk.").and_then(|s| s.split_once('.')).expect("mixer tensor name");
                let (which, first) = match suffix {
                    "attn_qkv_gate.weight" | "attn_qkv.weight" => ("input", 0),
                    "attn_gate.weight" => ("input", NCH),
                    "ssm_out.weight" | "attn_output.weight" => ("output", 0),
                    "attn_q.weight" => ("input", 0),
                    "attn_k.weight" => ("input", NQH * 2 * HD),
                    "attn_v.weight" => ("input", NQH * 2 * HD + NKV * HD),
                    _ => panic!("unexpected mixer tensor {}", t.name),
                };
                let (from, len) = (first * width, t.rows() * width);
                let low = file.bytes(&format!("blk.{layer}.{which}.low"), "U8").expect("mixers low");
                let high = file.bytes(&format!("blk.{layer}.{which}.high"), "U8").expect("mixers high");
                let scale = file.bytes(&format!("blk.{layer}.{which}.scale"), "F16").expect("mixers scale");
                return crate::model::pack::unpack_q6(&low[from / 2..][..len / 2], &high[from / 4..][..len / 4], &scale[from / 16..][..len / 16]).into();
            }
            let mut w = vec![0.0; width * t.rows()];
            w.par_chunks_exact_mut(width).enumerate().for_each(|(r, w)| self.m.gguf.row(t, r, w));
            crate::model::pack::through_q6(&mut w);
            w.into()
        }).clone();
        w.par_chunks_exact(width).map(|w| dot(w, x)).collect()
    }
    /// Only the weights in int8.
    fn packed(&self, t: &Tensor, x: &[f32]) -> Vec<f32> {
        if self.rounds { self.packed_rows(t, 0, t.rows(), x) } else { self.matvec(t, x) }
    }
    fn packed_rows(&self, t: &Tensor, first: usize, rows: usize, x: &[f32]) -> Vec<f32> {
        (0..rows).into_par_iter().map(|r| {
            let mut w = vec![0.0; t.ne[0]];
            self.m.gguf.row(t, first + r, &mut w);
            let [q, s] = crate::model::pack::quantize_q8(&w);
            w.iter_mut().enumerate().for_each(|(i, w)| *w = q[i] as i8 as f32 * half::f16::from_le_bytes([s[i / 32 * 2], s[i / 32 * 2 + 1]]).to_f32());
            dot(&w, x)
        }).collect()
    }
    fn joined(&self, parts: &[&Tensor], x: &[f32]) -> Vec<f32> {
        parts.iter().flat_map(|t| self.packed(t, x)).collect()
    }
    fn values(&self, l: usize, name: &str) -> Result<Vec<f32>> {
        self.floats(self.m.layer(l, name)?)
    }
    fn floats(&self, t: &Tensor) -> Result<Vec<f32>> {
        let mut v = vec![0.0; t.ne[0] * t.rows()];
        v.chunks_exact_mut(t.ne[0]).enumerate().for_each(|(r, v)| self.m.gguf.row(t, r, v));
        Ok(v)
    }

    /// RMS norm with weights, then the rotary embedding on the first NROT values.
    fn norm_rope(&self, x: &mut [f32], w: &[f32], place: Site) {
        let s = inv_rms(x, self.m.eps);
        x.iter_mut().zip(w).for_each(|(x, w)| *x *= s * w);
        let turns: Vec<f32> = turns(place, self.m.rope_base).collect();
        for i in 0..NROT / 2 {
            let (cos, sin) = (turns[i], turns[i + NROT / 2]);
            let (a, b) = (x[i], x[i + NROT / 2]);
            x[i] = a * cos - b * sin;
            x[i + NROT / 2] = a * sin + b * cos;
        }
    }

    /// Hyper-connection read: the streams mixed into one input, and how strongly each stream takes the output.
    pub fn mix(&self, streams: &[f32], norm: &Tensor, down: &[&Tensor], up: &Tensor) -> (Vec<f32>, [f32; HC]) {
        let mut xn = vec![0.0; D];
        self.m.gguf.row(norm, 0, &mut xn);
        for (xn, s) in xn.chunks_exact_mut(N).zip(streams.chunks_exact(N)) {
            let k = inv_rms(s, self.m.eps);
            xn.iter_mut().zip(s).for_each(|(x, s)| *x *= s * k);
        }
        let low = self.joined(down, &xn);
        let mut inject = [0.0; HC];
        if let Some(i) = low.get(LR..LR + HC) {
            inject.copy_from_slice(i);
        }
        let low: Vec<f32> = low[..LR].iter().map(|v| silu(v / HC as f32)).collect();
        let gate = self.packed(up, &low);
        let x = (0..N).map(|i| (0..HC).map(|c| xn[c * N + i] * sigmoid(gate[c * N + i])).sum::<f32>() / HC as f32);
        (x.collect(), inject)
    }

    /// Hashed 2- and 3-gram embeddings, gated into every stream, then a dilated causal convolution.
    fn ngram(&mut self) -> Result<()> {
        let e = self.m.ngram(&self.tokens)?;
        let l = self.m.ngram_layer;
        let key = self.matvec(self.m.layer(l, "ple_key.weight")?, &e);
        let value = self.matvec(self.m.layer(l, "ple_value.weight")?, &e);
        let (nk, nq) = (self.values(l, "ple_norm_key.weight")?, self.values(l, "ple_norm_query.weight")?);
        let (nc, conv) = (self.values(l, "ple_norm_conv.weight")?, self.values(l, "ple_conv1d.weight")?);

        // ple_hist holds the normed values of 9 to 1 tokens ago; the convolution looks 9, 6, 3 and 0 back
        let now = self.ple_hist.len();
        for c in 0..HC {
            let r = c * N..(c + 1) * N;
            let (key, s) = (&key[r.clone()], &self.streams[r.clone()]);
            let (rk, rq) = (inv_rms(key, self.m.eps), inv_rms(s, self.m.eps));
            let sim = (0..N).map(|i| key[i] * rk * nk[c * N + i] * s[i] * rq * nq[c * N + i]).sum::<f32>() / (N as f32).sqrt();
            let gate = sigmoid(sim.abs().max(1e-6).sqrt().copysign(sim));
            let gated: Vec<f32> = value.iter().map(|v| v * gate).collect();
            let rg = inv_rms(&gated, self.m.eps);
            self.ple_hist.extend((0..N).map(|i| gated[i] * rg * nc[c * N + i]));
            self.streams[r].iter_mut().zip(gated).for_each(|(s, g)| *s += g);
        }
        for i in 0..D {
            let sum: f32 = (0..4).map(|k| conv[i * 4 + k] * self.ple_hist[now - (3 - k) * 3 * D + i]).sum();
            self.streams[i] += silu(sum);
        }
        self.ple_hist.drain(..D);
        Ok(())
    }

    /// Gated DeltaNet.
    fn recurrent(&mut self, l: usize, x: &[f32]) -> Result<Vec<f32>> {
        let input: Vec<f32> = self.m.joined(l, "attn_qkv_gate.weight")?.iter().flat_map(|t| self.mixers(t, x)).collect();
        let beta_alpha = self.joined(&self.m.joined(l, "ssm_beta_alpha.weight")?, x);
        let conv = self.values(l, "ssm_conv1d.weight")?;
        let (a, dt, norm) = (self.values(l, "ssm_a")?, self.values(l, "ssm_dt.bias")?, self.values(l, "ssm_norm.weight")?);
        let (beta, alpha) = beta_alpha.split_at(NVH);
        let (input, gate) = input.split_at(NCH);
        let eps = self.m.eps;

        let st = &mut self.layers[l];
        st.hist.extend_from_slice(input);
        let mut qkv: Vec<f32> = (0..NCH).map(|c| silu((0..4).map(|k| conv[c * 4 + k] * st.hist[k * NCH + c]).sum())).collect();
        st.hist.drain(..NCH);
        for h in qkv[..2 * NKH * HS].chunks_exact_mut(HS) {
            let s = 1.0 / (dot(h, h) + 1e-6).sqrt();
            h.iter_mut().for_each(|v| *v *= s);
        }
        let head = |i: usize| &qkv[i * HS..(i + 1) * HS];

        let mut y = vec![0.0; NVH * HS];
        st.s.par_chunks_exact_mut(HS * HS).zip(y.par_chunks_exact_mut(HS)).enumerate().for_each(|(h, (s, y))| {
            let (q, k, v) = (head(h % NKH), head(NKH + h % NKH), head(2 * NKH + h));
            let keep = ((alpha[h] + dt[h]).exp().ln_1p() * a[h]).exp();
            let beta = sigmoid(beta[h]);
            let mut old = [0.0; HS];
            for (s, k) in s.chunks_exact_mut(HS).zip(k) {
                for c in 0..HS {
                    s[c] *= keep;
                    old[c] += s[c] * k;
                }
            }
            for ((s, k), q) in s.chunks_exact_mut(HS).zip(k).zip(q) {
                for c in 0..HS {
                    s[c] += k * (v[c] - old[c]) * beta;
                    y[c] += s[c] * q / (HS as f32).sqrt();
                }
            }
            let r = inv_rms(y, eps);
            for c in 0..HS {
                y[c] *= r * norm[c] * sigmoid(gate[h * HS + c]);
            }
        });
        Ok(self.mixers(self.m.layer(l, "ssm_out.weight")?, &y))
    }

    /// Gated attention over the unfinished block and the best KEEP finished blocks of POOL tokens.
    fn attention(&mut self, l: usize, x: &[f32]) -> Result<Vec<f32>> {
        let pos = self.tokens.len() - 1;
        let place = self.places[pos];
        let mut q = self.mixers(self.m.layer(l, "attn_q.weight")?, x);
        let mut k = self.mixers(self.m.layer(l, "attn_k.weight")?, x);
        let mut v = self.mixers(self.m.layer(l, "attn_v.weight")?, x);
        let (qn, kn) = (self.values(l, "attn_q_norm.weight")?, self.values(l, "attn_k_norm.weight")?);
        q.chunks_exact_mut(2 * HD).for_each(|h| self.norm_rope(&mut h[..HD], &qn, place));
        k.chunks_exact_mut(HD).for_each(|h| self.norm_rope(h, &kn, place));
        if self.small {
            k.chunks_exact_mut(HD).chain(v.chunks_exact_mut(HD)).for_each(rounded);
        }
        let raw = self.matvec(self.m.layer(l, "indexer.k_proj.weight")?, x);

        // the tensor cores take f16
        let rounds = self.rounds;
        if rounds {
            q.chunks_exact_mut(2 * HD).for_each(|h| in_halves(&mut h[..HD]));
            in_halves(&mut k);
            in_halves(&mut v);
        }
        let mut st = std::mem::take(&mut self.layers[l]);
        st.k.extend(k);
        st.v.extend(v);
        st.raw.extend(raw);
        let blocks = (pos + 1) / POOL;
        if (pos + 1).is_multiple_of(POOL) {
            let last = &st.raw[(pos + 1 - POOL) * IXD..];
            let mut mean: Vec<f32> = (0..IXD).map(|i| (0..POOL).map(|j| last[j * IXD + i]).sum::<f32>() / POOL as f32).collect();
            self.norm_rope(&mut mean, &self.values(l, "indexer.k_norm.weight")?, self.places[pos + 1 - POOL]);
            st.pooled.extend(mean);
        }
        let mut keep: Vec<usize> = (0..blocks).collect();
        if blocks > self.keep {
            let mut iq = self.matvec(self.m.layer(l, "indexer.q_proj.weight")?, x);
            let w = self.values(l, "indexer.q_norm.weight")?;
            iq.chunks_exact_mut(IXD).for_each(|h| self.norm_rope(h, &w, place));
            let score = |b: &[f32]| iq.chunks_exact(IXD).map(|q| dot(q, b).max(0.0)).sum();
            keep = top(&st.pooled.chunks_exact(IXD).map(score).collect::<Vec<f32>>(), self.keep);
            keep.sort_unstable();
        }
        let cells: Vec<usize> = keep.iter().flat_map(|b| b * POOL..(b + 1) * POOL).chain(blocks * POOL..pos + 1).collect();

        let mut y = vec![0.0; NQH * HD];
        y.par_chunks_exact_mut(HD).zip(q.par_chunks_exact(2 * HD)).enumerate().for_each(|(h, (y, q))| {
            let (q, gate) = q.split_at(HD);
            let at = |c: usize| (c * NKV + h * NKV / NQH) * HD;
            let mut w: Vec<f32> = cells.iter().map(|&c| dot(q, &st.k[at(c)..at(c) + HD]) / (HD as f32).sqrt()).collect();
            let max = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            w.iter_mut().for_each(|w| *w = (*w - max).exp());
            let sum: f32 = w.iter().sum();
            if rounds {
                in_halves(&mut w);
            }
            for (&c, w) in cells.iter().zip(&w) {
                y.iter_mut().zip(&st.v[at(c)..]).for_each(|(y, v)| *y += w / sum * v);
            }
            y.iter_mut().zip(gate).for_each(|(y, g)| *y *= sigmoid(*g));
        });
        self.layers[l] = st;
        Ok(self.mixers(self.m.layer(l, "attn_output.weight")?, &y))
    }

    fn experts(&mut self, l: usize, x: &[f32]) -> Result<Vec<f32>> {
        let logits = self.matvec(self.m.layer(l, "ffn_gate_inp.weight")?, x);
        let picks = top(&logits, TOPK);
        self.see("experts", l, &picks.iter().map(|&e| e as f32).collect::<Vec<_>>());
        let weight: Vec<f32> = picks.iter().map(|&e| (logits[e] - logits[picks[0]]).exp()).collect();
        let sum: f32 = weight.iter().sum();
        let shared = sigmoid(self.matvec(self.m.layer(l, "ffn_gate_inp_shexp.weight")?, x)[0]);

        let mut y = vec![0.0; N];
        let routed = picks.iter().zip(weight).map(|(&e, w)| ("exps", e, w / sum));
        for (kind, e, w) in routed.chain([("shexp", 0, shared)]) {
            let t = |part: &str| self.m.layer(l, &format!("ffn_{part}_{kind}.weight"));
            let gate = self.rounded_rows(t("gate")?, e * FF, FF, x, kind == "exps");
            let up = self.rounded_rows(t("up")?, e * FF, FF, x, kind == "exps");
            let h: Vec<f32> = gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect();
            let out = self.rounded_rows(t("down")?, e * N, N, &h, kind == "exps");
            y.iter_mut().zip(out).for_each(|(y, o)| *y += w * o);
        }
        Ok(y)
    }
}
