//! DFlash 2: a small model that drafts the next seven tokens at once from what the big one has seen. After the
//! authors' own code (github.com/z-lab/dflash, MIT) and the config of RadixArk/Qwen4-35B-A3B-Dflash2.

use std::collections::HashMap;
use std::fs::File;

use anyhow::{Context, Result, ensure};
use half::bf16;
use memmap2::Mmap;
use rayon::prelude::*;

use crate::model::{Model, N, VOCAB};
use crate::reference::{dot, inv_rms, silu, top};
use crate::sample::{Draft, Sampler};

/// Layers whose mixer input it is given, one after each of the config's target_layer_ids.
pub const TAPS: [usize; 5] = [20, 24, 28, 32, 36];
pub const LAYERS: usize = 5;
/// The last real token and the seven to come.
pub const BLOCK: usize = 8;
pub const MASK: usize = 248077;
pub const HEADS: usize = 16;
pub const KV_HEADS: usize = 2;
pub const HD: usize = 128;
pub const WINDOW: usize = 2048;
/// Values that share a dynamic convolution weight.
const GROUP: usize = 16;
pub const GROUPS: usize = N / GROUP;
pub const RANK: usize = 256;
pub const PICKS: usize = 16;
const EPS: f32 = 1e-6;
pub const THETA: f32 = 1e7;

/// The safetensors file, everything in bf16.
pub struct DraftModel {
    map: Mmap,
    /// where its values start, and how many there are
    tensors: HashMap<String, (usize, usize)>,
}

impl DraftModel {
    pub fn open(path: &str) -> Result<Self> {
        let file = File::open(path).with_context(|| path.to_string())?;
        // SAFETY: nobody changes a model file while we run
        let map = unsafe { Mmap::map(&file)? };
        let size = map.first_chunk().map(|n| u64::from_le_bytes(*n) as usize).context("an empty file")?;
        let head = map.get(8..8 + size).context("the drafter's header is cut off")?;
        let head: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(head)?;
        let mut tensors = HashMap::new();
        for (name, t) in head.iter().filter(|(name, _)| *name != "__metadata__") {
            ensure!(t["dtype"] == "BF16", "{name} is {}, not BF16", t["dtype"]);
            let at = |i: usize| t["data_offsets"][i].as_u64().map(|v| v as usize + 8 + size).context("a tensor without a place");
            let (from, to) = (at(0)?, at(1)?);
            ensure!(from <= to && to <= map.len(), "{name} is cut off");
            tensors.insert(name.clone(), (from, (to - from) / 2));
        }
        let m = Self { map, tensors };
        for (name, n) in [
            ("fc.weight", N * N * TAPS.len()),
            ("candidate_selector.predecessor_codebook", VOCAB * RANK),
            ("candidate_selector.successor_codebook", VOCAB * RANK),
            ("candidate_selector.hidden_projection.weight", RANK * N),
            ("layers.4.mlp_conv.kernel_projection.weight", 4 * GROUPS * N),
        ] {
            ensure!(m.raw(name)?.len() == n * 2, "{name} has the wrong size for this drafter");
        }
        Ok(m)
    }
    pub fn raw(&self, name: &str) -> Result<&[u8]> {
        let (at, n) = self.tensors.get(name).with_context(|| format!("the drafter has no {name}"))?;
        Ok(&self.map[*at..at + n * 2])
    }
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.raw(name)?.par_chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect())
    }
    fn code(&self, book: &str, token: usize) -> Result<Vec<f32>> {
        let all = self.raw(&format!("candidate_selector.{book}_codebook"))?;
        Ok(all[token * RANK * 2..][..RANK * 2].chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect())
    }

    /// Goes through the candidates of each place from left to right and draws what fits after the last one drawn.
    /// `hidden` is each place's projection. With `best` it always takes the likeliest.
    pub fn select(&self, hidden: &[f32], candidates: &[Vec<(usize, f32)>], anchor: usize, sampler: &mut Sampler, best: bool) -> Result<Vec<Draft>> {
        let (mut before, mut drafts) = (anchor, vec![]);
        for (hidden, candidates) in hidden.chunks_exact(RANK).zip(candidates) {
            let mut p = self.code("predecessor", before)?;
            p.iter_mut().zip(hidden).for_each(|(p, h)| *p *= h);
            let score = |&(t, v): &(usize, f32)| Ok((t, v + dot(&self.code("successor", t)?, &p)));
            let scores = candidates.iter().map(score).collect::<Result<Vec<_>>>()?;
            let at = Sampler { temperature: if sampler.temperature > 0.0 { sampler.temperature } else { 1.0 }, ..*sampler };
            let mut odds = at.odds(&scores);
            let likeliest = odds.iter().copied().fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
            if best || sampler.temperature <= 0.0 {
                odds = vec![(likeliest.0, 1.0)];
            }
            before = sampler.draw(&odds);
            drafts.push(Draft { token: before, odds, sure: likeliest.1 });
        }
        Ok(drafts)
    }
}

/// RMS norm of every row, as long as `weight`.
fn norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let row = |x: &[f32]| {
        let r = inv_rms(x, EPS);
        x.iter().zip(weight).map(|(x, w)| x * w * r).collect::<Vec<_>>()
    };
    x.chunks_exact(weight.len()).flat_map(row).collect()
}

/// Every row of x times a matrix.
fn matmul(w: &[f32], x: &[f32], width: usize) -> Vec<f32> {
    let (rows, t) = (w.len() / width, x.len() / width);
    let mut y = vec![0.0; rows * t];
    let by_row: Vec<Vec<f32>> = w.par_chunks_exact(width).with_min_len(16).map(|w| x.chunks_exact(width).map(|x| dot(w, x)).collect()).collect();
    for (r, v) in by_row.iter().enumerate() {
        v.iter().enumerate().for_each(|(k, v)| y[k * rows + r] = *v);
    }
    y
}

/// Turns the pairs (i, i + HD / 2) of one head.
fn rotate(x: &mut [f32], position: usize) {
    let (a, b) = x.split_at_mut(HD / 2);
    for (i, (a, b)) in a.iter_mut().zip(b).enumerate() {
        let (sin, cos) = (position as f32 * THETA.powf(-2.0 * i as f32 / HD as f32)).sin_cos();
        (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
    }
}

/// Each row and the one before it, weighted: `base` a value and tap, `dynamic` [row][..] a group and tap.
fn convolve(x: &[f32], dynamic: &[f32], from: usize, base: &[f32]) -> Vec<f32> {
    let value = |i: usize| {
        let (row, c) = (i / N, i % N);
        let tap = |tap: usize| base[tap * N + c] + dynamic[row * 4 * GROUPS + from + tap * GROUPS + c / GROUP];
        x[i] * tap(0) + if row > 0 { x[i - N] * tap(1) } else { 0.0 }
    };
    (0..x.len()).map(value).collect()
}

/// The slow, plain version.
pub struct DraftReference<'a> {
    file: &'a DraftModel,
    m: &'a Model,
    w: HashMap<String, Vec<f32>>,
    /// keys and values of the real tokens, by layer: [token][KV_HEADS][HD]
    kv: Vec<[Vec<f32>; 2]>,
}

impl<'a> DraftReference<'a> {
    pub fn new(file: &'a DraftModel, m: &'a Model) -> Result<Self> {
        let names = file.tensors.keys().filter(|n| !n.contains("codebook"));
        let w = names.map(|n| Ok((n.clone(), file.floats(n)?))).collect::<Result<_>>()?;
        Ok(Self { file, m, w, kv: vec![Default::default(); LAYERS] })
    }

    fn keys(&self, layer: usize, x: &[f32], position: usize) -> [Vec<f32>; 2] {
        let w = |name: &str| &self.w[&format!("layers.{layer}.self_attn.{name}.weight")];
        let mut k = norm(&matmul(w("k_proj"), x, N), w("k_norm"));
        k.chunks_exact_mut(HD).enumerate().for_each(|(i, k)| rotate(k, position + i / KV_HEADS));
        [k, matmul(w("v_proj"), x, N)]
    }

    /// Takes the taps of more real tokens, [token][TAPS][N].
    pub fn context(&mut self, taps: &[f32]) {
        let x = norm(&matmul(&self.w["fc.weight"], taps, N * TAPS.len()), &self.w["hidden_norm.weight"]);
        for l in 0..LAYERS {
            let [k, v] = self.keys(l, &x, self.kv[l][0].len() / (KV_HEADS * HD));
            self.kv[l][0].extend(k);
            self.kv[l][1].extend(v);
        }
    }

    fn attention(&self, layer: usize, x: &[f32]) -> Vec<f32> {
        let w = |name: &str| &self.w[&format!("layers.{layer}.self_attn.{name}.weight")];
        let [old_k, old_v] = &self.kv[layer];
        let start = old_k.len() / (KV_HEADS * HD);
        let [k, v] = self.keys(layer, x, start);
        let mut q = norm(&matmul(w("q_proj"), x, N), w("q_norm"));
        q.chunks_exact_mut(HD).enumerate().for_each(|(i, q)| rotate(q, start + i / HEADS));
        let head = |(i, q): (usize, &[f32])| {
            let (at, kv) = (start + i / HEADS, i % HEADS / (HEADS / KV_HEADS));
            let row = |old: &'_ [f32], new: &'_ [f32], p: usize| {
                let (from, p) = if p < start { (old, p) } else { (new, p - start) };
                let at = (p * KV_HEADS + kv) * HD;
                from[at..at + HD].to_vec()
            };
            // later drafts stay unseen: this drafter was trained causal
            let seen = (at + 1).saturating_sub(WINDOW)..at + 1;
            let mut score: Vec<f32> = seen.clone().map(|p| dot(q, &row(old_k, &k, p)) / (HD as f32).sqrt()).collect();
            let most = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            score.iter_mut().for_each(|s| *s = (*s - most).exp());
            let sum: f32 = score.iter().sum();
            let mut o = vec![0.0; HD];
            for (p, s) in seen.zip(score) {
                o.iter_mut().zip(row(old_v, &v, p)).for_each(|(o, v)| *o += s / sum * v);
            }
            o
        };
        let o: Vec<f32> = q.par_chunks_exact(HD).enumerate().flat_map_iter(head).collect();
        matmul(w("o_proj"), &o, HEADS * HD)
    }

    /// The seven tokens it expects after `anchor`, the last real one.
    pub fn draft(&self, anchor: usize) -> Result<Vec<Draft>> {
        let embed = self.m.gguf.tensor("token_embd.weight")?;
        let mut h = vec![0.0; BLOCK * N];
        for (i, h) in h.chunks_exact_mut(N).enumerate() {
            self.m.gguf.row(embed, if i == 0 { anchor } else { MASK }, h);
        }
        for l in 0..LAYERS {
            let w = |name: &str| &self.w[&format!("layers.{l}.{name}")];
            for (before, conv) in [("input_layernorm", "attention_conv"), ("post_attention_layernorm", "mlp_conv")] {
                let x = norm(&h, w(&format!("{before}.weight")));
                let dynamic = matmul(w(&format!("{conv}.kernel_projection.weight")), &x, N);
                let base = w(&format!("{conv}.base_kernel"));
                let x = convolve(&x, &dynamic, 0, &base[..2 * N]);
                let y = if conv == "attention_conv" {
                    self.attention(l, &x)
                } else {
                    let (gate, up) = (matmul(w("mlp.gate_proj.weight"), &x, N), matmul(w("mlp.up_proj.weight"), &x, N));
                    let hidden: Vec<f32> = gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect();
                    matmul(w("mlp.down_proj.weight"), &hidden, 3 * N)
                };
                let y = convolve(&y, &dynamic, 2 * GROUPS, &base[2 * N..]);
                h.iter_mut().zip(y).for_each(|(h, y)| *h += y);
            }
        }
        let x = norm(&h[N..], &self.w["norm.weight"]);
        let hidden = matmul(&self.w["candidate_selector.hidden_projection.weight"], &x, N);
        let head = crate::reference::Reference::new(self.m);
        let output = self.m.gguf.tensor("output.weight")?;
        let pick = |x: &[f32]| {
            let logits = head.matvec_rows(output, 0, VOCAB, x);
            top(&logits, PICKS).into_iter().map(|i| (i, logits[i])).collect()
        };
        self.file.select(&hidden, &x.chunks_exact(N).map(pick).collect::<Vec<_>>(), anchor, &mut Sampler { temperature: 0.0, top_p: 1.0, top_k: 1, seed: 0 }, true)
    }
}
