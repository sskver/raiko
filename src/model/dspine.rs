//! DSpine 2: a drafter that looks into the big model itself, at the keys and values its attention has picked and at the
//! states of its recurrent layers. After the authors' own code (github.com/Tencent/DSpine, Apache License 2.0, of which
//! none is here) and the config of tencent/Qwen4-35B-A3B-DSpine2-b8 of 25 December 2026.
//!
//! This is the slow, plain version, to check a fast one against.

use std::collections::HashMap;

use anyhow::{Result, ensure};
use half::bf16;
use rayon::prelude::*;

use crate::model::{HD, HS, Model, N, NKH, NKV, NQH, NROT, NVH, SPINE_CORE, SPINE_GROUP as GROUP, SPINE_GROUPS as GROUPS, SPINE_PICKS as BRIDGE_PICKS, SPINE_ROWS as ROWS, VOCAB, spine_head};
use crate::model::reference::{Reference, dot, inv_rms, sigmoid, silu, top};
use crate::model::tensors::Tensors;

pub const LAYERS: usize = 5;
/// Layers of the model: whose mixer input it is given, whose keys and values each of its layers reads, and whose
/// recurrent states.
pub const TAPS: [usize; 5] = [20, 24, 28, 32, 36];
pub const READS: [usize; LAYERS] = [23, 27, 31, 35, 39];
pub const STATES: [usize; 2] = [34, 38];
/// For each of its layers, which of STATES it reads, and if it goes on with the state itself from row to row.
pub const RECURRENT: [Option<(usize, bool)>; LAYERS] = [None, None, Some((0, false)), Some((0, true)), Some((1, true))];
/// The first layer with a bridge: it guesses the row's token and tells the next rows.
const BRIDGES: usize = 3;
const BRIDGE_HEADS: usize = 8;
/// Tokens the last part chooses from.
const CANDIDATES: usize = 1024;
const EPS: f32 = 1e-6;
const THETA: f32 = 1e7;

/// What it needs to know of the model, after the last token that is certain.
pub struct Seen {
    /// the token after that one
    pub anchor: usize,
    pub position: usize,
    /// what the head read
    pub hidden: Vec<f32>,
    /// [TAPS][N]
    pub taps: Vec<f32>,
    /// for each of READS the keys and values, [tokens][NKV][HD]
    pub kv: Vec<[Vec<f32>; 2]>,
    /// for each of STATES the state, [NVH][HS columns][HS rows], and the last three mixer inputs, the oldest first
    pub states: Vec<[Vec<f32>; 2]>,
}

pub struct SpineReference<'a> {
    m: &'a Model,
    w: HashMap<String, Vec<f32>>,
    /// tokens the bridges know, and their rows in the head and the embedding
    core: Vec<usize>,
    core_head: Vec<f32>,
    core_embed: Vec<f32>,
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

/// Each row and the one before it, weighted: `base` a value and tap, `dynamic` [row][..] a group and tap.
fn convolve(x: &[f32], dynamic: &[f32], from: usize, base: &[f32]) -> Vec<f32> {
    let value = |i: usize| {
        let (row, c) = (i / N, i % N);
        let tap = |tap: usize| base[tap * N + c] + dynamic[row * 4 * GROUPS + from + tap * GROUPS + c / GROUP];
        x[i] * tap(0) + if row > 0 { x[i - N] * tap(1) } else { 0.0 }
    };
    (0..x.len()).map(value).collect()
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let most = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|x| (x - most).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|e| e / sum).collect()
}
fn scale_rows(mut x: Vec<f32>, by: &[f32]) -> Vec<f32> {
    x.iter_mut().enumerate().for_each(|(i, x)| *x *= by[i % by.len()]);
    x
}
fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().enumerate().for_each(|(i, x)| *x += y[i % y.len()]);
}
/// silu(gate) * up, for outputs with the gate's values first or in two parts.
fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect()
}

impl<'a> SpineReference<'a> {
    pub fn new(file: &Tensors, m: &'a Model) -> Result<Self> {
        let names: Vec<_> = file.names().filter(|n| *n != "bridge.core_ids").collect();
        let w: HashMap<String, Vec<f32>> = names.into_iter().map(|n| Ok((n.clone(), file.floats(n)?))).collect::<Result<_>>()?;
        for (name, n) in [("context_proj.weight", 6 * N * N), ("slot_init.up", 6 * 512 * N), ("layers.4.gdn_reader.kv_proj.weight", (NKH + NVH) * HS * N)] {
            ensure!(w.get(name).is_some_and(|w| w.len() == n), "this is not the DSpine 2 drafter for Qwen4 that raiko knows: {name}");
        }
        let core = file.numbers("bridge.core_ids")?;
        ensure!(core.len() == SPINE_CORE && core.iter().all(|t| *t < VOCAB), "a token of the bridges is outside the vocabulary");
        let mut spine = Self { m, w, core, core_head: vec![], core_embed: vec![] };
        spine.core_head = spine.core.iter().map(|t| spine.row("output.weight", *t)).collect::<Result<Vec<_>>>()?.concat();
        spine.core_embed = spine.core.iter().map(|t| spine.row("token_embd.weight", *t)).collect::<Result<Vec<_>>>()?.concat();
        Ok(spine)
    }

    /// A token's row in the model's embedding or head, as bf16: so its authors have them.
    fn row(&self, table: &str, token: usize) -> Result<Vec<f32>> {
        let mut row = vec![0.0; N];
        self.m.gguf.row(self.m.gguf.tensor(table)?, token, &mut row);
        Ok(row.iter().map(|v| bf16::from_f32(*v).to_f32()).collect())
    }
    fn weight(&self, name: &str) -> &[f32] {
        &self.w[name]
    }

    /// The rows before the first layer, and what is added to all of them before each.
    fn start(&self, seen: &Seen, raw: &[f32], tap: &mut dyn FnMut(&str, &[f32])) -> (Vec<f32>, Vec<Vec<f32>>) {
        let w = |name: &str| self.weight(name);
        let taps: Vec<f32> = seen.taps.chunks_exact(N).enumerate().flat_map(|(i, x)| norm(x, w(&format!("aux_fusion.norms.{i}.weight")))).collect();
        let low: Vec<f32> = matmul(w("aux_fusion.down.weight"), &taps, TAPS.len() * N).into_iter().map(silu).collect();
        let mut fused = matmul(w("aux_fusion.up.weight"), &low, 512);
        add(&mut fused, &seen.hidden);
        tap("h_fused", &fused);

        let both = |part: &str| [norm(raw, w(&format!("{part}.enorm.weight"))), norm(&fused, w(&format!("{part}.hnorm.weight")))].concat();
        let first = scale_rows(matmul(w("mtp_slot0.eh_proj.weight"), &both("mtp_slot0"), 2 * N), w("mtp_slot0.gate"));
        tap("mtp_delta", &first);
        let low: Vec<f32> = matmul(w("slot_init.down.weight"), &both("slot_init"), 2 * N).into_iter().map(silu).collect();
        let mut rest = vec![0.0; (ROWS - 1) * N];
        for ((rest, low), up) in rest.chunks_exact_mut(N).zip(low.chunks_exact(512)).zip(w("slot_init.up").chunks_exact(512 * N)) {
            for (low, up) in low.iter().zip(up.chunks_exact(N)) {
                rest.iter_mut().zip(up).for_each(|(r, u)| *r += low * u);
            }
        }
        tap("tail_delta", &rest);

        let six = [&seen.taps[..], &seen.hidden].concat();
        let base = matmul(w("context_proj.weight"), &six, 6 * N);
        let context = |l: usize| {
            let share = softmax(&w("layer_fusion_weights")[l * 6..][..6]);
            let mut x = base.clone();
            for (share, six) in share.iter().zip(six.chunks_exact(N)) {
                x.iter_mut().zip(six).for_each(|(x, s)| *x += share * s);
            }
            let x = norm(&x, w("context_norm.weight"));
            scale_rows(matmul(w(&format!("layers.{l}.ctx_inject_proj.weight")), &x, N), w(&format!("layers.{l}.ctx_inject_gate")))
        };
        let context: Vec<_> = (0..LAYERS).map(context).collect();
        tap("ctxd0", &context[0]);

        let size = (dot(raw, raw) / N as f32).max(1e-6).sqrt();
        let mut h = raw.to_vec();
        add(&mut h, &first);
        h.extend(w("slot_init.slot_embed").iter().zip(&rest).map(|(e, r)| size * (e + r)));
        (h, context)
    }

    /// Attention to what the model's own layer has picked, to the rows up to this one, and to nothing at all.
    fn attention(&self, l: usize, x: &[f32], seen: &Seen) -> Vec<f32> {
        let w = |name: &str| self.weight(&format!("layers.{l}.qsa_reader.{name}"));
        // normed by 1 + the weight, and the first NROT values turned by the position
        let prepare = |x: &[f32], gamma: &[f32], row: usize| {
            let r = inv_rms(x, EPS);
            let mut x: Vec<f32> = x.iter().zip(gamma).map(|(x, g)| x * r * (1.0 + g)).collect();
            for i in 0..NROT / 2 {
                let (sin, cos) = ((seen.position + row) as f32 * THETA.powf(-2.0 * i as f32 / NROT as f32)).sin_cos();
                (x[i], x[i + NROT / 2]) = (x[i] * cos - x[i + NROT / 2] * sin, x[i + NROT / 2] * cos + x[i] * sin);
            }
            x
        };
        let queries = matmul(w("q_proj.weight"), x, N);
        let keys: Vec<f32> = matmul(w("k_proj.weight"), x, N).chunks_exact(HD).enumerate().flat_map(|(i, k)| prepare(k, w("k_norm.weight"), i / NKV)).collect();
        let values = matmul(w("v_proj.weight"), x, N);
        let [old_keys, old_values] = &seen.kv[l];
        let head = |(i, q): (usize, &[f32])| {
            let (row, head, kv) = (i / NQH, i % NQH, i % NQH / (NQH / NKV));
            let gate = &q[HD..];
            let mut q = prepare(&q[..HD], w("q_norm.weight"), row);
            q.iter_mut().zip(&w("q_scale")[head * HD..]).for_each(|(q, s)| *q *= 1.0 + s);
            fn rows(old: &[f32], new: &[f32], kv: usize, row: usize) -> impl Iterator<Item = Vec<f32>> {
                let pick = move |x: &[f32]| x.chunks_exact(HD).skip(kv).step_by(NKV).map(<[f32]>::to_vec).collect::<Vec<_>>();
                pick(old).into_iter().chain(pick(new).into_iter().take(row + 1))
            }
            let mut score: Vec<f32> = rows(old_keys, &keys, kv, row).map(|k| dot(&q, &k) / (HD as f32).sqrt()).collect();
            score.push(w("sink_logits")[head]);
            let mut o = vec![0.0; HD];
            for (p, v) in softmax(&score).iter().zip(rows(old_values, &values, kv, row)) {
                o.iter_mut().zip(v).for_each(|(o, v)| *o += p * v);
            }
            o.iter_mut().zip(gate).for_each(|(o, g)| *o *= sigmoid(*g));
            o
        };
        let o: Vec<f32> = queries.par_chunks_exact(2 * HD).enumerate().flat_map_iter(head).collect();
        matmul(w("o_proj.weight"), &o, NQH * HD)
    }

    /// A Gated DeltaNet over the rows that starts from the model's state, or only asks it.
    fn recurrent(&self, l: usize, x: &[f32], [state, before]: &[Vec<f32>; 2], goes_on: bool) -> Vec<f32> {
        let w = |name: &str| self.weight(&format!("layers.{l}.gdn_reader.{name}"));
        // the three tokens before are the model's, with its own inputs
        let all = [&before[..], x].concat();
        let convolved = |name: &str, conv: &str| {
            let v = matmul(w(name), &all, N);
            let width = v.len() / (ROWS + 3);
            let conv = w(conv);
            let value = |i: usize| (0..4).map(|j| conv[i % width * 4 + j] * v[i + j * width]).sum::<f32>();
            (0..ROWS * width).map(|i| silu(value(i))).collect::<Vec<_>>()
        };
        let unit = |mut x: Vec<f32>| {
            x.chunks_exact_mut(HS).for_each(|x| {
                let r = 1.0 / (dot(x, x) + 1e-6).sqrt();
                x.iter_mut().for_each(|x| *x *= r);
            });
            x
        };
        let q = unit(convolved("q_proj.weight", "conv_q_weight"));
        let z = matmul(w("in_proj_z.weight"), x, N);
        const KEYS: usize = NKH * HS;
        const WIDTH: usize = (NKH + NVH) * HS;
        let (mut k, mut v, mut beta, mut keep) = (vec![], vec![], vec![], vec![]);
        if goes_on {
            let kv = convolved("kv_proj.weight", "conv_kv_weight");
            k = unit(kv.chunks_exact(WIDTH).flat_map(|r| r[..KEYS].to_vec()).collect());
            v = kv.chunks_exact(WIDTH).flat_map(|r| r[KEYS..].to_vec()).collect();
            beta = matmul(w("in_proj_b.weight"), x, N).into_iter().map(sigmoid).collect();
            let soft = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
            keep = matmul(w("in_proj_a.weight"), x, N).iter().enumerate().map(|(i, a)| (-w("A_log")[i % NVH].exp() * soft(a + w("dt_bias")[i % NVH])).exp()).collect();
        }
        // [head][row][HS]
        let head = |h: usize| {
            let mut s = state[spine_head(h) * HS * HS..][..HS * HS].to_vec();
            let mut out = vec![];
            for row in 0..ROWS {
                let of = |x: &'_ [f32]| x[(row * NKH + h / 2) * HS..][..HS].to_vec();
                if goes_on {
                    let (k, v) = (of(&k), &v[(row * NVH + h) * HS..][..HS]);
                    let (beta, keep) = (beta[row * NVH + h], keep[row * NVH + h]);
                    for (s, v) in s.chunks_exact_mut(HS).zip(v) {
                        let delta = beta * (v - keep * dot(s, &k));
                        s.iter_mut().zip(&k).for_each(|(s, k)| *s = keep * *s + k * delta);
                    }
                }
                let q = of(&q);
                let o: Vec<f32> = s.chunks_exact(HS).map(|s| dot(s, &q) / (HS as f32).sqrt()).collect();
                let r = inv_rms(&o, EPS);
                let z = &z[(row * NVH + h) * HS..][..HS];
                out.extend(o.iter().zip(w("norm.weight")).zip(z).map(|((o, n), z)| o * r * n * sigmoid(*z)));
            }
            out
        };
        let heads: Vec<Vec<f32>> = (0..NVH).into_par_iter().map(head).collect();
        let y: Vec<f32> = (0..ROWS).flat_map(|row| heads.iter().flat_map(move |h| h[row * HS..][..HS].to_vec())).collect();
        scale_rows(matmul(w("out_proj.weight"), &y, NVH * HS), self.weight(&format!("layers.{l}.clsm_gate.base_scale")))
    }

    /// Each row guesses its token from a short list, and hears of the guesses of the rows before it.
    fn bridge(&self, b: usize, h: &mut [f32], raw: &[f32]) {
        let w = |name: &str| self.weight(&format!("bridge.{name}"));
        let of = |name: &str| self.weight(&format!("bridge.{name}.{b}.weight"));
        let mut asks = norm(&h[..(ROWS - 1) * N], of("read_norms"));
        let hidden = swiglu(&matmul(of("read_gate"), &asks, N), &matmul(of("read_down"), &asks, N));
        let more = matmul(of("read_up"), &hidden, hidden.len() / (ROWS - 1));
        asks.iter_mut().zip(more).for_each(|(a, m)| *a += w("read_res_scales")[b] * m);
        let sharp = 0.5 + 11.5 * sigmoid(w("raw_inv_temp")[b]);
        // the first row hears of the anchor
        let mut told = raw.to_vec();
        let logits = matmul(&self.core_head, &asks, N);
        for logits in logits.chunks_exact(self.core.len()) {
            let picks = top(logits, BRIDGE_PICKS);
            let share = softmax(&picks.iter().map(|p| logits[*p] * sharp).collect::<Vec<_>>());
            let mut guess = vec![0.0; N];
            for (p, share) in picks.iter().zip(share) {
                guess.iter_mut().zip(&self.core_embed[p * N..]).for_each(|(g, e)| *g += share * e);
            }
            told.extend(guess);
        }
        let told = norm(&told, of("emb_norms"));
        let (q, k, v) = (matmul(w("pfx_q.weight"), &norm(h, of("state_norms")), N), matmul(w("pfx_k.weight"), &told, N), matmul(w("pfx_v.weight"), &told, N));
        let width = q.len() / ROWS;
        let size = width / BRIDGE_HEADS;
        let mut u = vec![0.0; ROWS * width];
        for (i, u) in u.chunks_exact_mut(size).enumerate() {
            let (row, head) = (i / BRIDGE_HEADS, i % BRIDGE_HEADS);
            let at = |r: usize| (r * BRIDGE_HEADS + head) * size..(r * BRIDGE_HEADS + head + 1) * size;
            // the further back, the less it counts, and less so for the last heads
            let slope = -0.25 * 2f32.powf(head as f32 / (BRIDGE_HEADS - 1) as f32);
            let score: Vec<f32> = (0..=row).map(|r| dot(&q[at(row)], &k[at(r)]) / (size as f32).sqrt() + slope * (row - r) as f32).collect();
            for (r, p) in softmax(&score).iter().enumerate() {
                u.iter_mut().zip(&v[at(r)]).for_each(|(u, v)| *u += p * v);
            }
        }
        let delta = matmul(of("write_projs"), &u, width);
        for (h, delta) in h.chunks_exact_mut(N).zip(delta.chunks_exact(N)) {
            let by = (dot(h, h) / N as f32).max(1e-30).sqrt() * w("write_scales")[b];
            h.iter_mut().zip(delta).for_each(|(h, d)| *h += by * d);
        }
    }

    /// The likeliest tokens after the anchor, one after the other. `tap` sees every step.
    pub fn draft(&self, seen: &Seen, tap: &mut dyn FnMut(&str, &[f32])) -> Result<Vec<usize>> {
        let raw = self.row("token_embd.weight", seen.anchor)?;
        let (mut h, context) = self.start(seen, &raw, tap);
        for l in 0..LAYERS {
            let w = |name: &str| self.weight(&format!("layers.{l}.{name}"));
            add(&mut h, &context[l]);
            tap(&format!("h_in{l}"), &h);
            for (before, conv) in [("input_layernorm", "attn_conv"), ("post_attention_layernorm", "mlp_conv")] {
                let x = norm(&h, w(&format!("{before}.weight")));
                let dynamic = matmul(w(&format!("{conv}.kernel_projection.weight")), &x, N);
                let base = w(&format!("{conv}.base_kernel"));
                let x = convolve(&x, &dynamic, 0, &base[..2 * N]);
                let y = if conv == "attn_conv" {
                    tap(&format!("ak{l}"), &dynamic);
                    tap(&format!("hnc_a{l}"), &x);
                    let mut y = self.attention(l, &x, seen);
                    tap(&format!("ao_raw{l}"), &y);
                    let low: Vec<f32> = matmul(w("qsa_reader.o_adapt_down.weight"), &y, N).into_iter().map(silu).collect();
                    add(&mut y, &matmul(w("qsa_reader.o_adapt_up.weight"), &low, low.len() / ROWS));
                    if let Some((state, goes_on)) = RECURRENT[l] {
                        add(&mut y, &self.recurrent(l, &x, &seen.states[state], goes_on));
                    }
                    tap(&format!("ao_fin{l}"), &y);
                    y
                } else {
                    let hidden = swiglu(&matmul(w("mlp.gate_proj.weight"), &x, N), &matmul(w("mlp.up_proj.weight"), &x, N));
                    let y = matmul(w("mlp.down_proj.weight"), &hidden, hidden.len() / ROWS);
                    tap(&format!("mo{l}"), &y);
                    y
                };
                add(&mut h, &convolve(&y, &dynamic, 2 * GROUPS, &base[2 * N..]));
                if conv == "attn_conv" {
                    if l >= BRIDGES {
                        self.bridge(l - BRIDGES, &mut h, &raw);
                    }
                    tap(&format!("h_mid{l}"), &h);
                }
            }
            tap(&format!("h_mlp{l}"), &h);
        }
        let x = norm(&h, self.weight("norm.weight"));
        tap("h_raw", &x);

        let head = Reference::new(self.m);
        let output = self.m.gguf.tensor("output.weight")?;
        let w = |name: &str| self.weight(&format!("tail_corrector.{name}.weight"));
        let (mut before, mut drafts) = (seen.anchor, vec![]);
        for (s, x) in x.chunks_exact(N).enumerate() {
            let candidates = top(&head.matvec_rows(output, 0, VOCAB, x), CANDIDATES);
            let both = [norm(x, w("h_norm")), norm(&self.row("token_embd.weight", before)?, w("embed_norm"))].concat();
            let hidden = swiglu(&matmul(w("gate_proj"), &both, 2 * N), &matmul(w("up_proj"), &both, 2 * N));
            let mut x = x.to_vec();
            add(&mut x, &matmul(w("down_proj"), &hidden, hidden.len()));
            let scores = candidates.iter().map(|t| Ok(dot(&self.row("output.weight", *t)?, &x))).collect::<Result<Vec<_>>>()?;
            let best = top(&scores, 16);
            tap(&format!("scores{s}"), &best.iter().map(|b| scores[*b]).collect::<Vec<_>>());
            before = candidates[best[0]];
            drafts.push(before);
        }
        Ok(drafts)
    }
}

/// Drafts from the inputs in a file, and compares each step with what the authors' code made of them in f32: none may be
/// further off than `most`.
pub fn compare(path: &str, most: f32, draft: impl FnOnce(&Seen, &mut dyn FnMut(&str, &[f32])) -> Result<Vec<usize>>) -> Result<()> {
    let case = Tensors::open(path)?;
    let f = |name: &str| case.floats(name);
    let seen = Seen {
        anchor: case.numbers("anchor")?[0],
        position: case.numbers("position")?[0],
        hidden: f("in.hidden")?,
        taps: f("in.taps")?,
        kv: (0..LAYERS).map(|l| Ok([f(&format!("in.k{}", READS[l]))?, f(&format!("in.v{}", READS[l]))?])).collect::<Result<_>>()?,
        states: (0..STATES.len()).map(|s| Ok([f(&format!("in.state{s}"))?, f(&format!("in.before{s}"))?])).collect::<Result<_>>()?,
    };
    let mut steps = vec![];
    let drafts = draft(&seen, &mut |name, got| steps.push((name.to_string(), got.to_vec())))?;
    let mut worst = (0.0, String::new());
    print!("{path}: {} keys;", seen.kv[0][0].len() / NKV / HD);
    for (name, got) in &steps {
        let want = f(&format!("out.{name}"))?;
        ensure!(got.len() == want.len(), "{name} has {} values, not {}", got.len(), want.len());
        let off = (got.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / want.iter().map(|b| b * b).sum::<f32>()).sqrt();
        print!(" {name} {off:.0e}");
        if off.is_nan() || off > worst.0 {
            worst = (off, name.clone());
        }
    }
    let want = case.numbers("out.tokens")?;
    println!("\n  drafts {drafts:?}, theirs {want:?}; worst step {} off by {:.1e}", worst.1, worst.0);
    ensure!(drafts == want && worst.0 < most, "not the same as theirs");
    Ok(())
}
