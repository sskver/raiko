//! The model on the GPU.

use std::cell::RefCell;
use std::time::Instant;

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::gguf::Tensor;
use crate::gpu::{Buffer, Gpu, Kernel, Module};
use crate::dflash::TAPS;
use crate::model::*;
use crate::read;
use crate::pack::{Planes, planes, split_q8, to_bf16};

pub const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));

/// Tokens one pass can take.
pub const MAXT: usize = 8;
/// Rows of the rings that keep the last tokens' n-gram values and raw index keys.
const RING: usize = 2048;
/// The same for the recurrent layers' convolutions (kernels/recurrent.rs).
const HISTORY: usize = 16;

/// Rows of a matrix made of several, all with the same input.
pub const RECURRENT_ROWS: usize = NCH + NVH * HS;
pub const ATTENTION_ROWS: usize = NQH * 2 * HD + 2 * NKV * HD;
pub const INDEX_ROWS: usize = (IXH + 1) * IXD;
pub const NGRAM_ROWS: usize = D + N;
/// Shares attention splits its tokens into (kernels/attention.rs).
pub const SHARES: usize = 33;

/// What a token does to a recurrent head's state (kernels/recurrent.rs).
const LOG: usize = 2 * HS + 4;
/// Shared memory of a block of `attend`: queries, keys, weights and their scales.
pub const ATTEND_SHARED: usize = 8 * HD * 4 + 32 * (HD * 4 + 16) + 8 * 33 * 4;
/// Lanes that share a row of logits (kernels/top.rs).
const LANES: usize = 4096;

/// The hyper-connection read's weights: norm, down with its inject rows, up.
pub struct Mix(pub [Buffer; 5]);

pub enum Mixer {
    Recurrent {
        input: [Buffer; 2],
        output: [Buffer; 2],
        /// beta and alpha rows (2), convolution, a, dt, norm
        rest: [Buffer; 6],
        history: Buffer,
        state: Buffer,
        log: Buffer,
    },
    Attention {
        input: [Buffer; 2],
        output: [Buffer; 2],
        index: Buffer,
        /// the same as f16
        index_long: Buffer,
        /// query, key, index query, index key
        norms: [Buffer; 4],
        k: Buffer,
        v: Buffer,
        raw: Buffer,
        pooled: Buffer,
    },
}

pub struct Layer {
    pub mix: [Mix; 2],
    pub mixer: Mixer,
    pub router: Buffer,
    /// the same as f16
    pub router_long: Buffer,
    pub shared_gate_up: [Buffer; 2],
    pub shared_down: [Buffer; 2],
    pub gate_up: ([Buffer; 4], usize),
    pub down: ([Buffer; 4], usize),
}

pub struct Ngram {
    pub input: Buffer,
    /// the same as f16
    pub input_long: Buffer,
    /// key, query, convolution
    pub norms: [Buffer; 3],
    pub conv: Buffer,
    pub history: Buffer,
}

/// Kernels made for a number of tokens.
pub struct Sized {
    dense_2048: Kernel,
    dense_4096: Kernel,
    exact: Kernel,
    mix: Kernel,
    recurrent: Kernel,
    route: Kernel,
    gate_up: [Kernel; 2],
    down: [Kernel; 2],
}

pub struct Kernels {
    sized: Vec<Sized>,
    pub prepare: Kernel,
    pub attend: Kernel,
    pub score: Kernel,
    pub score_read: Kernel,
    pub choose: Kernel,
    gather: Kernel,
    pub ngram_gate: Kernel,
    pub ngram_conv: Kernel,
    top: Kernel,
}

/// A part of a buffer.
pub struct Part<'a> {
    pub buffer: &'a Buffer,
    pub at: usize,
    pub bytes: usize,
}

/// What passes from kernel to kernel.
pub struct Work {
    streams: Buffer,
    last: Buffer,
    inject: Buffer,
    /// what `last` and `inject` are when nothing is left to add
    nothing: Buffer,
    x: Buffer,
    xq: Buffer,
    xs: Buffer,
    parts: Buffer,
    /// for the grid barriers of `mix`, which never reset it, and for `route`, which does
    counter: Buffer,
    route_counter: Buffer,
    rows: Buffer,
    index: Buffer,
    y: Buffer,
    ys: Buffer,
    q: Buffer,
    iq: Buffer,
    shares: Buffer,
    sums: Buffer,
    logits: Buffer,
    weight: Buffer,
    h: Buffer,
    hs: Buffer,
    plan: Buffer,
    words: Buffer,
    pub out: Buffer,
    top: Buffer,
    /// inputs of the layers the drafter looks at: [TAPS][MAXT][N]
    taps: Buffer,
}

/// Sees each layer's results: name, layer, values for every token of the pass.
pub type Tap<'a> = &'a mut dyn FnMut(&str, usize, Vec<f32>) -> Result<()>;

/// When the last part ended, and the seconds of each.
pub type Laps = (Option<Instant>, Vec<(&'static str, f64)>);

pub struct Engine<'a> {
    pub gpu: Gpu,
    pub m: &'a Model,
    pub k: Kernels,
    pub w: Work,
    pub layers: Vec<Layer>,
    pub ngram: Ngram,
    pub head: (Mix, [Buffer; 2]),
    pub rope: Buffer,
    pub tokens: Vec<usize>,
    /// tokens there is room for
    pub context: usize,
    /// index blocks attention looks at; the model wants KEEP, tests want few
    pub keep: usize,
    pub pairs: bool,
    /// what long passes spend their time on, if anyone asks: that takes waiting for the GPU after each part
    pub laps: Option<RefCell<Laps>>,
    /// tokens of the last pass that stay
    pub kept: usize,
    /// of those, the ones whose updates recurrent states still wait for
    pub logged: usize,
    pub long: (read::Kernels, read::Work),
}

fn kernels(gpu: &Gpu) -> Result<(Kernels, read::Kernels)> {
    // blocks of 1024 threads need the smaller of the two
    let (small, large): (Module, Module) = (gpu.module(PTX, Some(64))?, gpu.module(PTX, Some(128))?);
    let sized = |t: usize| -> Result<Sized> {
        let k = |name: &str| large.kernel(&format!("{name}_{t}"));
        let s = Sized {
            dense_2048: k("dense_2048")?,
            dense_4096: k("dense_4096")?,
            exact: k("exact")?,
            mix: small.kernel(&format!("mix_{t}"))?,
            recurrent: small.kernel(&format!("recurrent_{t}"))?,
            route: k("route")?,
            gate_up: [k("gate_up_4")?, k("gate_up_5")?],
            down: [k("down_5")?, k("down_6")?],
        };
        s.mix.prefer_shared()?;
        Ok(s)
    };
    let long = read::Kernels::new(gpu, &large)?;
    let short = Kernels {
        sized: (1..=MAXT).map(sized).collect::<Result<_>>()?,
        prepare: large.kernel("attention_prepare")?,
        attend: large.kernel("attention_attend")?,
        score: large.kernel("choose_score")?,
        score_read: large.kernel("choose_score_read")?,
        choose: large.kernel("choose_best")?,
        gather: large.kernel("attention_gather")?,
        ngram_gate: small.kernel("ngram_gate")?,
        ngram_conv: large.kernel("ngram_conv")?,
        top: large.kernel("top")?,
    };
    Ok((short, long))
}

struct Loader<'a> {
    gpu: &'a Gpu,
    m: &'a Model,
    context: usize,
}

impl Loader<'_> {
    fn data(&self, t: &Tensor) -> &[u8] {
        self.m.gguf.data(t)
    }
    fn upload(&self, t: &Tensor) -> Result<Buffer> {
        self.gpu.upload(self.data(t))
    }
    /// Rows of several Q8_0 matrices, one after the other, with `zeros` empty ones at the end.
    fn q8(&self, ts: &[&Tensor], zeros: usize) -> Result<[Buffer; 2]> {
        let (mut q, mut s) = (vec![], vec![]);
        for t in ts {
            ensure!(t.ty == crate::quant::Type::Q8_0, "{} is {:?}, raiko needs Q8_0", t.name, t.ty);
            let [a, b] = split_q8(self.data(t));
            q.extend(a);
            s.extend(b);
        }
        q.resize(q.len() + zeros * ts[0].ne[0], 0);
        s.resize(s.len() + zeros * ts[0].ne[0] / 16, 0);
        Ok([self.gpu.upload(&q)?, self.gpu.upload(&s)?])
    }
    /// Rows of several matrices as f16, for long passes: a tile of kernels/tile.rs after the other, and larger by its gain.
    fn halves(&self, ts: &[&Tensor]) -> Result<Buffer> {
        let width = ts[0].ne[0];
        let mut v = vec![];
        for t in ts {
            let mut rows = vec![0f32; width * t.rows()];
            rows.par_chunks_exact_mut(width).enumerate().for_each(|(r, row)| self.m.gguf.row(t, r, row));
            v.par_extend(rows.par_iter().map(|v| half::f16::from_f32(v * read::TILE_GAIN).to_bits()));
        }
        v.resize((v.len() / width).next_multiple_of(read::TILE_ROWS) * width, 0);
        self.gpu.upload(&v)
    }
    fn bf16(&self, ts: &[&Tensor]) -> Result<Buffer> {
        let mut v = vec![];
        for t in ts {
            match t.ty {
                crate::quant::Type::BF16 => v.extend_from_slice(self.data(t)),
                crate::quant::Type::F32 => v.extend(to_bf16(self.data(t))?),
                // the Q8 file's: rounding to 16 bits is far below its own
                _ => {
                    let mut row = vec![0.0; t.ne[0]];
                    for r in 0..t.rows() {
                        self.m.gguf.row(t, r, &mut row);
                        v.extend(row.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()));
                    }
                }
            }
        }
        self.gpu.upload(&v)
    }
    fn floats(&self, t: &Tensor) -> Result<Buffer> {
        let mut v = vec![0.0; t.ne[0] * t.rows()];
        v.chunks_exact_mut(t.ne[0]).enumerate().for_each(|(r, v)| self.m.gguf.row(t, r, v));
        self.gpu.upload(&v)
    }
    fn planes(&self, p: &Planes) -> Result<([Buffer; 4], usize)> {
        let up = |v: &Vec<u8>| self.gpu.upload(v);
        Ok(([up(&p.low)?, up(&p.high)?, up(&p.scale)?, up(&p.top)?], p.bits))
    }
    fn mix(&self, norm: &Tensor, down: &Tensor, up: &Tensor) -> Result<Mix> {
        // the head's has no inject rows; read.rs wants whole tiles
        let [dq, ds] = self.q8(&[down], read::LOW_ROWS - down.rows())?;
        let [uq, us] = self.q8(&[up], 0)?;
        Ok(Mix([self.upload(norm)?, dq, ds, uq, us]))
    }

    fn layer(&self, l: usize) -> Result<Layer> {
        let t = |name: &str| self.m.layer(l, name);
        let mix = |half: &str| {
            let t = |name: &str| self.m.layer(l, &format!("hc_{half}_{name}.weight"));
            self.mix(t("norm")?, t("down_inject")?, t("up")?)
        };
        let mixer = if is_attention(l) {
            Mixer::Attention {
                input: self.q8(&[t("attn_q.weight")?, t("attn_k.weight")?, t("attn_v.weight")?], 0)?,
                output: self.q8(&[t("attn_output.weight")?], 0)?,
                index: self.bf16(&[t("indexer.q_proj.weight")?, t("indexer.k_proj.weight")?])?,
                index_long: self.halves(&[t("indexer.q_proj.weight")?, t("indexer.k_proj.weight")?])?,
                norms: [
                    self.upload(t("attn_q_norm.weight")?)?,
                    self.upload(t("attn_k_norm.weight")?)?,
                    self.upload(t("indexer.q_norm.weight")?)?,
                    self.upload(t("indexer.k_norm.weight")?)?,
                ],
                k: self.gpu.zeros(self.context * NKV * HD * 2)?,
                v: self.gpu.zeros(self.context * NKV * HD * 2)?,
                raw: self.gpu.zeros(RING * IXD * 4)?,
                pooled: self.gpu.zeros(self.context / POOL * IXD * 2)?,
            }
        } else {
            let [gq, gs] = self.q8(&[t("ssm_beta_alpha.weight")?], read::GATE_ROWS - 2 * NVH)?;
            Mixer::Recurrent {
                input: self.q8(&[t("attn_qkv_gate.weight")?], 0)?,
                output: self.q8(&[t("ssm_out.weight")?], 0)?,
                rest: [
                    gq,
                    gs,
                    self.floats(t("ssm_conv1d.weight")?)?,
                    self.upload(t("ssm_a")?)?,
                    self.upload(t("ssm_dt.bias")?)?,
                    self.upload(t("ssm_norm.weight")?)?,
                ],
                history: self.gpu.zeros(HISTORY * NCH * 4)?,
                state: self.gpu.zeros(NVH * HS * HS * 4)?,
                log: self.gpu.zeros(MAXT * NVH * LOG * 4)?,
            }
        };
        // each expert's gate rows, then its up rows
        let (gate, up) = (t("ffn_gate_exps.weight")?, t("ffn_up_exps.weight")?);
        ensure!(gate.ty == up.ty, "layer {l}: gate is {:?} and up {:?}", gate.ty, up.ty);
        let size = gate.bytes / NEXP;
        let mut both = Vec::with_capacity(gate.bytes * 2);
        for e in 0..NEXP {
            both.extend_from_slice(&self.data(gate)[e * size..][..size]);
            both.extend_from_slice(&self.data(up)[e * size..][..size]);
        }
        let down = t("ffn_down_exps.weight")?;
        let layer = Layer {
            mix: [mix("attn")?, mix("ffn")?],
            mixer,
            router: self.bf16(&[t("ffn_gate_inp.weight")?, t("ffn_gate_inp_shexp.weight")?])?,
            router_long: self.halves(&[t("ffn_gate_inp.weight")?, t("ffn_gate_inp_shexp.weight")?])?,
            shared_gate_up: self.q8(&[t("ffn_gate_shexp.weight")?, t("ffn_up_shexp.weight")?], 0)?,
            shared_down: self.q8(&[t("ffn_down_shexp.weight")?], 0)?,
            gate_up: self.planes(&planes(gate.ty, &both)?)?,
            down: self.planes(&planes(down.ty, self.data(down))?)?,
        };
        ensure!(matches!((layer.gate_up.1, layer.down.1), (4 | 5, 5 | 6)), "layer {l}: no kernels for its expert formats");
        Ok(layer)
    }
}

impl<'a> Engine<'a> {
    pub fn new(gpu: Gpu, m: &'a Model, context: usize, keep: usize, most: usize) -> Result<Self> {
        let context = context.next_multiple_of(POOL);
        let (k, long) = kernels(&gpu)?;
        let long = (long, read::Work::new(&gpu, context, keep, most)?);
        let load = Loader { gpu: &gpu, m, context };
        let t = |name: &str| m.gguf.tensor(name);
        let ple = |name: &str| m.layer(PLE_LAYER, &format!("ple_{name}.weight"));
        let mut layers = vec![];
        for l in 0..NL {
            eprint!("\rloading layer {}/{NL}", l + 1);
            layers.push(load.layer(l)?);
        }
        eprintln!();
        let ngram = Ngram {
            input: load.bf16(&[ple("key")?, ple("value")?])?,
            input_long: load.halves(&[ple("key")?, ple("value")?])?,
            norms: [load.upload(ple("norm_key")?)?, load.upload(ple("norm_query")?)?, load.upload(ple("norm_conv")?)?],
            conv: load.floats(ple("conv1d")?)?,
            history: gpu.zeros(RING * D * 4)?,
        };
        let head = (
            load.mix(t("output_hc_norm.weight")?, t("output_hc_down.weight")?, t("output_hc_up.weight")?)?,
            load.q8(&[t("output.weight")?], 0)?,
        );
        let rope: Vec<f32> = (0..context)
            .flat_map(|p| {
                let angle = move |i: usize| p as f32 * m.rope_base.powf(-2.0 * i as f32 / NROT as f32);
                (0..NROT / 2).map(move |i| angle(i).cos()).chain((0..NROT / 2).map(move |i| angle(i).sin()))
            })
            .collect();
        let rope = gpu.upload(&rope)?;

        let floats = |n: usize| gpu.zeros(n * MAXT * 4);
        let picks = TOPK + 1;
        let w = Work {
            streams: floats(D)?,
            last: floats(N)?,
            inject: floats(HC)?,
            nothing: floats(N)?,
            x: floats(N)?,
            xq: gpu.zeros(MAXT * N)?,
            xs: floats(N / 32)?,
            // [slices][token][rows], square sums, then the low-rank vectors (kernels/mix.rs)
            parts: floats(16 * (LR + HC + 1) + LR / 32 + LR / 2)?,
            counter: gpu.zeros(8)?,
            route_counter: gpu.zeros(4)?,
            rows: floats(RECURRENT_ROWS)?,
            index: floats(INDEX_ROWS)?,
            y: gpu.zeros(MAXT * NVH * HS)?,
            ys: floats(NVH * HS / 32)?,
            q: floats(NQH * HD)?,
            iq: floats(IXH * IXD)?,
            shares: floats(NQH * SHARES * HD)?,
            sums: floats(NQH * SHARES * 2)?,
            logits: floats(NEXP + 1)?,
            weight: floats(picks)?,
            h: gpu.zeros(MAXT * picks * FF)?,
            hs: floats(picks * FF / 32)?,
            plan: gpu.zeros((1 + MAXT * TOPK * (1 + MAXT)) * 4)?,
            words: floats(NGRAM_ROWS)?,
            out: floats(VOCAB)?,
            top: floats(5 * LANES)?,
            taps: floats(TAPS.len() * N)?,
        };
        Ok(Self { gpu, m, k, w, layers, ngram, head, rope, tokens: vec![], kept: 0, logged: 0, long, context, keep, pairs: true, laps: None })
    }

    /// Books the time since the last call under a name.
    pub fn lap(&self, name: &'static str) -> Result<()> {
        if let Some(laps) = &self.laps {
            self.gpu.sync()?;
            let (last, sums) = &mut *laps.borrow_mut();
            let now = Instant::now();
            let time = (now - last.replace(now).unwrap_or(now)).as_secs_f64();
            match sums.iter_mut().find(|s| s.0 == name) {
                Some(s) => s.1 += time,
                None => sums.push((name, time)),
            }
        }
        Ok(())
    }

    /// Forgets all tokens.
    pub fn reset(&mut self) -> Result<()> {
        self.gpu.sync()?;
        for l in &self.layers {
            if let Mixer::Recurrent { history, state, .. } = &l.mixer {
                history.clear()?;
                state.clear()?;
            }
        }
        self.ngram.history.clear()?;
        self.tokens.clear();
        self.kept = 0;
        self.logged = 0;
        Ok(())
    }

    /// What grows with every token: the buffer, bytes for a token, and how many tokens share a row.
    pub fn token_rows(&self) -> Vec<(&Buffer, usize, usize)> {
        let mut rows = vec![];
        for l in &self.layers {
            if let Mixer::Attention { k, v, pooled, .. } = &l.mixer {
                rows.extend([(k, NKV * HD * 2, 1), (v, NKV * HD * 2, 1), (pooled, IXD * 2 / POOL, POOL)]);
            }
        }
        rows
    }
    /// All else that `len` tokens leave behind, `logged` of them not yet in the recurrent states.
    pub fn state(&self, len: usize, logged: usize) -> Vec<Part<'_>> {
        // the last `n` rows of a ring; before the first token are zeros, and they count too
        fn last<'a>(ring: &'a Buffer, slots: usize, row: usize, len: usize, n: usize) -> impl Iterator<Item = Part<'a>> {
            (1..=n).map(move |i| Part { buffer: ring, at: (len + slots - i) % slots * row, bytes: row })
        }
        let mut parts = vec![];
        for l in &self.layers {
            match &l.mixer {
                Mixer::Recurrent { history, state, log, .. } => {
                    // its convolution looks 3 tokens back
                    parts.extend(last(history, HISTORY, NCH * 4, len, 3));
                    parts.push(Part { buffer: state, at: 0, bytes: state.bytes });
                    parts.push(Part { buffer: log, at: 0, bytes: logged * NVH * LOG * 4 });
                }
                Mixer::Attention { raw, .. } => parts.extend(last(raw, RING, IXD * 4, len, POOL - 1)),
            }
        }
        // and this one 9
        parts.extend(last(&self.ngram.history, RING, D * 4, len, 9));
        parts.retain(|p| p.bytes > 0);
        parts
    }
    /// Says that the buffers now hold what `tokens` left behind.
    pub fn go_to(&mut self, tokens: &[usize], logged: usize) {
        self.tokens = tokens.to_vec();
        self.kept = logged;
        self.logged = logged;
    }

    /// Of the last pass, only the first `n` tokens stay.
    pub fn keep(&mut self, n: usize) {
        assert!(n <= self.logged, "only the last short pass can be taken back");
        self.logged = n;
        self.tokens.truncate(self.tokens.len() - self.kept + n);
        self.kept = n;
    }

    fn mix(&self, t: usize, w: &Mix, fresh: bool) -> Result<()> {
        let s = &self.w;
        let [norm, dq, ds, uq, us] = &w.0;
        let (last, inject) = if fresh { (&s.nothing, &s.nothing) } else { (&s.last, &s.inject) };
        let args = [&s.streams, last, inject, norm, dq, ds, uq, us, &s.x, &s.xq, &s.xs, &s.inject, &s.parts, &s.counter].map(|b| b.ptr);
        // SAFETY: mix.rs's parameters, for at most MAXT tokens
        unsafe { self.k.sized[t - 1].mix.launch(64, (1024, 1), t.next_multiple_of(2) * 2304, &args) }
    }

    fn mixer(&self, t: usize, l: usize) -> Result<()> {
        let (s, k) = (&self.w, &self.k.sized[t - 1]);
        let pos = self.tokens.len() as u64;
        let input = |w: &[Buffer; 2], rows: usize| {
            let args = [w[0].ptr, w[1].ptr, s.xq.ptr, s.xs.ptr, s.rows.ptr, rows as u64];
            // SAFETY: dense.rs's parameters
            unsafe { k.dense_2048.launch(480, (256, 1), t * N * 9 / 8, &args) }
        };
        let output = |w: &[Buffer; 2]| {
            let args = [w[0].ptr, w[1].ptr, s.y.ptr, s.ys.ptr, s.last.ptr, N as u64];
            // SAFETY: dense.rs's parameters
            unsafe { k.dense_4096.launch(160, (256, 1), t * NVH * HS * 9 / 8, &args) }
        };
        match &self.layers[l].mixer {
            Mixer::Recurrent { input: i, output: o, rest, history, state, log } => {
                input(i, RECURRENT_ROWS)?;
                let [gq, gs, conv, a, dt, norm] = rest;
                let mut args = [&s.rows, &s.x, gq, gs, conv, a, dt, norm, history, state, &s.y, &s.ys, log].map(|b| b.ptr).to_vec();
                args.extend([self.logged as u64, pos]);
                let passes = (t * 3 * HS).div_ceil(1024);
                // SAFETY: recurrent.rs's parameters
                unsafe { k.recurrent.launch(NVH, (1024, 1), passes * 4224 + t * (32 + HS * 4 + 128), &args)? };
                output(o)
            }
            Mixer::Attention { input: i, output: o, index, index_long: _, norms, k: keys, v: values, raw, pooled } => {
                input(i, ATTENTION_ROWS)?;
                let [qn, kn, iqn, ikn] = norms;
                // SAFETY: the parameters of dense.rs's `exact` and of attention.rs
                unsafe {
                    k.exact.launch(INDEX_ROWS / 8, (256, 1), 0, &[index.ptr, s.x.ptr, s.index.ptr, INDEX_ROWS as u64])?;
                    let mut args =
                        [&s.rows, &s.index, qn, kn, iqn, ikn, &self.rope, &s.q, keys, values, &s.iq, raw, pooled].map(|b| b.ptr).to_vec();
                    args.push(pos);
                    self.k.prepare.launch(t * (NQH + NKV + IXH + 2), (256, 1), 32 + HD * 4, &args)?;
                    self.choose(t, self.tokens.len(), s.iq.ptr, pooled, false)?;
                    let args = [s.q.ptr, keys.ptr, values.ptr, s.shares.ptr, s.sums.ptr, self.long.1.list.ptr, self.keep as u64, pos];
                    self.k.attend.launch(t * NKV * SHARES, (256, 1), ATTEND_SHARED, &args)?;
                    let args = [&s.shares, &s.sums, &s.rows, &s.y, &s.ys].map(|b| b.ptr);
                    self.k.gather.launch(t * NQH, (256, 1), SHARES * 8, &args)?;
                }
                output(o)
            }
        }
    }

    /// Rates all index blocks for `t` tokens from `position` on, if they have to choose. `iq`: their queries.
    pub fn score(&self, t: usize, position: usize, iq: u64, pooled: &Buffer, long: bool) -> Result<bool> {
        let blocks = (position + t) / POOL;
        if blocks <= self.keep {
            return Ok(false);
        }
        let parts = blocks.div_ceil(32).min(if long { 160 } else { 80 });
        let args = [iq, pooled.ptr, self.long.1.scores.ptr, (self.context / POOL) as u64, t as u64, blocks as u64, parts as u64];
        // SAFETY: choose.rs's parameters
        unsafe {
            if long {
                self.k.score_read.launch(t.div_ceil(32) * parts, (256, 1), (32 * IXH + 32) * (IXD + 8) * 2, &args)?;
            } else {
                self.k.score.launch(t.div_ceil(8) * parts, (256, 1), 8 * IXH * IXD * 4 + 32 * (IXD * 4 + 16), &args)?;
            }
        }
        Ok(true)
    }

    /// Lists the index blocks that `t` tokens look at, if they have to choose.
    pub fn choose(&self, t: usize, position: usize, iq: u64, pooled: &Buffer, long: bool) -> Result<()> {
        if self.score(t, position, iq, pooled, long)? {
            let s = &self.long.1;
            let args = [s.scores.ptr, (self.context / POOL) as u64, s.list.ptr, self.keep as u64, position as u64];
            // SAFETY: choose.rs's parameters
            unsafe { self.k.choose.launch(t, (256, 1), 1024 + 64 + 16, &args)? };
        }
        Ok(())
    }

    fn experts(&self, t: usize, l: &Layer) -> Result<()> {
        let (s, k) = (&self.w, &self.k.sized[t - 1]);
        let ptr = |b: &[Buffer]| b.iter().map(|b| b.ptr).collect::<Vec<_>>();
        // SAFETY: experts.rs's parameters
        unsafe {
            let [gq, gs] = &l.shared_gate_up;
            let args = [&l.router, gq, gs, &s.x, &s.xq, &s.xs, &s.logits, &s.weight, &s.h, &s.hs, &s.plan, &s.route_counter].map(|b| b.ptr);
            k.route.launch(49, (256, 1), 1024, &args)?;
            let args = [ptr(&l.gate_up.0), [&s.xq, &s.xs, &s.h, &s.hs, &s.plan].map(|b| b.ptr).to_vec()].concat();
            k.gate_up[l.gate_up.1 - 4].launch((t * TOPK * 16).min(320), (256, 1), t * (N * 11 / 8 + 256), &args)?;
            let args = [ptr(&l.down.0), ptr(&l.shared_down), [&s.h, &s.hs, &s.weight, &s.plan, &s.last].map(|b| b.ptr).to_vec()].concat();
            k.down[l.down.1 - 5].launch(N / 16, (256, 1), t * (TOPK + 1) * (FF * 11 / 8 + 4), &args)
        }
    }

    /// The experts `route` chose, TOPK a token.
    fn picks(&self, t: usize) -> Result<Vec<f32>> {
        let plan: Vec<i32> = self.w.plan.read_f32(1 + MAXT * TOPK * (1 + MAXT))?.iter().map(|v| v.to_bits() as i32).collect();
        let mut picks = vec![-1.0; t * TOPK];
        for job in 0..plan[0] as usize {
            for p in &plan[1 + MAXT * TOPK + job * MAXT..][..MAXT] {
                if let Some(pick) = usize::try_from(*p).ok().and_then(|p| picks.get_mut(p)) {
                    *pick = plan[1 + job] as f32;
                }
            }
        }
        Ok(picks)
    }

    fn add_ngram(&self, t: usize) -> Result<()> {
        let (s, n, pos) = (&self.w, &self.ngram, self.tokens.len() as u64);
        // SAFETY: the parameters of dense.rs's `exact` and of ngram.rs
        unsafe {
            self.k.sized[t - 1].exact.launch(640, (256, 1), 0, &[n.input.ptr, s.words.ptr, s.rows.ptr, NGRAM_ROWS as u64])?;
            let [kn, qn, cn] = &n.norms;
            let mut args = [&s.streams, &s.last, &s.inject, &s.rows, kn, qn, cn, &n.history].map(|b| b.ptr).to_vec();
            args.push(pos);
            self.k.ngram_gate.launch(t * HC, (1024, 1), 512, &args)?;
            self.k.ngram_conv.launch(t * 32, (256, 1), 0, &[s.streams.ptr, n.history.ptr, n.conv.ptr, pos])
        }
    }

    /// Takes 1 to MAXT more tokens and leaves the logits after the last `rows` of them on the GPU. With `inputs`, every layer starts from those
    /// streams instead of the ones the layer before made; `tap` sees what the layers do.
    pub fn forward(&mut self, tokens: &[usize], rows: usize, inputs: Option<&[Vec<f32>]>, mut tap: Option<Tap>) -> Result<()> {
        let t = tokens.len();
        ensure!((1..=MAXT).contains(&t) && (1..=t).contains(&rows), "{t} tokens in one pass");
        ensure!(self.tokens.len() + t <= self.context, "more than the {} tokens there is room for", self.context);
        let (mut streams, mut words) = (vec![], vec![]);
        let mut all = self.tokens.clone();
        let mut row = vec![0.0; N];
        for &token in tokens {
            ensure!(token < VOCAB, "token {token} is outside the vocabulary");
            self.m.gguf.row(self.m.gguf.tensor("token_embd.weight")?, token, &mut row);
            (0..HC).for_each(|_| streams.extend_from_slice(&row));
            all.push(token);
            words.extend(self.m.ngram(&all)?);
        }
        self.w.streams.write(0, &streams)?;
        self.w.words.write(0, &words)?;

        // is there nothing left to add to the streams?
        let mut fresh = true;
        let see = |tap: &mut Option<Tap>, name: &str, l: usize, b: &Buffer, n: usize| match tap {
            Some(tap) => {
                self.gpu.sync()?;
                tap(name, l, b.read_f32(t * n)?)
            }
            None => Ok(()),
        };
        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(inputs) = inputs {
                self.gpu.sync()?;
                self.w.streams.write(0, &inputs[l])?;
                fresh = true;
            }
            if l == PLE_LAYER {
                if fresh {
                    self.w.last.clear()?;
                    self.w.inject.clear()?;
                }
                self.add_ngram(t)?;
                fresh = true;
            }
            self.mix(t, &layer.mix[0], fresh)?;
            see(&mut tap, "mixer_in", l, &self.w.x, N)?;
            if let Some(i) = TAPS.iter().position(|&tap| tap == l) {
                self.w.taps.copy(i * MAXT * N * 4, &self.w.x, t * N * 4)?;
            }
            self.mixer(t, l)?;
            see(&mut tap, "mixer_out", l, &self.w.last, N)?;
            self.mix(t, &layer.mix[1], false)?;
            see(&mut tap, "ffn_in", l, &self.w.x, N)?;
            self.experts(t, layer)?;
            see(&mut tap, "ffn_out", l, &self.w.last, N)?;
            if let Some(tap) = &mut tap {
                self.gpu.sync()?;
                tap("experts", l, self.picks(t)?)?;
            }
            fresh = false;
        }
        if let Some(inputs) = inputs {
            self.gpu.sync()?;
            self.w.streams.write(0, &inputs[NL])?;
            fresh = true;
        }
        self.mix(t, &self.head.0, fresh)?;
        see(&mut tap, "final", NL, &self.w.x, N)?;
        let at = |b: &Buffer, n: usize| b.ptr + ((t - rows) * n) as u64;
        // SAFETY: both hold `rows` rows from there on
        unsafe { self.head(at(&self.w.xq, N), at(&self.w.xs, N / 8), rows)? };
        self.gpu.sync()?;
        ensure!(self.w.counter.read_f32(2)?[1].to_bits() == 0, "the blocks of a kernel gave up waiting for each other");
        self.tokens = all;
        self.kept = t;
        self.logged = t;
        Ok(())
    }

    /// Logits of `rows` int8 rows, for `top` or `logits`.
    ///
    /// # Safety
    /// The pointers must be to that many rows and their scales.
    pub unsafe fn head(&self, xq: u64, xs: u64, rows: usize) -> Result<()> {
        let [q, s] = &self.head.1;
        // SAFETY: dense.rs's parameters
        unsafe { self.k.sized[rows - 1].dense_2048.launch(640, (256, 1), rows * N * 9 / 8, &[q.ptr, s.ptr, xq, xs, self.w.out.ptr, VOCAB as u64]) }
    }

    pub fn taps_buffer(&self) -> &Buffer {
        &self.w.taps
    }

    /// All logits of the last pass, one row after the other.
    pub fn logits(&self, rows: usize) -> Result<Vec<f32>> {
        self.w.out.read_f32(rows * VOCAB)
    }

    /// The `k` best tokens of each row, best first.
    pub fn top(&self, rows: usize, k: usize) -> Result<Vec<Vec<(usize, f32)>>> {
        // SAFETY: top.rs's parameters
        unsafe { self.k.top.launch(rows * LANES / 256, (256, 1), 0, &[self.w.out.ptr, self.w.top.ptr])? };
        let all = self.w.top.read_f32(rows * 5 * LANES)?;
        all.chunks_exact(5 * LANES).enumerate().map(|(row, v)| {
            let pairs = |at: usize| v[at * LANES..][..LANES].iter().zip(&v[(at + 1) * LANES..][..LANES]);
            let mut best: Vec<(usize, f32)> = pairs(0).chain(pairs(2)).map(|(v, i)| (i.to_bits() as usize, *v)).collect();
            let by = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
            best.select_nth_unstable_by(k, by);
            best.truncate(k);
            best.sort_unstable_by(by);
            let third = v[4 * LANES..].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if best[k - 1].1 < third {
                // a lane had three of them
                let all = self.w.out.read_f32((row + 1) * VOCAB)?;
                let all = &all[row * VOCAB..];
                return Ok(crate::reference::top(all, k).into_iter().map(|i| (i, all[i])).collect());
            }
            Ok(best)
        }).collect()
    }

    /// What the drafter wants to know of the last pass's first `n` tokens: [n][TAPS][N].
    pub fn taps(&self, n: usize) -> Result<Vec<f32>> {
        let all = self.w.taps.read_f32(TAPS.len() * MAXT * N)?;
        Ok((0..n).flat_map(|k| (0..TAPS.len()).flat_map(move |i| (i * MAXT + k) * N..(i * MAXT + k + 1) * N)).map(|i| all[i]).collect())
    }
}
