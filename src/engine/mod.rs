//! The model on the GPU.

pub mod beside;
pub mod cache;
pub mod copy;
pub mod duet;
pub mod eye;
pub mod far;
#[cfg(feature = "flash")]
pub mod flash;
pub mod gpu;
pub mod pair;
pub mod read;
pub mod sample;
pub mod spine;
pub mod write;

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

use crate::engine::cache::Shelf;
use crate::engine::far::{EACH, Far};
use crate::engine::gpu::{Buffer, Gpu, Kernel, Module, Place, Store};
use crate::model::*;
use crate::model::dspine::{READS, STATES, TAPS};
use crate::model::gguf::Tensor;
use crate::model::image::{PATCH, Site, Views, turns};
use crate::model::pack::{IQ4, Planes, planes, quantize_q6, quantize_q8, split_q8, to_bf16};
use crate::model::tensors::Tensors;
use crate::serve::look;

pub const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));

/// Shared memory of a block of `attention_attend`: queries or scores, a share's keys or values, weights.
pub const ATTEND_SHARED: usize = 8 * 1280 + 64 * (HD + 8) * 2 + 16 * 72 * 2;

/// The hyper-connection read's weights: norm, down with its inject rows, up; and the inject rows once more for long
/// passes, as f16 [D][HC].
pub struct Mix(pub [Buffer; 6]);
/// The most GPU blocks that look for a token's best index blocks.
pub const CHOOSERS: usize = 16;
/// The quick head is for at most so many tokens, and its 4 bits are off by less than MARGIN: by 1.94 at most in 88.9 million logits
/// near the top (LAB.md).
const CERTAIN: usize = 20;
const MARGIN: f32 = 2.5;
/// Blocks that `mix` has more, for the cores that it leaves free, and the bytes that they fetch.
const FREE: usize = 16;
const AHEAD: usize = 4 << 20;

/// Which of the expert kernels takes weights of so many bits: 4, 5, 6, and IQ4_XS.
fn format(bits: usize) -> usize {
    if bits == IQ4 { 3 } else { bits - 4 }
}

/// How the mixers' first and last matrices are loaded.
#[derive(Clone)]
pub enum Mixers {
    /// Q8_0 from the GGUF.
    Eight,
    /// Quantized to 6 bits from the GGUF's Q8_0 at load time.
    Six,
    /// Pre-packed 6-bit planes (`blk.{l}.{input,output}.{low,high,scale}`) from a safetensors file.
    File(Rc<Tensors>),
}

/// A mixer's first or last matrix: Q8_0 (`[q, scale]`) or 6-bit planes (`[low, high, scale]`, see `quantize_q6`).
pub enum Dense {
    Eight([Buffer; 2]),
    Six([Buffer; 3]),
}
impl Dense {
    fn slice(&self) -> &[Buffer] {
        match self {
            Self::Eight(b) => b,
            Self::Six(b) => b,
        }
    }
    fn first_two(&self) -> [&Buffer; 2] {
        match self {
            Self::Eight([a, b]) | Self::Six([a, b, _]) => [a, b],
        }
    }
}

pub enum Mixer {
    Recurrent {
        input: Dense,
        output: Dense,
        /// beta and alpha rows (2), convolution, a, dt, norm
        rest: [Buffer; 6],
    },
    Attention {
        input: Dense,
        output: Dense,
        index: Buffer,
        /// the same as f16
        index_long: Buffer,
        /// query, key, index query, index key
        norms: [Buffer; 4],
    },
}

/// What a layer's mixer remembers of a conversation.
pub enum Memory {
    Recurrent { history: Buffer, state: Buffer, log: Buffer },
    Attention { k: Buffer, v: Buffer, raw: Buffer, pooled: Buffer },
}

/// All that belongs to one conversation. The weights, the kernels and the work buffers know of none.
pub struct Conversation {
    /// its answer was stopped before the end, so somebody will go on with exactly this
    pub open: bool,
    /// of each layer
    pub memory: Vec<Memory>,
    pub tokens: Vec<usize>,
    /// a pass has begun and not ended: if it failed, nobody knows what the states hold
    pub broken: bool,
    /// what DSpine 2 wants to know of the last tokens, if it is there
    pub notes: Option<Notes>,
    /// old keys and values in RAM, if the context may get longer than the card has room for
    pub far: Option<Far>,
    /// last short pass's chosen block IDs per attention layer (`[WIDE][KEEP]`), used to seed the exact filter
    prev_lists: Vec<Buffer>,
    pub(crate) prev_scored: Cell<usize>,
    prev_keep: Cell<usize>,
    /// tokens of the last pass that stay
    pub kept: usize,
    /// of those, the ones whose updates recurrent states still wait for
    pub logged: usize,
    /// is it the second of two? See beside.rs
    back: bool,
}
impl Conversation {
    fn new(gpu: &Gpu, m: &Model, context: usize) -> Result<Self> {
        let memory = |kind: &Kind| {
            Ok(if *kind == Kind::Attention {
                Memory::Attention {
                    // `lay_out` gives them memory
                    k: gpu.alloc(4)?,
                    v: gpu.alloc(4)?,
                    raw: gpu.zeros(RING * IXD * 4)?,
                    pooled: gpu.zeros(context / POOL * IXD * 2)?,
                }
            } else {
                Memory::Recurrent {
                    history: gpu.zeros(HISTORY * NCH * 4)?,
                    state: gpu.zeros(NVH * HS * HS * 4)?,
                    // the last rows are for the drafter's recurrent layers, which log too, for nobody
                    log: gpu.zeros((WIDE + MAXT) * NVH * LOG * 4)?,
                }
            })
        };
        let attns = m.layers.iter().filter(|k| **k == Kind::Attention).count();
        let prev_lists = (0..attns).map(|_| gpu.zeros(WIDE * KEEP * 4)).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            memory: m.layers.iter().map(memory).collect::<Result<_>>()?,
            tokens: vec![],
            broken: false,
            notes: None,
            far: None,
            prev_lists,
            prev_scored: Cell::new(0),
            prev_keep: Cell::new(0),
            kept: 0,
            logged: 0,
            back: false,
            open: false,
        })
    }
    /// Of the last pass, only the first `n` tokens stay.
    fn keep(&mut self, n: usize) {
        assert!(n <= self.logged, "only the last short pass can be taken back");
        self.tokens.truncate(self.tokens.len() - self.kept + n);
        (self.logged, self.kept) = (n, n);
        if n == 0 {
            self.notes.iter().for_each(Notes::forget_scores);
            self.prev_scored.set(0);
        }
    }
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
}

/// Kernels made for a number of tokens.
pub struct Sized {
    dense_2048: Kernel,
    choose_dense: Kernel,
    choose_six: Kernel,
    six_2048: Kernel,
    six_4096: Kernel,
    dense_4096: Kernel,
    exact: Kernel,
    coarse: Kernel,
    mix: Kernel,
    recurrent: Kernel,
    route: Kernel,
    gate_up: [Kernel; 4],
    down: [Kernel; 3],
}

pub struct Kernels {
    sized: Vec<Sized>,
    pub prepare: Kernel,
    index: Kernel,
    cells: Kernel,
    pub attend: Kernel,
    pub score: Kernel,
    score_1: Kernel,
    score_4: Kernel,
    pub score_read: Kernel,
    pub choose: Kernel,
    choose_some: Kernel,
    choose_final: Kernel,
    choose_narrow: Kernel,
    choose_seed: Kernel,
    choose_filter: Kernel,
    choose_filter_final: Kernel,
    gather: Kernel,
    pub ngram_gate: Kernel,
    pub ngram_conv: Kernel,
    top: Kernel,
    sift: Kernel,
    judge: Kernel,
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
    /// the shared expert's h before it is rounded
    shared_h: Buffer,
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
    /// the candidates of the quick head, tokens and logits, and the most that any other token has in 4 bits
    likely: [Buffer; 3],
    /// where `top` lands: new memory for it each time would take longer than the copy
    landing: RefCell<Store>,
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
    /// the conversation that passes go on with
    pub c: Conversation,
    /// one that waits on the card, the tokens that each of the two has room for, and what `c.far` is when there is only one
    pub other: Option<Conversation>,
    half: usize,
    aside: Option<Far>,
    /// for checks: how often one of two got the whole card, from the front and from the back
    pub joined: [usize; 2],
    /// for checks: the second conversation's pieces are full of what is no number, before they are wiped
    pub rough: bool,
    /// the keys of all attention layers, then their values. None before `use_card` or `use_ram`
    kv: Rc<Buffer>,
    /// slots of a layer in there, and blocks of its ring
    laid: [usize; 2],
    /// the last inputs of the n-gram layer's convolution, and the other conversation's. That one is made for the first that comes
    words: Buffer,
    second: Option<Buffer>,
    rope: Buffer,
    /// what each row of `rope` is for now, and how many of them are right for the conversation. Only images change them
    places: Vec<Site>,
    placed: usize,
    /// so many rows are as text wants them
    straight: usize,
    /// the images among the tokens
    pub views: Views,
    /// what looks at images, if they are wanted
    pub eye: Option<eye::Eye>,
    /// tokens there is room for
    pub context: usize,
    /// index blocks attention looks at; the model wants KEEP, tests want few
    pub keep: usize,
    pub pairs: bool,
    /// long passes take the recurrent states through 64 tokens at a time, and not each; only checks want that
    pub chunks: bool,
    /// are they int8? See kernels/cells.rs
    pub small: bool,
    /// are the mixers' first and last matrices in 6 bits?
    pub six: bool,
    /// pre-packed 6-bit mixer planes if loaded from `--mixers-file`, kept for CPU reference checks
    pub mixers_file: Option<Rc<Tensors>>,
    /// the head in 4 bits, if the drafter has it: finds the candidates that the int8 rows then judge
    pub quick: Option<Rc<[Buffer; 2]>>,
    /// does `out` have the logits of all tokens? And the head's inputs for the pass, to make them
    pub whole: Cell<bool>,
    asked: Cell<([u64; 2], usize)>,
    /// passes whose candidates were not enough
    pub unsure: Cell<usize>,
    /// for checks: the layer whose recurrent kernels' input and output long passes leave here
    pub spy: Option<(usize, RefCell<Vec<Vec<f32>>>)>,
    /// what long passes spend their time on, if anyone asks: that takes waiting for the GPU after each part
    pub laps: Option<RefCell<Laps>>,
    pub long: (read::Kernels, read::Work),
}

/// Bytes of a token's keys in an attention layer, and of its values, in f16 or int8.
pub fn kv_row(small: bool) -> usize {
    if small { KV_ROW_8 } else { KV_ROW }
}
fn pointers(of: &[Buffer]) -> Vec<u64> {
    of.iter().map(|b| b.ptr).collect()
}
/// `small`: those that work with keys and values in int8.
fn kernels(gpu: &Gpu, small: bool) -> Result<(Kernels, read::Kernels)> {
    let kv = |name: &str| if small { format!("{name}_8") } else { name.to_string() };
    // blocks of 1024 threads need the smaller of the two
    let (small, large): (Module, Module) = (gpu.module(PTX, Some(64))?, gpu.module(PTX, Some(128))?);
    let sized = |t: usize| -> Result<Sized> {
        let k = |name: &str| large.kernel(&format!("{name}_{t}"));
        let s = Sized {
            dense_2048: k("dense_2048")?,
            choose_dense: k("choose_dense")?,
            choose_six: k("choose_six")?,
            six_2048: k("six_2048")?,
            six_4096: k("six_4096")?,
            dense_4096: k("dense_4096")?,
            exact: k("exact")?,
            coarse: k("coarse_2048")?,
            mix: small.kernel(&format!("mix_{t}"))?,
            recurrent: large.kernel(&format!("recurrent_{t}"))?,
            route: k("route")?,
            gate_up: [k("gate_up_4")?, k("gate_up_5")?, k("gate_up_6")?, k("gate_up_14")?],
            down: [k("down_4")?, k("down_5")?, k("down_6")?],
        };
        s.mix.prefer_shared()?;
        Ok(s)
    };
    let long = read::Kernels::new(gpu, &large, &kv)?;
    let short = Kernels {
        sized: (1..=WIDE).map(sized).collect::<Result<_>>()?,
        prepare: large.kernel(&kv("attention_prepare"))?,
        index: large.kernel("attention_index")?,
        cells: large.kernel(&kv("attention_cells"))?,
        attend: large.kernel(&kv("attention_attend"))?,
        score: large.kernel("choose_score")?,
        score_1: large.kernel("choose_score_1")?,
        score_4: large.kernel("choose_score_4")?,
        score_read: large.kernel("choose_score_read")?,
        choose: large.kernel("choose_best")?,
        choose_some: large.kernel("choose_some")?,
        choose_final: large.kernel("choose_final")?,
        choose_narrow: large.kernel("choose_narrow")?,
        choose_seed: large.kernel("choose_seed")?,
        choose_filter: large.kernel("choose_filter")?,
        choose_filter_final: large.kernel("choose_filter_final")?,
        gather: large.kernel("attention_gather")?,
        ngram_gate: small.kernel("ngram_gate")?,
        ngram_conv: large.kernel("ngram_conv")?,
        top: large.kernel("top")?,
        sift: large.kernel("head_sift")?,
        judge: large.kernel("judge")?,
    };
    short.score.prefer_shared()?;
    short.score_1.prefer_shared()?;
    short.score_4.prefer_shared()?;
    Ok((short, long))
}

impl Kernels {
    fn of(&self, t: usize) -> &Sized {
        &self.sized[t - 1]
    }
}

/// Which of the attention layers layer `l` is.
pub fn attention(l: usize) -> usize {
    l / (READS[1] - READS[0])
}

/// How many of `n` tokens a short pass takes.
pub fn fit(n: usize) -> usize {
    n.min(WIDE)
}

/// Rings with what the last HISTORY tokens left at some places of the model, a token's in row position % HISTORY. So it does
/// not matter which pass a token came with, and those taken back are written over.
pub struct Notes {
    rings: [Buffer; NOTES],
    /// for each of READS the chosen block IDs and their scores for each token of the last short pass: [READS][WIDE * cap * 2]
    lists_all: Rc<Buffer>,
    lists: Vec<Buffer>,
    cap: usize,
    /// tokens in the last short pass that filled `lists`, or 0 when stale (after a long pass, snapshot, or conversation switch)
    scored: Cell<usize>,
    /// `keep` used by that pass
    scored_keep: Cell<usize>,
}
/// The places: what the head reads, the mixer inputs of dspine.rs's TAPS and STATES, and the index queries of its READS.
const NOTES: usize = 1 + TAPS.len() + STATES.len() + READS.len();
#[derive(Clone, Copy)]
pub enum Spot {
    Hidden,
    Tap(usize),
    State(usize),
    Query(usize),
}
impl Notes {
    fn ring(&self, spot: Spot) -> (&Buffer, usize) {
        let i = match spot {
            Spot::Hidden => 0,
            Spot::Tap(i) => 1 + i,
            Spot::State(i) => 1 + TAPS.len() + i,
            Spot::Query(i) => 1 + TAPS.len() + STATES.len() + i,
        };
        (&self.rings[i], self.rings[i].bytes / HISTORY)
    }
    pub fn forget_scores(&self) {
        self.scored.set(0);
    }
    /// The buffer and the byte where a token's row starts, and the row's bytes.
    pub fn row(&self, spot: Spot, position: usize) -> (&Buffer, usize, usize) {
        let (ring, row) = self.ring(spot);
        (ring, position % HISTORY * row, row)
    }
    /// Keeps the last rows of `from`, which has `t` for the tokens from `position` on.
    /// Those rows begin at row `first`.
    fn write(&self, spot: Spot, position: usize, from: &Buffer, first: usize, t: usize) -> Result<()> {
        // a pass of WIDE can be taken back, and 3 tokens before it are still wanted
        let mut k = t - t.min(WIDE);
        while k < t {
            let (ring, at, row) = self.row(spot, position + k);
            let n = (t - k).min(HISTORY - (position + k) % HISTORY);
            ring.copy_part(at, from, (first + k) * row, n * row)?;
            k += n;
        }
        Ok(())
    }
}

struct Loader<'a> {
    gpu: &'a Gpu,
    m: &'a Model,
    mixers: &'a Mixers,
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
            let [a, b] = if t.ty == crate::model::quant::Type::Q8_0 {
                split_q8(self.data(t))
            } else {
                let mut v = vec![0f32; t.ne[0] * t.rows()];
                v.par_chunks_exact_mut(t.ne[0]).enumerate().for_each(|(r, row)| self.m.gguf.row(t, r, row));
                quantize_q8(&v)
            };
            q.extend(a);
            s.extend(b);
        }
        q.resize(q.len() + zeros * ts[0].ne[0], 0);
        s.resize(s.len() + zeros * ts[0].ne[0] / 16, 0);
        Ok([self.gpu.upload(&q)?, self.gpu.upload(&s)?])
    }
    /// A mixer's first or last matrix: Q8_0, packed into 6-bit planes from Q8_0, or uploaded directly from a pre-packed 6-bit safetensors file.
    fn mixer_matrix(&self, l: usize, which: &str, ts: &[&Tensor]) -> Result<Dense> {
        match self.mixers {
            Mixers::Eight => Ok(Dense::Eight(self.q8(ts, 0)?)),
            Mixers::Six => {
                let mut v = vec![];
                for t in ts {
                    let mut rows = vec![0f32; t.ne[0] * t.rows()];
                    rows.par_chunks_exact_mut(t.ne[0]).enumerate().for_each(|(r, row)| self.m.gguf.row(t, r, row));
                    v.extend(rows);
                }
                let [low, high, scales] = quantize_q6(&v);
                Ok(Dense::Six([self.gpu.upload(&low)?, self.gpu.upload(&high)?, self.gpu.upload(&scales)?]))
            }
            Mixers::File(file) => {
                let values: usize = ts.iter().map(|t| t.ne[0] * t.rows()).sum();
                let low = file.bytes(&format!("blk.{l}.{which}.low"), "U8")?;
                let high = file.bytes(&format!("blk.{l}.{which}.high"), "U8")?;
                let scale = file.bytes(&format!("blk.{l}.{which}.scale"), "F16")?;
                ensure!(
                    low.len() == values / 2 && high.len() == values / 4 && scale.len() == values / 16,
                    "blk.{l}.{which}: sizes ({}, {}, {}) do not match {values} values",
                    low.len(), high.len(), scale.len()
                );
                Ok(Dense::Six([self.gpu.upload(low)?, self.gpu.upload(high)?, self.gpu.upload(scale)?]))
            }
        }
    }
    /// Rows of several matrices as f16, for long passes: a tile of kernels/tile.rs after the other, and larger by its gain.
    fn halves(&self, ts: &[&Tensor]) -> Result<Buffer> {
        let width = ts[0].ne[0];
        let mut v = vec![];
        for t in ts {
            let mut rows = vec![0f32; width * t.rows()];
            rows.par_chunks_exact_mut(width).enumerate().for_each(|(r, row)| self.m.gguf.row(t, r, row));
            v.par_extend(rows.par_iter().map(|v| half::f16::from_f32(v * TILE_GAIN).to_bits()));
        }
        v.resize((v.len() / width).next_multiple_of(TILE_ROWS) * width, 0);
        self.gpu.upload(&v)
    }
    fn bf16(&self, ts: &[&Tensor]) -> Result<Buffer> {
        let mut v = vec![];
        for t in ts {
            match t.ty {
                crate::model::quant::Type::BF16 => v.extend_from_slice(self.data(t)),
                crate::model::quant::Type::F32 => v.extend(to_bf16(self.data(t))?),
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
        // the head's has no inject rows
        let [dq, ds] = self.q8(&[down], LR + HC - down.rows())?;
        let (mut four, mut row) = (vec![0u16; D * HC], vec![0.0; D]);
        for r in LR..down.rows() {
            self.m.gguf.row(down, r, &mut row);
            row.iter().enumerate().for_each(|(c, v)| four[c * HC + r - LR] = half::f16::from_f32(*v).to_bits());
        }
        let [uq, us] = self.q8(&[up], 0)?;
        Ok(Mix([self.upload(norm)?, dq, ds, uq, us, self.gpu.upload(&four)?]))
    }

    fn layer(&self, l: usize) -> Result<Layer> {
        let t = |name: &str| self.m.layer(l, name);
        let mix = |half: &str| {
            let t = |name: &str| self.m.layer(l, &format!("hc_{half}_{name}.weight"));
            self.mix(t("norm")?, t("down_inject")?, t("up")?)
        };
        let mixer = if self.m.layers[l] == Kind::Attention {
            Mixer::Attention {
                input: self.mixer_matrix(l, "input", &[t("attn_q.weight")?, t("attn_k.weight")?, t("attn_v.weight")?])?,
                output: self.mixer_matrix(l, "output", &[t("attn_output.weight")?])?,
                index: self.bf16(&[t("indexer.q_proj.weight")?, t("indexer.k_proj.weight")?])?,
                index_long: self.halves(&[t("indexer.q_proj.weight")?, t("indexer.k_proj.weight")?])?,
                norms: [
                    self.upload(t("attn_q_norm.weight")?)?,
                    self.upload(t("attn_k_norm.weight")?)?,
                    self.upload(t("indexer.q_norm.weight")?)?,
                    self.upload(t("indexer.k_norm.weight")?)?,
                ],
            }
        } else {
            let [gq, gs] = self.q8(&[t("ssm_beta_alpha.weight")?], GATE_ROWS - 2 * NVH)?;
            Mixer::Recurrent {
                input: self.mixer_matrix(l, "input", &[t("attn_qkv_gate.weight")?])?,
                output: self.mixer_matrix(l, "output", &[t("ssm_out.weight")?])?,
                rest: [
                    gq,
                    gs,
                    self.floats(t("ssm_conv1d.weight")?)?,
                    self.upload(t("ssm_a")?)?,
                    self.upload(t("ssm_dt.bias")?)?,
                    self.upload(t("ssm_norm.weight")?)?,
                ],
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
        ensure!(matches!((layer.gate_up.1, layer.down.1), (4..=6 | IQ4, 4..=6)), "layer {l}: no kernels for its expert formats");
        Ok(layer)
    }
}

impl<'a> Engine<'a> {
    /// `small`: keys and values in int8, which take half the memory and round.
    /// `mixers`: load the mixers' first and last matrices in 8 bits, 6 bits from Q8_0, or pre-packed 6-bit planes from a file.
    pub fn new(gpu: Gpu, m: &'a Model, context: usize, keep: usize, most: usize, small: bool, mixers: Mixers) -> Result<Self> {
        ensure!(!cfg!(feature = "flash"), "the kernels cannot run Qwen3.8-Flash-Next yet");
        let context = context.next_multiple_of(POOL);
        let (k, long) = kernels(&gpu, small)?;
        let long = (long, read::Work::new(&gpu, context, keep, most)?);
        let six = !matches!(mixers, Mixers::Eight);
        let load = Loader { gpu: &gpu, m, mixers: &mixers };
        let t = |name: &str| m.gguf.tensor(name);
        let ple = |name: &str| m.layer(m.ngram_layer, &format!("ple_{name}.weight"));
        let mut layers = vec![];
        for l in 0..m.layers.len() {
            eprint!("\rloading layer {}/{}", l + 1, m.layers.len());
            layers.push(load.layer(l)?);
        }
        eprintln!();
        let ngram = Ngram {
            input: load.bf16(&[ple("key")?, ple("value")?])?,
            input_long: load.halves(&[ple("key")?, ple("value")?])?,
            norms: [load.upload(ple("norm_key")?)?, load.upload(ple("norm_query")?)?, load.upload(ple("norm_conv")?)?],
            conv: load.floats(ple("conv1d")?)?,
        };
        let head = (
            load.mix(t("output_hc_norm.weight")?, t("output_hc_down.weight")?, t("output_hc_up.weight")?)?,
            load.q8(&[t("output.weight")?], 0)?,
        );
        let c = Conversation::new(&gpu, m, context)?;
        let places: Vec<Site> = (0..context as u32).map(|p| [p; 3]).collect();
        let rope = gpu.upload(&places.iter().flat_map(|p| turns(*p, m.rope_base)).collect::<Vec<f32>>())?;
        let words = gpu.zeros(RING * D * 4)?;
        // `lay_out` gives it memory
        let kv = gpu.alloc(4)?.into();

        let floats = |n: usize| gpu.zeros(n * WIDE * 4);
        let picks = TOPK + 1;
        let w = Work {
            streams: floats(D)?,
            last: floats(N)?,
            inject: floats(HC)?,
            nothing: floats(N)?,
            x: floats(N)?,
            xq: gpu.zeros(WIDE * N)?,
            xs: floats(N / 32)?,
            // [slices][token][rows], square sums, then the low-rank vectors (kernels/mix.rs)
            parts: floats(16 * (LR + HC + 1) + LR / 32 + LR / 2)?,
            counter: gpu.zeros(8)?,
            route_counter: gpu.zeros(4)?,
            shared_h: gpu.zeros(WIDE * FF * 4)?,
            rows: floats(RECURRENT_ROWS)?,
            index: floats(INDEX_ROWS)?,
            y: gpu.zeros(WIDE * NVH * HS)?,
            ys: floats(NVH * HS / 32)?,
            q: floats(NQH * HD)?,
            iq: floats(IXH * IXD)?,
            shares: floats(NQH * SHARES * HD)?,
            sums: floats(NQH * SHARES * 2)?,
            logits: floats(NEXP + 1)?,
            weight: floats(picks)?,
            h: gpu.zeros(WIDE * picks * FF)?,
            hs: floats(picks * FF / 32)?,
            plan: gpu.zeros((PLAN + WIDE * TOPK * (1 + WIDE)) * 4)?,
            words: floats(NGRAM_ROWS)?,
            out: floats(VOCAB)?,
            top: floats(5 * LANES)?,
            likely: [floats(CANDIDATES)?, floats(CANDIDATES)?, floats(1)?],
            landing: RefCell::new(gpu.store(Place::Ram, 5 * LANES * WIDE * 4)?),
        };
        let mixers_file = match mixers { Mixers::File(f) => Some(f), _ => None };
        Ok(Self { c, other: None, half: 0, aside: None, joined: [0; 2], rough: false, kv, laid: [0; 2], words, second: None, rope, places, placed: 0, straight: 0, small, six, mixers_file, gpu, m, k, w, layers, ngram, head, views: Views::default(), eye: None, long, context, keep, pairs: true, chunks: true, quick: None, whole: Cell::new(true), asked: Cell::new(([0; 2], 1)), unsure: Cell::new(0), spy: None, laps: None })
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
        // nothing of it has to come along to the front
        self.c.tokens.clear();
        self.join()?;
        self.clear()
    }
    /// The same for the one conversation, whatever else is on the card.
    pub fn clear(&mut self) -> Result<()> {
        self.gpu.sync()?;
        for m in &self.c.memory {
            if let Memory::Recurrent { history, state, .. } = m {
                history.clear()?;
                state.clear()?;
            }
        }
        self.words.clear()?;
        if let Some(notes) = &self.c.notes {
            notes.rings.iter().try_for_each(Buffer::clear)?;
            notes.forget_scores();
        }
        self.c.prev_scored.set(0);
        if let Some(far) = &mut self.c.far {
            far.reset()?;
        }
        self.c.tokens.clear();
        self.placed = 0;
        self.c.broken = false;
        self.c.kept = 0;
        self.c.logged = 0;
        Ok(())
    }

    /// Bytes of a token's keys in an attention layer, and of its values.
    pub fn kv_row(&self) -> usize {
        kv_row(self.small)
    }
    /// What grows with every token: the buffer, bytes for a token, and how many tokens share a row.
    pub fn token_rows(&self) -> Vec<(&Buffer, usize, usize)> {
        let mut rows = vec![];
        for m in &self.c.memory {
            if let Memory::Attention { k, v, pooled, .. } = m {
                rows.extend([(k, self.kv_row(), 1), (v, self.kv_row(), 1), (pooled, IXD * 2 / POOL, POOL)]);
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
        for m in &self.c.memory {
            match m {
                Memory::Recurrent { history, state, log } => {
                    // its convolution looks 3 tokens back
                    parts.extend(last(history, HISTORY, NCH * 4, len, 3));
                    parts.push(Part { buffer: state, at: 0, bytes: state.bytes });
                    parts.push(Part { buffer: log, at: 0, bytes: logged * NVH * LOG * 4 });
                }
                Memory::Attention { raw, .. } => parts.extend(last(raw, RING, IXD * 4, len, POOL - 1)),
            }
        }
        // and this one 9
        parts.extend(last(&self.words, RING, D * 4, len, 9));
        for ring in self.c.notes.iter().flat_map(|n| &n.rings) {
            parts.extend(last(ring, HISTORY, ring.bytes / HISTORY, len, 3));
        }
        parts.retain(|p| p.bytes > 0);
        parts
    }
    /// From now on only `slots` old blocks of a layer and the newest `ring` stay on the card. To be called with no tokens in it.
    /// The others are in the shelf, see `Cache::shelf`.
    pub fn use_ram(&mut self, slots: usize, ring: usize, shelf: Rc<RefCell<Shelf>>) -> Result<()> {
        ensure!(self.c.tokens.is_empty() && (slots + ring) * POOL <= self.context, "{slots} slots and a ring of {ring} blocks");
        let module = self.gpu.module(PTX, Some(64))?;
        self.c.far = Some(Far::new(&self.gpu, &module, self.attentions().len(), [self.context, self.keep, slots, ring], self.small, shelf)?);
        self.lay_out(slots, ring)
    }
    /// slots.rs's `own`, `ring` and `base` for an attention layer: without RAM each block has the place of its own number.
    pub fn home(&self, l: usize) -> [u64; 3] {
        self.c.far.as_ref().map_or([(self.context / POOL) as u64, 1, 0], |f| f.home(l))
    }
    /// Gives each attention layer its part of the memory for keys and values: first the slots of all, then their rings.
    fn lay_out(&mut self, slots: usize, ring: usize) -> Result<()> {
        let block = POOL * self.kv_row();
        let half = self.attentions().len() * (slots + ring) * block;
        ensure!(self.other.is_none(), "two conversations are there");
        self.laid = [slots, ring];
        if self.kv.bytes != 2 * half {
            // the old one has to go first, and that is when nobody has a part of it
            self.kv = self.gpu.alloc(4)?.into();
            for m in &mut self.c.memory {
                if let Memory::Attention { k, v, .. } = m {
                    [*k, *v] = [0; 2].map(|at| Buffer::part(&self.kv, at, 4));
                }
            }
            self.kv = self.gpu.zeros(2 * half)?.into();
        }
        let mut a = 0;
        for m in &mut self.c.memory {
            if let Memory::Attention { k, v, .. } = m {
                let at = a * slots * block;
                [*k, *v] = [at, half + at].map(|from| Buffer::part(&self.kv, from, half - at));
                a += 1;
            }
        }
        Ok(())
    }
    /// Keys and values of each attention layer.
    pub fn attentions(&self) -> Vec<[&Buffer; 2]> {
        self.c.memory.iter().filter_map(|m| if let Memory::Attention { k, v, .. } = m { Some([k, v]) } else { None }).collect()
    }

    /// Keys and values in int8 from now on. To be called with no tokens in it, and before `use_ram` or `use_card`.
    pub fn use_int8(&mut self) -> Result<()> {
        ensure!(self.c.tokens.is_empty() && self.c.far.is_none(), "keys and values cannot change once there are some");
        (self.k, self.long.0) = kernels(&self.gpu, true)?;
        self.small = true;
        Ok(())
    }
    /// All of it stays on the card. To be called with no tokens in it.
    pub fn use_card(&mut self) -> Result<()> {
        self.c.far = None;
        self.lay_out(self.context / POOL, 0)
    }
    /// How many slots a layer can have beside a ring of `ring` blocks if `spare` bytes of the card stay free, for `use_ram`. None if all
    /// blocks have room, for `use_card`. To be called once all else is on the card.
    pub fn slots_left(&self, ring: usize, spare: usize) -> Result<Option<usize>> {
        // what keys and values have now is given back first
        let blocks = (self.gpu.free()? + self.kv.bytes).saturating_sub(spare) / (self.attentions().len() * POOL * self.kv_row() * 2);
        // whole chunks: then none has blocks that may be fetched beside some that are still to be saved
        let slots = blocks.saturating_sub(ring) / EACH * EACH;
        ensure!(slots >= 2 * self.keep, "room for {blocks} blocks a layer, and the ring alone takes {ring}");
        Ok((blocks < self.context / POOL).then_some(slots))
    }
    /// Would the whole context fit on the card (at the current `small` setting) if `extra` more bytes were free?
    pub fn fits_with(&self, spare: usize, extra: usize) -> Result<bool> {
        let blocks = (self.gpu.free()? + self.kv.bytes + extra).saturating_sub(spare) / (self.attentions().len() * POOL * self.kv_row() * 2);
        Ok(blocks >= self.context / POOL)
    }
    /// What has to be done before a pass writes `t` tokens.
    pub fn make_room(&mut self, t: usize) -> Result<()> {
        let Some(mut far) = self.c.far.take() else { return Ok(()) };
        let rows: Vec<_> = self.token_rows().chunks(3).map(|r| [r[0].0, r[1].0, r[2].0]).collect();
        let done = far.before(&self.c.tokens, t, &rows);
        self.c.far = Some(far);
        done
    }
    /// From now on it keeps notes.
    pub fn take_notes(&mut self) -> Result<()> {
        let row = |i: usize| if i < NOTES - READS.len() { N } else { IXH * IXD };
        let rings = (0..NOTES).map(|i| self.gpu.zeros(HISTORY * row(i) * 4)).collect::<Result<Vec<_>>>()?;
        let cap = self.keep.max(KEEP);
        let layer_bytes = WIDE * cap * 2 * 4;
        let lists_all = Rc::new(self.gpu.alloc(READS.len() * layer_bytes)?);
        let lists = (0..READS.len()).map(|i| Buffer::part(&lists_all, i * layer_bytes, layer_bytes)).collect();
        self.c.notes = rings.try_into().ok().map(|rings| Notes { rings, lists_all, lists, cap, scored: Cell::new(0), scored_keep: Cell::new(0) });
        Ok(())
    }
    /// Notes what a layer reads (`query`: its index queries, once it has made them).
    pub fn note(&self, l: usize, query: bool, from: &Buffer, position: usize, t: usize) -> Result<()> {
        let Some(notes) = &self.c.notes else { return Ok(()) };
        Self::spots(l, query).try_for_each(|p| notes.write(p, position, from, 0, t))
    }
    /// What the drafter wants to know of a layer: its index queries, or what it reads.
    fn spots(l: usize, query: bool) -> impl Iterator<Item = Spot> {
        let find = |list: &[usize]| list.iter().position(|i| *i == l);
        let places = if query { [find(&READS).map(Spot::Query), None] } else { [find(&TAPS).map(Spot::Tap), find(&STATES).map(Spot::State)] };
        places.into_iter().flatten()
    }
    pub fn note_hidden(&self, from: &Buffer, position: usize, t: usize) -> Result<()> {
        self.c.notes.as_ref().map_or(Ok(()), |n| n.write(Spot::Hidden, position, from, 0, t))
    }
    /// Can `choose_narrow` derive `keep` best of `0..blocks` directly from the model's last short-pass lists?
    fn can_narrow(&self, notes: &Notes, blocks: usize, keep: usize) -> Option<(usize, usize)> {
        let t = notes.scored.get();
        let in_keep = notes.scored_keep.get();
        let total = self.c.tokens.len() / POOL;
        if t > 0 && self.c.kept > 0 && self.c.kept <= t && in_keep == self.keep && total > in_keep && blocks <= total && in_keep >= keep + (total - blocks) {
            Some((t, in_keep))
        } else {
            None
        }
    }
    /// Lists the `keep` best of the first `blocks` index blocks for the last token, in DSpine 2's READS[i].
    /// Then `places` gets where they are on the card, if that is not the same.
    pub fn best_blocks(&self, i: usize, blocks: usize, keep: usize, list: &Buffer, places: &Buffer) -> Result<bool> {
        let notes = self.c.notes.as_ref().context("nobody takes notes")?;
        ensure!(keep < blocks && list.bytes >= keep * 4, "{keep} of {blocks} blocks");
        if let Some((t, in_keep)) = self.can_narrow(notes, blocks, keep) {
            let layer_stride = (WIDE * notes.cap * 2) as u64;
            let in_ptr = notes.lists_all.ptr + (i as u64) * layer_stride * 4;
            let token_off = ((self.c.kept - 1) * in_keep) as u64;
            let score_off = ((t + self.c.kept - 1) * in_keep) as u64;
            let shared = 1024 + 64 + 8 + in_keep * 8;
            // SAFETY: choose_narrow's parameters, 1 layer from `in_ptr` to `list`
            unsafe {
                self.k.choose_narrow.launch(1, (256, 1), shared, &[in_ptr, list.ptr, layer_stride, 0, token_off, score_off, in_keep as u64, keep as u64, blocks as u64])?;
            }
        } else {
            let Memory::Attention { pooled, .. } = &self.c.memory[READS[i]] else { bail!("layer {} is no attention", READS[i]) };
            let (ring, at, _) = notes.row(Spot::Query(i), self.c.tokens.len() - 1);
            self.score_blocks(1, blocks, ring.ptr + at as u64, pooled, false, &self.long.1.scores)?;
            self.choose_from(1, blocks * POOL - 1, self.long.1.scores.ptr, list, keep)?;
        }
        let Some(far) = self.c.far.as_ref().filter(|f| f.full()) else { return Ok(false) };
        far.bring(attention(READS[i]), list, None, keep, places, self.memory(READS[i]))?;
        Ok(true)
    }
    /// The same for all `READS` layers at once, writing into contiguous `lists_all` (`out_stride` u32s per layer).
    pub fn best_blocks_all(&self, blocks: usize, keep: usize, lists_all: &Buffer, out_stride: usize, lists: &[Buffer], places: &[Buffer]) -> Result<[bool; READS.len()]> {
        let notes = self.c.notes.as_ref().context("nobody takes notes")?;
        ensure!(keep < blocks && out_stride >= keep && lists_all.bytes >= READS.len() * out_stride * 4, "{keep} of {blocks} blocks");
        if let Some((t, in_keep)) = self.can_narrow(notes, blocks, keep) {
            let in_stride = (WIDE * notes.cap * 2) as u64;
            let token_off = ((self.c.kept - 1) * in_keep) as u64;
            let score_off = ((t + self.c.kept - 1) * in_keep) as u64;
            let shared = 1024 + 64 + 8 + in_keep * 8;
            // SAFETY: choose_narrow's parameters across all READS layers
            unsafe {
                self.k.choose_narrow.launch(READS.len(), (256, 1), shared, &[notes.lists_all.ptr, lists_all.ptr, in_stride, out_stride as u64, token_off, score_off, in_keep as u64, keep as u64, blocks as u64])?;
            }
            let mut moved = [false; READS.len()];
            if let Some(far) = self.c.far.as_ref().filter(|f| f.full()) {
                for i in 0..READS.len() {
                    far.bring(attention(READS[i]), &lists[i], None, keep, &places[i], self.memory(READS[i]))?;
                    moved[i] = true;
                }
            }
            return Ok(moved);
        }
        let mut moved = [false; READS.len()];
        for i in 0..READS.len() {
            moved[i] = self.best_blocks(i, blocks, keep, &lists[i], &places[i])?;
        }
        Ok(moved)
    }
    /// Keys and values of an attention layer, or the state and log of a recurrent one.
    pub fn memory(&self, l: usize) -> [&Buffer; 2] {
        match &self.c.memory[l] {
            Memory::Attention { k, v, .. } => [k, v],
            Memory::Recurrent { state, log, .. } => [state, log],
        }
    }

    /// Says that the buffers now hold what `tokens` left behind.
    pub fn go_to(&mut self, tokens: &[usize], logged: usize) {
        assert!(self.c.far.is_none(), "snapshots do not know of the slots yet");
        self.c.tokens = tokens.to_vec();
        self.placed = 0;
        self.c.broken = false;
        self.c.kept = logged;
        self.c.logged = logged;
        if let Some(notes) = &self.c.notes {
            notes.forget_scores();
        }
        self.c.prev_scored.set(0);
    }

    /// The same with old keys and values in RAM. See `Far::take_over` for what has to be on the card.
    pub fn take_over(&mut self, tokens: &[usize], logged: usize) -> Result<()> {
        let mut far = self.c.far.take();
        let done = far.as_mut().map_or(Ok(()), |f| f.take_over(tokens));
        if done.is_ok() {
            self.go_to(tokens, logged);
        }
        self.c.far = far;
        done
    }

    /// Of the last pass, only the first `n` tokens stay.
    pub fn keep(&mut self, n: usize) {
        self.c.keep(n);
        self.placed = self.placed.min(self.c.tokens.len());
    }

    /// Checks `tokens` that a pass is about to take, and makes `rope` right for them and those before.
    fn settle(&mut self, tokens: &[usize]) -> Result<()> {
        let eye = &mut self.eye;
        self.views.see(tokens, &mut |p| {
            let start = Instant::now();
            let out = eye.as_mut().context("an image, and nothing to look at it with")?.look(p, None)?;
            look::detail(&format!("looked at an image of {}x{} pixels, {} tokens: {:.0} ms", p.wide * PATCH, p.high * PATCH, p.tokens(), start.elapsed().as_secs_f64() * 1e3));
            Ok(out)
        })?;
        tokens.iter().try_for_each(|&t| self.views.check(t))?;
        let known = self.c.tokens.len();
        let at = |i: usize| if i < known { self.c.tokens[i] } else { tokens[i - known] };
        let mut before = self.placed.checked_sub(1).map(|i| (at(i), self.places[i]));
        // rows that change, those next to each other together
        let mut runs: Vec<(usize, Vec<Site>)> = vec![];
        for i in self.placed..known + tokens.len() {
            let place = self.views.place(before, at(i))?;
            before = Some((at(i), place));
            if place != self.places[i] {
                match runs.last_mut() {
                    Some((first, run)) if *first + run.len() == i => run.push(place),
                    _ => runs.push((i, vec![place])),
                }
            }
        }
        for (first, run) in runs {
            self.rope.write(first * NROT * 4, &run.iter().flat_map(|p| turns(*p, self.m.rope_base)).collect::<Vec<f32>>())?;
            self.places[first..first + run.len()].copy_from_slice(&run);
            self.straight = self.straight.min(first);
        }
        self.placed = known + tokens.len();
        Ok(())
    }
    /// Puts the first `n` places back to where text has them, if an image of an earlier conversation has moved some.
    fn straighten(&mut self, n: usize) -> Result<()> {
        for i in self.straight..n {
            let place = [i as u32; 3];
            if self.places[i] != place {
                self.rope.write(i * NROT * 4, &turns(place, self.m.rope_base).collect::<Vec<f32>>())?;
                self.places[i] = place;
            }
        }
        self.straight = self.straight.max(n);
        Ok(())
    }
    /// For checks: as if a long conversation with an image had been here, whose places are not where text has them.
    pub fn bend(&mut self) -> Result<()> {
        let from = 100;
        let bent: Vec<Site> = (from..self.places.len()).map(|i| [i as u32 - 40; 3]).collect();
        self.rope.write(from * NROT * 4, &bent.iter().flat_map(|p| turns(*p, self.m.rope_base)).collect::<Vec<f32>>())?;
        self.places[from..].copy_from_slice(&bent);
        (self.straight, self.placed) = (self.straight.min(from), self.placed.min(from));
        Ok(())
    }
    /// Where each of the tokens is.
    pub fn places(&self) -> &[Site] {
        &self.places[..self.c.tokens.len()]
    }
    /// The position of the text that comes next.
    pub fn next_place(&self) -> Result<usize> {
        let mut last = self.placed.checked_sub(1).map(|i| (self.c.tokens[i], self.places[i]));
        // after going to another conversation nobody has placed its tokens yet
        for &token in &self.c.tokens[self.placed..] {
            last = Some((token, self.views.place(last, token)?));
        }
        Ok(self.views.place(last, 0)?[0] as usize)
    }

    /// `next`: what is read after it.
    fn mix(&self, t: usize, w: &Mix, fresh: bool, next: [&Buffer; 2]) -> Result<()> {
        let s = &self.w;
        let [norm, dq, ds, uq, us, _] = &w.0;
        // what fits the L2 cache. With one or two tokens `mix` is done before that is there
        let room = if t > 2 { AHEAD } else { 0 };
        let a = next[0].bytes.min(room);
        let bytes = [a, next[1].bytes.min(room - a)];
        let (last, inject) = if fresh { (s.nothing.ptr, s.nothing.ptr) } else { (s.last.ptr, s.inject.ptr) };
        let args = [
            s.streams.ptr, last, inject, norm.ptr, dq.ptr, ds.ptr, uq.ptr, us.ptr, s.x.ptr, s.xq.ptr, s.xs.ptr,
            s.inject.ptr, s.parts.ptr, s.counter.ptr, next[0].ptr, next[1].ptr, bytes[0] as u64, bytes[1] as u64,
        ];
        // SAFETY: mix.rs's parameters, for at most WIDE tokens
        unsafe { self.k.of(t).mix.launch(64 + if room > 0 { FREE } else { 0 }, (1024, 1), t.next_multiple_of(2) * 2304 + 576, &args) }
    }

    fn mixer(&self, t: usize, l: usize) -> Result<()> {
        let (s, k) = (&self.w, &self.k.of(t));
        let pos = self.c.tokens.len() as u64;
        let input = |w: &Dense, rows: usize| {
            let kernel = match w { Dense::Eight(_) => &k.dense_2048, Dense::Six(_) => &k.six_2048 };
            let args = [&pointers(w.slice())[..], &[s.xq.ptr, s.xs.ptr, s.rows.ptr, rows as u64]].concat();
            // SAFETY: dense.rs's parameters
            unsafe { kernel.launch(480, (256, 1), t * N * 9 / 8, &args) }
        };
        let output = |w: &Dense| {
            let kernel = match w { Dense::Eight(_) => &k.dense_4096, Dense::Six(_) => &k.six_4096 };
            let args = [&pointers(w.slice())[..], &[s.y.ptr, s.ys.ptr, s.last.ptr, N as u64]].concat();
            // SAFETY: dense.rs's parameters
            unsafe { kernel.launch(if t > MAXT { 80 } else { 160 }, (256, 1), t * NVH * HS * 9 / 8, &args) }
        };
        match (&self.layers[l].mixer, &self.c.memory[l]) {
            (Mixer::Recurrent { input: i, output: o, rest }, Memory::Recurrent { history, state, log }) => {
                input(i, RECURRENT_ROWS)?;
                let [gq, gs, conv, a, dt, norm] = rest;
                let args = [
                    s.rows.ptr, s.x.ptr, gq.ptr, gs.ptr, conv.ptr, a.ptr, dt.ptr, norm.ptr, history.ptr, state.ptr,
                    s.y.ptr, s.ys.ptr, log.ptr, s.parts.ptr, s.counter.ptr, self.c.logged as u64, 0, pos,
                ];
                // SAFETY: recurrent.rs's parameters
                unsafe { k.recurrent.launch(NVH * 2, (512, 1), t * (HS * 12 + 128), &args)? };
                output(o)
            }
            (Mixer::Attention { input: i, output: o, index, index_long: _, norms }, Memory::Attention { k: keys, v: values, raw, pooled }) => {
                let chooses = (self.c.tokens.len() + t) / POOL > self.keep;
                if !chooses {
                    input(i, ATTENTION_ROWS)?;
                }
                let [qn, kn, iqn, ikn] = norms;
                // SAFETY: the parameters of dense.rs's `exact` and of attention.rs
                unsafe {
                    k.exact.launch(INDEX_ROWS / 8, (256, 1), t * 256, &[index.ptr, s.x.ptr, s.index.ptr, INDEX_ROWS as u64])?;
                    let mut args =
                        [&s.rows, &s.index, qn, kn, iqn, ikn, &self.rope, &s.q, keys, values, &s.iq, raw, pooled].map(|b| b.ptr).to_vec();
                    args.push(pos);
                    let home = self.home(attention(l));
                    args.extend(home);
                    let prepare = if chooses { (&self.k.index, IXH + 2) } else { (&self.k.prepare, NQH + NKV + IXH + 2) };
                    prepare.0.launch(t * prepare.1, (256, 1), 32 + HD * 4, &args)?;
                    let notes = self.c.notes.as_ref().and_then(|n| READS.iter().position(|r| *r == l).map(|i| (n, &n.lists[i])));
                    let attn = attention(l);
                    let mut list = &self.long.1.list;
                    if chooses {
                        let save = notes.filter(|(n, _)| self.keep <= n.cap);
                        if let Some((_, dest)) = save {
                            list = dest;
                        } else if self.keep <= KEEP {
                            list = &self.c.prev_lists[attn];
                        }
                        let prev = if self.c.prev_scored.get() > 0 && self.c.kept > 0 && self.c.kept <= self.c.prev_scored.get() && self.c.prev_keep.get() == self.keep && self.keep <= KEEP {
                            list.ptr + ((self.c.kept - 1) * self.keep * 4) as u64
                        } else {
                            0
                        };
                        // few cores can choose, so the others do the matrix meanwhile
                        self.score(t, self.c.tokens.len(), s.iq.ptr, pooled, false, None)?;
                        self.choose_beside(t, self.long.1.scores.ptr, i, list, save.is_some(), prev)?;
                        self.k.cells.launch(t * (NQH + NKV), (256, 1), 32 + HD * 4, &args)?;
                    }
                    let asked = chooses;
                    if let Some((notes, _)) = notes {
                        notes.scored.set(if asked && self.keep <= notes.cap { t } else { 0 });
                        notes.scored_keep.set(self.keep);
                    }
                    if let (true, Some(far)) = (asked, self.c.far.as_ref().filter(|f| f.full())) {
                        far.bring(attention(l), list, None, t * self.keep, &far.places, [keys, values])?;
                        list = &far.places;
                    }
                    let [own, ring, base] = home;
                    let args = [s.q.ptr, keys.ptr, values.ptr, s.shares.ptr, s.sums.ptr, list.ptr, self.keep as u64, pos, own, ring, base];
                    self.k.attend.launch(t * NKV * SHARES, (256, 1), ATTEND_SHARED, &args)?;
                    let args = [&s.shares, &s.sums, &s.rows, &s.y, &s.ys].map(|b| b.ptr);
                    self.k.gather.launch(t * NQH, (256, 1), SHARES * 8, &args)?;
                }
                output(o)
            }
            _ => bail!("layer {l} has the memory of another kind"),
        }
    }

    /// Rates all index blocks for `t` tokens from `position` on, if they have to choose. `iq`: their queries.
    pub fn score(&self, t: usize, position: usize, iq: u64, pooled: &Buffer, long: bool, to: Option<&Buffer>) -> Result<bool> {
        let blocks = (position + t) / POOL;
        if blocks <= self.keep {
            return Ok(false);
        }
        self.score_blocks(t, blocks, iq, pooled, long, to.unwrap_or(&self.long.1.scores))?;
        Ok(true)
    }
    /// The same for the first `blocks`, however few.
    fn score_blocks(&self, t: usize, blocks: usize, iq: u64, pooled: &Buffer, long: bool, to: &Buffer) -> Result<()> {
        let (kernel, warps, cap) = if long {
            (&self.k.score_read, 8, 160)
        } else if t == 1 {
            (&self.k.score_1, 1, 320)
        } else if t <= 4 {
            (&self.k.score_4, 4, 240)
        } else {
            (&self.k.score, 8, 160 / t.div_ceil(8))
        };
        let parts = blocks.div_ceil(32).min(cap);
        let args = [iq, pooled.ptr, to.ptr, (self.context / POOL) as u64, t as u64, blocks as u64, parts as u64];
        // SAFETY: choose.rs's parameters
        unsafe {
            if long {
                kernel.launch(t.div_ceil(32) * parts, (256, 1), (32 * IXH + 32) * (IXD + 8) * 2, &args)?;
            } else {
                kernel.launch(t.div_ceil(warps) * parts, ((warps * 32) as u32, 1), warps * IXH * IXD * 4 + 32 * (IXD * 4 + 16), &args)?;
            }
        }
        Ok(())
    }

    /// Lists the index blocks that `t` tokens look at, if they have to choose: says if so. `to`: where the scores go, if
    /// somebody wants them after.
    pub fn choose(&self, t: usize, position: usize, iq: u64, pooled: &Buffer, long: bool, to: Option<&Buffer>) -> Result<bool> {
        let asked = self.score(t, position, iq, pooled, long, to)?;
        if asked {
            let s = &self.long.1;
            self.choose_from(t, position, to.unwrap_or(&s.scores).ptr, &s.list, self.keep)?;
        }
        Ok(asked)
    }
    /// How many GPU blocks look for a token's best index blocks.
    fn choosers(&self, t: usize, position: usize, keep: usize) -> usize {
        let blocks = (position + 1) / POOL;
        // from `raiko lab -k choose`
        let parts = match blocks { 0..8192 => 1, 8192..32768 => 4, 32768..98304 => 8, _ => CHOOSERS };
        if blocks / parts <= keep || t * parts * keep * 8 > self.long.1.some.bytes { 1 } else { parts }
    }
    /// `choose_from` for a short pass at the end of the tokens, and an attention layer's first matrix.
    fn choose_beside(&self, t: usize, scores: u64, w: &Dense, list: &Buffer, save_scores: bool, prev: u64) -> Result<()> {
        let (s, long, position) = (&self.w, &self.long.1, self.c.tokens.len());
        let parts = self.choosers(t, position, self.keep);
        let cap = (long.some.bytes / (t * 8)).min(8192);
        let use_filter = parts > 1 && self.keep <= KEEP && cap >= self.keep * 4;
        let to = if parts > 1 { &long.some } else { list };
        let stride = (self.context / POOL) as u64;
        let [t64, keep, parts64] = [t, self.keep, parts].map(|n| n as u64);
        let k = self.k.of(t);
        let kernel = match w { Dense::Eight(_) => &k.choose_dense, Dense::Six(_) => &k.choose_six };
        let bounds_ptr = if use_filter { long.bounds.ptr } else { 0 };
        let cap_arg = if use_filter { cap as u64 } else { save_scores as u64 };
        let args = [
            &[scores, stride, to.ptr, bounds_ptr, cap_arg, keep, position as u64, parts64], &pointers(w.slice())[..],
            &[s.xq.ptr, s.xs.ptr, s.rows.ptr, ATTENTION_ROWS as u64],
        ].concat();
        // SAFETY: choose.rs's parameters
        unsafe {
            if use_filter {
                self.k.choose_seed.launch(t, (256, 1), 1024 + 64 + 8 + 128 + 1024 * 8, &[scores, stride, prev, keep, long.bounds.ptr, keep, position as u64])?;
            }
            kernel.launch(t * parts + 480, (256, 1), t * N * 9 / 8, &args)?;
            if parts > 1 {
                let out_scores = if save_scores { list.ptr + (t * self.keep * 4) as u64 } else { 0 };
                if use_filter {
                    let shared = 1024 + 64 + 8 + self.keep.next_power_of_two() * 8;
                    self.k.choose_filter_final.launch(t, (256, 1), shared, &[scores, stride, long.some.ptr, long.bounds.ptr, list.ptr, out_scores, t64, keep, position as u64, cap as u64])?;
                } else {
                    self.k.choose_final.launch(t, (256, 1), 1024 + 64 + 16, &[long.some.ptr, list.ptr, out_scores, t64, keep, parts64])?;
                }
            }
        }
        Ok(())
    }
    /// The same from their scores. Among many blocks several GPU blocks look for a token, and then one among what they found.
    fn choose_from(&self, t: usize, position: usize, scores: u64, list: &Buffer, keep: usize) -> Result<()> {
        const SHARED: usize = 1024 + 64 + 16;
        let (stride, some) = ((self.context / POOL) as u64, &self.long.1.some);
        let parts = self.choosers(t, position, keep);
        // SAFETY: choose.rs's parameters
        unsafe {
            if parts == 1 {
                return self.k.choose.launch(t, (256, 1), SHARED, &[scores, stride, list.ptr, keep as u64, position as u64]);
            }
            let [t64, keep, parts64] = [t, keep, parts].map(|n| n as u64);
            self.k.choose_some.launch(t * parts, (256, 1), SHARED, &[scores, stride, some.ptr, t64, keep, position as u64, parts64])?;
            self.k.choose_final.launch(t, (256, 1), SHARED, &[some.ptr, list.ptr, 0, t64, keep, parts64])
        }
    }

    fn experts(&self, t: usize, l: &Layer) -> Result<()> {
        let (s, k) = (&self.w, &self.k.of(t));
        let ptr = |b: &[Buffer]| b.iter().map(|b| b.ptr).collect::<Vec<_>>();
        // SAFETY: experts.rs's parameters
        unsafe {
            let [gq, gs] = &l.shared_gate_up;
            let args = [&l.router, gq, gs, &s.x, &s.xq, &s.xs, &s.logits, &s.weight, &s.shared_h, &s.plan, &s.route_counter].map(|b| b.ptr);
            k.route.launch(ROUTE_BLOCKS, (256, 1), 1024 + t * 256, &args)?;
            let args = [ptr(&l.gate_up.0), [&s.xq, &s.xs, &s.shared_h, &s.h, &s.hs, &s.plan].map(|b| b.ptr).to_vec()].concat();
            k.gate_up[format(l.gate_up.1)].launch((t * TOPK * 16).min(320), (256, 1), t * (N * 5 / 4 + 256), &args)?;
            let args = [ptr(&l.down.0), ptr(&l.shared_down), [&s.h, &s.hs, &s.weight, &s.plan, &s.last].map(|b| b.ptr).to_vec()].concat();
            k.down[format(l.down.1)].launch(N.div_ceil(DOWN_ROWS), (DOWN_ROWS as u32 * 16, 1), t * (TOPK + 1) * (FF * 5 / 4 + 4), &args)
        }
    }

    /// For checks: the bytes of memory that all launches of a kernel in a pass of `t` tokens have to read, if the layers use so
    /// many experts each. Nothing for those that only read what others have just made.
    pub fn reads(&self, kernel: &str, t: usize, used: &[usize]) -> usize {
        let whole = |b: &[Buffer]| b.iter().map(|b| b.bytes).sum::<usize>();
        // a part of the experts, for each layer
        let experts = |of: &dyn Fn(&Layer) -> usize| self.layers.iter().zip(used).map(|(l, n)| of(l) / NEXP * n).sum();
        let mixers = |recurrent: &dyn Fn(&Mixer) -> usize| self.layers.iter().map(|l| recurrent(&l.mixer)).sum::<usize>();
        let len = self.c.tokens.len();
        match kernel {
            "head" => whole(&self.head.1),
            "dense_2048" => mixers(&|m| match m { Mixer::Recurrent { input: Dense::Eight(b), .. } | Mixer::Attention { input: Dense::Eight(b), .. } => whole(b), _ => 0 }),
            "dense_4096" => mixers(&|m| match m { Mixer::Recurrent { output: Dense::Eight(b), .. } | Mixer::Attention { output: Dense::Eight(b), .. } => whole(b), _ => 0 }),
            "six_2048" => mixers(&|m| match m { Mixer::Recurrent { input: Dense::Six(b), .. } | Mixer::Attention { input: Dense::Six(b), .. } => whole(b), _ => 0 }),
            "six_4096" => mixers(&|m| match m { Mixer::Recurrent { output: Dense::Six(b), .. } | Mixer::Attention { output: Dense::Six(b), .. } => whole(b), _ => 0 }),
            "exact" => self.ngram.input.bytes + mixers(&|m| if let Mixer::Attention { index, .. } = m { index.bytes } else { 0 }),
            // and the streams, which it also writes
            "mix" => (2 * self.layers.len() + 1) * (D * 4 * t * 2) + self.layers.iter().flat_map(|l| &l.mix).chain([&self.head.0]).map(|m| whole(&m.0[..5])).sum::<usize>(),
            "recurrent" => mixers(&|m| if let Mixer::Recurrent { rest, .. } = m { NVH * HS * HS * 4 + whole(rest) } else { 0 }),
            "attention_attend" => mixers(&|m| if let Mixer::Attention { .. } = m { t * len.min(self.keep * POOL) * self.kv_row() * 2 } else { 0 }),
            "choose_score" => mixers(&|m| if let Mixer::Attention { .. } = m { len / POOL * IXD * 2 } else { 0 }),
            "route" => self.layers.iter().map(|l| l.router.bytes + whole(&l.shared_gate_up)).sum(),
            "gate_up" => experts(&|l| whole(&l.gate_up.0)),
            "down" => experts(&|l| whole(&l.down.0)) + self.layers.iter().map(|l| whole(&l.shared_down)).sum::<usize>(),
            _ => 0,
        }
    }

    /// For checks: where `route` leaves its plan, the layer's last.
    pub fn plan(&self) -> &Buffer {
        &self.w.plan
    }

    /// The experts `route` chose, TOPK a token.
    fn picks(&self, t: usize) -> Result<Vec<f32>> {
        let plan: Vec<i32> = self.w.plan.read_f32(PLAN + WIDE * TOPK * (1 + WIDE))?.iter().map(|v| v.to_bits() as i32).collect();
        let mut picks = vec![-1.0; t * TOPK];
        for job in 0..plan[0] as usize {
            for p in &plan[PLAN + WIDE * TOPK + job * WIDE..][..WIDE] {
                if let Some(pick) = usize::try_from(*p).ok().and_then(|p| picks.get_mut(p)) {
                    *pick = plan[PLAN + job] as f32;
                }
            }
        }
        Ok(picks)
    }

    fn add_ngram(&self, t: usize) -> Result<()> {
        let (s, n, pos) = (&self.w, &self.ngram, self.c.tokens.len() as u64);
        // SAFETY: the parameters of dense.rs's `exact` and of ngram.rs
        unsafe {
            self.k.of(t).exact.launch(NGRAM_ROWS / 8, (256, 1), t * 256, &[n.input.ptr, s.words.ptr, s.rows.ptr, NGRAM_ROWS as u64])?;
            let [kn, qn, cn] = &n.norms;
            let mut args = [&s.streams, &s.last, &s.inject, &s.rows, kn, qn, cn, &self.words].map(|b| b.ptr).to_vec();
            args.push(pos);
            self.k.ngram_gate.launch(t * HC, (1024, 1), 512, &args)?;
            self.k.ngram_conv.launch(t * 32, (256, 1), 0, &[s.streams.ptr, self.words.ptr, n.conv.ptr, pos])
        }
    }

    /// Takes 1 to WIDE more tokens and leaves the logits after the last `rows` of them on the GPU. With `inputs`, every layer starts from those
    /// streams instead of the ones the layer before made; `tap` sees what the layers do.
    pub fn forward(&mut self, tokens: &[usize], rows: usize, inputs: Option<&[Vec<f32>]>, mut tap: Option<Tap>) -> Result<()> {
        let t = tokens.len();
        ensure!(fit(t) == t && (1..=t).contains(&rows), "{t} tokens in one pass");
        ensure!(self.c.tokens.len() + t <= self.most(), "more than the {} tokens there is room for", self.most());
        ensure!(!self.c.broken, "the last pass failed: start over, or go back to a snapshot");
        self.settle(tokens)?;
        let (mut streams, mut words) = (vec![], vec![]);
        // all that an n-gram needs
        let mut all = self.c.tokens[self.c.tokens.len().saturating_sub(NGRAM)..].to_vec();
        let mut row = vec![0.0; N];
        for &token in tokens {
            self.views.embed(self.m, self.m.gguf.tensor("token_embd.weight")?, token, &mut row);
            (0..HC).for_each(|_| streams.extend_from_slice(&row));
        }
        self.c.broken = true;
        self.w.streams.write(0, &streams)?;
        self.make_room(t)?;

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
            if l == self.m.ngram_layer {
                // they are far apart in a large table, and the GPU is busy with the layers before
                for &token in tokens {
                    all.push(token);
                    words.extend(self.m.ngram(&all)?);
                }
                self.w.words.write(0, &words)?;
                if fresh {
                    self.w.last.clear()?;
                    self.w.inject.clear()?;
                }
                self.add_ngram(t)?;
                fresh = true;
            }
            let (Mixer::Recurrent { input, .. } | Mixer::Attention { input, .. }) = &layer.mixer;
            self.mix(t, &layer.mix[0], fresh, input.first_two())?;
            see(&mut tap, "mixer_in", l, &self.w.x, N)?;
            self.note(l, false, &self.w.x, self.c.tokens.len(), t)?;
            self.mixer(t, l)?;
            self.note(l, true, &self.w.iq, self.c.tokens.len(), t)?;
            see(&mut tap, "mixer_out", l, &self.w.last, N)?;
            self.mix(t, &layer.mix[1], false, [&layer.router, &layer.shared_gate_up[0]])?;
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
            self.w.streams.write(0, &inputs[self.layers.len()])?;
            fresh = true;
        }
        self.mix(t, &self.head.0, fresh, self.head.1.each_ref())?;
        self.note_hidden(&self.w.x, self.c.tokens.len(), t)?;
        see(&mut tap, "final", self.layers.len(), &self.w.x, N)?;
        let at = |b: &Buffer, n: usize| b.ptr + ((t - rows) * n) as u64;
        // SAFETY: both hold `rows` rows from there on
        unsafe { self.head([at(&self.w.xq, N), at(&self.w.xs, N / 8)], rows)? };
        self.gpu.sync()?;
        ensure!(self.w.counter.read_f32(2)?[1].to_bits() == 0, "the blocks of a kernel gave up waiting for each other");
        let chose = (self.c.tokens.len() + t) / POOL > self.keep && self.keep <= KEEP;
        self.c.prev_scored.set(if chose { t } else { 0 });
        self.c.prev_keep.set(self.keep);
        self.c.tokens.extend(tokens);
        self.c.broken = false;
        self.c.kept = t;
        self.c.logged = t;
        Ok(())
    }

    /// Logits of `rows` int8 rows, for `top`: of all tokens, or of those that the quick head finds likely.
    ///
    /// # Safety
    /// The pointers must be to that many rows and their scales.
    unsafe fn head(&self, x: [u64; 2], rows: usize) -> Result<()> {
        self.asked.set((x, rows));
        let Some(quick) = &self.quick else { return self.whole_head() };
        self.whole.set(false);
        let (s, [q, d], [tokens, scores, cut]) = (&self.w, &self.head.1, &self.w.likely);
        // SAFETY: the parameters of dense.rs's `coarse`, of top.rs and of dspine.rs's `spine_sift`
        unsafe {
            self.k.of(rows).coarse.launch(640, (256, 1), rows * N * 9 / 8, &[quick[0].ptr, quick[1].ptr, x[0], x[1], s.out.ptr, VOCAB as u64])?;
            self.k.top.launch(rows * LANES / 256, (256, 1), 0, &[s.out.ptr, s.top.ptr])?;
            self.k.sift.launch(rows, (256, 1), 128, &[s.top.ptr, tokens.ptr, cut.ptr])?;
            self.k.judge.launch(rows * CANDIDATES / 8, (256, 1), 0, &[q.ptr, d.ptr, x[0], x[1], tokens.ptr, scores.ptr])
        }
    }
    fn whole_head(&self) -> Result<()> {
        let ([q, d], (x, rows)) = (&self.head.1, self.asked.get());
        self.whole.set(true);
        // SAFETY: dense.rs's parameters, and `head` was given the pointers
        unsafe { self.k.of(rows).dense_2048.launch(640, (256, 1), rows * N * 9 / 8, &[q.ptr, d.ptr, x[0], x[1], self.w.out.ptr, VOCAB as u64]) }
    }

    /// The head's int8 rows and their scales.
    pub fn head_rows(&self) -> &[Buffer; 2] {
        &self.head.1
    }

    /// All logits of the last pass, one row after the other.
    pub fn logits(&self, rows: usize) -> Result<Vec<f32>> {
        if !self.whole.get() {
            self.whole_head()?;
        }
        self.w.out.read_f32(rows * VOCAB)
    }

    /// The `k` best tokens of each row, best first.
    pub fn top(&self, rows: usize, k: usize) -> Result<Vec<Vec<(usize, f32)>>> {
        if !self.whole.get() && k <= CERTAIN {
            let mut landing = self.w.landing.borrow_mut();
            let tokens = landing.start::<f32>(&self.w.likely[0], rows * CANDIDATES)?.wait()?.to_vec();
            let cuts = landing.start::<f32>(&self.w.likely[2], rows)?.wait()?.to_vec();
            let scores = landing.start::<f32>(&self.w.likely[1], rows * CANDIDATES)?.wait()?;
            let best: Vec<_> = scores.chunks_exact(CANDIDATES).zip(tokens.chunks_exact(CANDIDATES)).map(|(v, i)| best_of([(v, i)], k)).collect();
            // could a token that is not among them belong to the best?
            if best.iter().zip(cuts).all(|(best, cut)| best.get(k - 1).is_some_and(|b| b.1 > cut + MARGIN)) {
                return Ok(best);
            }
            self.unsure.set(self.unsure.get() + 1);
        }
        if !self.whole.get() {
            self.whole_head()?;
        }
        // SAFETY: top.rs's parameters
        unsafe { self.k.top.launch(rows * LANES / 256, (256, 1), 0, &[self.w.out.ptr, self.w.top.ptr])? };
        let mut landing = self.w.landing.borrow_mut();
        let all = landing.start::<f32>(&self.w.top, rows * 5 * LANES)?.wait()?;
        all.chunks_exact(5 * LANES).enumerate().map(|(row, v)| {
            let Some(best) = best_of_lanes(v, k) else {
                // a lane had three of them (or some are NaN)
                let all = self.w.out.read_f32((row + 1) * VOCAB)?;
                let all = &all[row * VOCAB..];
                return Ok(crate::model::reference::top(all, k).into_iter().map(|i| (i, all[i])).collect());
            };
            Ok(best)
        }).collect()
    }
}

/// The `k` best of what top.rs leaves of a row, unless a lane had three that may belong to them. Of equal ones the lower number.
pub fn best_of_lanes(v: &[f32], k: usize) -> Option<Vec<(usize, f32)>> {
    let best = best_of([0, 2].map(|at| v[at * LANES..][..2 * LANES].split_at(LANES)), k);
    let third = largest(&v[4 * LANES..]);
    (best.len() == k && best[k - 1].1 > third).then_some(best)
}

/// The largest value. NaN counts for nothing.
fn largest(v: &[f32]) -> f32 {
    // eight at a time: the compiler makes that one instruction, but not a plain `fold`
    let mut m = [f32::NEG_INFINITY; 8];
    let (chunks, rest) = v.as_chunks::<8>();
    for c in chunks {
        for (m, c) in m.iter_mut().zip(c) {
            *m = if *c > *m { *c } else { *m };
        }
    }
    m.iter().chain(rest).fold(f32::NEG_INFINITY, |a, b| if *b > a { *b } else { a })
}

/// The `k` best of values and their tokens, best first; of equals, the first token.
fn best_of<const LISTS: usize>(lists: [(&[f32], &[f32]); LISTS], k: usize) -> Vec<(usize, f32)> {
    const PART: usize = 128;
    let mut tops: Vec<f32> = lists.iter().flat_map(|(v, _)| v.chunks(PART).map(largest)).collect();
    let parts = tops.clone();
    // k parts have a value at least this large, so the k best are too, and all others can be passed over
    let least = if (1..=tops.len()).contains(&k) { *tops.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a)).1 } else { f32::NEG_INFINITY };
    let mut best = vec![];
    let all = lists.iter().flat_map(|(v, i)| v.chunks(PART).zip(i.chunks(PART)));
    for ((values, tokens), _) in all.zip(&parts).filter(|(_, top)| **top >= least) {
        best.extend(values.iter().zip(tokens).filter(|(v, _)| **v >= least).map(|(v, i)| (i.to_bits() as usize, *v)));
    }
    best.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    best.truncate(k);
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_best() {
        let mut x = 1u32;
        let mut noise = |n: usize, kinds: u32| -> Vec<f32> {
            let mut one = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; (x % kinds) as f32 - 2500.0 };
            (0..n).map(|_| one()).collect()
        };
        for (k, kinds) in [1, 16, 20, 64, 100].into_iter().flat_map(|k| [3, 5000, 1 << 24].map(|kinds| (k, kinds))) {
            for spread in [false, true] {
                let (mut a, b) = (noise(LANES, kinds), noise(LANES, kinds));
                if spread {
                    // the best of k parts are the k best: nothing else is left over
                    a.chunks_mut(128).take(k).enumerate().for_each(|(i, a)| a[i % 128] = 1e9 + i as f32 * 1e3);
                }
                let tokens = |first: u32| (0..LANES as u32).map(|i| f32::from_bits(first + i)).collect::<Vec<_>>();
                let (ta, tb) = (tokens(0), tokens(LANES as u32));
                let mut want: Vec<(usize, f32)> = a.iter().chain(&b).copied().enumerate().collect();
                want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                assert_eq!(best_of([(&a, &ta), (&b, &tb)], k), want[..k]);
                assert_eq!(largest(&a), a.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            }
        }
    }
}
