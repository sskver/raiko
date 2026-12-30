//! Long passes for prompts: up to MAXREAD tokens go through each layer at once, on the tensor cores.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::both::PAIR_SHARES;
use crate::dflash::TAPS;
use crate::engine::*;
use crate::gpu::{Buffer, Gpu, Kernel, Module};
use crate::model::*;

/// Tokens the n-gram layer and the raw index keys take at once: they go through rings of 2048 rows.
const RINGED: usize = 1528;
/// What a block of kernels/tile.rs takes: tokens, rows, bytes of shared memory.
const TILE: usize = 192;
pub const TILE_ROWS: usize = 128;
pub const TILE_GAIN: f32 = 64.0;
/// Rows of the router with the shared expert's gate, in whole tiles.
const ROUTER_ROWS: usize = (NEXP + 1).next_multiple_of(TILE_ROWS);
const TILE_SHARED: usize = 2 * (TILE + TILE_ROWS) * 144;
/// Rows of the hyper-connection's down projection, and of beta and alpha, with the empty ones that fill the tile.
pub const LOW_ROWS: usize = 384;
pub const GATE_ROWS: usize = 128;
/// Tokens attention takes at once: its shares need a lot of memory.
const ATTEND: usize = 64;
const PICKS: usize = TOPK + 1;

pub struct Kernels {
    tile: [Kernel; 5],
    start: Kernel,
    streams: Kernel,
    low: Kernel,
    mixed: Kernel,
    gate: Kernel,
    sum: Kernel,
    pick: Kernel,
    recurrent_prepare: Kernel,
    recurrent: Kernel,
    recurrent_out: Kernel,
    attend: Kernel,
    attend_pair: Kernel,
    gather_pair: Kernel,
    choose_pair: Kernel,
    gather: Kernel,
}

pub struct Work {
    embed: Buffer,
    r: Buffer,
    /// normed streams, f16
    n: Buffer,
    /// other inputs of matrices, f16
    h: Buffer,
    x: Buffer,
    half_x: Buffer,
    low: Buffer,
    rows: Buffer,
    index_rows: Buffer,
    last: Buffer,
    inject: Buffer,
    q: Buffer,
    iq: Buffer,
    part: Buffer,
    sums: Buffer,
    ids: Buffer,
    weight: Buffer,
    /// rows for each pick, then for each token's shared expert
    made: Buffer,
    place: Buffer,
    /// 0, 1, 2, ..: the tokens in their own order
    order: Buffer,
    all: Buffer,
    index: Buffer,
    tasks: Buffer,
    pub taps: Buffer,
    /// tokens one long pass can take
    pub most: usize,
    /// for ATTEND tokens: how each index block suits them, and the best ones
    pub scores: Buffer,
    pub list: Buffer,
    counts: Buffer,
}

impl Kernels {
    pub fn new(gpu: &Gpu, large: &Module) -> Result<Self> {
        let tiles = gpu.module(PTX, Some(168))?;
        let k = |name: &str| large.kernel(name);
        let kernels = Self {
            tile: [tiles.kernel("tile_4")?, tiles.kernel("tile_5")?, tiles.kernel("tile_6")?, tiles.kernel("tile_8")?, tiles.kernel("tile_16")?],
            start: k("read_start")?,
            streams: k("read_streams")?,
            low: k("read_low")?,
            mixed: k("read_mixed")?,
            gate: k("read_gate")?,
            sum: k("read_sum")?,
            pick: k("read_pick")?,
            recurrent_prepare: k("recurrent_prepare")?,
            recurrent: k("recurrent_read")?,
            recurrent_out: k("recurrent_out")?,
            attend: k("attention_attend_read")?,
            attend_pair: k("attention_pair")?,
            gather_pair: k("attention_gather_pair")?,
            choose_pair: k("choose_pair")?,
            gather: k("attention_gather_read")?,
        };
        kernels.attend.prefer_shared()?;
        kernels.attend_pair.prefer_shared()?;
        Ok(kernels)
    }
}

impl Work {
    pub fn new(gpu: &Gpu, context: usize, keep: usize, most: usize) -> Result<Self> {
        let floats = |n: usize| gpu.zeros(n * most * 4);
        let halves = |n: usize| gpu.zeros(n * most * 2);
        // a task for each expert and TILE tokens
        let tasks = NEXP + most * TOPK / TILE;
        Ok(Self {
            embed: floats(N)?,
            r: floats(D)?,
            n: halves(D)?,
            h: halves(PICKS * FF)?,
            x: floats(N)?,
            half_x: halves(N)?,
            low: floats(LOW_ROWS)?,
            rows: floats(RECURRENT_ROWS)?,
            index_rows: floats(INDEX_ROWS)?,
            last: floats(N)?,
            inject: floats(HC)?,
            q: floats(NQH * HD)?,
            iq: floats(IXH * IXD)?,
            part: gpu.alloc(ATTEND * NQH * SHARES * HD * 4)?,
            sums: gpu.alloc(ATTEND * NQH * SHARES * 2 * 4)?,
            ids: floats(TOPK)?,
            weight: floats(PICKS)?,
            made: floats(PICKS * N)?,
            place: floats(PICKS * 2)?,
            order: gpu.upload(&(0..(most * TOPK) as u32).collect::<Vec<_>>())?,
            most,
            all: floats(1)?,
            index: floats(TOPK)?,
            tasks: gpu.zeros(tasks * 12)?,
            taps: floats(TAPS.len() * N)?,
            scores: gpu.alloc(ATTEND * context / POOL * 4)?,
            list: gpu.alloc(ATTEND * keep * 4)?,
            counts: gpu.zeros(ATTEND / 2 * 4)?,
        })
    }
}

/// `count` tokens from `first` on through one matrix, for kernels/tile.rs.
fn tasks(matrix: usize, first: usize, count: usize) -> impl Iterator<Item = u32> {
    (0..count).step_by(TILE).flat_map(move |i| [matrix as u32, (first + i) as u32, (count - i).min(TILE) as u32])
}

/// Sorts picks by expert. Gives each sorted pick's token; the tasks; and for each token its rows in that order, with
/// their ranks, the shared expert's last.
fn group(ids: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut count = [0; NEXP];
    ids.iter().for_each(|&e| count[e as usize] += 1);
    let (mut first, mut all) = ([0; NEXP], vec![]);
    let mut sum = 0;
    for e in 0..NEXP {
        first[e] = sum;
        all.extend(tasks(e, sum, count[e]));
        sum += count[e];
    }
    let (mut index, mut place) = (vec![0; ids.len()], Vec::with_capacity(ids.len() / TOPK * PICKS * 2));
    for (token, picks) in ids.chunks_exact(TOPK).enumerate() {
        let mut ranks: [usize; TOPK] = std::array::from_fn(|r| r);
        ranks.sort_unstable_by_key(|&r| picks[r]);
        for r in ranks {
            let at = &mut first[picks[r] as usize];
            index[*at] = token as u32;
            place.extend([*at as u32, r as u32]);
            *at += 1;
        }
        place.extend([(ids.len() + token) as u32, TOPK as u32]);
    }
    (index, all, place)
}

/// How many of `left` tokens the next long pass takes; 0 if it is not worth one.
pub fn pass(left: usize, most: usize) -> usize {
    if left < 32 {
        return 0;
    }
    // recurrent_read keeps the last three tokens' inputs in a ring of 16 rows, and they must not land on the three of
    // the pass before, which another block may still be reading
    let n = left.min(most);
    match n % 16 {
        0..3 => n - n % 16 - 3,
        r @ 14.. => n - (r - 13),
        _ => n,
    }
}

impl Engine<'_> {
    /// x is f16, y f32.
    #[allow(clippy::too_many_arguments)]
    fn tile(&self, w: &[u64; 4], bits: usize, width: usize, rows: usize, tasks: (&Buffer, usize), index: &Buffer, x: u64, y: u64) -> Result<()> {
        let k = &self.long.0.tile[match bits { 8 => 3, 16 => 4, b => b - 4 }];
        let args = [w[0], w[1], w[2], w[3], width as u64, rows as u64, tasks.0.ptr, index.ptr, x, width as u64, y];
        // SAFETY: tile.rs's parameters
        unsafe { k.launch(tasks.1 * rows / TILE_ROWS, (384, 1), TILE_SHARED, &args) }
    }
    /// All `t` tokens through a Q8 matrix.
    fn dense(&self, w: &[Buffer; 2], width: usize, rows: usize, t: usize, x: &Buffer, y: &Buffer) -> Result<()> {
        let w8 = &self.long.1;
        self.tile(&[w[0].ptr, 0, w[1].ptr, 0], 8, width, rows, (&w8.all, t.div_ceil(TILE)), &w8.order, x.ptr, y.ptr)
    }

    fn read_mix(&self, t: usize, w: &Mix, write: bool) -> Result<()> {
        let (k, s) = &self.long;
        let [norm, dq, ds, uq, us] = &w.0;
        // SAFETY: the parameters of read.rs and tile.rs
        unsafe {
            k.streams.launch(t * HC, (256, 1), 32, &[s.r.ptr, s.last.ptr, s.inject.ptr, norm.ptr, s.n.ptr, write as u64])?;
            self.lap("mix streams")?;
            self.tile(&[dq.ptr, 0, ds.ptr, 0], 8, D, LOW_ROWS, (&s.all, t.div_ceil(TILE)), &s.order, s.n.ptr, s.low.ptr)?;
            self.lap("mix down")?;
            k.low.launch(t, (256, 1), 0, &[&s.low, &s.h, &s.inject].map(|b| b.ptr))?;
            self.tile(&[uq.ptr, 0, us.ptr, 0], 8, LR, D, (&s.all, t.div_ceil(TILE)), &s.order, s.h.ptr, s.rows.ptr)?;
            self.lap("mix up")?;
            k.mixed.launch(t * 8, (256, 1), 0, &[&s.n, &s.rows, &s.x, &s.half_x].map(|b| b.ptr))?;
        }
        self.lap("mix gates")
    }

    fn read_mixer(&self, t: usize, l: usize) -> Result<()> {
        let (k, s) = &self.long;
        let pos = self.tokens.len();
        match &self.layers[l].mixer {
            Mixer::Recurrent { input, output, rest, history, state, log } => {
                self.dense(input, N, RECURRENT_ROWS, t, &s.half_x, &s.rows)?;
                self.lap("recurrent in")?;
                let [gq, gs, conv, a, dt, norm] = rest;
                self.tile(&[gq.ptr, 0, gs.ptr, 0], 8, N, GATE_ROWS, (&s.all, t.div_ceil(TILE)), &s.order, s.half_x.ptr, s.low.ptr)?;
                // `made` is free until the experts
                let mut prepare = [&s.rows, &s.low, conv, a, dt, history, &s.made].map(|b| b.ptr).to_vec();
                prepare.extend([pos as u64, t as u64]);
                let args = [s.made.ptr, state.ptr, s.q.ptr, log.ptr, self.logged as u64, t as u64];
                // SAFETY: recurrent.rs's parameters
                unsafe {
                    k.recurrent_prepare.launch(4 * t.div_ceil(32), (256, 1), 0, &prepare)?;
                    self.lap("recurrent prepare")?;
                    k.recurrent.launch(NVH * 2, (512, 1), 0, &args)?;
                    self.lap("recurrent state")?;
                    k.recurrent_out.launch(t * NVH / 2, (256, 1), 32, &[&s.q, &s.rows, norm, &s.h].map(|b| b.ptr))?
                };
                self.lap("recurrent out")?;
                self.dense(output, NVH * HS, N, t, &s.h, &s.last)
            }
            Mixer::Attention { input, output, index: _, index_long, norms, k: keys, v: values, raw, pooled } => {
                self.dense(input, N, ATTENTION_ROWS, t, &s.half_x, &s.rows)?;
                self.lap("attention in")?;
                let [qn, kn, iqn, ikn] = norms;
                // SAFETY: the parameters of dense.rs and attention.rs
                unsafe {
                    self.tile(&[index_long.ptr, 0, 0, 0], 16, N, INDEX_ROWS, (&s.all, t.div_ceil(TILE)), &s.order, s.half_x.ptr, s.index_rows.ptr)?;
                    for first in (0..t).step_by(RINGED) {
                        let count = RINGED.min(t - first);
                        let at = |b: &Buffer, width: usize| b.ptr + (first * width * 4) as u64;
                        let args = [
                            at(&s.rows, ATTENTION_ROWS), at(&s.index_rows, INDEX_ROWS), qn.ptr, kn.ptr, iqn.ptr, ikn.ptr, self.rope.ptr,
                            at(&s.q, NQH * HD), keys.ptr, values.ptr, at(&s.iq, IXH * IXD), raw.ptr, pooled.ptr, (pos + first) as u64,
                        ];
                        self.k.prepare.launch(count * (NQH + NKV + IXH + 2), (256, 1), 32 + HD * 4, &args)?;
                    }
                    self.lap("attention prepare")?;
                    for first in (0..t).step_by(ATTEND) {
                        let n = ATTEND.min(t - first);
                        let q = s.q.ptr + (first * NQH * HD * 4) as u64;
                        let input = s.rows.ptr + (first * ATTENTION_ROWS * 4) as u64;
                        let y = s.h.ptr + (first * NQH * HD * 2) as u64;
                        if self.pairs {
                            let (pos, pairs) = (pos + first, n.div_ceil(2));
                            let listed = self.score(n, pos, s.iq.ptr + (first * IXH * IXD * 4) as u64, pooled, true)?;
                            self.lap("att score")?;
                            if listed {
                                let stride = (self.context / POOL) as u64;
                                let args = [s.scores.ptr, stride, s.list.ptr, s.counts.ptr, self.keep as u64, pos as u64, n as u64];
                                k.choose_pair.launch(pairs, (256, 1), 1024 + 64 + 16, &args)?;
                                self.lap("att choose")?;
                            }
                            let listed = listed as u64;
                            let args = [
                                q, keys.ptr, values.ptr, s.part.ptr, s.sums.ptr, s.list.ptr, s.counts.ptr, self.keep as u64, pos as u64,
                                n as u64, listed, 0,
                            ];
                            let shared = (16 + 64) * (HD + 8) * 2 + 16 * 72 * 2 + 16 * 4;
                            k.attend_pair.launch(pairs * NKV * PAIR_SHARES, (256, 1), shared, &args)?;
                            let args = [s.part.ptr, s.sums.ptr, input, y, s.counts.ptr, pos as u64, listed];
                            k.gather_pair.launch(n * NQH, (256, 1), PAIR_SHARES * 8, &args)?;
                            self.lap("att attend")?;
                            continue;
                        }
                        self.choose(n, pos + first, s.iq.ptr + (first * IXH * IXD * 4) as u64, pooled, true)?;
                        self.lap("att choose")?;
                        let args = [q, keys.ptr, values.ptr, s.part.ptr, s.sums.ptr, s.list.ptr, self.keep as u64, (pos + first) as u64];
                        k.attend.launch(n * NKV * SHARES, (256, 1), 8 * 1280 + 64 * (HD + 8) * 2 + 16 * 72 * 2, &args)?;
                        k.gather.launch(n * NQH, (256, 1), SHARES * 8, &[s.part.ptr, s.sums.ptr, input, y])?;
                        self.lap("att attend")?;
                    }
                }
                self.lap("attention")?;
                self.dense(output, NQH * HD, N, t, &s.h, &s.last)
            }
        }
    }

    fn read_experts(&self, t: usize, l: &Layer) -> Result<()> {
        let (k, s) = &self.long;
        // SAFETY: the parameters of dense.rs and experts.rs
        unsafe {
            let all = (&s.all, t.div_ceil(TILE));
            self.tile(&[l.router_long.ptr, 0, 0, 0], 16, N, ROUTER_ROWS, all, &s.order, s.half_x.ptr, s.rows.ptr)?;
            k.pick.launch(t.div_ceil(8), (256, 1), 0, &[s.rows.ptr, ROUTER_ROWS as u64, s.ids.ptr, s.weight.ptr, t as u64])?;
            self.lap("route")?;
        }
        let ids: Vec<u32> = s.ids.read_f32(t * TOPK)?.iter().map(|v| v.to_bits()).collect();
        // the shared expert needs no picks, and keeps the GPU busy while the host sorts them
        let shared = |b: &Buffer, width: usize| b.ptr + (t * TOPK * width) as u64;
        self.dense(&l.shared_gate_up, N, 2 * FF, t, &s.half_x, &s.rows)?;
        let (index, tasks, place) = group(&ids);
        s.index.write(0, &index)?;
        s.tasks.write(0, &tasks)?;
        s.place.write(0, &place)?;
        self.lap("group, shared gate/up")?;
        let tasks = (&s.tasks, tasks.len() / 3);
        let ptr = |w: &[Buffer; 4]| [w[0].ptr, w[1].ptr, w[2].ptr, w[3].ptr];
        // SAFETY: the parameters of read.rs
        unsafe {
            k.gate.launch(t * 2, (256, 1), 0, &[s.rows.ptr, shared(&s.h, FF * 2)])?;
            self.tile(&ptr(&l.gate_up.0), l.gate_up.1, N, 2 * FF, tasks, &s.index, s.half_x.ptr, s.made.ptr)?;
            self.lap("gate/up")?;
            k.gate.launch(t * TOPK * 2, (256, 1), 0, &[s.made.ptr, s.h.ptr])?;
            let [q, d] = &l.shared_down;
            let all = (&s.all, t.div_ceil(TILE));
            self.tile(&[q.ptr, 0, d.ptr, 0], 8, FF, N, all, &s.order, shared(&s.h, FF * 2), shared(&s.made, N * 4))?;
            self.lap("shared down")?;
            self.tile(&ptr(&l.down.0), l.down.1, FF, N, tasks, &s.order, s.h.ptr, s.made.ptr)?;
            self.lap("down")?;
            k.sum.launch(t * 8, (256, 1), 0, &[&s.made, &s.place, &s.weight, &s.last].map(|b| b.ptr))
        }
    }

    /// Takes `pass(..)` tokens at once and leaves the logits after the last on the GPU. None of them can be taken back.
    /// `tap` sees what the layers do.
    pub fn read(&mut self, tokens: &[usize], mut tap: Option<Tap>) -> Result<()> {
        self.lap("")?;
        let t = tokens.len();
        ensure!(t > 0 && pass(t, self.long.1.most) == t, "{t} tokens in one long pass");
        ensure!(self.tokens.len() + t <= self.context, "more than the {} tokens there is room for", self.context);
        let mut all = self.tokens.clone();
        let before = all.len();
        all.extend(tokens);
        let (mut embed, mut words) = (vec![0.0; t * N], vec![0u16; t * N]);
        let table = self.m.gguf.tensor("token_embd.weight")?;
        let m = self.m;
        embed.par_chunks_exact_mut(N).zip(words.par_chunks_exact_mut(N)).enumerate().try_for_each(|(i, (e, words))| {
            let end = before + i + 1;
            ensure!(all[end - 1] < VOCAB, "token {} is outside the vocabulary", all[end - 1]);
            m.gguf.row(table, all[end - 1], e);
            let e = m.ngram(&all[end.saturating_sub(NGRAM)..end])?;
            words.iter_mut().zip(e).for_each(|(w, e)| *w = half::f16::from_f32(e).to_bits());
            Ok(())
        })?;
        let (k, s) = &self.long;
        let mut see = |name: &str, l: usize, b: &Buffer| match &mut tap {
            Some(tap) => tap(name, l, b.read_f32(t * N)?),
            None => Ok(()),
        };
        self.lap("embed")?;
        s.embed.write(0, &embed)?;
        s.last.write(0, &words)?; // f16
        s.all.write(0, &tasks(0, 0, t).collect::<Vec<_>>())?;
        // SAFETY: the parameters of read.rs, dense.rs and ngram.rs
        unsafe {
            k.start.launch(t * 8, (256, 1), 0, &[s.embed.ptr, s.r.ptr])?;
            // the words wait there until layer 1
            let n = &self.ngram;
            s.embed.copy(0, &s.last, t * N * 2)?;
            for (l, layer) in self.layers.iter().enumerate() {
                let write = l > 0;
                if l == PLE_LAYER {
                    let [kn, qn, cn] = &n.norms;
                    let all = (&s.all, t.div_ceil(TILE));
                    self.tile(&[n.input_long.ptr, 0, 0, 0], 16, N, NGRAM_ROWS, all, &s.order, s.embed.ptr, s.rows.ptr)?;
                    self.lap("n-gram")?;
                    for first in (0..t).step_by(RINGED) {
                        let (count, pos) = (RINGED.min(t - first), (self.tokens.len() + first) as u64);
                        let at = |b: &Buffer, width: usize| b.ptr + (first * width * 4) as u64;
                        let r = at(&s.r, D);
                        let args = [r, at(&s.last, N), at(&s.inject, HC), at(&s.rows, NGRAM_ROWS), kn.ptr, qn.ptr, cn.ptr, n.history.ptr, pos];
                        self.k.ngram_gate.launch(count * HC, (1024, 1), 512, &args)?;
                        self.k.ngram_conv.launch(count * 32, (256, 1), 0, &[r, n.history.ptr, n.conv.ptr, pos])?;
                    }
                }
                self.read_mix(t, &layer.mix[0], write && l != PLE_LAYER)?;
                see("mixer_in", l, &s.x)?;
                if let Some(i) = TAPS.iter().position(|&tap| tap == l) {
                    s.taps.copy(i * s.most * N * 4, &s.x, t * N * 4)?;
                }
                self.read_mixer(t, l)?;
                self.lap("mixer out")?;
                see("mixer_out", l, &s.last)?;
                self.read_mix(t, &layer.mix[1], true)?;
                see("ffn_in", l, &s.x)?;
                self.read_experts(t, layer)?;
                self.lap("sum")?;
                see("ffn_out", l, &s.last)?;
            }
            self.read_mix(t, &self.head.0, true)?;
            see("final", NL, &s.x)?;
            let [q, d] = &self.head.1;
            // the last token's logits
            s.tasks.write(0, &[0u32, 0, 1])?;
            let x = s.half_x.ptr + ((t - 1) * N * 2) as u64;
            self.tile(&[q.ptr, 0, d.ptr, 0], 8, N, VOCAB, (&s.tasks, 1), &s.order, x, self.w.out.ptr)?;
        }
        self.gpu.sync()?;
        self.lap("head")?;
        self.tokens = all;
        self.kept = t;
        self.logged = 0;
        Ok(())
    }
}
