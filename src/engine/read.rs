//! Long passes for prompts: up to MAXREAD tokens go through each layer at once, on the tensor cores.

use std::cell::RefCell;

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::engine::*;
use crate::engine::far::Far;
use crate::engine::gpu::{Buffer, Gpu, Kernel, Module, Place, Store};
use crate::model::*;

/// Tokens of a long pass. They fill 40 tiles: with the 2 tiles of rows of the hyper-connection's down matrix that is a
/// GPU block for each of the 80 cores, and one tile more would take twice as long.
pub const MOST: usize = 40 * TILE;
/// Tokens the n-gram layer and the raw index keys take at once: they go through rings of 2048 rows.
const RINGED: usize = 1528;
/// Shared memory of a block of kernels/tile.rs: two stages.
const TILE_SHARED: usize = 2 * TILE_STAGE;
/// In place of 8 bits: Q8 weights, and results as f16.
const Q8_TO_HALF: usize = 80;
/// Tokens attention takes at once. Each needs memory, but with 64 there are too few blocks of `choose_pair` for the GPU.
pub const ATTEND: usize = 256;
/// The same for tokens that are not in pairs, which is only for checks: those need more memory.
const ALONE: usize = 64;
/// Results that the GPU blocks of one group leave, one for a head and share.
const PARTS: usize = NQH * if ATTEND * PAIR_SHARES > ALONE * SHARES { ATTEND * PAIR_SHARES } else { ALONE * SHARES };

/// Shared memory of a block of kernels/few.rs that takes `tokens`.
const fn few_shared(tokens: usize) -> usize {
    2 * (tokens + TILE_ROWS) * TILE_PITCH
}

pub struct Kernels {
    tile: [Kernel; 8],
    /// experts with few tokens, for 4, 5 and 6 bits: `gate` and `up`, then `down`
    few: [[Kernel; 4]; 2],
    /// dense matrices for FEW and FEW / 2 tokens a block: Q8, f16, then 6-bit mixers
    thin: [[Kernel; 2]; 3],
    /// those for FEW / 2 tokens with half the rows a block
    half: [Kernel; 3],
    /// and the same Q8 matrix by halves of its columns, with 128 or 64 rows a block
    split: [Kernel; 2],
    start: Kernel,
    streams: Kernel,
    low: Kernel,
    mixed: Kernel,
    gate: Kernel,
    sum: Kernel,
    pick: Kernel,
    recurrent_prepare: Kernel,
    recurrent: Kernel,
    chunk_solve: Kernel,
    chunk_run: Kernel,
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
    /// what each stream adds to the gates of the write that follows
    gates: Buffer,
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
    /// a recurrent layer's history as the pass before left it
    old: Buffer,
    place: Buffer,
    /// 0, 1, 2, ..: the tokens in their own order
    order: Buffer,
    /// all tokens of the pass, cut for TILE, FEW and FEW / 2 tokens a block, one list after the other
    all: Buffer,
    index: Buffer,
    tasks: Buffer,
    /// embeddings and n-gram values on their way to the GPU, and picks on their way back
    embeds: RefCell<Store>,
    words: RefCell<Store>,
    picked: RefCell<Store>,
    /// tokens one long pass can take
    pub most: usize,
    /// for ATTEND tokens: how each index block suits them, and the best ones
    pub scores: Buffer,
    pub list: Buffer,
    /// what the first half of the search leaves for the second, for the tokens of a short pass
    pub some: Buffer,
    /// per-token `[lb, b_cut, count, pad]` for exact lower-bound filtering
    pub bounds: Buffer,
    counts: Buffer,
}

impl Kernels {
    pub fn new(gpu: &Gpu, large: &Module, kv: &dyn Fn(&str) -> String) -> Result<Self> {
        let tiles = gpu.module(PTX, Some(168))?;
        let k = |name: &str| large.kernel(name);
        let kernels = Self {
            tile: [tiles.kernel("tile_4")?, tiles.kernel("tile_5")?, tiles.kernel("tile_6")?, tiles.kernel("tile_8")?, tiles.kernel("tile_16")?, tiles.kernel("tile_8_half")?, tiles.kernel("tile_six")?, tiles.kernel("tile_14")?],
            few: [[tiles.kernel("few_4_long")?, tiles.kernel("few_5_long")?, tiles.kernel("few_6_long")?, tiles.kernel("few_14_long")?], [tiles.kernel("few_4")?, tiles.kernel("few_5")?, tiles.kernel("few_6")?, tiles.kernel("few_14")?]],
            thin: [[tiles.kernel("few_8_32")?, tiles.kernel("few_8_16")?], [tiles.kernel("few_16_32")?, tiles.kernel("few_16_16")?], [tiles.kernel("few_six_32")?, tiles.kernel("few_six_16")?]],
            half: [tiles.kernel("few_8_16_half")?, tiles.kernel("few_16_16_half")?, tiles.kernel("few_six_16_half")?],
            split: [tiles.kernel("few_8_16_split")?, tiles.kernel("few_8_16_half_split")?],
            start: k("read_start")?,
            streams: k("read_streams")?,
            low: k("read_low")?,
            mixed: k("read_mixed")?,
            gate: k("read_gate")?,
            sum: k("read_sum")?,
            pick: k("read_pick")?,
            recurrent_prepare: k("recurrent_prepare")?,
            recurrent: k("recurrent_read")?,
            chunk_solve: k("chunk_solve")?,
            chunk_run: k("chunk_run")?,
            recurrent_out: k("recurrent_out")?,
            attend: k(&kv("attention_attend"))?,
            attend_pair: k(&kv("attention_pair"))?,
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
            low: gpu.alloc(most.max(2 * SPLIT) * LR * 4)?,
            gates: floats(HC * HC)?,
            rows: floats(RECURRENT_ROWS)?,
            index_rows: floats(INDEX_ROWS)?,
            last: floats(N)?,
            inject: floats(HC)?,
            q: floats(NQH * HD)?,
            iq: floats(IXH * IXD)?,
            part: gpu.alloc(PARTS * HD * 4)?,
            sums: gpu.alloc(PARTS * 2 * 4)?,
            ids: floats(TOPK)?,
            weight: floats(PICKS)?,
            made: floats(PICKS * N)?,
            old: gpu.zeros(HISTORY * NCH * 4)?,
            place: floats(PICKS * 2)?,
            order: gpu.upload(&(0..(most * TOPK) as u32).collect::<Vec<_>>())?,
            most,
            all: floats(1)?,
            index: floats(TOPK)?,
            tasks: gpu.zeros(tasks * 12)?,
            embeds: RefCell::new(gpu.store(Place::Ram, most * N * 4)?),
            words: RefCell::new(gpu.store(Place::Ram, most * N * 2)?),
            picked: RefCell::new(gpu.store(Place::Ram, most * TOPK * 4)?),
            scores: gpu.alloc(ATTEND * context / POOL * 4)?,
            list: gpu.alloc(ATTEND * keep * 4)?,
            some: gpu.alloc(WIDE * CHOOSERS * keep * 8)?,
            bounds: gpu.zeros(WIDE * 4 * 4)?,
            counts: gpu.zeros(ATTEND / 2 * 4)?,
        })
    }
}

/// `count` tokens from `first` on through one matrix, for kernels/tile.rs.
fn tasks(matrix: usize, first: usize, count: usize, most: usize) -> impl Iterator<Item = [u32; 3]> {
    (0..count).step_by(most).map(move |i| [matrix as u32, (first + i) as u32, (count - i).min(most) as u32])
}

/// `Work::all` for a pass of t tokens.
fn cuts(t: usize) -> Vec<[u32; 3]> {
    [TILE, FEW, FEW / 2].into_iter().flat_map(|most| tasks(0, 0, t, most)).collect()
}

/// Which of the lists of `cuts` a dense matrix with so many rows is done soonest with. From `raiko lab -k few`: what
/// blocks for fewer tokens take of the time of a block of kernels/tile.rs, if there are fewer than the GPU has cores, and
/// if there are many.
fn best_cut(t: usize, rows: usize) -> usize {
    const CORES: usize = 80;
    let blocks = |most: usize| t.div_ceil(most) * rows / TILE_ROWS;
    let whole = 100 * blocks(TILE).div_ceil(CORES);
    let few = (blocks(FEW) / 2).max(40);
    let fewer = (blocks(FEW / 2) * 35 / 100).max(25);
    if whole <= few.min(fewer) { 0 } else if few <= fewer { 1 } else { 2 }
}

/// Are blocks of half as many rows sooner done? As long as each has a core of its own (`raiko lab -k few`).
fn halved(t: usize, rows: usize, cut: usize) -> bool {
    cut == 2 && t.div_ceil(FEW / 2) * rows / (TILE_ROWS / 2) <= 80
}

/// Sorts picks by expert. Gives each sorted pick's token; the tasks, and how many of them, the first, are for
/// kernels/few.rs; and for each token its rows in that order, with their ranks, the shared expert's last.
fn group(ids: &[u32]) -> (Vec<u32>, Vec<[u32; 3]>, usize, Vec<u32>) {
    let mut count = [0; NEXP];
    ids.iter().for_each(|&e| count[e as usize] += 1);
    let (mut first, mut all) = ([0; NEXP], vec![]);
    let mut sum = 0;
    for e in 0..NEXP {
        first[e] = sum;
        all.extend(tasks(e, sum, count[e], TILE));
        sum += count[e];
    }
    let few = all.iter().filter(|t| t[2] as usize <= FEW).count();
    all.sort_by_key(|t| t[2] as usize > FEW);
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
    (index, all, few, place)
}

/// Fewer tokens than this are read sooner in short passes: a long one takes 50 ms even for a few.
const SHORT: usize = 48;

/// How many of `left` tokens the next long pass takes; 0 if it is not worth one.
pub fn pass(left: usize, most: usize) -> usize {
    if left < SHORT {
        return 0;
    }
    left.min(most)
}

impl Engine<'_> {
    /// All `t` tokens through a matrix. x is f16, y f32 (f16 with Q8_TO_HALF).
    #[allow(clippy::too_many_arguments)]
    fn tile(&self, w: [&Buffer; 2], bits: usize, width: usize, rows: usize, t: usize, x: u64, y: u64) -> Result<()> {
        let (k, s) = &self.long;
        let cut = if bits == Q8_TO_HALF { 0 } else { best_cut(t, rows) };
        let half = halved(t, rows, cut);
        let (kernel, most) = match (cut, bits) {
            (0, 8) => (&k.tile[3], TILE),
            (0, 16) => (&k.tile[4], TILE),
            (0, _) => (&k.tile[5], TILE),
            (_, bits) if half => (&k.half[(bits == 16) as usize], FEW / 2),
            (cut, bits) => (&k.thin[(bits == 16) as usize][cut - 1], FEW / cut),
        };
        let before: usize = [TILE, FEW][..cut].iter().map(|&most| t.div_ceil(most)).sum();
        let args = [w[0].ptr, 0, w[1].ptr, 0, width as u64, rows as u64, s.all.ptr + (before * 12) as u64, s.order.ptr, x, width as u64, y];
        let (threads, shared) = if cut == 0 { (384, TILE_SHARED) } else { (256, few_shared(most)) };
        // SAFETY: the parameters of tile.rs and few.rs
        unsafe { kernel.launch(t.div_ceil(most) * rows / if half { TILE_ROWS / 2 } else { TILE_ROWS }, (threads, 1), shared, &args) }
    }
    /// The same through a Q8 matrix.
    fn dense(&self, w: &[Buffer; 2], width: usize, rows: usize, t: usize, x: &Buffer, y: &Buffer) -> Result<()> {
        self.tile([&w[0], &w[1]], 8, width, rows, t, x.ptr, y.ptr)
    }
    /// The same through a mixer matrix, in 8 bits or in `quantize_q6`'s 6-bit planes.
    fn mixer_dense(&self, w: &Dense, width: usize, rows: usize, t: usize, x: &Buffer, y: &Buffer) -> Result<()> {
        match w {
            Dense::Eight(w) => self.dense(w, width, rows, t, x, y),
            Dense::Six(w) => {
                let (k, s) = &self.long;
                let cut = best_cut(t, rows);
                let half = halved(t, rows, cut);
                let (kernel, most) = match cut {
                    0 => (&k.tile[6], TILE),
                    _ if half => (&k.half[2], FEW / 2),
                    _ => (&k.thin[2][cut - 1], FEW / cut),
                };
                let before: usize = [TILE, FEW][..cut].iter().map(|&most| t.div_ceil(most)).sum();
                let args = [w[0].ptr, w[1].ptr, w[2].ptr, 0, width as u64, rows as u64, s.all.ptr + (before * 12) as u64, s.order.ptr, x.ptr, width as u64, y.ptr];
                let (threads, shared) = if cut == 0 { (384, TILE_SHARED) } else { (256, few_shared(most)) };
                // SAFETY: the parameters of tile.rs and few.rs
                unsafe { kernel.launch(t.div_ceil(most) * rows / if half { TILE_ROWS / 2 } else { TILE_ROWS }, (threads, 1), shared, &args) }
            }
        }
    }
    /// The picks of `group` through their experts. `down` has short rows.
    fn picked(&self, w: &([Buffer; 4], usize), width: usize, rows: usize, tasks: [usize; 2], index: &Buffer, x: &Buffer, y: &Buffer) -> Result<()> {
        let (k, s) = &self.long;
        let ([a, b, c, d], bits) = w;
        let [few, all] = tasks;
        let (short, kind) = ((width < rows) as usize, format(*bits));
        let small = if short == 0 { 384 } else { 256 };
        for (kernel, first, count, threads, shared) in [
            (&k.few[short][kind], 0, few, small, few_shared(FEW)),
            (&k.tile[if *bits == IQ4 { 7 } else { kind }], few, all - few, 384, TILE_SHARED),
        ] {
            if count > 0 {
                let args = [a.ptr, b.ptr, c.ptr, d.ptr, width as u64, rows as u64, s.tasks.ptr + (first * 12) as u64, index.ptr, x.ptr, width as u64, y.ptr];
                // SAFETY: the parameters of tile.rs and few.rs
                unsafe { kernel.launch(count * rows / TILE_ROWS, (threads, 1), shared, &args)? };
            }
        }
        Ok(())
    }

    fn read_mix(&self, t: usize, split: bool, w: &Mix, write: bool) -> Result<()> {
        let (k, s) = &self.long;
        let [norm, dq, ds, uq, us, four] = &w.0;
        // SAFETY: the parameters of read.rs and tile.rs
        unsafe {
            k.streams.launch(t * HC, (256, 1), 32 * (1 + HC), &[s.r.ptr, s.last.ptr, s.inject.ptr, norm.ptr, s.n.ptr, write as u64, four.ptr, s.gates.ptr])?;
            self.lap("mix streams")?;
            // its 8,192 columns take a block longest: two share them
            if split {
                let blocks = t.div_ceil(FEW / 2) * 2 * LR / TILE_ROWS;
                let half = 2 * blocks <= 80;
                let kernel = &k.split[half as usize];
                let before = t.div_ceil(TILE) + t.div_ceil(FEW);
                let args = [dq.ptr, 0, ds.ptr, 0, D as u64, LR as u64, s.all.ptr + (before * 12) as u64, s.order.ptr, s.n.ptr, D as u64, s.low.ptr];
                kernel.launch(blocks << half as usize, (256, 1), few_shared(FEW / 2), &args)?;
            } else {
                self.tile([dq, ds], 8, D, LR, t, s.n.ptr, s.low.ptr)?;
            }
            self.lap("mix down")?;
            k.low.launch(t, (256, 1), 0, &[s.low.ptr, s.h.ptr, s.inject.ptr, s.gates.ptr, split as u64])?;
            self.tile([uq, us], Q8_TO_HALF, LR, D, t, s.h.ptr, s.rows.ptr)?;
            self.lap("mix up")?;
            k.mixed.launch(t * 8, (256, 1), 0, &[&s.n, &s.rows, &s.x, &s.half_x].map(|b| b.ptr))?;
        }
        self.lap("mix gates")
    }

    /// `end`: nobody wants more than the last token's result. Then attention drops the others once it has their keys and
    /// values, and the results of the last one or two are all there is. Returns how many there are.
    fn read_mixer(&self, mut t: usize, l: usize, end: bool) -> Result<usize> {
        let (k, s) = &self.long;
        let mut pos = self.c.tokens.len();
        match (&self.layers[l].mixer, &self.c.memory[l]) {
            (Mixer::Recurrent { input, output, rest }, Memory::Recurrent { history, state, log }) => {
                self.mixer_dense(input, N, RECURRENT_ROWS, t, &s.half_x, &s.rows)?;
                self.lap("recurrent in")?;
                let [gq, gs, conv, a, dt, norm] = rest;
                self.tile([gq, gs], 8, N, GATE_ROWS, t, s.half_x.ptr, s.low.ptr)?;
                // `made` is free until the experts
                s.old.copy(0, history, history.bytes)?;
                let mut prepare = [&s.rows, &s.low, conv, a, dt, history, &s.old, &s.made].map(|b| b.ptr).to_vec();
                prepare.extend([pos as u64, t as u64]);
                let args = [s.made.ptr, state.ptr, s.q.ptr, log.ptr, self.c.logged as u64, t as u64];
                // SAFETY: recurrent.rs's parameters
                unsafe {
                    k.recurrent_prepare.launch(4 * t.div_ceil(32), (256, 1), 0, &prepare)?;
                    self.lap("recurrent prepare")?;
                    if self.chunks {
                        // `made` has room for three times as much
                        let (chunks, at) = (t.div_ceil(CHUNK), s.made.ptr + (t * (NCH + 128) * 4).next_multiple_of(256) as u64);
                        let solve = at + (chunks * NKH * 2 * CHUNK * HS * 2) as u64;
                        let decay = solve + (chunks * NVH * 2 * CHUNK * CHUNK * 2) as u64;
                        ensure!(decay + (chunks * NVH * 2 * CHUNK * 4) as u64 <= s.made.ptr + s.made.bytes as u64, "no room for {chunks} chunks");
                        // four of f16 [CHUNK][CHUNK + 8], 32 pieces, and two of beta and keep
                        let shared = 4 * CHUNK * (CHUNK + 8) * 2 + 32 * 1280 + 4 * CHUNK * 4;
                        k.chunk_solve.launch(chunks * NKH, (256, 1), shared, &[s.made.ptr, at, solve, decay, t as u64])?;
                        self.lap("recurrent solve")?;
                        let shared = CHUNK * (HS + 8) * 2 + 2 * CHUNK * (CHUNK + 8) * 2 + HS * 40 * 2;
                        let args = [s.made.ptr, at, solve, decay, state.ptr, s.q.ptr, log.ptr, self.c.logged as u64, t as u64];
                        k.chunk_run.launch(NVH * 4, (256, 1), shared, &args)?;
                    } else {
                        k.recurrent.launch(NVH * 2, (512, 1), 0, &args)?;
                    }
                    self.lap("recurrent state")?;
                    if let Some((_, seen)) = self.spy.as_ref().filter(|s| s.0 == l) {
                        self.gpu.sync()?;
                        seen.borrow_mut().extend([s.made.read_f32(t * (NCH + 128))?, s.q.read_f32(t * NVH * HS)?]);
                    }
                    k.recurrent_out.launch(t * NVH / 2, (256, 1), 32, &[&s.q, &s.rows, norm, &s.h].map(|b| b.ptr))?
                };
                self.lap("recurrent out")?;
                self.mixer_dense(output, NVH * HS, N, t, &s.h, &s.last)?;
            }
            (Mixer::Attention { input, output, index: _, index_long, norms }, Memory::Attention { k: keys, v: values, raw, pooled }) => {
                self.mixer_dense(input, N, ATTENTION_ROWS, t, &s.half_x, &s.rows)?;
                self.lap("attention in")?;
                let [qn, kn, iqn, ikn] = norms;
                // SAFETY: the parameters of dense.rs and attention.rs
                unsafe {
                    self.tile([index_long, index_long], 16, N, INDEX_ROWS, t, s.half_x.ptr, s.index_rows.ptr)?;
                    let [own, ring, base] = self.home(attention(l));
                    for first in (0..t).step_by(RINGED) {
                        let count = RINGED.min(t - first);
                        let at = |b: &Buffer, width: usize| b.ptr + (first * width * 4) as u64;
                        let args = [
                            at(&s.rows, ATTENTION_ROWS), at(&s.index_rows, INDEX_ROWS), qn.ptr, kn.ptr, iqn.ptr, ikn.ptr, self.rope.ptr,
                            at(&s.q, NQH * HD), keys.ptr, values.ptr, at(&s.iq, IXH * IXD), raw.ptr, pooled.ptr, (pos + first) as u64, own, ring, base,
                        ];
                        self.k.prepare.launch(count * (NQH + NKV + IXH + 2), (256, 1), 32 + HD * 4, &args)?;
                    }
                    if end {
                        // two if they are a pair, so that the last one's result is what it would be among all
                        let left = 2 - t % 2;
                        for (b, row) in [(&s.r, D), (&s.inject, HC), (&s.q, NQH * HD), (&s.rows, ATTENTION_ROWS), (&s.iq, IXH * IXD)] {
                            b.move_up((t - left) * row * 4, left * row * 4)?;
                        }
                        (pos, t) = (pos + t - left, left);
                        s.all.write(0, &cuts(t))?;
                    }
                    self.lap("attention prepare")?;
                    let most = self.c.far.as_ref().filter(|f| f.full()).map_or(ATTEND, Far::group);
                    let group = if self.pairs { ATTEND.min(most) } else { ALONE };
                    let far = self.c.far.as_ref().filter(|f| f.full());
                    let stage = far.map_or(Ok(None), |f| f.stage(attention(l)))?;
                    let slots = self.attentions()[0];
                    for first in (0..t).step_by(group) {
                        let n = group.min(t - first);
                        let q = s.q.ptr + (first * NQH * HD * 4) as u64;
                        let input = s.rows.ptr + (first * ATTENTION_ROWS * 4) as u64;
                        let y = s.h.ptr + (first * NQH * HD * 2) as u64;
                        if self.pairs {
                            let (pos, pairs) = (pos + first, n.div_ceil(2));
                            let listed = self.score(n, pos, s.iq.ptr + (first * IXH * IXD * 4) as u64, pooled, true, None)?;
                            self.lap("att score")?;
                            if listed {
                                let stride = (self.context / POOL) as u64;
                                let args = [s.scores.ptr, stride, s.list.ptr, s.counts.ptr, self.keep as u64, pos as u64, n as u64];
                                k.choose_pair.launch(pairs, (256, 1), 1024 + 64 + 16, &args)?;
                                self.lap("att choose")?;
                            }
                            let mut list = &s.list;
                            if let (true, Some(far), None) = (listed, far, stage) {
                                far.bring(attention(l), list, Some(&s.counts), pairs * 2 * self.keep, &far.places, [keys, values])?;
                                list = &far.places;
                                self.lap("att bring")?;
                            }
                            let listed = listed as u64;
                            let (keys, values, base, from) = match stage {
                                Some((at, base, from)) => (slots[0].ptr + at, slots[1].ptr + at, base, from),
                                None => (keys.ptr, values.ptr, base, 1 << 30),
                            };
                            let args = [
                                q, keys, values, s.part.ptr, s.sums.ptr, list.ptr, s.counts.ptr, self.keep as u64, pos as u64,
                                n as u64, listed, 0, own, ring, base, from,
                            ];
                            let shared = (16 + 64) * (HD + 8) * 2 + 16 * 72 * 2 + 16 * 4;
                            k.attend_pair.launch(pairs * NKV * PAIR_SHARES, (256, 1), shared, &args)?;
                            let args = [s.part.ptr, s.sums.ptr, input, y, s.counts.ptr, pos as u64, listed];
                            k.gather_pair.launch(n * NQH, (256, 1), PAIR_SHARES * 8, &args)?;
                            self.lap("att attend")?;
                            continue;
                        }
                        self.choose(n, pos + first, s.iq.ptr + (first * IXH * IXD * 4) as u64, pooled, true, None)?;
                        self.lap("att choose")?;
                        let args = [q, keys.ptr, values.ptr, s.part.ptr, s.sums.ptr, s.list.ptr, self.keep as u64, (pos + first) as u64, own, ring, base];
                        k.attend.launch(n * NKV * SHARES, (256, 1), ATTEND_SHARED, &args)?;
                        k.gather.launch(n * NQH, (256, 1), SHARES * 8, &[s.part.ptr, s.sums.ptr, input, y])?;
                        self.lap("att attend")?;
                    }
                    if let Some(far) = far {
                        far.leave_stage(attention(l), slots)?;
                    }
                }
                self.lap("attention")?;
                self.mixer_dense(output, NQH * HD, N, t, &s.h, &s.last)?;
            }
            _ => bail!("layer {l} has the memory of another kind"),
        }
        Ok(t)
    }

    fn read_experts(&self, t: usize, l: &Layer) -> Result<()> {
        let (k, s) = &self.long;
        // SAFETY: the parameters of dense.rs and experts.rs
        unsafe {
            self.tile([&l.router_long, &l.router_long], 16, N, ROUTER_ROWS, t, s.half_x.ptr, s.rows.ptr)?;
            k.pick.launch(t.div_ceil(8), (256, 1), 0, &[s.rows.ptr, ROUTER_ROWS as u64, s.ids.ptr, s.weight.ptr, t as u64])?;
            self.lap("route")?;
        }
        let mut picked = s.picked.borrow_mut();
        let ids = picked.start::<u32>(&s.ids, t * TOPK)?;
        // the shared expert needs no picks, and keeps the GPU busy while the host gets and sorts them
        let shared = |b: &Buffer, width: usize| b.ptr + (t * TOPK * width) as u64;
        self.dense(&l.shared_gate_up, N, 2 * FF, t, &s.half_x, &s.rows)?;
        let [q, d] = &l.shared_down;
        // SAFETY: the parameters of read.rs
        unsafe {
            k.gate.launch(t * 2, (256, 1), 0, &[s.rows.ptr, shared(&s.h, FF * 2)])?;
            self.tile([q, d], 8, FF, N, t, shared(&s.h, FF * 2), shared(&s.made, N * 4))?;
        }
        let (index, tasks, few, place) = group(ids.wait()?);
        s.index.write(0, &index)?;
        s.tasks.write(0, &tasks)?;
        s.place.write(0, &place)?;
        self.lap("group, shared expert")?;
        let tasks = [few, tasks.len()];
        // SAFETY: the parameters of read.rs
        unsafe {
            self.picked(&l.gate_up, N, 2 * FF, tasks, &s.index, &s.half_x, &s.made)?;
            self.lap("gate/up")?;
            k.gate.launch(t * TOPK * 2, (256, 1), 0, &[s.made.ptr, s.h.ptr])?;
            self.picked(&l.down, FF, N, tasks, &s.order, &s.h, &s.made)?;
            self.lap("down")?;
            k.sum.launch(t * 8, (256, 1), 0, &[&s.made, &s.place, &s.weight, &s.last].map(|b| b.ptr))
        }
    }

    /// Takes `pass(..)` tokens at once and leaves the logits after the last on the GPU. None of them can be taken back.
    /// `tap` sees what the layers do.
    pub fn read(&mut self, tokens: &[usize], mut tap: Option<Tap>) -> Result<()> {
        self.lap("")?;
        let mut t = tokens.len();
        ensure!(t > 0 && pass(t, self.long.1.most) == t, "{t} tokens in one long pass");
        ensure!(self.c.tokens.len() + t <= self.most(), "more than the {} tokens there is room for", self.most());
        let mut all = self.c.tokens.clone();
        let before = all.len();
        all.extend(tokens);
        ensure!(!self.c.broken, "the last pass failed: start over, or go back to a snapshot");
        self.settle(tokens)?;
        // from here on slots may be given up
        self.c.broken = true;
        self.make_room(t)?;
        ensure!(self.pairs || self.c.far.as_ref().is_none_or(|f| !f.full()), "tokens alone cannot get old blocks out of RAM");
        let table = self.m.gguf.tensor("token_embd.weight")?;
        let m = self.m;
        let (mut embeds, mut words) = (self.long.1.embeds.borrow_mut(), self.long.1.words.borrow_mut());
        let (embeds, words) = (embeds.fill::<f32>(t * N)?, words.fill::<u16>(t * N)?);
        embeds.values.par_chunks_exact_mut(N).zip(tokens).for_each(|(e, &t)| self.views.embed(m, table, t, e));
        let mut words = Some(words);
        let (k, s) = &self.long;
        // who looks at the layers wants to see every token
        let last_only = tap.is_none();
        // so few that each half of a block's columns has a core. For all of the pass, also where only its last token is left: the sums
        // are added up in another order, and must not depend on who looks
        let split = t <= SPLIT;
        let mut see = |name: &str, l: usize, b: &Buffer, t: usize| match &mut tap {
            Some(tap) => tap(name, l, b.read_f32(t * N)?),
            None => Ok(()),
        };
        self.lap("embed")?;
        embeds.load(&s.embed)?;
        s.all.write(0, &cuts(t))?;
        // SAFETY: the parameters of read.rs, dense.rs and ngram.rs
        unsafe {
            k.start.launch(t * 8, (256, 1), 0, &[s.embed.ptr, s.r.ptr])?;
            let n = &self.ngram;
            for (l, layer) in self.layers.iter().enumerate() {
                let write = l > 0;
                if l == self.m.ngram_layer {
                    // made here because the GPU is still busy with the layer before; as f16
                    if let Some(words) = words.take() {
                        words.values.par_chunks_exact_mut(N).enumerate().try_for_each(|(i, words)| {
                            let end = before + i + 1;
                            let e = m.ngram(&all[end.saturating_sub(NGRAM)..end])?;
                            words.iter_mut().zip(e).for_each(|(w, e)| *w = half::f16::from_f32(e).to_bits());
                            anyhow::Ok(())
                        })?;
                        words.load(&s.embed)?;
                    }
                    let [kn, qn, cn] = &n.norms;
                    self.tile([&n.input_long, &n.input_long], 16, N, NGRAM_ROWS, t, s.embed.ptr, s.rows.ptr)?;
                    self.lap("n-gram")?;
                    for first in (0..t).step_by(RINGED) {
                        let (count, pos) = (RINGED.min(t - first), (self.c.tokens.len() + first) as u64);
                        let at = |b: &Buffer, width: usize| b.ptr + (first * width * 4) as u64;
                        let r = at(&s.r, D);
                        let args = [r, at(&s.last, N), at(&s.inject, HC), at(&s.rows, NGRAM_ROWS), kn.ptr, qn.ptr, cn.ptr, self.words.ptr, pos];
                        self.k.ngram_gate.launch(count * HC, (1024, 1), 512, &args)?;
                        self.k.ngram_conv.launch(count * 32, (256, 1), 0, &[r, self.words.ptr, n.conv.ptr, pos])?;
                    }
                }
                self.read_mix(t, split, &layer.mix[0], write && l != self.m.ngram_layer)?;
                see("mixer_in", l, &s.x, t)?;
                self.note(l, false, &s.x, self.c.tokens.len(), t)?;
                t = self.read_mixer(t, l, last_only && l + 1 == self.layers.len())?;
                self.note(l, true, &s.iq, before + tokens.len() - t, t)?;
                self.lap("mixer out")?;
                see("mixer_out", l, &s.last, t)?;
                self.read_mix(t, split, &layer.mix[1], true)?;
                see("ffn_in", l, &s.x, t)?;
                self.read_experts(t, layer)?;
                self.lap("sum")?;
                see("ffn_out", l, &s.last, t)?;
            }
            self.read_mix(t, split, &self.head.0, true)?;
            self.note_hidden(&s.x, before + tokens.len() - t, t)?;
            see("final", self.layers.len(), &s.x, t)?;
            let [q, d] = &self.head.1;
            // the last token's logits
            s.all.write(0, &cuts(1))?;
            let x = s.half_x.ptr + ((t - 1) * N * 2) as u64;
            self.tile([q, d], 8, N, VOCAB, 1, x, self.w.out.ptr)?;
            self.whole.set(true);
        }
        self.gpu.sync()?;
        self.lap("head")?;
        if let Some(far) = self.c.far.as_mut().filter(|f| f.full()) {
            far.after()?;
        }
        self.c.kept = tokens.len();
        self.c.tokens = all;
        self.c.broken = false;
        self.c.logged = 0;
        self.c.notes.iter().for_each(|n| n.forget_scores());
        self.c.prev_scored.set(0);
        Ok(())
    }
}
