//! Qwen3.8-Flash-Next on the GPU, in short passes only. Its experts are 50 GB: each layer has slots on the card for some of them, and the
//! others come from pinned RAM, which the GPU does by itself, or from the file, for a computer with less RAM.
//!
//! `raiko layers` runs each layer from the CPU's own streams, so that an error stays in the layer that makes it, and a small card is
//! enough. `raiko write` runs all of it.

use std::cell::{Cell, RefCell};

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

use crate::engine::{ATTEND_SHARED, PTX, kv_row};
use crate::engine::gpu::{Buffer, Gpu, Kernel, Module, Place, Store};
use crate::lab::books;
use crate::model::*;
use crate::model::gguf::Tensor;
use crate::model::pack::quantize_q8;
use crate::model::quant::Type;
use crate::model::reference::Reference;

/// Threads of ngram.rs's `gate`, and of dense.rs's `exact`: a thread has 4 values of a row, or 8.
const GATE_THREADS: u32 = (N / 4) as u32;
const EXACT_THREADS: u32 = (N / 8) as u32;
/// Blocks of `mix`. All must be on the card at once, one for each of a V100's cores.
const MIX_BLOCKS: usize = D / 512 * 4;

struct Sized {
    dense: Kernel,
    output: Kernel,
    exact: Kernel,
    mix: Kernel,
    recurrent: Kernel,
    /// 2S, 3XXS, 3S, NL
    gate_up: [Kernel; 4],
    /// NL, Q2
    down: [Kernel; 2],
}
struct Kernels {
    sized: Vec<Sized>,
    prepare: Kernel,
    attend: Kernel,
    gather: Kernel,
    score: Kernel,
    choose: Kernel,
    ngram_gate: Kernel,
    ngram_conv: Kernel,
    plan: Kernel,
    fetch: Kernel,
}
impl Kernels {
    fn new(gpu: &Gpu) -> Result<Self> {
        let (small, large): (Module, Module) = (gpu.module(PTX, Some(64))?, gpu.module(PTX, Some(128))?);
        let sized = |t: usize| -> Result<Sized> {
            let k = |name: &str| large.kernel(&format!("{name}_{t}"));
            let mix = small.kernel(&format!("mix_{t}"))?;
            mix.prefer_shared()?;
            Ok(Sized {
                dense: k("dense_2560")?,
                output: k("dense_6144")?,
                exact: k("exact")?,
                mix,
                recurrent: k("recurrent")?,
                gate_up: [k("flash_gate_up_2s")?, k("flash_gate_up_3xxs")?, k("flash_gate_up_3s")?, k("flash_gate_up_nl")?],
                down: [k("flash_down_nl")?, k("flash_down_q2")?],
            })
        };
        Ok(Self {
            sized: (1..=MAXT).map(sized).collect::<Result<_>>()?,
            prepare: large.kernel("attention_prepare")?,
            attend: large.kernel("attention_attend")?,
            gather: large.kernel("attention_gather")?,
            score: large.kernel("choose_score")?,
            choose: large.kernel("choose_best")?,
            ngram_gate: small.kernel("ngram_gate")?,
            ngram_conv: large.kernel("ngram_conv")?,
            plan: large.kernel("flash_plan")?,
            fetch: large.kernel("flash_fetch")?,
        })
    }
}

/// norm, down with its inject rows, up
struct Mix([Buffer; 5]);
enum Mixer {
    /// beta and alpha (2), convolution, a, dt, norm; then history, state, log
    Recurrent { input: [Buffer; 2], output: [Buffer; 2], rest: [Buffer; 6], memory: [Buffer; 3] },
    /// index; query, key, index query, index key norms; then keys, values, raw, pooled
    Attention { input: [Buffer; 2], output: [Buffer; 2], index: Buffer, norms: [Buffer; 4], memory: [Buffer; 4] },
}
/// Weights of a layer's experts. An expert has two pieces of the file, its gate and up rows or the two halves of down.
struct Books {
    /// main, signs, more, d for each slot, and the table
    card: [Buffer; 5],
    /// bytes of an expert in each plane
    each: [usize; 4],
    /// which kernel is for them
    kind: usize,
    ty: Type,
}
/// Where experts are that are not on the card.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Home {
    /// pinned, and the GPU fetches them
    Ram,
    /// the CPU reads them from the file once the GPU says which: slow
    File,
}
struct Experts {
    books: [Books; 2],
    slots: usize,
    /// table, owner, used, missing, names: see kernels/flash.rs
    lists: [Buffer; 5],
    /// the planes of all experts, and where `flash_fetch` finds them
    ram: Option<(Store, Buffer)>,
    launch: Cell<u32>,
}
struct Layer {
    mix: [Mix; 2],
    mixer: Mixer,
    router: Buffer,
    shared: [[Buffer; 2]; 2],
    experts: Experts,
}
struct Ngram {
    input: Buffer,
    norms: [Buffer; 3],
    conv: Buffer,
    history: Buffer,
}

/// The pieces of the file that expert `e` has in layer `l`: gate, up, and the halves of down.
fn pieces(m: &Model, l: usize, e: usize) -> Result<[[&[u8]; 2]; 2]> {
    let part = |name: &str| -> Result<&[u8]> {
        let t = m.layer(l, name)?;
        let n = t.bytes / NEXP;
        Ok(&m.gguf.data(t)[e * n..(e + 1) * n])
    };
    let down = part("ffn_down_exps.weight")?;
    Ok([[part("ffn_gate_exps.weight")?, part("ffn_up_exps.weight")?], down.split_at(down.len() / 2).into()])
}
/// An expert's planes, as the kernels want them.
fn planes(m: &Model, l: usize, e: usize, types: [Type; 2]) -> Result<[[Vec<u8>; 4]; 2]> {
    let mut planes: [[Vec<u8>; 4]; 2] = Default::default();
    for ((ty, pieces), planes) in types.into_iter().zip(pieces(m, l, e)?).zip(&mut planes) {
        for b in pieces.into_iter().flat_map(|p| p.chunks_exact(ty.bytes(256).unwrap_or(1))) {
            books::lay_out(ty, b, planes.each_mut());
        }
    }
    Ok(planes)
}

struct Loader<'a> {
    gpu: &'a Gpu,
    m: &'a Model,
    context: usize,
}
impl Loader<'_> {
    fn floats(&self, ts: &[&Tensor]) -> Vec<f32> {
        let mut all = vec![];
        for t in ts {
            let mut v = vec![0.0; t.ne[0] * t.rows()];
            v.par_chunks_exact_mut(t.ne[0]).enumerate().for_each(|(r, v)| self.m.gguf.row(t, r, v));
            all.extend(v);
        }
        all
    }
    fn plain(&self, t: &Tensor) -> Result<Buffer> {
        self.gpu.upload(&self.floats(&[t]))
    }
    /// Whatever they are in the file, as int8 rows with a scale for each 32 values.
    fn q8(&self, ts: &[&Tensor], zeros: usize) -> Result<[Buffer; 2]> {
        let mut v = self.floats(ts);
        v.resize(v.len() + zeros * ts[0].ne[0], 0.0);
        let [q, s] = quantize_q8(&v);
        Ok([self.gpu.upload(&q)?, self.gpu.upload(&s)?])
    }
    fn bf16(&self, ts: &[&Tensor]) -> Result<Buffer> {
        self.gpu.upload(&self.floats(ts).par_iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect::<Vec<_>>())
    }
    fn mix(&self, norm: &Tensor, down: &[&Tensor], up: &Tensor) -> Result<Mix> {
        let rows: usize = down.iter().map(|t| t.rows()).sum();
        // the head's has no inject rows
        let ([dq, ds], [uq, us]) = (self.q8(down, LR + HC - rows)?, self.q8(&[up], 0)?);
        Ok(Mix([self.plain(norm)?, dq, ds, uq, us]))
    }
    /// `slots` of them on the card. If that is all, they are there from the start.
    fn experts(&self, l: usize, slots: usize, home: Home) -> Result<Experts> {
        let t = |name: &str| self.m.layer(l, name).map(|t| t.ty);
        let types = [t("ffn_gate_exps.weight")?, t("ffn_down_exps.weight")?];
        ensure!(types[0] == t("ffn_up_exps.weight")?, "layer {l}: gate and up are not of the same type");
        ensure!((TOPK..=NEXP).contains(&slots), "{slots} slots for {NEXP} experts, of which a token wants {TOPK}");
        let (all, m) = (slots == NEXP, self.m);
        let first = planes(self.m, l, 0, types)?;
        let books = |i: usize| -> Result<Books> {
            let kind = match types[i] {
                Type::IQ2_S => 0,
                Type::IQ3_XXS => 1,
                Type::IQ3_S => 2,
                Type::IQ4_XS | Type::IQ4_NL => 3,
                Type::Q2_0 => 4,
                ty => bail!("no expert kernel for {ty:?}"),
            };
            let each = first[i].each_ref().map(Vec::len);
            let plane = |p: usize| self.gpu.alloc((each[p] * slots).max(16));
            Ok(Books { card: [plane(0)?, plane(1)?, plane(2)?, plane(3)?, self.gpu.upload(&books::table(types[i]))?], each, kind, ty: types[i] })
        };
        let books = [books(0)?, books(1)?];
        let each: Vec<usize> = books.iter().flat_map(|b| b.each).collect();
        // where a plane starts among all of a layer
        let start = |p: usize| each[..p].iter().sum::<usize>() * NEXP;
        let ram = if !all && home == Home::Ram {
            let store = self.gpu.store(Place::Ram, start(8))?;
            let at = store.address().context("not in RAM")?;
            (0..NEXP).into_par_iter().try_for_each(|e| -> Result<()> {
                for (p, plane) in planes(m, l, e, types)?.iter().flatten().enumerate() {
                    // SAFETY: each expert has a part of its own in each plane, inside the store, and nobody reads it yet
                    unsafe { std::ptr::copy_nonoverlapping(plane.as_ptr(), (at as usize + start(p) + e * each[p]) as *mut u8, plane.len()) };
                }
                Ok(())
            })?;
            let pieces: Vec<u64> = (0..8).flat_map(|p| [at + start(p) as u64, books[p / 4].card[p % 4].ptr, each[p] as u64, 0]).collect();
            Some((store, self.gpu.upload(&pieces)?))
        } else {
            None
        };
        let numbers = |n: usize, f: &dyn Fn(usize) -> u32| self.gpu.upload(&(0..n).map(f).collect::<Vec<u32>>());
        let home = |i: usize| if all { i as u32 } else { u32::MAX };
        let e = Experts {
            books,
            slots,
            lists: [numbers(NEXP, &home)?, numbers(slots, &home)?, self.gpu.zeros(slots * 4)?, self.gpu.zeros((4 + 2 * MAXT * TOPK) * 4)?, self.gpu.zeros(MAXT * TOPK * 4)?],
            ram,
            launch: Cell::new(0),
        };
        if all {
            const MANY: usize = 64;
            for first in (0..NEXP).step_by(MANY) {
                let some = (first..first + MANY).into_par_iter().map(|e| planes(m, l, e, types)).collect::<Result<Vec<_>>>()?;
                for p in 0..8 {
                    let v: Vec<u8> = some.iter().flat_map(|s| &s[p / 4][p % 4]).copied().collect();
                    e.books[p / 4].card[p % 4].write(first * each[p], &v)?;
                }
            }
        }
        Ok(e)
    }
    /// Brings what `flash_plan` misses from the file.
    fn bring(&self, l: usize, e: &Experts) -> Result<()> {
        self.gpu.sync()?;
        let list: Vec<usize> = e.lists[3].read_f32(4 + 2 * MAXT * TOPK)?.iter().map(|v| v.to_bits() as usize).collect();
        let (types, m) = (e.books.each_ref().map(|b| b.ty), self.m);
        let new = list[4..][..list[0] * 2].par_chunks(2).map(|n| Ok((n[1], planes(m, l, n[0], types)?))).collect::<Result<Vec<_>>>()?;
        for (slot, planes) in new {
            for (b, planes) in e.books.iter().zip(planes) {
                for ((card, each), plane) in b.card.iter().zip(b.each).zip(planes) {
                    if each > 0 {
                        card.write(slot * each, &plane)?;
                    }
                }
            }
        }
        Ok(())
    }
    fn ngram(&self) -> Result<Ngram> {
        let t = |name: &str| self.m.layer(self.m.ngram_layer, &format!("ple_{name}.weight"));
        Ok(Ngram {
            input: self.bf16(&[t("key")?, t("value")?])?,
            norms: [self.plain(t("norm_key")?)?, self.plain(t("norm_query")?)?, self.plain(t("norm_conv")?)?],
            conv: self.plain(t("conv1d")?)?,
            history: self.gpu.zeros(RING * D * 4)?,
        })
    }
    fn layer(&self, l: usize, slots: usize, home: Home) -> Result<Layer> {
        let t = |name: &str| self.m.layer(l, name);
        let mix = |half: &str| {
            let t = |name: &str| self.m.layer(l, &format!("hc_{half}_{name}.weight"));
            self.mix(t("norm")?, &self.m.joined(l, &format!("hc_{half}_down_inject.weight"))?, t("up")?)
        };
        let mixer = if self.m.layers[l] == Kind::Attention {
            Mixer::Attention {
                input: self.q8(&[t("attn_q.weight")?, t("attn_k.weight")?, t("attn_v.weight")?], 0)?,
                output: self.q8(&[t("attn_output.weight")?], 0)?,
                index: self.bf16(&[t("indexer.q_proj.weight")?, t("indexer.k_proj.weight")?])?,
                norms: [
                    self.plain(t("attn_q_norm.weight")?)?,
                    self.plain(t("attn_k_norm.weight")?)?,
                    self.plain(t("indexer.q_norm.weight")?)?,
                    self.plain(t("indexer.k_norm.weight")?)?,
                ],
                memory: [
                    self.gpu.zeros(self.context * kv_row(false))?,
                    self.gpu.zeros(self.context * kv_row(false))?,
                    self.gpu.zeros(RING * IXD * 4)?,
                    self.gpu.zeros(self.context / POOL * IXD * 2)?,
                ],
            }
        } else {
            let [gq, gs] = self.q8(&self.m.joined(l, "ssm_beta_alpha.weight")?, 0)?;
            Mixer::Recurrent {
                input: self.q8(&self.m.joined(l, "attn_qkv_gate.weight")?, 0)?,
                output: self.q8(&[t("ssm_out.weight")?], 0)?,
                rest: [gq, gs, self.plain(t("ssm_conv1d.weight")?)?, self.plain(t("ssm_a")?)?, self.plain(t("ssm_dt.bias")?)?, self.plain(t("ssm_norm.weight")?)?],
                memory: [self.gpu.zeros(HISTORY * NCH * 4)?, self.gpu.zeros(NVH * HS * HS * 4)?, self.gpu.zeros(WIDE * NVH * LOG * 4)?],
            }
        };
        Ok(Layer {
            mix: [mix("attn")?, mix("ffn")?],
            mixer,
            router: self.bf16(&[t("ffn_gate_inp.weight")?, t("ffn_gate_inp_shexp.weight")?])?,
            shared: [self.q8(&[t("ffn_gate_shexp.weight")?, t("ffn_up_shexp.weight")?], 0)?, self.q8(&[t("ffn_down_shexp.weight")?], 0)?],
            experts: self.experts(l, slots, home)?,
        })
    }
}

/// What passes from kernel to kernel, for MAXT tokens.
struct Work {
    streams: Buffer,
    last: Buffer,
    inject: Buffer,
    nothing: Buffer,
    x: Buffer,
    xq: Buffer,
    xs: Buffer,
    parts: Buffer,
    mix_counter: Buffer,
    recurrent_counter: Buffer,
    rows: Buffer,
    index: Buffer,
    y: Buffer,
    ys: Buffer,
    q: Buffer,
    iq: Buffer,
    shares: Buffer,
    sums: Buffer,
    scores: Buffer,
    list: Buffer,
    logits: Buffer,
    weight: Buffer,
    shared_rows: Buffer,
    h: Buffer,
    hs: Buffer,
    plan: Buffer,
    words: Buffer,
    rope: Buffer,
}

struct Runner {
    k: Kernels,
    w: Work,
    context: usize,
    keep: usize,
    logged: Cell<usize>,
}
impl Runner {
    fn new(gpu: &Gpu, m: &Model, context: usize, keep: usize) -> Result<Self> {
        let floats = |n: usize| gpu.zeros(n * MAXT * 4);
        let rope: Vec<f32> = (0..context)
            .flat_map(|p| {
                let angle = move |i: usize| p as f32 * m.rope_base.powf(-2.0 * i as f32 / NROT as f32);
                (0..NROT / 2).map(move |i| angle(i).cos()).chain((0..NROT / 2).map(move |i| angle(i).sin()))
            })
            .collect();
        let w = Work {
            streams: floats(D)?,
            last: floats(N)?,
            inject: floats(HC)?,
            nothing: floats(N)?,
            x: floats(N)?,
            xq: gpu.zeros(MAXT * N)?,
            xs: floats(N / 32)?,
            // the slices' parts of each row, their squares, then the low rank's bytes and scales
            parts: floats(D / 512 * (LR + HC) + D / 512 + 2 * LR)?,
            mix_counter: gpu.zeros(8)?,
            recurrent_counter: gpu.zeros(NVH * 8)?,
            rows: floats(RECURRENT_ROWS.max(ATTENTION_ROWS))?,
            index: floats(INDEX_ROWS)?,
            y: gpu.zeros(MAXT * NVH * HS)?,
            ys: floats(NVH * HS / 32)?,
            q: floats(NQH * HD)?,
            iq: floats(IXH * IXD)?,
            shares: floats(NQH * SHARES * HD)?,
            sums: floats(NQH * SHARES * 2)?,
            scores: floats(context / POOL)?,
            list: floats(keep)?,
            logits: floats(NEXP + 1)?,
            weight: floats(PICKS)?,
            shared_rows: floats(2 * FF)?,
            h: gpu.zeros(MAXT * PICKS * FF)?,
            hs: floats(PICKS * FF / 32)?,
            plan: gpu.zeros((PLAN + WIDE * TOPK * (1 + WIDE)) * 4)?,
            words: floats(N)?,
            rope: gpu.upload(&rope)?,
        };
        Ok(Self { k: Kernels::new(gpu)?, w, context, keep, logged: Cell::new(0) })
    }

    fn mix(&self, t: usize, w: &Mix, fresh: bool) -> Result<()> {
        let s = &self.w;
        let [norm, dq, ds, uq, us] = &w.0;
        let (last, inject) = if fresh { (&s.nothing, &s.nothing) } else { (&s.last, &s.inject) };
        let mut args = [&s.streams, last, inject, norm, dq, ds, uq, us, &s.x, &s.xq, &s.xs, &s.inject, &s.parts, &s.mix_counter].map(|b| b.ptr).to_vec();
        // nothing to fetch ahead
        args.extend([s.x.ptr, s.x.ptr, 0, 0]);
        // mix.rs's list of what is in shared memory
        let even = t.next_multiple_of(2);
        let shared = even * (2 * 512 + 128) + t * (HC * 8 + 2 * LR + LR / 8 + 2 * HC * 32 * 4) + 512 + 64 + 64 + 16;
        // SAFETY: mix.rs's parameters, for at most MAXT tokens
        unsafe { self.k.sized[t - 1].mix.launch(MIX_BLOCKS, (1024, 1), shared, &args) }
    }

    fn mixer(&self, t: usize, position: usize, mixer: &Mixer) -> Result<()> {
        let (s, k) = (&self.w, &self.k.sized[t - 1]);
        let pos = position as u64;
        let input = |w: &[Buffer; 2], rows: usize| {
            // SAFETY: dense.rs's parameters
            unsafe { k.dense.launch(480, (256, 1), t * N * 9 / 8, &[w[0].ptr, w[1].ptr, s.xq.ptr, s.xs.ptr, s.rows.ptr, rows as u64]) }
        };
        let output = |w: &[Buffer; 2]| {
            // SAFETY: the same
            unsafe { k.output.launch(160, (256, 1), t * NVH * HS * 9 / 8, &[w[0].ptr, w[1].ptr, s.y.ptr, s.ys.ptr, s.last.ptr, N as u64]) }
        };
        match mixer {
            Mixer::Recurrent { input: i, output: o, rest: [gq, gs, conv, a, dt, norm], memory: [history, state, log] } => {
                input(i, RECURRENT_ROWS)?;
                let mut args = [&s.rows, &s.x, gq, gs, conv, a, dt, norm, history, state, &s.y, &s.ys, log, &s.parts, &s.recurrent_counter].map(|b| b.ptr).to_vec();
                args.extend([self.logged.get() as u64, 0, pos]);
                // SAFETY: recurrent.rs's parameters
                unsafe { k.recurrent.launch(NVH * 2, (512, 1), t * (HS * 12 + 128 + 16), &args)? };
                output(o)
            }
            Mixer::Attention { input: i, output: o, index, norms: [qn, kn, iqn, ikn], memory: [keys, values, raw, pooled] } => {
                input(i, ATTENTION_ROWS)?;
                let home = [(self.context / POOL) as u64, 1, 0];
                // SAFETY: the parameters of dense.rs's `exact`, of attention.rs and of choose.rs
                unsafe {
                    k.exact.launch(INDEX_ROWS / 8, (EXACT_THREADS, 1), t * N, &[index.ptr, s.x.ptr, s.index.ptr, INDEX_ROWS as u64])?;
                    let mut args = [&s.rows, &s.index, qn, kn, iqn, ikn, &s.rope, &s.q, keys, values, &s.iq, raw, pooled].map(|b| b.ptr).to_vec();
                    args.push(pos);
                    args.extend(home);
                    self.k.prepare.launch(t * (NQH + NKV + IXH + 2), (256, 1), 32 + HD * 4, &args)?;
                    let (blocks, stride) = ((position + t) / POOL, (self.context / POOL) as u64);
                    if blocks > self.keep {
                        let parts = blocks.div_ceil(32).min(80);
                        let args = [s.iq.ptr, pooled.ptr, s.scores.ptr, stride, t as u64, blocks as u64, parts as u64];
                        self.k.score.launch(t.div_ceil(8) * parts, (256, 1), 8 * IXH * IXD * 4 + 32 * (IXD * 4 + 16), &args)?;
                        self.k.choose.launch(t, (256, 1), 1024 + 64 + 16, &[s.scores.ptr, stride, s.list.ptr, self.keep as u64, pos])?;
                    }
                    let args = [s.q.ptr, keys.ptr, values.ptr, s.shares.ptr, s.sums.ptr, s.list.ptr, self.keep as u64, pos, home[0], home[1], home[2]];
                    self.k.attend.launch(t * NKV * SHARES, (256, 1), ATTEND_SHARED, &args)?;
                    self.k.gather.launch(t * NQH, (256, 1), SHARES * 8, &[&s.shares, &s.sums, &s.rows, &s.y, &s.ys].map(|b| b.ptr))?;
                }
                output(o)
            }
        }
    }

    /// `load`: for experts that come from the file; `n` is the layer's number.
    fn experts(&self, t: usize, l: &Layer, n: usize, load: &Loader) -> Result<()> {
        let (s, k) = (&self.w, &self.k.sized[t - 1]);
        let [[gq, gs], [dq, ds]] = &l.shared;
        // SAFETY: the parameters of dense.rs and flash.rs
        unsafe {
            k.exact.launch((NEXP + 1).div_ceil(8), (EXACT_THREADS, 1), t * N, &[l.router.ptr, s.x.ptr, s.logits.ptr, (NEXP + 1) as u64])?;
            k.dense.launch(160, (256, 1), t * N * 9 / 8, &[gq.ptr, gs.ptr, s.xq.ptr, s.xs.ptr, s.shared_rows.ptr, 2 * FF as u64])?;
            let e = &l.experts;
            ensure!(e.slots >= t * TOPK, "{} slots are too few for {t} tokens at once", e.slots);
            e.launch.set(e.launch.get() + 1);
            ensure!(e.launch.get() < 1 << 23, "too many passes for the slots' ages");
            let [table, owner, used, missing, names] = e.lists.each_ref().map(|b| b.ptr);
            let args = [s.logits.ptr, s.weight.ptr, s.plan.ptr, t as u64, table, owner, used, e.slots as u64, e.launch.get() as u64, missing, names];
            self.k.plan.launch(1, (256, 1), NEXP / 8 + 3 * MAXT * TOPK * 4 + NEXP * 4 + 32, &args)?;
            if let Some((_, pieces)) = &e.ram {
                self.k.fetch.launch(160, (256, 1), 0, &[missing, pieces.ptr])?;
            } else if e.slots < NEXP {
                load.bring(n, e)?;
            }
            let [gate_up, down] = &e.books;
            let mut args = gate_up.card.each_ref().map(|b| b.ptr).to_vec();
            args.extend([&s.xq, &s.xs, &s.shared_rows, &s.h, &s.hs, &s.plan].map(|b| b.ptr));
            k.gate_up[gate_up.kind].launch((t * TOPK * FF / 32).min(320), (320, 1), t * (N * 9 / 8 + 64 * 32) + 8192, &args)?;
            let mut args = down.card.each_ref().map(|b| b.ptr).to_vec();
            args.extend([dq, ds, &s.h, &s.hs, &s.weight, &s.plan, &s.last].map(|b| b.ptr));
            k.down[down.kind - 3].launch(N / 32, (128, 1), t * PICKS * (FF * 5 / 4 + 4) + 16 + 1024, &args)
        }
    }

    /// `before`: the last output and inject, which the streams do not have yet.
    fn add_ngram(&self, t: usize, position: usize, n: &Ngram, before: [&Buffer; 2]) -> Result<()> {
        let s = &self.w;
        let [kn, qn, cn] = &n.norms;
        // SAFETY: the parameters of dense.rs's `exact` and of ngram.rs
        unsafe {
            self.k.sized[t - 1].exact.launch(NGRAM_ROWS / 8, (EXACT_THREADS, 1), t * N, &[n.input.ptr, s.words.ptr, s.rows.ptr, NGRAM_ROWS as u64])?;
            let mut args = [&s.streams, before[0], before[1], &s.rows, kn, qn, cn, &n.history].map(|b| b.ptr).to_vec();
            args.push(position as u64);
            self.k.ngram_gate.launch(t * HC, (GATE_THREADS, 1), 512, &args)?;
            self.k.ngram_conv.launch(t * D / 256, (256, 1), 0, &[s.streams.ptr, n.history.ptr, n.conv.ptr, position as u64])
        }
    }

    /// The experts `flash_plan` chose for each token.
    fn picks(&self, t: usize, e: &Experts) -> Result<Vec<Vec<usize>>> {
        let plan: Vec<i32> = self.w.plan.read_f32(PLAN + WIDE * TOPK * (1 + WIDE))?.iter().map(|v| v.to_bits() as i32).collect();
        let names = e.lists[4].read_f32(MAXT * TOPK)?;
        let mut picks = vec![vec![]; t];
        for job in 0..plan[0] as usize {
            for p in plan[PLAN + WIDE * TOPK + job * WIDE..][..WIDE].iter().filter(|p| **p >= 0) {
                picks[*p as usize / TOPK].push(names[job].to_bits() as usize);
            }
        }
        Ok(picks)
    }
}

fn error(got: &[f32], want: &[f32]) -> f64 {
    let size = |v: &mut dyn Iterator<Item = f32>| v.map(|v| (v as f64).powi(2)).sum::<f64>().sqrt();
    size(&mut got.iter().zip(want).map(|(a, b)| a - b)) / size(&mut want.iter().copied())
}

/// What the CPU made: [name][layer][token].
type Seen = Vec<Vec<Vec<Vec<f32>>>>;
/// The same from a file, if it is about the same tokens.
fn recall(bytes: &[u8], mark: &[f32], layers: usize) -> Option<Seen> {
    let v: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let (tokens, mut v) = (mark.len() - 1, v.strip_prefix(mark)?);
    let mut take = |row: usize| (0..tokens).map(|_| { let (a, b) = v.split_at_checked(row)?; v = b; Some(a.to_vec()) }).collect::<Option<Vec<_>>>();
    // the last layer only has streams, and what the others start from has one more
    (0..6).map(|name| (0..layers).map(|l| match name {
        4 => take(D),
        _ if l + 1 == layers => Some(vec![]),
        5 => take(TOPK),
        _ => take(N),
    }).collect()).collect()
}

/// Every layer (or `only` some) on the GPU, from the streams that the CPU has there, in passes of all sizes by turns.
/// `known`: a file that keeps what the CPU makes of these tokens.
pub fn layers(gpu: &Gpu, m: &Model, tokens: &[usize], keep: usize, only: Option<Vec<usize>>, known: Option<&str>, (slots, home): (usize, Home)) -> Result<()> {
    const NAMES: [&str; 6] = ["mixer_in", "mixer_out", "ffn_in", "ffn_out", "streams", "experts"];
    // [name][layer][token]
    let seen: RefCell<Seen> = RefCell::new(vec![vec![vec![]; m.layers.len() + 1]; NAMES.len()]);
    let mut r = Reference::new(m);
    r.keep = keep;
    r.tap = Some(Box::new(|name, l, v| {
        if let Some(i) = NAMES.iter().position(|n| *n == name) {
            // a layer starts from what the one before leaves
            seen.borrow_mut()[i][l + (name == "streams") as usize].push(v.to_vec());
        }
    }));
    let mark: Vec<f32> = tokens.iter().chain([&keep]).map(|t| *t as f32).collect();
    let old = known.and_then(|path| std::fs::read(path).ok()).and_then(|b| recall(&b, &mark, m.layers.len() + 1));
    let made = old.is_none();
    for &t in if made { tokens } else { &[] } {
        let mut row = vec![0.0; N];
        m.gguf.row(m.gguf.tensor("token_embd.weight")?, t, &mut row);
        seen.borrow_mut()[4][0].push(row.repeat(HC));
        r.step(t)?;
    }
    r.tap = None;
    let seen = old.unwrap_or(seen.take());
    if let (true, Some(path)) = (made, known) {
        let floats = mark.iter().chain(seen.iter().flatten().flatten().flatten());
        std::fs::write(path, floats.flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    }
    // once more from the same streams, but rounded as the GPU does it
    let part = only.clone().unwrap_or((0..m.layers.len()).collect());
    let exact = seen;
    let near: RefCell<Seen> = RefCell::new(vec![vec![vec![]; m.layers.len() + 1]; NAMES.len()]);
    let mut r = Reference::new(m);
    (r.keep, r.rounds, r.only) = (keep, true, Some(part));
    r.from = Some(Box::new(|l, token| exact[4][l][token].clone()));
    r.tap = Some(Box::new(|name, l, v| {
        if let Some(i) = NAMES.iter().position(|n| *n == name && name != "streams") {
            near.borrow_mut()[i][l].push(v.to_vec());
        }
    }));
    for &t in tokens {
        r.step(t)?;
    }
    r.tap = None;
    let mut seen = near.take();
    seen[4] = exact[4].clone();
    let run = Runner::new(gpu, m, 4096, keep)?;
    let load = Loader { gpu, m, context: 4096 };
    let score = |l: usize, x: &[f32], e: usize| -> Result<f32> { Ok(r.matvec_rows(m.layer(l, "ffn_gate_inp.weight")?, e, 1, x)[0]) };
    let (mut times, mut done) = ([[0f32; 4]; MAXT], 0);
    let (mut worst, mut swapped, mut bad) = ([(0f64, 0, 0); 4], vec![], 0);
    println!("layer: error of the middle token / the worst against a CPU that rounds the same, and in brackets what rounding costs (middle)");
    for l in only.unwrap_or((0..m.layers.len()).collect()) {
        let layer = load.layer(l, slots, home)?;
        let ngram = if l == m.ngram_layer {
            Some(load.ngram()?)
        } else {
            None
        };
        run.logged.set(0);
        let mut errors = vec![vec![]; 4];
        let (mut at, mut pass) = (0, 0);
        while at < tokens.len() {
            let t = [1, 3, 8, 2, 5, 4, 7, 6][pass % 8].min(tokens.len() - at);
            pass += 1;
            // nobody else resets them
            run.w.mix_counter.clear()?;
            run.w.recurrent_counter.clear()?;
            run.w.streams.write(0, &seen[4][l][at..at + t].concat())?;
            if let Some(n) = &ngram {
                let words = (at..at + t).map(|p| m.ngram(&tokens[..=p])).collect::<Result<Vec<_>>>()?.concat();
                run.w.words.write(0, &words)?;
                run.add_ngram(t, at, n, [&run.w.nothing; 2])?;
            }
            let check = |i: usize, b: &Buffer| -> Result<Vec<f64>> {
                gpu.sync()?;
                let got = b.read_f32(t * N)?;
                Ok(got.chunks_exact(N).zip(&seen[i][l][at..]).map(|(got, want)| error(got, want)).collect())
            };
            // the CPU's input for the next kernel: else a difference in the 4th digit tips some of its values to the next step of int8
            let exactly = |i: usize| -> Result<()> {
                let x = seen[i][l][at..at + t].concat();
                let (q, scale): (Vec<Vec<i8>>, Vec<f32>) = x.chunks(32).map(|x| {
                    let s = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                    (x.iter().map(|v| if s > 0.0 { (v / s).round_ties_even() as i8 } else { 0 }).collect(), s)
                }).unzip();
                run.w.x.write(0, &x)?;
                run.w.xq.write(0, &q.concat())?;
                run.w.xs.write(0, &scale)
            };
            run.mix(t, &layer.mix[0], true)?;
            errors[0].extend(check(0, &run.w.x)?);
            exactly(0)?;
            run.mixer(t, at, &layer.mixer)?;
            errors[1].extend(check(1, &run.w.last)?);
            run.mix(t, &layer.mix[1], false)?;
            errors[2].extend(check(2, &run.w.x)?);
            exactly(2)?;
            run.experts(t, &layer, l, &load)?;
            let out = check(3, &run.w.last)?;
            for (k, got) in run.picks(t, &layer.experts)?.iter().enumerate() {
                let want: Vec<usize> = seen[5][l][at + k].iter().map(|v| *v as usize).collect();
                let lost: Vec<usize> = want.iter().filter(|e| !got.contains(e)).copied().collect();
                let new: Vec<usize> = got.iter().filter(|e| !want.contains(e)).copied().collect();
                match (lost.first(), new.first()) {
                    (None, None) => errors[3].push(out[k]),
                    (Some(a), Some(b)) => {
                        let x = &seen[2][l][at + k];
                        swapped.push((l, at + k, lost.len(), score(l, x, *a)? - score(l, x, *b)?));
                    }
                    _ => bail!("layer {l}, token {}: {} experts", at + k, got.len()),
                }
            }
            let flags = run.w.recurrent_counter.read_f32(NVH * 2)?.iter().skip(1).step_by(2).any(|v| v.to_bits() != 0);
            ensure!(!flags && run.w.mix_counter.read_f32(2)?[1].to_bits() == 0, "layer {l}: blocks gave up waiting for each other");
            run.logged.set(t);
            at += t;
        }
        // how long each part takes: the best of 6, for all pass sizes, from the last streams
        for t in 1..=MAXT {
            let parts: [&dyn Fn() -> Result<()>; 4] = [&|| run.mix(t, &layer.mix[0], true), &|| run.mixer(t, 64, &layer.mixer), &|| run.mix(t, &layer.mix[1], false), &|| run.experts(t, &layer, l, &load)];
            let mut best = [f32::INFINITY; 4];
            for _ in 0..6 {
                run.w.mix_counter.clear()?;
                for (best, part) in best.iter_mut().zip(&parts) {
                    *best = best.min(gpu.time(*part)?);
                }
            }
            times[t - 1].iter_mut().zip(best).for_each(|(sum, ms)| *sum += ms);
        }
        done += 1;
        let mut line = format!("{l:>2} {:?}", m.layers[l]);
        for (i, e) in errors.iter_mut().enumerate() {
            let far = e.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or((0, 0.0), |(at, e)| (at, *e));
            if far.1.is_nan() || far.1 > worst[i].0 {
                worst[i] = (far.1, l, far.0);
            }
            bad += e.iter().filter(|e| e.is_nan() || **e > 0.005).count();
            e.sort_by(f64::total_cmp);
            let mut cost: Vec<f64> = seen[i][l].iter().zip(&exact[i][l]).map(|(a, b)| error(a, b)).collect();
            cost.sort_by(f64::total_cmp);
            line += &format!("  {} {:.4}/{:.4} ({:.3})", NAMES[i], e.get(e.len() / 2).unwrap_or(&f64::NAN), far.1, cost[cost.len() / 2]);
        }
        println!("{line}");
    }
    for (i, (e, l, at)) in worst.iter().enumerate() {
        println!("worst {}: {e:.4} in layer {l} (token {at})", NAMES[i]);
    }
    println!("{} tokens picked another expert somewhere, the scores apart by at most {:.4}", swapped.len(), swapped.iter().map(|s| s.3.abs()).fold(0.0, f32::max));
    println!("ms of a pass in these {done} layers, with all experts it wants on the card. The tokens are the last ones of the text");
    println!("tokens    mix  mixer    mix  experts    all");
    for (t, ms) in times.iter().enumerate() {
        println!("{:>6} {:>6.2} {:>6.2} {:>6.2} {:>8.2} {:>6.2}", t + 1, ms[0], ms[1], ms[2], ms[3], ms.iter().sum::<f32>());
    }
    ensure!(bad == 0, "{bad} results are off by more than 0.005");
    Ok(())
}

/// The whole model.
pub struct Flash<'a> {
    gpu: &'a Gpu,
    m: &'a Model,
    load: Loader<'a>,
    run: Runner,
    layers: Vec<Layer>,
    ngram: Ngram,
    head: (Mix, [Buffer; 2]),
    out: Buffer,
    pub tokens: Vec<usize>,
}

impl<'a> Flash<'a> {
    pub fn new(gpu: &'a Gpu, m: &'a Model, context: usize, keep: usize, slots: usize, home: Home) -> Result<Self> {
        let context = context.next_multiple_of(POOL);
        let load = Loader { gpu, m, context };
        let mut layers = vec![];
        for l in 0..m.layers.len() {
            eprint!("\rloading layer {}/{}", l + 1, m.layers.len());
            layers.push(load.layer(l, slots, home)?);
        }
        eprintln!();
        let t = |name: &str| m.gguf.tensor(name);
        let head = (load.mix(t("output_hc_norm.weight")?, &[t("output_hc_down.weight")?], t("output_hc_up.weight")?)?, load.q8(&[t("output.weight")?], 0)?);
        Ok(Self { gpu, m, run: Runner::new(gpu, m, context, keep)?, layers, ngram: load.ngram()?, head, out: gpu.zeros(VOCAB * 4)?, tokens: vec![], load })
    }

    /// Takes 1 to MAXT more tokens, and leaves the logits after the last one on the card.
    pub fn forward(&mut self, tokens: &[usize]) -> Result<()> {
        let (t, at) = (tokens.len(), self.tokens.len());
        ensure!((1..=MAXT).contains(&t) && at + t <= self.run.context, "{t} tokens after {at}");
        let (run, w) = (&self.run, &self.run.w);
        // nobody else resets them, and they must not run over
        w.mix_counter.clear()?;
        w.recurrent_counter.clear()?;
        let (mut streams, mut row) = (vec![], vec![0.0; N]);
        for &token in tokens {
            ensure!(token < VOCAB, "token {token} is outside the vocabulary");
            self.m.gguf.row(self.m.gguf.tensor("token_embd.weight")?, token, &mut row);
            (0..HC).for_each(|_| streams.extend_from_slice(&row));
        }
        w.streams.write(0, &streams)?;
        self.tokens.extend(tokens);
        let words = (at..at + t).map(|p| self.m.ngram(&self.tokens[(p + 1).saturating_sub(NGRAM)..=p])).collect::<Result<Vec<_>>>()?.concat();
        w.words.write(0, &words)?;
        for (l, layer) in self.layers.iter().enumerate() {
            let mut fresh = l == 0;
            if l == self.m.ngram_layer {
                run.add_ngram(t, at, &self.ngram, [&w.last, &w.inject])?;
                fresh = true;
            }
            run.mix(t, &layer.mix[0], fresh)?;
            run.mixer(t, at, &layer.mixer)?;
            run.mix(t, &layer.mix[1], false)?;
            run.experts(t, layer, l, &self.load)?;
        }
        run.mix(t, &self.head.0, false)?;
        let (last, [q, s]) = ((t - 1) as u64, &self.head.1);
        // SAFETY: dense.rs's parameters, for the last token's row
        unsafe {
            let args = [q.ptr, s.ptr, w.xq.ptr + last * N as u64, w.xs.ptr + last * (N / 8) as u64, self.out.ptr, VOCAB as u64];
            run.k.sized[0].dense.launch(640, (256, 1), N * 9 / 8, &args)?;
        }
        self.gpu.sync()?;
        let gave_up = w.recurrent_counter.read_f32(NVH * 2)?.iter().skip(1).step_by(2).any(|v| v.to_bits() != 0);
        ensure!(!gave_up && w.mix_counter.read_f32(2)?[1].to_bits() == 0, "the blocks of a kernel gave up waiting for each other");
        run.logged.set(t);
        Ok(())
    }
    pub fn logits(&self) -> Result<Vec<f32>> {
        self.out.read_f32(VOCAB)
    }
    /// What the head reads, for the tokens of the last pass.
    pub fn hidden(&self, t: usize) -> Result<Vec<f32>> {
        self.run.w.x.read_f32(t * N)
    }
    /// Experts that had to be fetched so far.
    pub fn missed(&self) -> Result<usize> {
        self.layers.iter().map(|l| Ok(l.experts.lists[3].read_f32(2)?[1].to_bits() as usize)).sum()
    }
}
