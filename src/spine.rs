//! DSpine 2 on the GPU (kernels/dspine.rs), the same steps as in dspine.rs. All matrices are bf16 as they came, and the last
//! part goes to the CPU and back for every token: this one is right, not fast.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use half::{bf16, f16};

use crate::dspine::{LAYERS, READS, RECURRENT, STATES, Seen, TAPS};
use crate::engine::{Engine, PTX, Spot};
use crate::gpu::{Buffer, Gpu, Kernel};
use crate::model::{HD, HS, Model, N, NKH, NKV, NQH, NROT, NVH, POOL, SPINE_CORE as CORE, SPINE_ROWS as ROWS};
use crate::reference::{inv_rms, sigmoid, top};
use crate::sample::{Draft, Sampler};
use crate::tensors::Tensors;

const EPS: f32 = 1e-6;
const CANDIDATES: usize = 1024;
/// Of those, how many `pick` gets to see.
const BEST: usize = 64;
type Pick<'a> = &'a mut dyn FnMut(&[(usize, f32)]) -> usize;
type Look<'a> = &'a mut dyn FnMut(&str, &[f32]);
/// Values in each of the buffers between the steps: no step makes more.
const ROOM: usize = 10 * (NKH + NVH) * HS;

/// Where on the GPU what it needs to know of the model is.
pub struct Inputs {
    pub anchor: usize,
    pub position: usize,
    /// [N]
    pub hidden: Buffer,
    /// [5][N]
    pub taps: Buffer,
    /// for each of READS where keys and values are, f16 [context][NKV][HD], and which tokens count
    pub kv: Vec<[u64; 2]>,
    pub lists: Vec<Buffer>,
    pub cells: usize,
    /// for each of STATES where the state is, and what it has yet to learn (recurrent.rs) of `logged` tokens; and the last
    /// three inputs
    pub states: Vec<[u64; 2]>,
    pub logged: usize,
    pub before: Vec<Buffer>,
    /// what of all that nobody else keeps
    _own: Vec<Buffer>,
}

/// Which tokens a layer of the drafter looks at, of `len`: all, or those of the model's best blocks from the best on until
/// there are CELLS less NEAR, and the last NEAR.
pub fn picks(suits: &[f32], len: usize) -> Vec<u32> {
    const CELLS: usize = 2048;
    const NEAR: usize = 512;
    if len <= CELLS {
        return (0..len as u32).collect();
    }
    let far = top(suits, crate::model::KEEP.min(suits.len())).into_iter().flat_map(|b| b * POOL..(b + 1) * POOL).filter(|p| *p < len - NEAR);
    far.take(CELLS - NEAR).chain(len - NEAR..len).map(|p| p as u32).collect()
}

pub struct Spine<'a> {
    m: &'a Model,
    gpu: Gpu,
    k: HashMap<String, Kernel>,
    /// large tensors as bf16, small ones as f32
    w: HashMap<String, Buffer>,
    core_head: Buffer,
    core_embed: Buffer,
    /// softmax of the layer fusion weights, then some single numbers the CPU needs
    share: Buffer,
    small: HashMap<String, Vec<f32>>,
    b: HashMap<&'static str, Buffer>,
}

const BUFFERS: [&str; 27] = [
    "raw", "six", "rms", "low", "fused", "both", "first", "base", "contexts", "add", "h", "x", "conv", "dynamic", "q", "k", "v", "turned_q", "turned_k",
    "y", "z", "ten", "t1", "t2", "t3", "scores", "rope",
];

impl<'a> Spine<'a> {
    pub fn new(gpu: &Gpu, file: &Tensors, m: &'a Model) -> Result<Self> {
        let module = gpu.module(PTX, Some(128))?;
        let names = ["dense_1", "dense_5", "dense_6", "dense_7", "dense_10", "norm", "conv", "gate", "add", "slots", "context", "turn", "attend", "recurrent",
            "guess", "tell", "write", "score"];
        let mut k: HashMap<_, _> = names.iter().map(|n| Ok((n.to_string(), module.kernel(&format!("spine_{n}"))?))).collect::<Result<_>>()?;
        k.insert("last".into(), module.kernel("draft_norm")?);
        let (mut w, mut small) = (HashMap::new(), HashMap::new());
        for name in file.names().filter(|n| *n != "bridge.core_ids") {
            let values = file.floats(name)?;
            let buffer = if values.len() >= 1 << 15 { gpu.upload(file.raw(name)?)? } else { gpu.upload(&values)? };
            w.insert(name.clone(), buffer);
            if values.len() <= 2 * N {
                small.insert(name.clone(), values);
            }
        }
        let core = file.numbers("bridge.core_ids")?;
        ensure!(core.len() == CORE, "the bridges know {} tokens, not {CORE}", core.len());
        let rows = |table: &str| -> Result<Buffer> {
            let table = m.gguf.tensor(table)?;
            let mut row = vec![0.0; N];
            let mut all = Vec::with_capacity(CORE * N);
            for t in &core {
                m.gguf.row(table, *t, &mut row);
                all.extend(row.iter().map(|v| bf16::from_f32(*v).to_bits()));
            }
            gpu.upload(&all)
        };
        let share: Vec<f32> = small["layer_fusion_weights"]
            .chunks_exact(6)
            .flat_map(|w| {
                let sum: f32 = w.iter().map(|w| w.exp()).sum();
                w.iter().map(move |w| w.exp() / sum)
            })
            .collect();
        Ok(Self {
            m,
            gpu: gpu.clone(),
            k,
            w,
            core_head: rows("output.weight")?,
            core_embed: rows("token_embd.weight")?,
            share: gpu.upload(&share)?,
            small,
            b: BUFFERS.iter().map(|n| Ok((*n, gpu.zeros(ROOM * 4)?))).collect::<Result<_>>()?,
        })
    }

    /// Puts inputs that the CPU has where the kernels want them.
    pub fn place(&self, seen: &Seen) -> Result<Inputs> {
        let halves = |v: &[f32]| v.iter().map(|v| f16::from_f32(*v).to_bits()).collect::<Vec<_>>();
        let cells = seen.kv[0][0].len() / NKV / HD;
        let all: Vec<u32> = (0..cells as u32).collect();
        let own = |v: &[[Vec<u16>; 2]]| v.iter().flatten().map(|v| self.gpu.upload(v)).collect::<Result<Vec<_>>>();
        let kv = own(&seen.kv.iter().map(|[k, v]| [halves(k), halves(v)]).collect::<Vec<_>>())?;
        let states = seen.states.iter().map(|[s, _]| self.gpu.upload(s)).collect::<Result<Vec<_>>>()?;
        Ok(Inputs {
            anchor: seen.anchor,
            position: seen.position,
            hidden: self.gpu.upload(&seen.hidden)?,
            taps: self.gpu.upload(&seen.taps)?,
            kv: kv.chunks_exact(2).map(|b| [b[0].ptr, b[1].ptr]).collect(),
            lists: (0..LAYERS).map(|_| self.gpu.upload(&all)).collect::<Result<_>>()?,
            cells,
            states: states.iter().map(|b| [b.ptr; 2]).collect(),
            logged: 0,
            before: seen.states.iter().map(|[_, b]| self.gpu.upload(b)).collect::<Result<_>>()?,
            _own: kv.into_iter().chain(states).collect(),
        })
    }
    /// What the engine knows after its last token.
    pub fn look(&self, e: &Engine, anchor: usize) -> Result<Inputs> {
        let (notes, len) = (e.notes.as_ref().context("nobody takes notes")?, e.tokens.len());
        ensure!(len > 0, "nothing to go on from");
        let taps = self.gpu.alloc(TAPS.len() * N * 4)?;
        for i in 0..TAPS.len() {
            let (ring, at, row) = notes.row(Spot::Tap(i), len - 1);
            taps.copy_part(i * row, ring, at, row)?;
        }
        let hidden = self.gpu.alloc(N * 4)?;
        let (ring, at, row) = notes.row(Spot::Hidden, len - 1);
        hidden.copy_part(0, ring, at, row)?;
        let before = |i: usize| -> Result<Buffer> {
            // zeros before the first token
            let three = self.gpu.zeros(3 * N * 4)?;
            for back in 1..=len.min(3) {
                let (ring, at, row) = notes.row(Spot::State(i), len - back);
                three.copy_part((3 - back) * row, ring, at, row)?;
            }
            Ok(three)
        };
        let lists = (0..LAYERS).map(|i| Ok(picks(&if len > 2048 { e.suits(i)? } else { vec![] }, len))).collect::<Result<Vec<_>>>()?;
        let of = |layers: &[usize]| layers.iter().map(|l| e.memory(*l).map(|b| b.ptr)).collect();
        Ok(Inputs {
            anchor,
            position: len,
            hidden,
            taps,
            kv: of(&READS),
            cells: lists[0].len(),
            lists: lists.iter().map(|l| self.gpu.upload(l)).collect::<Result<_>>()?,
            states: of(&STATES),
            logged: e.logged,
            before: (0..STATES.len()).map(before).collect::<Result<_>>()?,
            _own: vec![],
        })
    }

    fn weight(&self, name: &str) -> Result<u64> {
        Ok(self.w.get(name).with_context(|| format!("the drafter has no {name}"))?.ptr)
    }
    fn embed(&self, token: usize) -> Result<Vec<f32>> {
        let mut row = vec![0.0; N];
        self.m.gguf.row(self.m.gguf.tensor("token_embd.weight")?, token, &mut row);
        Ok(row.iter().map(|v| bf16::from_f32(*v).to_f32()).collect())
    }
    fn run(&self, name: &str, blocks: usize, shared: usize, args: &[u64]) -> Result<()> {
        // SAFETY: every caller below gives a kernel of kernels/dspine.rs its grid, its room and its parameters, and each
        // buffer has ROOM values
        unsafe { self.k[name].launch(blocks, (256, 1), shared, args) }.with_context(|| name.to_string())
    }
    /// rows x = the matrix `w` times each of `t` rows of x, each output times its value of `gain`.
    fn dense(&self, t: usize, w: &str, gain: &str, x: u64, y: u64, width: usize) -> Result<()> {
        let matrix = &self.w.get(w).with_context(|| format!("the drafter has no {w}"))?;
        let rows = matrix.bytes / 2 / width;
        ensure!(rows * t <= ROOM, "{w} makes too much");
        let gain = if gain.is_empty() { 0 } else { self.weight(gain)? };
        self.run(&format!("dense_{t}"), rows.div_ceil(8), 0, &[matrix.ptr, gain, x, y, width as u64, rows as u64])
    }
    fn add(&self, x: u64, y: u64, values: usize, every: usize, by: f32) -> Result<()> {
        self.run("add", values / 256, 0, &[x, y, every as u64, by.to_bits() as u64])
    }
    fn gate(&self, gate: u64, up: u64, y: u64, values: usize) -> Result<()> {
        self.run("gate", values / 256, 0, &[gate, up, y])
    }

    /// The tokens after the anchor, as SpineReference::draft. The engine lends its head. `pick` chooses each from the best and
    /// their scores, `tap` sees the steps.
    pub fn draft(
        &self, e: &Engine, seen: &Inputs, pick: Pick, mut tap: Option<Look>,
    ) -> Result<Vec<usize>> {
        let b = |name: &str| self.b[name].ptr;
        let at = |p: u64, values: usize| p + (values * 4) as u64;
        let mut look = |name: &str, buffer: &str, values: usize| -> Result<()> {
            if let Some(tap) = &mut tap {
                self.gpu.sync()?;
                tap(name, &self.b[buffer].read_f32(values)?);
            }
            Ok(())
        };
        const ALL: usize = ROWS * N;

        // the rows before the first layer
        let raw = self.embed(seen.anchor)?;
        self.b["raw"].write(0, &raw)?;
        self.b["six"].copy(0, &seen.taps, 5 * N * 4)?;
        self.b["six"].copy(5 * N * 4, &seen.hidden, N * 4)?;
        for i in 0..5 {
            self.run("norm", 1, 32, &[at(b("six"), i * N), self.weight(&format!("aux_fusion.norms.{i}.weight"))?, at(b("rms"), i * N), 0])?;
        }
        self.dense(1, "aux_fusion.down.weight", "", b("rms"), b("t1"), 5 * N)?;
        self.gate(b("t1"), 0, b("low"), 512)?;
        self.dense(1, "aux_fusion.up.weight", "", b("low"), b("fused"), 512)?;
        self.add(at(b("six"), 5 * N), b("fused"), N, N, 1.0)?;
        look("h_fused", "fused", N)?;
        let both = |part: &str| -> Result<()> {
            self.run("norm", 1, 32, &[b("raw"), self.weight(&format!("{part}.enorm.weight"))?, b("both"), 0])?;
            self.run("norm", 1, 32, &[b("fused"), self.weight(&format!("{part}.hnorm.weight"))?, at(b("both"), N), 0])
        };
        both("mtp_slot0")?;
        self.dense(1, "mtp_slot0.eh_proj.weight", "mtp_slot0.gate", b("both"), b("first"), 2 * N)?;
        look("mtp_delta", "first", N)?;
        both("slot_init")?;
        self.dense(1, "slot_init.down.weight", "", b("both"), b("t1"), 2 * N)?;
        self.gate(b("t1"), 0, b("low"), 6 * 512)?;
        let size = (raw.iter().map(|v| v * v).sum::<f32>() / N as f32).max(1e-6).sqrt();
        let slots = [b("low"), self.weight("slot_init.up")?, self.weight("slot_init.slot_embed")?, at(b("h"), N), size.to_bits() as u64];
        self.run("slots", 6 * 8, 0, &slots)?;
        self.b["h"].copy(0, &self.b["raw"], N * 4)?;
        self.add(b("first"), b("h"), N, N, 1.0)?;

        self.dense(1, "context_proj.weight", "", b("six"), b("base"), 6 * N)?;
        self.run("context", 5 * 8, 0, &[b("base"), b("six"), self.share.ptr, b("t1")])?;
        self.run("norm", 5, 32, &[b("t1"), self.weight("context_norm.weight")?, b("t2"), 0])?;
        for l in 0..LAYERS {
            let name = |part: &str| format!("layers.{l}.ctx_inject_{part}");
            self.dense(1, &name("proj.weight"), &name("gate"), at(b("t2"), l * N), at(b("contexts"), l * N), N)?;
        }
        look("ctxd0", "contexts", N)?;
        let turn = |p: usize, i: usize| (p as f64 * 1e7f64.powf(-2.0 * i as f64 / NROT as f64)).sin_cos();
        let rope = |p: usize| (0..NROT / 2).map(move |i| turn(p, i).1 as f32).chain((0..NROT / 2).map(move |i| turn(p, i).0 as f32));
        self.b["rope"].write(0, &(0..ROWS).flat_map(|r| rope(seen.position + r)).collect::<Vec<_>>())?;

        for (l, reads) in RECURRENT.into_iter().enumerate() {
            let name = |part: &str| format!("layers.{l}.{part}");
            let w = |part: &str| self.weight(&name(part));
            self.add(at(b("contexts"), l * N), b("h"), ALL, N, 1.0)?;
            look(&format!("h_in{l}"), "h", ALL)?;
            for (before, conv) in [("input_layernorm", "attn_conv"), ("post_attention_layernorm", "mlp_conv")] {
                self.run("norm", ROWS, 32, &[b("h"), w(&format!("{before}.weight"))?, b("x"), 0])?;
                self.dense(ROWS, &name(&format!("{conv}.kernel_projection.weight")), "", b("x"), b("dynamic"), N)?;
                let base = w(&format!("{conv}.base_kernel"))?;
                self.run("conv", ROWS * 8, 0, &[b("x"), b("dynamic"), base, 0, b("conv")])?;
                if conv == "attn_conv" {
                    look(&format!("ak{l}"), "dynamic", ROWS * 512)?;
                    look(&format!("hnc_a{l}"), "conv", ALL)?;
                    self.attention(l, seen)?;
                    look(&format!("ao_raw{l}"), "y", ALL)?;
                    self.dense(ROWS, &name("qsa_reader.o_adapt_down.weight"), "", b("y"), b("t1"), N)?;
                    self.gate(b("t1"), 0, b("t2"), ROWS * 256)?;
                    self.dense(ROWS, &name("qsa_reader.o_adapt_up.weight"), "", b("t2"), b("t3"), 256)?;
                    self.add(b("t3"), b("y"), ALL, ALL, 1.0)?;
                    if let Some((state, goes_on)) = reads {
                        self.recurrent(l, seen, state, goes_on)?;
                    }
                    look(&format!("ao_fin{l}"), "y", ALL)?;
                } else {
                    self.dense(ROWS, &name("mlp.gate_proj.weight"), "", b("conv"), b("t1"), N)?;
                    self.dense(ROWS, &name("mlp.up_proj.weight"), "", b("conv"), b("t2"), N)?;
                    self.gate(b("t1"), b("t2"), b("t3"), ROWS * 3 * N)?;
                    self.dense(ROWS, &name("mlp.down_proj.weight"), "", b("t3"), b("y"), 3 * N)?;
                    look(&format!("mo{l}"), "y", ALL)?;
                }
                self.run("conv", ROWS * 8, 0, &[b("y"), at(b("dynamic"), 256), at(base, 2 * N), b("h"), b("h")])?;
                if conv == "attn_conv" {
                    if l >= LAYERS - 2 {
                        self.bridge(l + 2 - LAYERS)?;
                    }
                    look(&format!("h_mid{l}"), "h", ALL)?;
                }
            }
            look(&format!("h_mlp{l}"), "h", ALL)?;
        }

        // the last part. Its norm also gives the int8 rows that the head wants
        let (xq, xs) = (b("t1"), b("t2"));
        // SAFETY: draft.rs's parameters
        unsafe { self.k["last"].launch(ROWS, (1024, 1), 128, &[b("h"), self.weight("norm.weight")?, b("x"), xq, xs])? };
        look("h_raw", "x", ALL)?;
        // SAFETY: they hold ROWS rows
        unsafe { e.head(xq, xs, ROWS)? };
        self.gpu.sync()?;
        let logits = e.logits(ROWS)?;
        let x = self.b["x"].read_f32(ALL)?;
        let norm = |x: &[f32], w: &str| {
            let r = inv_rms(x, EPS);
            x.iter().zip(&self.small[w]).map(|(x, w)| x * w * r).collect::<Vec<_>>()
        };
        let [head, scales] = e.head_rows();
        let (mut before, mut drafts) = (seen.anchor, vec![]);
        for (s, (logits, x)) in logits.chunks_exact(logits.len() / ROWS).zip(x.chunks_exact(N)).enumerate() {
            let tokens = top(logits, CANDIDATES);
            self.b["q"].write(0, &tokens.iter().map(|t| *t as u32).collect::<Vec<_>>())?;
            self.b["both"].write(0, &[norm(x, "tail_corrector.h_norm.weight"), norm(&self.embed(before)?, "tail_corrector.embed_norm.weight")].concat())?;
            self.dense(1, "tail_corrector.gate_proj.weight", "", b("both"), b("t1"), 2 * N)?;
            self.dense(1, "tail_corrector.up_proj.weight", "", b("both"), b("t2"), 2 * N)?;
            self.gate(b("t1"), b("t2"), b("t3"), 2 * N)?;
            self.dense(1, "tail_corrector.down_proj.weight", "", b("t3"), b("y"), 2 * N)?;
            self.add(at(b("x"), s * N), b("y"), N, N, 1.0)?;
            self.run("score", CANDIDATES / 8, 0, &[head.ptr, scales.ptr, b("q"), b("y"), b("scores")])?;
            self.gpu.sync()?;
            let scores = self.b["scores"].read_f32(CANDIDATES)?;
            let best: Vec<_> = top(&scores, BEST).into_iter().map(|b| (tokens[b], scores[b])).collect();
            if let Some(tap) = &mut tap {
                tap(&format!("scores{s}"), &best.iter().take(16).map(|b| b.1).collect::<Vec<_>>());
            }
            before = pick(&best);
            drafts.push(before);
        }
        Ok(drafts)
    }

    /// Drafts for `verify`: drawn from the odds, or the likeliest.
    pub fn drafts(&self, e: &Engine, anchor: usize, sampler: &mut Sampler, likeliest: bool) -> Result<Vec<Draft>> {
        let mut drafts = vec![];
        let as_one = Sampler { temperature: if sampler.temperature > 0.0 { sampler.temperature } else { 1.0 }, ..*sampler };
        let mut pick = |best: &[(usize, f32)]| {
            let mut odds = as_one.target(best);
            let sure = odds[0].1;
            if likeliest || sampler.temperature <= 0.0 {
                odds = vec![(best[0].0, 1.0)];
            }
            let token = sampler.draw(&odds);
            drafts.push(Draft { token, odds, sure });
            token
        };
        self.draft(e, &self.look(e, anchor)?, &mut pick, None)?;
        Ok(drafts)
    }

    /// "conv" to "y"
    fn attention(&self, l: usize, seen: &Inputs) -> Result<()> {
        let b = |name: &str| self.b[name].ptr;
        let name = |part: &str| format!("layers.{l}.qsa_reader.{part}");
        let w = |part: &str| self.weight(&name(part));
        for (part, y) in [("q_proj.weight", "q"), ("k_proj.weight", "k"), ("v_proj.weight", "v")] {
            self.dense(ROWS, &name(part), "", b("conv"), b(y), N)?;
        }
        let (heads, step) = (NQH as u64, 2 * HD as u64);
        self.run("turn", ROWS * NQH, 32 + HD * 4, &[b("q"), w("q_norm.weight")?, w("q_scale")?, b("rope"), b("turned_q"), heads, step])?;
        self.run("turn", ROWS * NKV, 32 + HD * 4, &[b("k"), w("k_norm.weight")?, 0, b("rope"), b("turned_k"), NKV as u64, HD as u64])?;
        let [keys, values] = seen.kv[l];
        let args = [b("turned_q"), b("q"), b("turned_k"), b("v"), keys, values, seen.lists[l].ptr, seen.cells as u64, w("sink_logits")?, b("t1")];
        self.run("attend", ROWS * NQH, 32 + 8 * HD * 4 + (seen.cells + ROWS) * 4, &args)?;
        self.dense(ROWS, &name("o_proj.weight"), "", b("t1"), b("y"), NQH * HD)
    }

    /// Adds to "y" what the recurrent part makes of "conv".
    fn recurrent(&self, l: usize, seen: &Inputs, state: usize, goes_on: bool) -> Result<()> {
        let b = |name: &str| self.b[name].ptr;
        let name = |part: &str| format!("layers.{l}.gdn_reader.{part}");
        let w = |part: &str| self.weight(&name(part));
        ensure!(state < STATES.len(), "a state nobody has");
        self.b["ten"].copy(0, &seen.before[state], 3 * N * 4)?;
        let [state, log] = seen.states[state];
        self.b["ten"].copy(3 * N * 4, &self.b["conv"], ROWS * N * 4)?;
        self.dense(10, &name("q_proj.weight"), "", b("ten"), b("q"), N)?;
        self.dense(ROWS, &name("in_proj_z.weight"), "", b("conv"), b("z"), N)?;
        let mut going = [0; 6];
        if goes_on {
            self.dense(10, &name("kv_proj.weight"), "", b("ten"), b("k"), N)?;
            self.dense(ROWS, &name("in_proj_b.weight"), "", b("conv"), b("t1"), N)?;
            self.dense(ROWS, &name("in_proj_a.weight"), "", b("conv"), b("t2"), N)?;
            going = [b("k"), w("conv_kv_weight")?, b("t1"), b("t2"), w("A_log")?, w("dt_bias")?];
        }
        let [kv, conv_kv, beta, alpha, a_log, dt] = going;
        let args = [b("q"), w("conv_q_weight")?, kv, conv_kv, b("z"), beta, alpha, a_log, dt, w("norm.weight")?, state, log, seen.logged as u64, b("t3")];
        self.run("recurrent", NVH, 32 + (HS * HS + ROWS * 3 * HS + HS) * 4, &args)?;
        self.dense(ROWS, &name("out_proj.weight"), &format!("layers.{l}.clsm_gate.base_scale"), b("t3"), b("t1"), NVH * HS)?;
        self.add(b("t1"), b("y"), ROWS * N, ROWS * N, 1.0)
    }

    /// Changes "h".
    fn bridge(&self, n: usize) -> Result<()> {
        let b = |name: &str| self.b[name].ptr;
        let of = |part: &str| format!("bridge.{part}.{n}.weight");
        const ASK: usize = ROWS - 1;
        self.run("norm", ASK, 32, &[b("h"), self.weight(&of("read_norms"))?, b("x"), 0])?;
        self.dense(ASK, &of("read_gate"), "", b("x"), b("t1"), N)?;
        self.dense(ASK, &of("read_down"), "", b("x"), b("t2"), N)?;
        self.gate(b("t1"), b("t2"), b("t3"), ASK * 384)?;
        self.dense(ASK, &of("read_up"), "", b("t3"), b("t1"), 384)?;
        self.add(b("t1"), b("x"), ASK * N, ASK * N, self.small["bridge.read_res_scales"][n])?;
        self.run("dense_6", CORE / 8, 0, &[self.core_head.ptr, 0, b("x"), b("scores"), N as u64, CORE as u64])?;
        let sharp = 0.5 + 11.5 * sigmoid(self.small["bridge.raw_inv_temp"][n]);
        self.b["t2"].copy(0, &self.b["raw"], N * 4)?;
        self.run("guess", ASK, 160, &[b("scores"), self.core_embed.ptr, b("t2") + (N * 4) as u64, sharp.to_bits() as u64])?;
        self.run("norm", ROWS, 32, &[b("t2"), self.weight(&of("emb_norms"))?, b("t3"), 0])?;
        self.run("norm", ROWS, 32, &[b("h"), self.weight(&of("state_norms"))?, b("x"), 0])?;
        self.dense(ROWS, "bridge.pfx_q.weight", "", b("x"), b("q"), N)?;
        self.dense(ROWS, "bridge.pfx_k.weight", "", b("t3"), b("k"), N)?;
        self.dense(ROWS, "bridge.pfx_v.weight", "", b("t3"), b("v"), N)?;
        self.run("tell", ROWS, 0, &[b("q"), b("k"), b("v"), b("t1")])?;
        self.dense(ROWS, &of("write_projs"), "", b("t1"), b("t2"), 512)?;
        self.run("write", ROWS, 32, &[b("h"), b("t2"), self.small["bridge.write_scales"][n].to_bits() as u64])
    }
}
