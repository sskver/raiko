//! DSpine 2 on the GPU: kernels/dspine.rs for the steps between the matrices, dense.rs for those, recurrent.rs with the
//! drafter's weights for what it does to the model's states. dspine.rs has the same steps in plain words.

use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;

use anyhow::{Context, Result, ensure};
use half::{bf16, f16};

use crate::engine::{Engine, PTX, Spot};
use crate::engine::gpu::{Buffer, Gpu, Kernel, Place, Store};
use crate::engine::sample::{Draft, Sampler};
use crate::model::*;
use crate::model::dspine::{LAYERS, READS, RECURRENT, STATES, Seen, TAPS};
use crate::model::pack::{quantize_q4, quantize_q8};
use crate::model::reference::sigmoid;
use crate::model::tensors::Tensors;

const ROWS: usize = SPINE_ROWS;
/// The model's tokens a layer looks at: the last NEAR, and of those before the ones in the FAR blocks that suit best.
const CELLS: usize = 2048;
const NEAR: usize = 512;
const FAR: usize = (CELLS - NEAR) / POOL;
/// Cells in one share of the attention, and the most there can be.
const SHARE: usize = 64;
const SHARES: usize = CELLS / SHARE + 1;
/// Rows that a layer makes for its attention: queries with their gates, keys, values.
const QKV: usize = (2 * NQH + 2 * NKV) * HD;
/// Values in each of the buffers between the steps: no step makes more, `top` for two conversations the most.
const ROOM: usize = 2 * ROWS * 5 * LANES;
/// The row where a second conversation begins, if there is none.
const ALONE: usize = u32::MAX as usize;
/// Narrow matrices are filled up with zeros to this, which dense.rs can do.
const NARROW: usize = 512;
const FF_ROWS: usize = 6144;

/// How often a draft at each depth is kept if those before it are, for how sure the drafter is (SPINE_SURE): from `raiko walk`,
/// 5,016 tokens that the model wrote at temperature 1, see LAB.md. Its own odds promise too much, most of all where it is sure.
const KEPT: [[f32; SPINE_SURE]; ROWS] = [
    [0.05, 0.29, 0.45, 0.47, 0.60, 0.66, 0.67, 0.69, 0.78, 0.79, 0.98],
    [0.05, 0.38, 0.26, 0.39, 0.53, 0.58, 0.61, 0.63, 0.67, 0.77, 0.97],
    [0.05, 0.18, 0.27, 0.41, 0.43, 0.54, 0.53, 0.58, 0.60, 0.69, 0.97],
    [0.05, 0.09, 0.28, 0.31, 0.43, 0.48, 0.54, 0.62, 0.56, 0.67, 0.97],
    [0.05, 0.32, 0.38, 0.38, 0.43, 0.49, 0.48, 0.54, 0.57, 0.70, 0.97],
    [0.05, 0.17, 0.34, 0.28, 0.37, 0.48, 0.51, 0.58, 0.61, 0.61, 0.98],
    [0.05, 0.08, 0.16, 0.25, 0.40, 0.51, 0.49, 0.51, 0.65, 0.67, 0.97],
];

type Look<'a> = &'a mut dyn FnMut(&str, &[f32]);

/// How tokens are chosen.
pub struct How<'a> {
    pub sampler: &'a mut Sampler,
    /// always the best, though the odds are the sampler's
    pub likeliest: bool,
    /// the drafts end where all together would be kept less often
    pub least: f32,
    /// for tests: these are taken, whatever the odds are
    pub told: &'a [usize],
}

/// What `Spine::spoil` can break: old is of 5 tokens before, and others are the model's other layers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spoil {
    Nothing,
    OldHidden,
    OldTaps,
    OldInputs,
    InputsReversed,
    StatesSwapped,
    KeysOfOthers,
    ValuesOfOthers,
}
impl Spoil {
    pub const ALL: [Self; 8] = [
        Self::Nothing, Self::OldHidden, Self::OldTaps, Self::OldInputs, Self::InputsReversed, Self::StatesSwapped, Self::KeysOfOthers, Self::ValuesOfOthers,
    ];
}

/// Where the engine has what is not copied, and how much of it counts.
pub struct Inputs {
    /// whose buffers have what is copied: the first conversation's of a step, or the second's
    side: usize,
    /// of the anchor's embedding
    size: f32,
    /// tokens so far
    len: usize,
    kv: Vec<[u64; 2]>,
    /// in int8, see Engine::small
    small: bool,
    /// cells are the blocks in the list, then those from `near` on, `blocks` in all
    far: usize,
    near: usize,
    blocks: usize,
    /// for each of STATES the state and its log, of `logged` tokens
    states: Vec<[u64; 2]>,
    logged: usize,
    /// where blocks are, see Engine::home
    home: Vec<[u64; 3]>,
}

/// The rows of a step that belong to one conversation.
struct Side<'s> {
    seen: &'s Inputs,
    first: usize,
    rows: usize,
}

/// What a conversation has for itself in a step: copies of what the model left, and the blocks it looks at.
struct Own {
    b: HashMap<&'static str, Buffer>,
    lists_all: Rc<Buffer>,
    lists: Vec<Buffer>,
    /// where those blocks are, if `moved` says that it is not at their number
    places: Vec<Buffer>,
    moved: [Cell<bool>; LAYERS],
}
impl Own {
    fn new(gpu: &Gpu) -> Result<Self> {
        let lists_all = Rc::new(gpu.zeros(READS.len() * CELLS * 4)?);
        let lists = (0..READS.len()).map(|i| Buffer::part(&lists_all, i * CELLS * 4, CELLS * 4)).collect();
        Ok(Self {
            b: OWN.iter().chain(&TENS.concat()).map(|n| Ok((*n, gpu.zeros(OWN_ROOM * 4)?))).collect::<Result<_>>()?,
            lists_all,
            lists,
            places: READS.iter().map(|_| gpu.zeros(CELLS * 4)).collect::<Result<_>>()?,
            moved: READS.map(|_| Cell::new(false)),
        })
    }
}

/// A matrix of 4 or 8 bits and its scales.
struct Matrix {
    q: Buffer,
    s: Buffer,
    coarse: bool,
}
fn matrix(gpu: &Gpu, v: &[f32], coarse: bool) -> Result<Matrix> {
    let [q, s] = if coarse { quantize_q4(v) } else { quantize_q8(v) };
    Ok(Matrix { q: gpu.upload(&q)?, s: gpu.upload(&s)?, coarse })
}

struct Half {
    norm: Buffer,
    dynamic: Matrix,
    base: Buffer,
}
struct Recurrent {
    input: Matrix,
    gates: Matrix,
    /// convolution, a, dt, norm
    rest: [Buffer; 4],
    output: Matrix,
}
struct Layer {
    attention: Half,
    qkv: Matrix,
    /// q norm, k norm, q scale, sinks
    rest: [Buffer; 4],
    output: Matrix,
    adapt: [Matrix; 2],
    recurrent: Option<Recurrent>,
    mlp: Half,
    gate_up: Matrix,
    down: Matrix,
    inject: Matrix,
}
struct Bridge {
    norms: [Buffer; 3],
    read: Matrix,
    read_up: Matrix,
    write: Matrix,
    read_scale: f32,
    sharp: f32,
    write_scale: f32,
}

pub struct Spine<'a> {
    m: &'a Model,
    gpu: Gpu,
    k: HashMap<String, Kernel>,
    /// drafts that are prepared: 4, 5 or ROWS. No row looks at a later one, so the first are the same
    pub rows: Cell<usize>,
    layers: Vec<Layer>,
    bridges: Vec<Bridge>,
    /// what the first rows are made with, by its name: matrices as bf16, vectors as f32
    first: HashMap<String, Buffer>,
    /// those that `plain` multiplies with, if they are large, with their gains in them
    packed: HashMap<String, Matrix>,
    /// softmax of the layer fusion weights
    share: Buffer,
    core_head: Matrix,
    core_embed: Buffer,
    ask: [Matrix; 2],
    last_norm: Buffer,
    /// the last part's halves for a row and for the token before, its way down, its norms
    tail: [Matrix; 3],
    tail_norms: [Buffer; 2],
    /// the embeddings in int8 (VRAM or pinned RAM), and the model's head in 4 bits: it finds the candidates, the model's own rows judge them
    embed: [Store; 2],
    /// in 4 bits, for all tokens. The engine finds its own candidates with it too
    pub head: Rc<[Buffer; 2]>,
    logits: Buffer,
    kept: Buffer,
    b: HashMap<&'static str, Buffer>,
    own: [Own; 2],
    part: Buffer,
    /// pinned host staging for async `raw` and `rope` upload (two slots), plus precomputed rope speeds
    staging: Store,
    slot: Cell<usize>,
    rope_speeds: [f64; NROT / 2],
}

const BUFFERS: [&str; 29] = [
    "rms", "low", "fused", "both", "first", "base", "h", "x", "xq", "xs", "conv", "cq", "cs", "dynamic", "rows", "turned_q", "turned_k", "y",
    "y2", "y3", "tq", "ts", "t1", "t2", "sums", "history", "tokens", "scores", "zero",
];
/// Those of `Own`, with TENS, and the values in each.
const OWN: [&str; 5] = ["raw", "six", "contexts", "rope", "out"];
const OWN_ROOM: usize = (ROWS + 3) * N;

impl<'a> Spine<'a> {
    /// `coarse`: the large matrices in 4 bits, which drafts as well and is faster. In 8 each step is closer to Tencent's.
    /// `embed_in`: where the 540 MB int8 embedding table lives (VRAM, or pinned RAM that the GPU reads over PCIe).
    pub fn new(gpu: &Gpu, file: &Tensors, m: &'a Model, coarse: bool, embed_in: Place) -> Result<Self> {
        let module = gpu.module(PTX, Some(128))?;
        let mut k = HashMap::new();
        for name in [
            "spine_dense_1", "spine_norm", "spine_gate", "spine_add", "spine_slots", "spine_context", "spine_turn", "spine_guess", "spine_tell", "spine_write", "spine_conv",
            "spine_next", "spine_gate_q", "spine_round", "spine_seen", "spine_look", "spine_look_8", "spine_gather", "spine_sift", "spine_embed", "spine_mingle", "spine_score", "spine_draw", "spine_norm_q", "spine_norm_q_2",
            "dense_512_3", "dense_512_4", "dense_512_5", "dense1_2048_3", "dense1_2048_4", "dense1_2048_5", "dense_2048_3", "dense_2048_4", "dense_2048_5", "dense_2048_8", "dense_4096_4", "dense_4096_5", "dense_6144_4", "dense_6144_5", "recurrent_4", "recurrent_5",
            "coarse_2048_3", "coarse_2048_4", "coarse_2048_5", "coarse_2048_8", "coarse_4096_4", "coarse_4096_5", "coarse_6144_4", "coarse_6144_5",
            "dense_512_6", "dense_512_7", "dense1_2048_6", "dense1_2048_7", "dense_2048_1", "dense_2048_6", "dense_2048_7", "dense_2048_10", "dense_4096_1", "dense_4096_7", "dense_6144_7", "spine_past", "recurrent_7", "top_words", "coarse_2048_1", "coarse_2048_6", "coarse_2048_7", "coarse_2048_10", "coarse_after_2048", "coarse_after_4096", "coarse_4096_1", "coarse_4096_7", "coarse_6144_7", "coarse_10240_1", "coarse_12288_1",
        ] {
            k.insert(name.to_string(), module.kernel(name)?);
        }
        // for the rows of two conversations
        for t in 7..=2 * ROWS {
            for (width, kinds) in [(512, &["dense"][..]), (N, &["dense", "coarse"]), (4096, &["coarse"]), (FF_ROWS, &["coarse"])] {
                for kind in kinds {
                    let name = format!("{kind}_{width}_{t}");
                    if t != 13 || width <= N {
                        k.insert(name.clone(), module.kernel(&name)?);
                    }
                }
            }
        }
        let floats = |name: &str| file.floats(name);
        let vector = |name: &str| gpu.upload(&floats(name)?);
        let matrix = |v: &[f32]| matrix(gpu, v, false);
        let rough = |v: &[f32]| self::matrix(gpu, v, coarse);
        // each row times its value of a gain
        let gained = |name: &str, gain: &str| -> Result<Vec<f32>> {
            let (w, gain) = (floats(name)?, floats(gain)?);
            let width = w.len() / gain.len();
            Ok(w.iter().enumerate().map(|(i, w)| w * gain[i / width]).collect())
        };
        // more zeros at the end of each row, or more rows of them
        let wider = |v: Vec<f32>, width: usize| v.chunks_exact(width).flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(0.0, NARROW - width))).collect::<Vec<_>>();
        let more = |mut v: Vec<f32>| {
            v.resize(NARROW * N, 0.0);
            v
        };
        let layer = |(l, reads): (usize, Option<(usize, bool)>)| -> Result<Layer> {
            let name = |part: &str| format!("layers.{l}.{part}");
            let f = |part: &str| floats(&name(part));
            let half = |norm: &str, conv: &str| -> Result<Half> {
                Ok(Half {
                    norm: vector(&name(&format!("{norm}.weight")))?,
                    dynamic: matrix(&f(&format!("{conv}.kernel_projection.weight"))?)?,
                    base: vector(&name(&format!("{conv}.base_kernel")))?,
                })
            };
            let qsa = |part: &str| f(&format!("qsa_reader.{part}"));
            Ok(Layer {
                attention: half("input_layernorm", "attn_conv")?,
                qkv: rough(&[qsa("q_proj.weight")?, qsa("k_proj.weight")?, qsa("v_proj.weight")?].concat())?,
                rest: [vector(&name("qsa_reader.q_norm.weight"))?, vector(&name("qsa_reader.k_norm.weight"))?, vector(&name("qsa_reader.q_scale"))?, vector(&name("qsa_reader.sink_logits"))?],
                output: rough(&qsa("o_proj.weight")?)?,
                adapt: [matrix(&more(qsa("o_adapt_down.weight")?))?, matrix(&wider(qsa("o_adapt_up.weight")?, 256))?],
                recurrent: reads.map(|(_, goes_on)| Self::recurrent_weights(gpu, file, l, goes_on, coarse)).transpose()?,
                mlp: half("post_attention_layernorm", "mlp_conv")?,
                gate_up: rough(&[f("mlp.gate_proj.weight")?, f("mlp.up_proj.weight")?].concat())?,
                down: rough(&f("mlp.down_proj.weight")?)?,
                inject: rough(&gained(&name("ctx_inject_proj.weight"), &name("ctx_inject_gate"))?)?,
            })
        };
        let bridge = |n: usize| -> Result<Bridge> {
            let of = |part: &str| format!("bridge.{part}.{n}.weight");
            let one = |name: &str| Ok::<_, anyhow::Error>(floats(name)?[n]);
            Ok(Bridge {
                norms: [vector(&of("read_norms"))?, vector(&of("emb_norms"))?, vector(&of("state_norms"))?],
                read: matrix(&[more(floats(&of("read_gate"))?), more(floats(&of("read_down"))?)].concat())?,
                read_up: matrix(&wider(floats(&of("read_up"))?, 384))?,
                write: matrix(&floats(&of("write_projs"))?)?,
                read_scale: one("bridge.read_res_scales")?,
                sharp: 0.5 + 11.5 * sigmoid(one("bridge.raw_inv_temp")?),
                write_scale: one("bridge.write_scales")?,
            })
        };
        let mut packed = HashMap::new();
        if coarse {
            for name in ["aux_fusion.down.weight", "slot_init.down.weight", "context_proj.weight"] {
                packed.insert(name.to_string(), rough(&floats(name)?)?);
            }
            packed.insert("mtp_slot0.eh_proj.weight".into(), rough(&gained("mtp_slot0.eh_proj.weight", "mtp_slot0.gate")?)?);
        }
        let mut first = HashMap::new();
        for name in file.names().filter(|n| ["aux_fusion.", "mtp_slot0.", "slot_init.", "context_"].iter().any(|p| n.starts_with(p)) && !packed.contains_key(*n)) {
            let large = floats(name)?.len() > 6 * N;
            first.insert(name.clone(), if large { gpu.upload(file.raw(name)?)? } else { vector(name)? });
        }
        // pack batched norm weights so `spine_norm` runs in 3 launches instead of 9
        let aux_norms: Vec<f32> = (0..5).map(|i| floats(&format!("aux_fusion.norms.{i}.weight"))).collect::<Result<Vec<_>>>()?.concat();
        first.insert("aux_fusion.norms".into(), gpu.upload(&aux_norms)?);
        for part in ["mtp_slot0", "slot_init"] {
            let both = [floats(&format!("{part}.enorm.weight"))?, floats(&format!("{part}.hnorm.weight"))?].concat();
            first.insert(format!("{part}.both_norms"), gpu.upload(&both)?);
        }
        let share: Vec<f32> = floats("layer_fusion_weights")?
            .chunks_exact(6)
            .flat_map(|w| {
                let sum: f32 = w.iter().map(|w| w.exp()).sum();
                w.iter().map(move |w| w.exp() / sum)
            })
            .collect();
        let core = file.numbers("bridge.core_ids")?;
        ensure!(core.len() == SPINE_CORE, "the bridges know {} tokens, not {SPINE_CORE}", core.len());
        let table = |name: &str, tokens: &mut dyn Iterator<Item = usize>| -> Result<Vec<f32>> {
            let (t, mut row, mut all) = (m.gguf.tensor(name)?, vec![0.0; N], vec![]);
            for token in tokens {
                m.gguf.row(t, token, &mut row);
                all.extend_from_slice(&row);
            }
            Ok(all)
        };
        let embed = [gpu.store(embed_in, VOCAB * N)?, gpu.store(embed_in, VOCAB * N / 16)?];
        let head = [gpu.alloc(VOCAB * N / 2)?, gpu.alloc(VOCAB * N / 16)?];
        for from in (0..VOCAB).step_by(4096) {
            let [q, s] = quantize_q8(&table("token_embd.weight", &mut (from..VOCAB.min(from + 4096)))?);
            embed[0].write(from * N, &q)?;
            embed[1].write(from * N / 16, &s)?;
            let [q, s] = quantize_q4(&table("output.weight", &mut (from..VOCAB.min(from + 4096)))?);
            head[0].write(from * N / 2, &q)?;
            head[1].write(from * N / 16, &s)?;
        }
        // the last part's input is a row, then the token before: a matrix for each half
        let tail = |part: usize| -> Result<Vec<f32>> {
            let rows = [floats("tail_corrector.gate_proj.weight")?, floats("tail_corrector.up_proj.weight")?].concat();
            Ok(rows.chunks_exact(N).skip(part).step_by(2).flatten().copied().collect())
        };
        let staging = gpu.store(Place::Ram, 2 * (N + ROWS * NROT) * 4)?;
        let rope_speeds = std::array::from_fn(|i| 1e7f64.powf(-2.0 * i as f64 / NROT as f64));
        Ok(Self {
            rows: Cell::new(ROWS),
            m,
            gpu: gpu.clone(),
            k,
            packed,
            layers: RECURRENT.into_iter().enumerate().map(layer).collect::<Result<_>>()?,
            bridges: (0..2).map(bridge).collect::<Result<_>>()?,
            first,
            share: gpu.upload(&share)?,
            core_head: rough(&table("output.weight", &mut core.iter().copied())?)?,
            core_embed: gpu.upload(&table("token_embd.weight", &mut core.iter().copied())?.iter().map(|v| bf16::from_f32(*v).to_bits()).collect::<Vec<_>>())?,
            ask: [matrix(&floats("bridge.pfx_q.weight")?)?, matrix(&[floats("bridge.pfx_k.weight")?, floats("bridge.pfx_v.weight")?].concat())?],
            last_norm: vector("norm.weight")?,
            tail: [rough(&tail(0)?)?, self::matrix(gpu, &tail(1)?, true)?, self::matrix(gpu, &floats("tail_corrector.down_proj.weight")?, true)?],
            tail_norms: [vector("tail_corrector.h_norm.weight")?, vector("tail_corrector.embed_norm.weight")?],
            embed,
            head: head.into(),
            logits: gpu.alloc(2 * ROWS * SPINE_WORDS * 4)?,
            kept: gpu.upload(KEPT.as_flattened())?,
            b: BUFFERS.iter().map(|n| Ok((*n, gpu.zeros(ROOM * 4)?))).collect::<Result<_>>()?,
            own: [Own::new(gpu)?, Own::new(gpu)?],
            part: gpu.alloc(SHARES * NKV * 8 * ROWS * HD * 4)?,
            staging,
            slot: Cell::new(0),
            rope_speeds,
        })
    }

    /// Is the embedding table in pinned RAM rather than on the card?
    pub fn embed_in_ram(&self) -> bool {
        self.embed[0].address().is_some()
    }
    /// Bytes taken by the embedding table (about 540 MB).
    pub fn embed_bytes(&self) -> usize {
        self.embed[0].bytes + self.embed[1].bytes
    }
    /// Moves the embedding table from VRAM to pinned RAM, freeing 540 MB on the card. No-op if already in RAM.
    pub fn embed_to_ram(&mut self) -> Result<()> {
        if !self.embed_in_ram() {
            self.embed = [self.embed[0].to_ram()?, self.embed[1].to_ram()?];
        }
        Ok(())
    }

    /// The weights as kernels/recurrent.rs wants the model's: q, k, v and gate rows, and the heads in the model's order.
    fn recurrent_weights(gpu: &Gpu, file: &Tensors, l: usize, goes_on: bool, coarse: bool) -> Result<Recurrent> {
        let f = |part: &str| file.floats(&format!("layers.{l}.gdn_reader.{part}"));
        // `width` values for each of HS channels of a value head
        let heads = |from: &[f32], width: usize| {
            let mut to = vec![0.0; from.len()];
            for (h, from) in from.chunks_exact(HS * width).enumerate() {
                to[spine_head(h) * HS * width..][..HS * width].copy_from_slice(from);
            }
            to
        };
        const KEYS: usize = NKH * HS;
        let (q, z, conv_q) = (f("q_proj.weight")?, f("in_proj_z.weight")?, f("conv_q_weight")?);
        // one that only asks has no keys and values: with zeros the state stays as it is
        let (kv, conv_kv) = if goes_on { (f("kv_proj.weight")?, f("conv_kv_weight")?) } else { (vec![0.0; (NKH + NVH) * HS * N], vec![0.0; (NKH + NVH) * HS * 4]) };
        let input = [&q[..], &kv[..KEYS * N], &heads(&kv[KEYS * N..], N), &heads(&z, N)].concat();
        let conv = [&conv_q[..], &conv_kv[..KEYS * 4], &heads(&conv_kv[KEYS * 4..], 4)].concat();
        let (mut gates, mut a, mut dt) = (vec![0.0; 2 * NVH * N], vec![0.0; NVH], vec![0.0; NVH]);
        if goes_on {
            let (beta, alpha, log, bias) = (f("in_proj_b.weight")?, f("in_proj_a.weight")?, f("A_log")?, f("dt_bias")?);
            for h in 0..NVH {
                let to = spine_head(h);
                gates[to * N..][..N].copy_from_slice(&beta[h * N..][..N]);
                gates[(NVH + to) * N..][..N].copy_from_slice(&alpha[h * N..][..N]);
                (a[to], dt[to]) = (-log[h].exp(), bias[h]);
            }
        }
        let gain = file.floats(&format!("layers.{l}.clsm_gate.base_scale"))?;
        let output = f("out_proj.weight")?.chunks_exact(NVH * HS).zip(gain).flat_map(|(row, gain)| heads(row, 1).into_iter().map(move |v| v * gain)).collect::<Vec<_>>();
        Ok(Recurrent {
            input: matrix(gpu, &input, coarse)?,
            // for recurrent.rs, which has only int8
            gates: matrix(gpu, &gates, false)?,
            rest: [gpu.upload(&conv)?, gpu.upload(&a)?, gpu.upload(&dt)?, gpu.upload(&f("norm.weight")?)?],
            output: matrix(gpu, &output, coarse)?,
        })
    }

    fn run(&self, name: &str, blocks: usize, block: usize, shared: usize, args: &[u64]) -> Result<()> {
        // SAFETY: every caller below gives a kernel its grid, its room and its parameters, and each buffer has ROOM values
        unsafe { self.k[name].launch(blocks, (block as u32, 1), shared, args) }.with_context(|| name.to_string())
    }
    fn at(&self, name: &str, values: usize) -> u64 {
        self.b[name].ptr + (values * 4) as u64
    }
    fn own(&self, side: usize, name: &str, values: usize) -> u64 {
        self.own[side].b[name].ptr + (values * 4) as u64
    }
    /// y = W x for `t` rows of int8 x, that many values wide.
    fn dense(&self, w: &Matrix, t: usize, [xq, xs]: [u64; 2], width: usize, y: u64) -> Result<()> {
        let rows = w.s.bytes * 16 / width;
        ensure!(rows * t <= ROOM, "a matrix makes too much");
        let narrow = !w.coarse && width == N && rows <= 640 && (3..=7).contains(&t);
        let kind = if w.coarse { "coarse" } else if narrow { "dense1" } else { "dense" };
        // blocks that match each kernel's rows-per-block and the card's 80 cores
        let per = if width == 512 { 32 } else if narrow || width > N && !(w.coarse && width == 4096 && t == 1) { 8 } else { 16 };
        let cap = if width > N { 160 } else { 480 };
        let blocks = (rows / per).clamp(8, cap);
        self.run(&format!("{kind}_{width}_{t}"), blocks, 256, t * width * 9 / 8, &[w.q.ptr, w.s.ptr, xq, xs, y, rows as u64])
    }
    /// The same for one row of f32, with one of the matrices for the first rows, in bf16 if it is not `packed`.
    fn plain(&self, w: &str, gain: &str, x: u64, y: u64, width: usize) -> Result<()> {
        if let Some(matrix) = self.packed.get(w) {
            let t = ["tq", "ts"].map(|n| self.b[n].ptr);
            self.round(x, 0, 0.0, t, width)?;
            return self.dense(matrix, 1, t, width, y);
        }
        let matrix = &self.first[w];
        let rows = matrix.bytes / 2 / width;
        let gain = if gain.is_empty() { 0 } else { self.first[gain].ptr };
        self.run("spine_dense_1", rows.div_ceil(8), 256, 0, &[matrix.ptr, gain, x, y, width as u64, rows as u64])
    }
    fn round(&self, x: u64, y: u64, by: f32, [xq, xs]: [u64; 2], values: usize) -> Result<()> {
        self.run("spine_round", values / 256, 256, 0, &[x, y, by.to_bits() as u64, xq, xs])
    }

    /// Sends what only the CPU knows, all of it before the first launch. Returns the size of the anchor's embedding.
    fn send(&self, side: usize, anchor: usize, place: usize, write_out: bool) -> Result<f32> {
        let mut raw = [0.0f32; N];
        self.m.gguf.row(self.m.gguf.tensor("token_embd.weight")?, anchor, &mut raw);
        const PAIRS: usize = NROT / 2;
        let mut rope = [0f32; ROWS * NROT];
        for (r, row) in rope.chunks_exact_mut(NROT).enumerate() {
            for (i, speed) in self.rope_speeds.iter().enumerate() {
                let (sin, cos) = ((place + r) as f64 * speed).sin_cos();
                (row[i], row[PAIRS + i]) = (cos as f32, sin as f32);
            }
        }
        let stride = (N + ROWS * NROT) * 4;
        let base = self.slot.get() * stride;
        self.slot.set(1 - self.slot.get());
        self.staging.write(base, &raw)?;
        self.staging.write(base + N * 4, &rope)?;
        self.staging.load(base, &self.own[side].b["raw"], 0, N * 4)?;
        self.staging.load(base + N * 4, &self.own[side].b["rope"], 0, ROWS * NROT * 4)?;
        if write_out {
            self.own[side].b["out"].write(0, &[anchor as u32, 0, 1f32.to_bits()])?;
        }
        Ok((raw.iter().map(|v| v * v).sum::<f32>() / N as f32).max(1e-6).sqrt())
    }

    /// Puts inputs that the CPU has where a draft wants them.
    pub fn place(&self, seen: &Seen) -> Result<(Inputs, Vec<Buffer>)> {
        let halves = |v: &[f32]| v.iter().map(|v| f16::from_f32(*v).to_bits()).collect::<Vec<_>>();
        self.own[0].b["six"].write(0, &seen.taps)?;
        self.own[0].b["six"].write(5 * N * 4, &seen.hidden)?;
        let mut own = vec![];
        for (i, [state, before]) in seen.states.iter().enumerate() {
            self.b["t1"].write(0, before)?;
            self.round(self.at("t1", 0), 0, 0.0, TENS[i].map(|b| self.own(0, b, 0)), 3 * N)?;
            own.push(self.gpu.upload(state)?);
        }
        for v in seen.kv.iter().flatten() {
            own.push(self.gpu.upload(&halves(v))?);
        }
        let log = self.gpu.zeros((WIDE + MAXT) * NVH * LOG * 4)?;
        let cells = seen.kv[0][0].len() / NKV / HD;
        let inputs = Inputs {
            side: 0,
            size: self.send(0, seen.anchor, seen.position, true)?,
            len: seen.position,
            kv: own[2..].chunks_exact(2).map(|b| [b[0].ptr, b[1].ptr]).collect(),
            far: 0,
            near: 0,
            blocks: cells.div_ceil(POOL),
            states: own[..2].iter().map(|b| [b.ptr, log.ptr]).collect(),
            logged: 0,
            small: false,
            home: vec![[u32::MAX as u64, 1, 0]; LAYERS],
        };
        own.push(log);
        Ok((inputs, own))
    }
    /// The same with what the engine knows after its last token.
    pub fn look(&self, e: &Engine, anchor: usize) -> Result<Inputs> {
        self.look_as(0, e, anchor)
    }
    /// The same for the first (0) or the second (1) conversation of a step.
    pub fn look_as(&self, side: usize, e: &Engine, anchor: usize) -> Result<Inputs> {
        let (notes, len) = (e.c.notes.as_ref().context("nobody takes notes")?, e.c.tokens.len());
        ensure!(len > 0, "nothing to go on from");
        let size = self.send(side, anchor, e.next_place()?, false)?;
        let mut args = vec![];
        for i in 0..=TAPS.len() {
            let (ring, at, _) = notes.row(if i < TAPS.len() { Spot::Tap(i) } else { Spot::Hidden }, len - 1);
            args.push(ring.ptr + at as u64);
        }
        for i in 0..STATES.len() {
            for back in [3, 2, 1] {
                let (ring, at, _) = notes.row(Spot::State(i), len.saturating_sub(back));
                // zeros before the first token
                args.push(if len >= back { ring.ptr + at as u64 } else { self.at("zero", 0) });
            }
        }
        args.push(self.own(side, "six", 0));
        args.extend(TENS.iter().flatten().map(|b| self.own(side, b, 0)));
        args.push(self.own(side, "out", 0));
        args.push(anchor as u64);
        self.run("spine_seen", 12 * N / 256, 256, 0, &args)?;
        // whole blocks before the last NEAR tokens. If none has to be left out, there is nothing to choose
        let before = len.saturating_sub(NEAR) / POOL;
        let (far, own) = (if before > FAR { FAR } else { 0 }, &self.own[side]);
        if far > 0 {
            let moved = e.best_blocks_all(before, FAR, &own.lists_all, CELLS, &own.lists, &own.places)?;
            for (slot, m) in own.moved.iter().zip(moved) {
                slot.set(m);
            }
        }
        let near = if far > 0 { before } else { 0 };
        let of = |layers: &[usize]| layers.iter().map(|l| e.memory(*l).map(|b| b.ptr)).collect();
        Ok(Inputs { side, size, len, kv: of(&READS), small: e.small, far, near, blocks: far + len.div_ceil(POOL) - near, states: of(&STATES), logged: e.c.logged, home: READS.map(|l| e.home(crate::engine::attention(l))).to_vec() })
    }
    /// For checks: makes something of what `look` has found wrong.
    pub fn spoil(&self, e: &Engine, seen: &mut Inputs, what: Spoil) -> Result<()> {
        const BACK: usize = 5;
        let notes = e.c.notes.as_ref().context("nobody takes notes")?;
        let old = seen.len.checked_sub(1 + BACK + 3).context("a longer text")? + 2;
        let six = |i: usize, spot: Spot| {
            let (ring, at, row) = notes.row(spot, old);
            self.own[0].b["six"].copy_part(i * row, ring, at, row)
        };
        let three = |of: &dyn Fn(usize) -> usize| -> Result<()> {
            for (i, ten) in TENS.iter().enumerate() {
                for k in 0..3 {
                    let to = [self.own(0, ten[0], k * N / 4), self.own(0, ten[1], k * N / 32)];
                    let (ring, at, _) = notes.row(Spot::State(i), of(k));
                    self.round(ring.ptr + at as u64, 0, 0.0, to, N)?;
                }
            }
            Ok(())
        };
        match what {
            Spoil::Nothing => {}
            Spoil::OldHidden => six(TAPS.len(), Spot::Hidden)?,
            Spoil::OldTaps => (0..TAPS.len()).try_for_each(|i| six(i, Spot::Tap(i)))?,
            Spoil::OldInputs => three(&|k| old + k - 2)?,
            Spoil::InputsReversed => three(&|k| seen.len - 1 - k)?,
            Spoil::StatesSwapped => seen.states.swap(0, 1),
            Spoil::KeysOfOthers => {
                let first = seen.kv[0][0];
                (0..LAYERS).for_each(|l| seen.kv[l][0] = seen.kv.get(l + 1).map_or(first, |kv| kv[0]));
            }
            Spoil::ValuesOfOthers => {
                let first = seen.kv[0][1];
                (0..LAYERS).for_each(|l| seen.kv[l][1] = seen.kv.get(l + 1).map_or(first, |kv| kv[1]));
            }
        }
        Ok(())
    }
    /// For checks: all that `look` has copied or chosen, by name.
    pub fn given(&self, seen: &Inputs) -> Result<Vec<(String, Vec<u32>)>> {
        self.gpu.sync()?;
        let bits = |b: &Buffer, n: usize| Ok::<_, anyhow::Error>(b.read_f32(n)?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let mut all = vec![("six".to_string(), bits(&self.own[0].b["six"], 6 * N)?)];
        for ([q, s], l) in TENS.iter().zip(STATES) {
            all.push((format!("before {l}"), [bits(&self.own[0].b[q], 3 * N / 4)?, bits(&self.own[0].b[s], 3 * N / 32)?].concat()));
        }
        for (list, l) in self.own[0].lists.iter().zip(READS) {
            let mut blocks = bits(list, seen.far)?;
            blocks.sort_unstable();
            let near = (seen.near..seen.near + seen.blocks - seen.far).map(|b| b as u32);
            all.push((format!("cells {l}"), blocks.into_iter().chain(near).flat_map(|b| (0..POOL as u32).map(move |i| b * POOL as u32 + i)).filter(|p| (*p as usize) < seen.len).collect()));
        }
        Ok(all)
    }

    /// Drafts for `verify`: drawn from the odds, or the likeliest.
    pub fn drafts(&self, e: &Engine, anchor: usize, how: How) -> Result<Vec<Draft>> {
        self.draft(e, &self.look(e, anchor)?, how, None)
    }

    /// The tokens after the anchor, as SpineReference::draft. The engine lends its head. `tap` sees the steps.
    pub fn draft(&self, e: &Engine, seen: &Inputs, how: How, tap: Option<Look>) -> Result<Vec<Draft>> {
        self.step(e, &[Side { seen, first: 0, rows: self.rows.get() }], &mut [how], tap)?.pop().context("no drafts")
    }

    /// Drafts for two conversations at once, each as if alone. `look_as` has been at the first as 0 and at the second as 1.
    pub fn draft_both(&self, e: &Engine, [a, b]: [&Inputs; 2], [ra, rb]: [usize; 2], mut hows: [How; 2]) -> Result<[Vec<Draft>; 2]> {
        ensure!(a.side == 0 && b.side == 1 && [ra, rb].iter().all(|r| [4, 5, ROWS].contains(r)), "{ra} and {rb} rows");
        let sides = [Side { seen: a, first: 0, rows: ra }, Side { seen: b, first: ra, rows: rb }];
        self.step(e, &sides, &mut hows, None)?.try_into().ok().context("drafts for two")
    }

    fn step(&self, e: &Engine, sides: &[Side], hows: &mut [How], mut tap: Option<Look>) -> Result<Vec<Vec<Draft>>> {
        let b = |name: &str| self.b[name].ptr;
        let (x, c, t) = ([b("xq"), b("xs")], [b("cq"), b("cs")], [b("tq"), b("ts")]);
        let look = |tap: &mut Option<Look>, name: &str, buffer: &str, values: usize| -> Result<()> {
            if let Some(tap) = tap {
                self.gpu.sync()?;
                tap(name, &self.b[buffer].read_f32(values)?);
            }
            Ok(())
        };
        let rows = sides.iter().map(|s| s.rows).sum::<usize>();
        let all = rows * N;
        let second = sides.get(1).map_or(ALONE, |s| s.first);
        // a row for each conversation, and 0 if there is no second one
        let own = |name: &str, values: usize| [0, 1].map(|i| if i < sides.len() { self.own(i, name, values) } else { 0 });
        for side in sides {
            self.start(side, &mut tap)?;
        }
        self.run("spine_norm_q", rows, 1024, 128, &[b("h"), 0, self.layers[0].attention.norm.ptr, b("x"), x[0], x[1]])?;
        for (l, layer) in self.layers.iter().enumerate() {
            look(&mut tap, &format!("h_in{l}"), "h", all)?;
            let begin = |half: &Half, to: [u64; 2]| -> Result<()> {
                self.dense(&half.dynamic, rows, x, N, b("dynamic"))?;
                self.run("spine_conv", rows * 8, 256, 0, &[b("x"), b("dynamic"), half.base.ptr, b("conv"), to[0], to[1], second as u64])
            };
            // the recurrent part wants it after the model's last three inputs
            let after = |side: usize| match (&layer.recurrent, RECURRENT[l]) {
                (Some(_), Some((state, _))) => Some([self.own(side, TENS[state][0], 3 * N / 4), self.own(side, TENS[state][1], 3 * N / 32)]),
                _ => None,
            };
            let first = after(0).filter(|_| sides.len() == 1).unwrap_or(c);
            let end = |half: &Half, parts: [u64; 3], [more, more_second]: [u64; 2], norm: &Buffer| {
                let base = half.base.ptr + (2 * N * 4) as u64;
                let args = [
                    parts[0], parts[1], parts[2], self.at("dynamic", 256), base, more, b("h"), norm.ptr, b("x"), x[0], x[1], second as u64, more_second,
                ];
                self.run("spine_next", rows, 1024, 128, &args)
            };

            begin(&layer.attention, first)?;
            // the rows of two are not together there, so each has its own copy too
            for (i, side) in sides.iter().enumerate().filter(|_| sides.len() > 1) {
                if let Some(to) = after(i) {
                    let args = [self.at("x", side.first * N), self.at("dynamic", side.first * 512), layer.attention.base.ptr, self.at("conv", side.first * N), to[0], to[1], ALONE as u64];
                    self.run("spine_conv", side.rows * 8, 256, 0, &args)?;
                }
            }
            look(&mut tap, &format!("ak{l}"), "dynamic", rows * 512)?;
            look(&mut tap, &format!("hnc_a{l}"), "conv", all)?;
            self.attention(l, layer, sides, first)?;
            look(&mut tap, &format!("ao_raw{l}"), "y", all)?;
            self.round(b("y"), 0, 0.0, t, all)?;
            self.dense(&layer.adapt[0], rows, t, N, b("t1"))?;
            self.run("spine_gate_q", rows * NARROW / 256, 256, 0, &[b("t1"), NARROW as u64, NARROW as u64, 0, t[0], t[1]])?;
            self.dense(&layer.adapt[1], rows, t, NARROW, b("y2"))?;
            let mut third = 0;
            if let (Some(r), Some((state, _))) = (&layer.recurrent, RECURRENT[l]) {
                self.recurrent(r, sides, state)?;
                third = b("y3");
            }
            let bridge = l.checked_sub(LAYERS - self.bridges.len()).map(|n| &self.bridges[n]);
            end(&layer.attention, [b("y"), b("y2"), third], [0; 2], bridge.map_or(&layer.mlp.norm, |b| &b.norms[0]))?;
            if let Some(bridge) = bridge {
                self.bridge(bridge, rows, second, own("raw", 0))?;
                self.run("spine_norm_q", rows, 1024, 128, &[b("h"), 0, layer.mlp.norm.ptr, b("x"), x[0], x[1]])?;
            }
            look(&mut tap, &format!("h_mid{l}"), "h", all)?;

            begin(&layer.mlp, c)?;
            self.dense(&layer.gate_up, rows, c, N, b("rows"))?;
            self.run("spine_gate_q", rows * FF_ROWS / 256, 256, 0, &[b("rows"), 2 * FF_ROWS as u64, FF_ROWS as u64, 1, t[0], t[1]])?;
            self.dense(&layer.down, rows, t, FF_ROWS, b("y"))?;
            look(&mut tap, &format!("mo{l}"), "y", all)?;
            let (more, norm) = self.layers.get(l + 1).map_or(([0; 2], &self.last_norm), |n| (own("contexts", (l + 1) * N), &n.attention.norm));
            end(&layer.mlp, [b("y"), 0, 0], more, norm)?;
        }
        look(&mut tap, "h_raw", "x", all)?;

        // the head, and the tokens that can come at each place
        let choose = |blocks: usize, from: usize, tokens: usize, to: u64| {
            let w = [self.head[0].ptr + (from * N / 2) as u64, self.head[1].ptr + (from * N / 16) as u64];
            self.run(&format!("coarse_2048_{rows}"), blocks, 256, all * 9 / 8, &[w[0], w[1], x[0], x[1], to, tokens as u64])
        };
        choose(640, 0, SPINE_WORDS, self.logits.ptr)?;
        choose(20, VOCAB - SPINE_SPECIAL, SPINE_SPECIAL, b("t2"))?;
        self.run("top_words", rows * LANES / 256, 256, 0, &[self.logits.ptr, b("t2"), b("t1")])?;
        self.run("spine_sift", rows, 256, 128, &[b("t1"), b("tokens"), b("t2")])?;

        // the last part: a token depends on the one before
        self.run("spine_norm_q", rows, 1024, 128, &[b("x"), 0, self.tail_norms[0].ptr, b("conv"), c[0], c[1]])?;
        self.dense(&self.tail[0], rows, c, N, b("rows"))?;
        let [head, scales] = e.head_rows();
        for s in 0..sides.iter().map(|s| s.rows).max().unwrap_or(0) {
            for (i, (side, how)) in sides.iter().zip(&mut *hows).enumerate().filter(|(_, (side, _))| s < side.rows) {
                let row = side.first + s;
                let (out, tokens) = (|s: usize| self.own(i, "out", s * SPINE_OUT), self.at("tokens", row * SPINE_CANDIDATES));
                self.run("spine_embed", 1, 256, 32, &[out(s), self.embed[0].ptr(), self.embed[1].ptr(), self.tail_norms[1].ptr, t[0], t[1]])?;
                let after = |w: &Matrix, width: usize, y: u64| {
                    let rows = w.s.bytes * 16 / width;
                    let args = [out(s), w.q.ptr, w.s.ptr, t[0], t[1], y, rows as u64];
                    self.run(&format!("coarse_after_{width}"), (rows / 16).min(480), 256, width * 9 / 8, &args)
                };
                after(&self.tail[1], N, b("t1"))?;
                self.run("spine_mingle", 2 * N / 256, 256, 0, &[out(s), self.at("rows", row * 4 * N), b("t1"), t[0], t[1]])?;
                after(&self.tail[2], 2 * N, b("t2"))?;
                self.run("spine_score", SPINE_CANDIDATES / 4, 128, 0, &[out(s), head.ptr, scales.ptr, tokens, self.at("x", row * N), b("t2"), b("scores")])?;
                if let Some(tap) = &mut tap {
                    self.gpu.sync()?;
                    let mut best = self.b["scores"].read_f32(SPINE_CANDIDATES)?;
                    best.sort_by(|a, b| b.total_cmp(a));
                    tap(&format!("scores{s}"), &best[..16]);
                }
                let sampler = &mut *how.sampler;
                let sharp = if sampler.temperature > 0.0 { 1.0 / sampler.temperature } else { 1.0 };
                let chance = if how.likeliest || sampler.temperature <= 0.0 { -1.0 } else { sampler.chance() };
                let told = how.told.get(s).map_or(u32::MAX, |t| *t as u32);
                let kept = self.kept.ptr + (s * SPINE_SURE * 4) as u64;
                let how = [sharp.to_bits() as u64, sampler.top_k as u64, sampler.top_p.to_bits() as u64, chance.to_bits() as u64, told as u64, kept, how.least.to_bits() as u64];
                self.run("spine_draw", 1, 256, SPINE_BEST * 8 + SPINE_CANDIDATES * 4, &[&[b("scores"), tokens, out(s + 1)], &how[..]].concat())?;
            }
        }
        self.gpu.sync()?;
        let read = |(i, (side, how)): (usize, (&Side, &How))| {
            let out = self.own[i].b["out"].read_f32((side.rows + 1) * SPINE_OUT)?;
            let greedy = how.likeliest || how.sampler.temperature <= 0.0;
            let draft = |o: &[f32]| {
                let token = |v: f32| v.to_bits() as usize;
                let all = o[3..][..SPINE_BEST].iter().map(|t| token(*t)).zip(o[3 + SPINE_BEST..].iter().copied()).filter(|o| o.1 > 0.0);
                Draft { token: token(o[0]), sure: o[1], odds: if greedy { vec![(token(o[0]), 1.0)] } else { all.collect() } }
            };
            Ok(out.chunks_exact(SPINE_OUT).skip(1).take_while(|o| o[0].to_bits() != u32::MAX).map(draft).collect())
        };
        sides.iter().zip(&*hows).enumerate().map(read).collect()
    }

    /// "six" and the anchor to "h", the first layer's part of "contexts" in it.
    fn start(&self, side: &Side, tap: &mut Option<Look>) -> Result<()> {
        let b = |name: &str| self.b[name].ptr;
        let w = |name: &str| self.first[name].ptr;
        let (seen, rows, h) = (side.seen, side.rows, self.at("h", side.first * N));
        let own = |name: &str, values: usize| self.own(seen.side, name, values);
        let mut look = |name: &str, buffer: &str| -> Result<()> {
            if let Some(tap) = tap {
                self.gpu.sync()?;
                tap(name, &self.b.get(buffer).unwrap_or_else(|| &self.own[0].b[buffer]).read_f32(N)?);
            }
            Ok(())
        };
        let silu = |x: u64, y: u64, values: usize| self.run("spine_gate", values / 256, 256, 0, &[x, 0, y]);
        let add = |x: u64, base: u64, y: u64, values: usize| self.run("spine_add", values / 256, 256, 0, &[x, base, y, N as u64, 1f32.to_bits() as u64]);

        self.run("spine_norm", 5, 256, 32, &[own("six", 0), 0, w("aux_fusion.norms"), b("rms"), N as u64])?;
        self.plain("aux_fusion.down.weight", "", b("rms"), b("t1"), 5 * N)?;
        silu(b("t1"), b("low"), 512)?;
        self.plain("aux_fusion.up.weight", "", b("low"), b("fused"), 512)?;
        add(own("six", 5 * N), 0, b("fused"), N)?;
        look("h_fused", "fused")?;
        let both = |part: &str| self.run("spine_norm", 2, 256, 32, &[own("raw", 0), b("fused"), w(&format!("{part}.both_norms")), b("both"), N as u64]);
        both("mtp_slot0")?;
        self.plain("mtp_slot0.eh_proj.weight", "mtp_slot0.gate", b("both"), b("first"), 2 * N)?;
        look("mtp_delta", "first")?;
        both("slot_init")?;
        self.plain("slot_init.down.weight", "", b("both"), b("t1"), 2 * N)?;
        silu(b("t1"), b("low"), 6 * 512)?;
        self.run("spine_slots", (rows - 1) * 8, 128, 512 * 4, &[b("low"), w("slot_init.up"), w("slot_init.slot_embed"), h + (N * 4) as u64, seen.size.to_bits() as u64])?;
        add(b("first"), own("raw", 0), h, N)?;

        self.plain("context_proj.weight", "", own("six", 0), b("base"), 6 * N)?;
        self.run("spine_context", 5 * 8, 256, 0, &[b("base"), own("six", 0), self.share.ptr, b("t1")])?;
        let [q, s] = [b("tq"), b("ts")];
        self.run("spine_norm_q", LAYERS, 1024, 128, &[b("t1"), 0, w("context_norm.weight"), b("t2"), q, s])?;
        for (l, layer) in self.layers.iter().enumerate() {
            self.dense(&layer.inject, 1, [q + (l * N) as u64, s + (l * N / 8) as u64], N, own("contexts", l * N))?;
        }
        look("ctxd0", "contexts")?;
        add(own("contexts", 0), 0, h, rows * N)
    }

    /// The first convolution to "y".
    fn attention(&self, l: usize, layer: &Layer, sides: &[Side], c: [u64; 2]) -> Result<()> {
        let b = |name: &str| self.b[name].ptr;
        let (t, rows) = ([b("tq"), b("ts")], sides.iter().map(|s| s.rows).sum::<usize>());
        self.dense(&layer.qkv, rows, c, N, b("rows"))?;
        let [q_norm, k_norm, q_scale, sinks] = layer.rest.each_ref().map(|b| b.ptr);
        let keys = 2 * NQH * HD;
        let stride = QKV as u64;
        for Side { seen, first, rows } in sides {
            let (made, own) = (self.at("rows", first * QKV), &self.own[seen.side]);
            let args = [made, q_norm, k_norm, q_scale, self.own(seen.side, "rope", 0), b("turned_q"), b("turned_k"), stride, *rows as u64];
            self.run("spine_turn", rows * (NQH + NKV), 256, 32 + HD * 4, &args)?;
            let shares = (seen.blocks * POOL).div_ceil(SHARE);
            ensure!(shares <= SHARES, "too many cells");
            let [k, v] = seen.kv[l];
            let list = if own.moved[l].get() { &own.places[l] } else { &own.lists[l] };
            let which = [list.ptr, seen.far as u64, seen.near as u64, seen.blocks as u64, seen.len as u64, seen.home[l][0], seen.home[l][1], seen.home[l][2]];
            self.run(if seen.small { "spine_look_8" } else { "spine_look" }, NKV * shares, 256, 84_224, &[&[b("turned_q"), k, v], &which[..], &[self.part.ptr, b("sums")]].concat())?;
            let to = [t[0] + (first * NQH * HD) as u64, t[1] + (first * NQH * HD / 8) as u64];
            let args = [b("turned_q"), b("turned_k"), made, stride, (keys + NKV * HD) as u64, self.part.ptr, b("sums"), shares as u64, sinks, to[0], to[1]];
            self.run("spine_gather", rows * NQH, 256, 800, &args)?;
        }
        self.dense(&layer.output, rows, t, NQH * HD, b("y"))
    }

    /// The first convolution and the model's state to "y3".
    fn recurrent(&self, r: &Recurrent, sides: &[Side], state: usize) -> Result<()> {
        let b = |name: &str| self.b[name].ptr;
        let (t, rows) = ([b("tq"), b("ts")], sides.iter().map(|s| s.rows).sum::<usize>());
        let [conv, a, dt, norm] = r.rest.each_ref().map(|b| b.ptr);
        for Side { seen, first, rows } in sides {
            // the model's last three inputs, then the rows, which spine_conv put there
            let [ten, tens] = TENS[state].map(|n| self.own(seen.side, n, 0));
            self.dense(&r.input, rows + 3, [ten, tens], N, b("rows"))?;
            self.run("spine_past", 3 * NCH / 1024, 256, 0, &[b("rows"), RECURRENT_ROWS as u64, b("history"), NCH as u64])?;
            let [model, log] = seen.states[state];
            let to = [t[0] + (first * NVH * HS) as u64, t[1] + (first * NVH * HS / 8) as u64];
            // as if this were the second half of a pass: then the state is only read
            let args = [
                self.at("rows", 3 * RECURRENT_ROWS), self.at("conv", first * N), r.gates.q.ptr, r.gates.s.ptr, conv, a, dt, norm, b("history"), model, to[0], to[1], log,
                b("t1"), b("zero") + (ROOM * 4 - 8) as u64, seen.logged as u64, WIDE as u64, 3,
            ];
            self.run(&format!("recurrent_{rows}"), NVH * 2, 512, rows * (HS * 12 + 128), &args)?;
        }
        self.dense(&r.output, rows, t, NVH * HS, b("y3"))
    }

    /// Changes "h". Its first norm of it is in "x" already.
    /// `raw`: the anchors' embeddings.
    fn bridge(&self, w: &Bridge, rows: usize, second: usize, raw: [u64; 2]) -> Result<()> {
        let b = |name: &str| self.b[name].ptr;
        let (x, t) = ([b("xq"), b("xs")], [b("tq"), b("ts")]);
        let ask = rows - 1;
        self.dense(&w.read, ask, x, N, b("t1"))?;
        self.run("spine_gate_q", ask * NARROW / 256, 256, 0, &[b("t1"), 2 * NARROW as u64, NARROW as u64, 1, t[0], t[1]])?;
        self.dense(&w.read_up, ask, t, NARROW, b("t2"))?;
        self.round(b("x"), b("t2"), w.read_scale, x, ask * N)?;
        self.dense(&self.core_head, ask, x, N, b("rows"))?;
        self.run("spine_guess", ask, 256, 256, &[b("rows"), self.core_embed.ptr, self.at("y3", N), w.sharp.to_bits() as u64])?;
        self.run("spine_norm_q_2", 2 * rows, 1024, 128, &[b("y3"), raw[0], w.norms[1].ptr, b("t2"), t[0], t[1], b("h"), w.norms[2].ptr, b("x"), x[0], x[1], rows as u64, second as u64, raw[1]])?;
        self.dense(&self.ask[0], rows, x, N, b("turned_q"))?;
        self.dense(&self.ask[1], rows, t, N, b("turned_k"))?;
        self.run("spine_tell", rows, 256, 0, &[b("turned_q"), b("turned_k"), b("t2"), second as u64])?;
        self.round(b("t2"), 0, 0.0, t, rows * NARROW)?;
        self.dense(&w.write, rows, t, NARROW, b("t2"))?;
        self.run("spine_write", rows, 256, 32, &[b("h"), b("t2"), w.write_scale.to_bits() as u64])
    }
}

/// For each of STATES the model's last three inputs and the rows, int8 and scales.
const TENS: [[&str; 2]; STATES.len()] = [["ten_q0", "ten_s0"], ["ten_q1", "ten_s1"]];
