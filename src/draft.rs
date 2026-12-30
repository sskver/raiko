//! The drafter on the GPU (kernels/draft.rs). Its matrices become Q8, except for the first.

use std::sync::LazyLock;

use anyhow::Result;

use crate::dflash::*;
use crate::engine::{Engine, PTX, Part};
use crate::gpu::{Buffer, Gpu, Kernel};
use crate::model::{Model, N};
use crate::shape::{DRAFT_FF as HIDDEN, DRAFT_KEYS as KEYS, DRAFT_SHARES as SHARES, DRAFT_WINDOW as RING, MAXT, WIDE};
use crate::pack::quantize_q8;
use crate::sample::{Draft, Sampler};

const DYNAMIC: usize = 4 * GROUPS;
const KV_ROWS: usize = 2 * KV_HEADS * HD;
const QKV_ROWS: usize = N + KV_ROWS;

/// A convolution and the norm before it.
struct Conv {
    dynamic: [Buffer; 2],
    base: Buffer,
}
struct Layer {
    attention: Conv,
    mlp: Conv,
    qkv: [Buffer; 2],
    output: [Buffer; 2],
    gate_up: [Buffer; 2],
    down: [Buffer; 2],
    q_norm: Buffer,
    k_norm: Buffer,
    mlp_norm: Buffer,
    /// of the next layer, or the last of all
    next_norm: Buffer,
}

struct Kernels {
    /// by number of tokens
    dense: Vec<Kernel>,
    down: Kernel,
    fuse: Kernel,
    norm: Kernel,
    conv: Kernel,
    add: Kernel,
    gate: Kernel,
    remember: Kernel,
    attend: Kernel,
    gather: Kernel,
}

struct Work {
    rope: Buffer,
    h: Buffer,
    x: Buffer,
    xq: Buffer,
    xs: Buffer,
    dynamic: Buffer,
    rows: Buffer,
    y: Buffer,
    part: Buffer,
    sums: Buffer,
    hidden: Buffer,
}

pub struct Drafter<'a> {
    file: &'a DraftModel,
    m: &'a Model,
    /// the embeddings of the tokens to come: all the same
    /// the embedding of the mask for all rows but the first
    mask: Buffer,
    k: Kernels,
    w: Work,
    layers: Vec<Layer>,
    fuse: Buffer,
    fuse_norm: Buffer,
    first_norm: Buffer,
    /// the key and value rows of all layers, and all their key norms
    kv: [Buffer; 2],
    k_norms: Buffer,
    select: [Buffer; 2],
    keys: Buffer,
    values: Buffer,
    /// real tokens it knows
    len: usize,
}

/// Cosines, then sines, of each position from `first` on.
fn rope(first: usize, rows: usize) -> Vec<f32> {
    static TURNS: LazyLock<[f64; HD / 2]> = LazyLock::new(|| std::array::from_fn(|i| (THETA as f64).powf(-2.0 * i as f64 / HD as f64)));
    let turns = &*TURNS;
    let angle = |p: usize, i: usize| p as f64 * turns[i];
    let row = |p: usize| (0..HD / 2).map(move |i| angle(p, i).cos() as f32).chain((0..HD / 2).map(move |i| angle(p, i).sin() as f32));
    (first..first + rows).flat_map(row).collect()
}

impl<'a> Drafter<'a> {
    pub fn new(gpu: &Gpu, file: &'a DraftModel, m: &'a Model) -> Result<Self> {
        let q8 = |names: &[String]| -> Result<[Buffer; 2]> {
            let (mut q, mut s) = (vec![], vec![]);
            for name in names {
                let [a, b] = quantize_q8(&file.floats(name)?);
                q.extend(a);
                s.extend(b);
            }
            Ok([gpu.upload(&q)?, gpu.upload(&s)?])
        };
        let up = |name: &str| gpu.upload(&file.floats(name)?);
        let layer = |l: usize| -> Result<Layer> {
            let w = |name: &str| format!("layers.{l}.{name}.weight");
            let conv = |name: &str| -> Result<Conv> {
                Ok(Conv { dynamic: q8(&[w(&format!("{name}.kernel_projection"))])?, base: up(&format!("layers.{l}.{name}.base_kernel"))? })
            };
            Ok(Layer {
                attention: conv("attention_conv")?,
                mlp: conv("mlp_conv")?,
                qkv: q8(&["q_proj", "k_proj", "v_proj"].map(|n| w(&format!("self_attn.{n}"))))?,
                output: q8(&[w("self_attn.o_proj")])?,
                gate_up: q8(&["mlp.gate_proj", "mlp.up_proj"].map(w))?,
                down: q8(&[w("mlp.down_proj")])?,
                q_norm: up(&w("self_attn.q_norm"))?,
                k_norm: up(&w("self_attn.k_norm"))?,
                mlp_norm: up(&w("post_attention_layernorm"))?,
                next_norm: up(&if l + 1 < LAYERS { format!("layers.{}.input_layernorm.weight", l + 1) } else { "norm.weight".into() })?,
            })
        };
        let attention = |part: &str| (0..LAYERS).map(|l| format!("layers.{l}.self_attn.{part}.weight")).collect::<Vec<_>>();
        let (k, v) = (attention("k_proj"), attention("v_proj"));
        let kv: Vec<String> = k.into_iter().zip(v).flat_map(|(k, v)| [k, v]).collect();
        let k_norms = attention("k_norm").iter().map(|n| file.floats(n)).collect::<Result<Vec<_>>>()?.concat();

        let module = gpu.module(PTX, Some(128))?;
        let kernel = |name: &str| module.kernel(name);
        let k = Kernels {
            dense: (1..=MAXT).map(|t| kernel(&format!("dense_2048_{t}"))).collect::<Result<_>>()?,
            down: kernel("dense_6144_8")?,
            fuse: kernel("draft_fuse")?,
            norm: kernel("draft_norm")?,
            conv: kernel("draft_conv")?,
            add: kernel("draft_add")?,
            gate: kernel("draft_gate")?,
            remember: kernel("draft_remember")?,
            attend: kernel("draft_attend")?,
            gather: kernel("draft_gather")?,
        };
        let floats = |n: usize| gpu.zeros(n * 4);
        let w = Work {
            rope: floats(BLOCK * HD)?,
            h: floats(BLOCK * N)?,
            x: floats(BLOCK * N)?,
            xq: gpu.zeros(BLOCK * HIDDEN)?,
            xs: floats(BLOCK * HIDDEN / 32)?,
            dynamic: floats(BLOCK * DYNAMIC)?,
            rows: floats(BLOCK * 2 * HIDDEN)?,
            y: floats(BLOCK * N)?,
            part: floats(BLOCK * HEADS * SHARES * HD)?,
            sums: floats(BLOCK * HEADS * SHARES * 2)?,
            hidden: floats(BLOCK * RANK)?,
        };
        let mut mask = vec![0.0; N];
        m.gguf.row(m.gguf.tensor("token_embd.weight")?, MASK, &mut mask);
        let cache = || gpu.zeros(LAYERS * (RING + BLOCK) * KV_HEADS * HD * 2);
        Ok(Self {
            file,
            m,
            mask: gpu.upload(&mask.repeat(BLOCK - 1))?,
            k,
            w,
            layers: (0..LAYERS).map(layer).collect::<Result<_>>()?,
            fuse: gpu.upload(file.raw("fc.weight")?)?,
            fuse_norm: up("hidden_norm.weight")?,
            first_norm: up("layers.0.input_layernorm.weight")?,
            kv: q8(&kv)?,
            k_norms: gpu.upload(&k_norms)?,
            select: q8(&["candidate_selector.hidden_projection.weight".into()])?,
            keys: cache()?,
            values: cache()?,
            len: 0,
        })
    }

    /// `t` rows of x through a matrix.
    fn dense(&self, w: &[Buffer; 2], t: usize, y: &Buffer, rows: usize) -> Result<()> {
        let args = [w[0].ptr, w[1].ptr, self.w.xq.ptr, self.w.xs.ptr, y.ptr, rows as u64];
        // SAFETY: dense.rs's parameters
        unsafe { self.k.dense[t - 1].launch((rows / 16).min(480), (256, 1), t * N * 9 / 8, &args) }
    }

    /// Takes the first `n` tokens of the engine's last pass.
    pub fn context(&mut self, e: &Engine, n: usize) -> Result<()> {
        (0..n).step_by(MAXT).try_for_each(|i| self.learn(e.taps_buffer().ptr + (i * N * 4) as u64, MAXT.min(n - i), WIDE))
    }
    /// The same for the engine's last long pass. `after`: tokens that will follow before the next draft; what those push
    /// out of the window is left out.
    pub fn context_long(&mut self, e: &Engine, n: usize, after: usize) -> Result<()> {
        let first = (n + after).saturating_sub(RING).min(n);
        self.len += first;
        for i in (first..n).step_by(MAXT) {
            self.learn(e.long.1.taps.ptr + (i * N * 4) as u64, MAXT.min(n - i), e.long.1.most)?;
        }
        Ok(())
    }
    fn learn(&mut self, taps: u64, n: usize, stride: usize) -> Result<()> {
        let w = &self.w;
        w.rope.write(0, &rope(self.len, n))?;
        // SAFETY: draft.rs's parameters
        unsafe {
            self.k.fuse.launch(N / 8, (256, 1), 0, &[self.fuse.ptr, taps, w.y.ptr, n as u64, stride as u64])?;
            self.k.norm.launch(n, (1024, 1), 128, &[&w.y, &self.fuse_norm, &w.x, &w.xq, &w.xs].map(|b| b.ptr))?;
            let rows = LAYERS * KV_ROWS;
            self.dense(&self.kv, n, &w.rows, rows)?;
            let args = [w.rows.ptr, rows as u64, self.k_norms.ptr, w.rope.ptr, self.keys.ptr, self.values.ptr, LAYERS as u64, 0, self.len as u64, RING as u64];
            self.k.remember.launch(n * LAYERS, (128, 1), 0, &args)?;
        }
        self.len += n;
        Ok(())
    }

    /// Real tokens it knows.
    pub fn len(&self) -> usize {
        self.len
    }
    /// All that the tokens before leave behind.
    pub fn state(&self) -> [Part<'_>; 2] {
        [&self.keys, &self.values].map(|b| Part { buffer: b, at: 0, bytes: b.bytes })
    }
    /// Says that the buffers now hold what `len` tokens left behind.
    pub fn go_to(&mut self, len: usize) {
        self.len = len;
    }

    /// Forgets all tokens.
    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Seven tokens for after `anchor`, the last real one.
    pub fn draft(&self, e: &Engine, anchor: usize, sampler: &mut Sampler, likeliest: bool, told: &[usize]) -> Result<Vec<Draft>> {
        let (k, w) = (&self.k, &self.w);
        let embed = self.m.gguf.tensor("token_embd.weight")?;
        let mut h = vec![0.0; N];
        self.m.gguf.row(embed, anchor, &mut h);
        w.h.write(0, &h)?;
        w.h.copy(N * 4, &self.mask, self.mask.bytes)?;
        w.rope.write(0, &rope(self.len, BLOCK))?;
        let shares = self.len.min(RING).div_ceil(KEYS) + 1;
        let ptr = |b: &[&Buffer]| b.iter().map(|b| b.ptr).collect::<Vec<_>>();
        // SAFETY: the parameters of draft.rs and dense.rs
        unsafe {
            k.norm.launch(BLOCK, (1024, 1), 128, &ptr(&[&w.h, &self.first_norm, &w.x, &w.xq, &w.xs]))?;
            for (l, layer) in self.layers.iter().enumerate() {
                let conv = |c: &Conv| {
                    self.dense(&c.dynamic, BLOCK, &w.dynamic, DYNAMIC)?;
                    k.conv.launch(BLOCK * 8, (256, 1), 0, &ptr(&[&w.x, &w.dynamic, &c.base, &w.xq, &w.xs]))
                };
                let add = |c: &Conv, norm: &Buffer| k.add.launch(BLOCK, (1024, 1), 128, &ptr(&[&w.y, &w.dynamic, &c.base, &w.h, norm, &w.x, &w.xq, &w.xs]));

                conv(&layer.attention)?;
                self.dense(&layer.qkv, BLOCK, &w.rows, QKV_ROWS)?;
                let at = (l * (RING + BLOCK) * KV_HEADS * HD * 2) as u64;
                let (keys, values, stride) = (self.keys.ptr + at, self.values.ptr + at, QKV_ROWS as u64);
                let args = [w.rows.ptr + N as u64 * 4, stride, layer.k_norm.ptr, w.rope.ptr, keys, values, 1, RING as u64, 0, BLOCK as u64];
                k.remember.launch(BLOCK, (128, 1), 0, &args)?;
                let args = [w.rows.ptr, stride, layer.q_norm.ptr, w.rope.ptr, keys, values, w.part.ptr, w.sums.ptr, shares as u64, self.len as u64];
                k.attend.launch(BLOCK * KV_HEADS * shares, (256, 1), 0, &args)?;
                k.gather.launch(BLOCK * HEADS / 2, (256, 1), 0, &[w.part.ptr, w.sums.ptr, w.xq.ptr, w.xs.ptr, shares as u64])?;
                self.dense(&layer.output, BLOCK, &w.y, N)?;
                add(&layer.attention, &layer.mlp_norm)?;

                conv(&layer.mlp)?;
                self.dense(&layer.gate_up, BLOCK, &w.rows, 2 * HIDDEN)?;
                k.gate.launch(BLOCK * HIDDEN / 256, (256, 1), 0, &ptr(&[&w.rows, &w.xq, &w.xs]))?;
                let args = [layer.down[0].ptr, layer.down[1].ptr, w.xq.ptr, w.xs.ptr, w.y.ptr, N as u64];
                k.down.launch(N / 8, (256, 1), BLOCK * HIDDEN * 9 / 8, &args)?;
                add(&layer.mlp, &layer.next_norm)?;
            }
            // the last real token's row is done
            let (t, xq, xs) = (BLOCK - 1, w.xq.ptr + N as u64, w.xs.ptr + N as u64 / 8);
            let args = [self.select[0].ptr, self.select[1].ptr, xq, xs, w.hidden.ptr, RANK as u64];
            k.dense[t - 1].launch(RANK / 16, (256, 1), t * N * 9 / 8, &args)?;
            e.head(xq, xs, t)?;
        }
        let best = e.top(BLOCK - 1, PICKS)?;
        self.file.select(&w.hidden.read_f32((BLOCK - 1) * RANK)?, &best, anchor, sampler, likeliest, told)
    }
}
