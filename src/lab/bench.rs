//! Times the kernels on real matrices of the model, and checks every result.

mod experts;
mod mix;
mod tile;

use anyhow::{Result, ensure};
use half::f16;

use crate::engine::PTX;
use crate::engine::gpu::{Buffer, Gpu, Kernel, Module};
use crate::model::Model;
use crate::model::gguf::Tensor;
use crate::model::pack::split_q8;
use crate::model::quant::Type;

const MAXT: usize = 4;

/// The inputs both ways: int8 plane and f32 scales (raiko), and ggml's q8_1 blocks (Strata).
struct Inputs {
    q: Vec<i8>,
    d: Vec<f32>,
    blocks: Vec<u8>,
}

fn inputs(n: usize) -> Inputs {
    // xorshift: the same numbers every run
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1 << 23) as f32 - 1.0
    };
    let mut x = Inputs { q: vec![], d: vec![], blocks: vec![] };
    for _ in 0..n * MAXT / 32 {
        let v: [f32; 32] = std::array::from_fn(|_| next());
        // rounded to f16, as q8_1 stores it, so that every kernel is given the same input
        let d = f16::from_f32(v.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0);
        let q = v.map(|v| (v / d.to_f32()).round().clamp(-127.0, 127.0) as i8);
        x.d.push(d.to_f32());
        x.q.extend(q);
        x.blocks.extend(d.to_le_bytes().into_iter().chain([0, 0]));
        x.blocks.extend(q.map(|q| q as u8));
    }
    x
}

fn expected(data: &[u8], width: usize, x: &Inputs) -> Vec<f32> {
    use rayon::prelude::*;
    let nb = width / 32;
    let row = |(t, row): (usize, &[u8])| -> f32 {
        let block = |(b, w): (usize, &[u8])| {
            let q = &x.q[(t * nb + b) * 32..][..32];
            let sum: i32 = w[2..].iter().zip(q).map(|(w, q)| (*w as i8) as i32 * *q as i32).sum();
            f16::from_le_bytes([w[0], w[1]]).to_f64() * x.d[t * nb + b] as f64 * sum as f64
        };
        row.chunks_exact(34).enumerate().map(block).sum::<f64>() as f32
    };
    (0..MAXT).flat_map(|t| data.par_chunks_exact(nb * 34).map(move |r| (t, r)).map(row).collect::<Vec<_>>()).collect()
}

struct Bench<'a> {
    gpu: &'a Gpu,
    want: Vec<f32>,
    rows: usize,
    bytes: usize,
    out: Buffer,
}

impl Bench<'_> {
    /// Median time of one launch, in microseconds. `run(i)` launches on copy i of the matrix, so that no run finds
    /// the weights in the cache.
    fn measure(&self, t: usize, copies: usize, run: impl Fn(usize) -> Result<()>) -> Result<f32> {
        self.gpu.sync()?;
        run(0)?;
        self.gpu.sync()?;
        let got = self.out.read_f32(t * self.rows)?;
        let rms = (self.want.iter().map(|v| (v * v) as f64).sum::<f64>() / self.want.len() as f64).sqrt() as f32;
        let err = got.iter().zip(&self.want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / rms;
        ensure!(err < 1e-5, "wrong result: off by {err:.1e} of the rms");
        let n = copies.max(16);
        let mut times = vec![];
        for _ in 0..15 {
            times.push(self.gpu.time(|| (0..n).try_for_each(|i| run(i % copies)))? * 1000.0 / n as f32);
        }
        times.sort_by(f32::total_cmp);
        Ok(times[times.len() / 2])
    }

    fn report(&self, name: &str, k: &Kernel, times: &[f32], note: &str) -> Result<()> {
        let (regs, stack) = k.cost()?;
        print!("  {name:<8}");
        for us in times {
            print!("{us:8.1} us {:4.0} GB/s", self.bytes as f32 / us / 1000.0);
        }
        println!("   {regs} regs{}{note}", if stack > 0 { format!(", {stack} B STACK") } else { String::new() });
        Ok(())
    }
}

pub fn run(m: &Model, index: i32, only: Option<&str>, other: Option<&str>) -> Result<()> {
    let gpu = Gpu::open(index)?;
    println!("{}", gpu.name()?);
    let ours = gpu.module(PTX, None)?;
    let other = other.map(|p| gpu.module(&std::fs::read_to_string(p)?, None)).transpose()?;
    if only.is_none_or(|o| o == "dense") {
        println!("dense: one launch for 1 to {MAXT} inputs, and weight bytes read a second");
        for name in ["blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.0.hc_ffn_down_inject.weight", "blk.0.hc_ffn_up.weight"] {
            dense(&gpu, m, m.gguf.tensor(name)?, &ours, other.as_ref())?;
        }
    }
    if only.is_none_or(|o| o == "mix") {
        mix::run(&gpu, m, &gpu.module(PTX, Some(64))?, other.as_ref())?;
    }
    if only.is_none_or(|o| o == "tile") {
        tile::run(&gpu, m, PTX)?;
    }
    if only.is_none_or(|o| o == "experts") {
        experts::run(&gpu, &experts::prepare(&gpu, m)?, &gpu.module(PTX, Some(128))?)?;
    }
    Ok(())
}

fn dense(gpu: &Gpu, m: &Model, t: &Tensor, ours: &Module, other: Option<&Module>) -> Result<()> {
    ensure!(t.ty == Type::Q8_0, "{} is {:?}, not Q8_0", t.name, t.ty);
    let (width, rows, data) = (t.ne[0], t.rows(), m.gguf.data(t));
    println!("{} {width} -> {rows}", t.name);
    let x = inputs(width);
    let copies = (64 << 20) / t.bytes + 1;
    let b = Bench { gpu, want: expected(data, width, &x), rows, bytes: t.bytes, out: gpu.alloc(MAXT * rows * 4)? };
    let (xq, xd, xb) = (gpu.upload(&x.q)?, gpu.upload(&x.d)?, gpu.upload(&x.blocks)?);

    {
        let [q, d] = split_q8(data);
        let mats = (0..copies).map(|_| Ok((gpu.upload(&q)?, gpu.upload(&d)?))).collect::<Result<Vec<_>>>()?;
        for (label, module) in [("rust", Some(ours)), ("c++", other)] {
            let Some(module) = module else { continue };
            let (mut best, mut grids) = (vec![], vec![]);
            let mut last = None;
            for t in 1..=MAXT {
                let k = module.kernel(&format!("dense_{width}_{t}"))?;
                let shared = t * width + t * width / 32 * 4;
                let mut top = (f32::MAX, 0);
                for grid in [80, 160, 240, 320, 480, 640] {
                    if grid * 8 > rows.next_multiple_of(8) && grid > 80 {
                        continue;
                    }
                    let us = b.measure(t, copies, |i| {
                        let args = [mats[i].0.ptr, mats[i].1.ptr, xq.ptr, xd.ptr, b.out.ptr, rows as u64];
                        // SAFETY: dense.rs's parameters; the buffers hold width x rows weights, MAXT inputs and outputs
                        unsafe { k.launch(grid, (256, 1), shared, &args) }
                    })?;
                    if us < top.0 {
                        top = (us, grid);
                    }
                }
                best.push(top.0);
                grids.push(top.1);
                last = Some(k);
            }
            if let Some(k) = last {
                b.report(label, &k, &best, &format!(", {grids:?} blocks"))?;
            }
        }
    }
    if let Some(module) = other {
        let mats = (0..copies).map(|_| gpu.upload(data)).collect::<Result<Vec<_>>>()?;
        let mut times = vec![];
        let mut last = None;
        for t in 1..=MAXT {
            let k = module.kernel(&format!("strata_{t}"))?;
            times.push(b.measure(t, copies, |i| {
                let args = [mats[i].ptr, xb.ptr, b.out.ptr, width as u64, rows as u64];
                // SAFETY: native_mmvq_multi_kernel's parameters, on ggml's own blocks
                unsafe { k.launch(rows.div_ceil(2), (32, 4), 0, &args) }
            })?);
            last = Some(k);
        }
        if let Some(k) = last {
            b.report("strata", &k, &times, "")?;
        }
    }
    Ok(())
}
