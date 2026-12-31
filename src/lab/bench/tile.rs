//! Many tokens through a matrix on the tensor cores: checked against the CPU on the first, a middle and the last token.

use anyhow::{Result, ensure};
use half::f16;

use crate::engine::gpu::Gpu;
use crate::model::*;
use crate::model::gguf::Tensor;
use crate::model::pack::{planes, quantize_q6, split_q8, through_q6};
use crate::model::quant::Type;
use crate::model::reference::Reference;

/// Bytes of shared memory (kernels/tile.rs).
const SHARED: usize = 2 * (192 + 128) * 144;

pub fn run(gpu: &Gpu, m: &Model, ptx: &str) -> Result<()> {
    let module = gpu.module(ptx, Some(168))?;
    let r = Reference::new(m);
    let t = |l: usize, n: &str| m.layer(l, &format!("{n}.weight"));
    // a tensor, how many matrices it is, tokens for each, and whether to pack as 6-bit mixer planes
    let cases = [
        (t(0, "attn_qkv_gate")?, 1, 1536, false),
        (t(0, "attn_qkv_gate")?, 1, 1536, true),
        (t(0, "attn_qkv_gate")?, 1, 200, false),
        (t(0, "attn_qkv_gate")?, 1, 200, true),
        (t(0, "ssm_out")?, 1, 1536, false),
        (t(0, "ssm_out")?, 1, 1536, true),
        (t(0, "ffn_gate_exps")?, NEXP, 48, false),
        (t(30, "ffn_gate_exps")?, NEXP, 48, false),
        (t(0, "ffn_down_exps")?, NEXP, 48, false),
        (t(30, "ffn_down_exps")?, NEXP, 48, false),
        (t(30, "ffn_down_exps")?, NEXP, 13, false),
    ];
    for (w, matrices, tokens, six) in cases {
        run_one(gpu, m, &module, &r, w, [matrices, tokens], six)?;
    }
    Ok(())
}

fn run_one(gpu: &Gpu, m: &Model, module: &crate::engine::gpu::Module, r: &Reference, w: &Tensor, [matrices, tokens]: [usize; 2], six: bool) -> Result<()> {
    let (width, rows) = (w.ne[0], w.rows() / matrices);
    let data = m.gguf.data(w);
    let mut q6_ref: Option<Vec<f32>> = None;
    let (name, buffers) = if six {
        use rayon::prelude::*;
        let mut v = vec![0f32; width * w.rows()];
        v.par_chunks_exact_mut(width).enumerate().for_each(|(row, dst)| m.gguf.row(w, row, dst));
        let [low, high, scales] = quantize_q6(&v);
        through_q6(&mut v);
        q6_ref = Some(v);
        ("tile_six".to_string(), [gpu.upload(&low)?, gpu.upload(&high)?, gpu.upload(&scales)?, gpu.zeros(4)?])
    } else if w.ty == Type::Q8_0 {
        let [q, s] = split_q8(data);
        ("tile_8".to_string(), [gpu.upload(&q)?, gpu.zeros(4)?, gpu.upload(&s)?, gpu.zeros(4)?])
    } else {
        let p = planes(w.ty, data)?;
        (format!("tile_{}", p.bits), [gpu.upload(&p.low)?, gpu.upload(&p.high)?, gpu.upload(&p.scale)?, gpu.upload(&p.top)?])
    };
    let all = matrices * tokens;
    // the inputs, any numbers; the experts read them in another order
    let x: Vec<f32> = (0..1536 * width).map(|i| ((i * 7919 % 10007) as f32 / 5003.0 - 1.0) * (1.0 + (i % 13) as f32 / 4.0)).collect();
    let halves: Vec<u16> = x.iter().map(|v| f16::from_f32(*v).to_bits()).collect();
    let index: Vec<u32> = (0..all).map(|i| (if matrices > 1 { i * 577 % 1536 } else { i }) as u32).collect();
    let tasks: Vec<u32> = (0..matrices)
        .flat_map(|e| (0..tokens).step_by(192).flat_map(move |f| [e as u32, (e * tokens + f) as u32, (tokens - f).min(192) as u32]))
        .collect();
    let blocks = tasks.len() / 3 * rows / 128;
    let (gx, gi, gt, y) = (gpu.upload(&halves)?, gpu.upload(&index)?, gpu.upload(&tasks)?, gpu.zeros(all * rows * 4)?);
    let kernel = module.kernel(&name)?;
    let b = |i: usize| buffers[i].ptr;
    let args = [b(0), b(1), b(2), b(3), width as u64, rows as u64, gt.ptr, gi.ptr, gx.ptr, width as u64, y.ptr];
    // SAFETY: tile.rs's parameters
    let run = || unsafe { kernel.launch(blocks, (384, 1), SHARED, &args) };
    run()?;
    let mut time = f32::INFINITY;
    for _ in 0..5 {
        time = time.min(gpu.time(run)?);
    }
    let y = y.read_f32(all * rows)?;
    let mut worst = 0f32;
    for e in [0, matrices / 2, matrices - 1] {
        for k in [0, tokens / 2, tokens - 1] {
            let at = e * tokens + k;
            let from = index[at] as usize * width;
            let want: Vec<f32> = match &q6_ref {
                Some(v) => v[e * rows * width..][..rows * width]
                    .chunks_exact(width)
                    .map(|row| row.iter().zip(&x[from..from + width]).map(|(a, b)| a * b).sum())
                    .collect(),
                None => r.matvec_rows(w, e * rows, rows, &x[from..from + width]),
            };
            let got = &y[at * rows..][..rows];
            let (mut off, mut size) = (0.0, 0.0);
            for (a, b) in got.iter().zip(&want) {
                off += (a - b).powi(2);
                size += b * b;
            }
            let error = (off / size).sqrt();
            worst = if error.is_nan() { f32::INFINITY } else { worst.max(error) };
        }
    }
    let macs = all as f64 * rows as f64 * width as f64;
    println!(
        "{:<28} {:>4} x {tokens:<5} {:>8.0} us  {:>5.1} T/s  error {worst:.1e}",
        format!("{} {}", w.name.trim_end_matches(".weight"), if six { "Q6".to_string() } else { format!("{:?}", w.ty) }), matrices, time * 1e3, macs / time as f64 / 1e9
    );
    ensure!(worst < 3e-3, "the tensor cores disagree with the CPU");
    Ok(())
}
