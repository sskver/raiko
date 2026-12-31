//! `raiko lab -k books`: how fast can the V100 unpack and multiply the formats of Qwen3.8-Flash-Next's experts? Made-up weights in
//! llama.cpp's blocks are laid out for kernels/books.rs, and every result is compared with the CPU's decoder (src/model/quant.rs).

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::engine::gpu::Gpu;
use crate::model::grids::{GRID_2S, GRID_3S, GRID_3XXS, LEVELS_2S, LEVELS_3XXS};
use crate::model::quant::Type;

const WIDTH: usize = 2048;
/// 48 rows for each warp of 320 blocks: 252 million weights, far more than the L2 cache holds
const BLOCKS: usize = 320;
const ROWS: usize = BLOCKS * 8 * 48;
const NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// 256 weights as the kernel wants them: main, signs, more, d.
pub fn lay_out(ty: Type, s: &[u8], out: [&mut Vec<u8>; 4]) {
    let [main, signs, more, d] = out;
    match ty {
        // blocks of 32 weights, value i beside value i + 16: neighbours are to share a byte
        Type::Q4_0 | Type::IQ4_NL => {
            for b in s.chunks_exact(18) {
                let v: [u8; 32] = std::array::from_fn(|i| b[2 + i % 16] >> (i / 16 * 4) & 15);
                main.extend(v.chunks_exact(2).map(|v| v[0] | v[1] << 4));
                more.extend(&b[..2]);
            }
        }
        Type::Q2_0 => {
            for b in s.chunks_exact(18) {
                main.extend(&b[2..]);
                d.extend(&b[..2]);
            }
        }
        Type::IQ2_S => {
            main.extend(&s[2..34]);
            signs.extend(&s[34..66]);
            for i in 0..4 {
                more.extend([s[66 + i * 2], s[67 + i * 2], s[74 + i * 2], s[75 + i * 2]]);
            }
            d.extend(&s[..2]);
        }
        Type::IQ3_XXS => {
            main.extend(&s[2..66]);
            signs.extend(&s[66..98]);
            d.extend(&s[..2]);
        }
        Type::IQ3_S => {
            main.extend(&s[2..66]);
            signs.extend(&s[74..106]);
            more.extend(&s[66..74]);
            more.extend(&s[106..110]);
            d.extend(&s[..2]);
        }
        // like IQ4_NL, but for the scales: 6 bits each times one of 16, which f16 can hold to 1 in 2,048
        Type::IQ4_XS => {
            let d = half::f16::from_le_bytes([s[0], s[1]]).to_f32();
            for g in 0..8 {
                let scale = (s[4 + g / 2] >> (g % 2 * 4) & 15) as i32 | ((s[2 + g / 4] >> (g % 4 * 2) & 3) as i32) << 4;
                more.extend(half::f16::from_f32(d * (scale - 32) as f32).to_le_bytes());
                let v: [u8; 32] = std::array::from_fn(|i| s[8 + g * 16 + i % 16] >> (i / 16 * 4) & 15);
                main.extend(v.chunks_exact(2).map(|v| v[0] | v[1] << 4));
            }
        }
        _ => unreachable!("no kernel for {ty:?}"),
    }
}

/// The entries with a byte for each weight.
pub fn table(ty: Type) -> Vec<u32> {
    let word = |v: [u8; 4]| u32::from_le_bytes(v);
    match ty {
        Type::IQ2_S => GRID_2S.iter().flat_map(|e| [0, 8].map(|at| word(std::array::from_fn(|i| LEVELS_2S[(e >> (at + i * 2) & 3) as usize])))).collect(),
        Type::IQ3_XXS => GRID_3XXS.iter().map(|e| word(std::array::from_fn(|i| LEVELS_3XXS[(e >> (i * 3) & 7) as usize]))).collect(),
        Type::IQ3_S => GRID_3S.iter().map(|e| word(std::array::from_fn(|i| (2 * (e >> (i * 3) & 7) + 1) as u8))).collect(),
        Type::IQ4_NL | Type::IQ4_XS => (0..256).map(|b| word([NL[b & 15] as u8, NL[b >> 4] as u8, 0, 0])).collect(),
        _ => vec![0; 4],
    }
}

pub fn run(gpu: &Gpu, ptx: &str) -> Result<()> {
    let module = gpu.module(ptx, Some(168))?;
    let noise = |seed: u64| {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        }
    };
    let mut next = noise(7);
    let x: Vec<i8> = (0..4 * WIDTH).map(|_| (next() as i8).max(-127)).collect();
    let on_gpu = gpu.upload(&x)?;
    println!("{:.0} million weights, {BLOCKS} blocks. T/s: 10^12 products a second; GB/s: weights read. The best of 6", (ROWS * WIDTH) as f64 / 1e6);
    println!("{:<8} {:>6} {:>6} {:>30} {:>30} {:>30}", "", "bits", "GB", "1 token: ms, T/s, GB/s", "2 tokens", "4 tokens");
    for (ty, name) in [(Type::Q4_0, "plain"), (Type::IQ4_NL, "nl"), (Type::Q2_0, "q2"), (Type::IQ2_S, "2s"), (Type::IQ3_XXS, "3xxs"), (Type::IQ3_S, "3s")] {
        let bytes = ty.bytes(256)?;
        // scales of any size would hide small mistakes behind large rows: d is 1/64 to 1/32 everywhere
        let every = match ty {
            Type::Q4_0 | Type::IQ4_NL | Type::Q2_0 => 18,
            _ => bytes,
        };
        let parts: Vec<(Vec<u8>, [Vec<u8>; 4])> = (0..ROWS / 64)
            .into_par_iter()
            .map(|p| {
                let mut next = noise(p as u64 + 1);
                let mut raw: Vec<u8> = (0..64 * WIDTH / 256 * bytes).map(|_| next()).collect();
                raw.chunks_exact_mut(every).for_each(|b| b[1] = 0x24);
                let mut planes: [Vec<u8>; 4] = Default::default();
                raw.chunks_exact(bytes).for_each(|b| lay_out(ty, b, planes.each_mut()));
                (raw, planes)
            })
            .collect();
        let planes = (0..4)
            .map(|i| {
                let all: Vec<u8> = parts.iter().flat_map(|p| &p.1[i]).copied().collect();
                gpu.upload(if all.is_empty() { &[0; 16] } else { &all })
            })
            .collect::<Result<Vec<_>>>()?;
        let read: usize = parts.iter().map(|p| p.1.iter().map(Vec::len).sum::<usize>()).sum();
        ensure!(read == parts.iter().map(|p| p.0.len()).sum::<usize>(), "{ty:?}: laid out in {read} bytes, which is not what it takes");
        let table = gpu.upload(&table(ty))?;
        let mut line = format!("{name:<8} {:>6.2} {:>6.3}", bytes as f32 / 32.0, read as f32 / 1e9);
        for tokens in [1, 2, 4] {
            let y = gpu.zeros(ROWS * tokens * 4)?;
            let kernel = module.kernel(&format!("lab_books_{name}_{tokens}"))?;
            let args = [planes[0].ptr, planes[1].ptr, planes[2].ptr, planes[3].ptr, table.ptr, on_gpu.ptr, y.ptr, ROWS as u64];
            let mut ms = f32::INFINITY;
            for _ in 0..6 {
                // SAFETY: the kernel's parameters, and y has a value for each row and token
                ms = ms.min(gpu.time(|| unsafe { kernel.launch(BLOCKS, (256, 1), 4 * WIDTH + 4 * WIDTH / 4 + 8192, &args) })?);
            }
            let y = y.read_f32(ROWS * tokens)?;
            // all rows of every 16th part
            let wrong: usize = parts
                .par_iter()
                .enumerate()
                .filter(|(p, _)| p % 16 == 0)
                .map(|(p, (raw, _))| {
                    let mut w = vec![0.0; 64 * WIDTH];
                    ty.decode(raw, &mut w);
                    let mut wrong = 0;
                    for (r, w) in w.chunks_exact(WIDTH).enumerate() {
                        for (k, x) in x.chunks_exact(WIDTH).take(tokens).enumerate() {
                            let (mut want, mut size) = (0f64, 0f64);
                            for (w, x) in w.iter().zip(x) {
                                want += *w as f64 * *x as f64;
                                size += (*w as f64 * *x as f64).abs();
                            }
                            wrong += ((y[(p * 64 + r) * tokens + k] as f64 - want).abs() > 1e-6 * size) as usize;
                        }
                    }
                    wrong
                })
                .sum();
            ensure!(wrong == 0, "{ty:?}, {tokens} tokens: {wrong} rows are not the CPU's");
            let s = ms as f64 / 1e3;
            line += &format!("{:>15.3} {:>6.2} {:>7.0}", ms, (ROWS * WIDTH * tokens) as f64 / s / 1e12, read as f64 / s / 1e9);
        }
        println!("{line}");
    }
    println!("all rows that were compared are the CPU's");
    Ok(())
}
