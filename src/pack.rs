//! Rearranges weights for the kernels. Only the places of the bits change, never a value.

use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::quant::Type;

/// Q8_0 blocks as two planes: the int8 values, and the f16 scales.
pub fn split_q8(data: &[u8]) -> [Vec<u8>; 2] {
    let blocks = data.len() / 34;
    let (mut q, mut s) = (vec![0; blocks * 32], vec![0; blocks * 2]);
    for ((b, q), s) in data.chunks_exact(34).zip(q.chunks_exact_mut(32)).zip(s.chunks_exact_mut(2)) {
        s.copy_from_slice(&b[..2]);
        q.copy_from_slice(&b[2..]);
    }
    [q, s]
}

/// Floats as Q8_0, in the same two parts.
pub fn quantize_q8(v: &[f32]) -> [Vec<u8>; 2] {
    let (mut q, mut s) = (vec![0; v.len()], vec![0; v.len() / 16]);
    v.par_chunks_exact(32).zip(q.par_chunks_exact_mut(32)).zip(s.par_chunks_exact_mut(2)).for_each(|((v, q), s)| {
        let scale = half::f16::from_f32(v.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0);
        s.copy_from_slice(&scale.to_le_bytes());
        let r = if scale.to_f32() > 0.0 { 1.0 / scale.to_f32() } else { 0.0 };
        q.iter_mut().zip(v).for_each(|(q, v)| *q = (v * r).round().clamp(-127.0, 127.0) as i8 as u8);
    });
    [q, s]
}

/// The planes kernels/experts.rs describes.
pub struct Planes {
    pub bits: usize,
    pub low: Vec<u8>,
    pub high: Vec<u8>,
    pub scale: Vec<u8>,
    pub top: Vec<u8>,
}

/// Repacks Q4_K, Q5_K or Q6_K blocks.
pub fn planes(ty: Type, data: &[u8]) -> Result<Planes> {
    let bits = match ty {
        Type::Q4_K => 4,
        Type::Q5_K => 5,
        Type::Q6_K => 6,
        _ => bail!("no expert kernel for {ty:?}"),
    };
    let size = ty.bytes(256)?;
    let blocks = data.len() / size;
    // bytes a block; Q4 has no high plane, but the kernel has its parameter
    let high = [1, 32, 64][bits - 4];
    let mut p = Planes { bits, low: vec![0; blocks * 128], high: vec![0; blocks * high], scale: vec![0; blocks * 16], top: vec![0; blocks * 4] };
    const MANY: usize = 1024;
    data.par_chunks(size * MANY)
        .zip(p.low.par_chunks_mut(128 * MANY))
        .zip(p.high.par_chunks_mut(high * MANY))
        .zip(p.scale.par_chunks_mut(16 * MANY).zip(p.top.par_chunks_mut(4 * MANY)))
        .for_each(|(((data, low), highs), (scale, top))| {
            for (b, s) in data.chunks_exact(size).enumerate() {
                if bits == 6 {
                    scale[b * 16..][..16].copy_from_slice(&s[192..208]);
                    top[b * 4..][..2].copy_from_slice(&s[208..210]);
                } else {
                    let (scales, mins) = crate::quant::scales_k(&s[4..16]);
                    for g in 0..8 {
                        scale[b * 16 + g * 2] = scales[g];
                        scale[b * 16 + g * 2 + 1] = mins[g];
                    }
                    top[b * 4..][..4].copy_from_slice(&s[..4]);
                }
                for g in 0..8 {
                    // the group's low 4 bits, and those above
                    let (half, quarter) = (g / 4, g % 4);
                    let (from, shift) = match bits {
                        6 => (half * 64 + quarter % 2 * 32, quarter / 2 * 4),
                        _ => (size - 128 + g / 2 * 32, g % 2 * 4),
                    };
                    let v: [u8; 32] = std::array::from_fn(|i| s[from + i] >> shift & 15);
                    for i in 0..16 {
                        low[b * 128 + g * 16 + i] = v[i] | v[i + 16] << 4;
                    }
                    let above: [u8; 32] = match bits {
                        5 => std::array::from_fn(|i| s[16 + i] >> g & 1),
                        6 => std::array::from_fn(|i| s[128 + half * 32 + i] >> (quarter * 2) & 3),
                        _ => continue,
                    };
                    // word i of a group is values 4i .. 4i + 4, byte j of it value 4i + j
                    let mut h = [0u8; 8];
                    for (n, v) in above.iter().enumerate() {
                        let (i, j) = (n / 4, n % 4);
                        match bits {
                            5 => h[j] |= v << i,
                            _ => h[i / 4 * 4 + j] |= v << (i % 4 * 2),
                        }
                    }
                    highs[b * high + g * high / 8..][..high / 8].copy_from_slice(&h[..high / 8]);
                }
            }
        });
    Ok(p)
}

/// f32 values that are all bf16 ones, as bf16.
pub fn to_bf16(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() / 2);
    for v in data.chunks_exact(4) {
        if v[0] != 0 || v[1] != 0 {
            bail!("the router's weights need more than 16 bits");
        }
        out.extend(&v[2..]);
    }
    Ok(out)
}
