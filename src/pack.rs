//! Rearranges weights for the kernels. Only the places of the bits change, never a value.

use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::quant::Type;

/// Q8_0 blocks as two planes: the int8 values, and the f16 scales.
pub fn split_q8(data: &[u8]) -> [Vec<u8>; 2] {
    let blocks = data.chunks_exact(34);
    [blocks.clone().flat_map(|b| &b[2..]).copied().collect(), blocks.flat_map(|b| &b[..2]).copied().collect()]
}

/// The planes kernels/experts.rs describes.
#[derive(Default)]
pub struct Planes {
    pub bits: usize,
    pub low: Vec<u8>,
    pub high: Vec<u8>,
    pub scale: Vec<u8>,
    pub top: Vec<u8>,
}

/// The parts of a 256-value block: its 32-value groups' bits, their two scale bytes, and the block's f16 pair.
struct Block {
    q: [u8; 256],
    scale: [[u8; 2]; 8],
    top: [u8; 4],
}

fn read(ty: Type, s: &[u8]) -> Block {
    let mut b = Block { q: [0; 256], scale: [[0; 2]; 8], top: [0; 4] };
    if ty == Type::Q6_K {
        for (i, q) in b.q.iter_mut().enumerate() {
            let (g, i) = (i / 128, i % 128);
            let low = s[g * 64 + i % 64] >> (i / 64 * 4) & 15;
            *q = low | (s[128 + g * 32 + i % 32] >> (i / 32 * 2) & 3) << 4;
        }
        for (g, d) in b.scale.iter_mut().enumerate() {
            *d = [s[192 + g * 2], s[193 + g * 2]];
        }
        b.top[..2].copy_from_slice(&s[208..210]);
        return b;
    }
    let low = &s[s.len() - 128..];
    let (scales, mins) = crate::quant::scales_k(&s[4..16]);
    for (i, q) in b.q.iter_mut().enumerate() {
        let (g, i) = (i / 32, i % 32);
        *q = low[g / 2 * 32 + i] >> (g % 2 * 4) & 15;
        if ty == Type::Q5_K {
            *q |= (s[16 + i] >> g & 1) << 4;
        }
    }
    for (g, d) in b.scale.iter_mut().enumerate() {
        *d = [scales[g], mins[g]];
    }
    b.top.copy_from_slice(&s[..4]);
    b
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
    let parts: Vec<Planes> = data
        .par_chunks(size * 4096)
        .map(|data| {
            let mut p = Planes { bits, ..Planes::default() };
            for s in data.chunks_exact(size) {
                let b = read(ty, s);
                for v in b.q.chunks_exact(32) {
                    p.low.extend((0..16).map(|i| v[i] & 15 | v[i + 16] << 4));
                    // word i of a group is values 4i .. 4i + 4, byte j of it value 4i + j
                    let mut high = 0u64;
                    for (n, v) in v.iter().enumerate() {
                        let (i, j) = (n / 4, n % 4);
                        high |= match bits {
                            5 => ((v >> 4) as u64) << (j * 8 + i),
                            _ => ((v >> 4) as u64) << (i / 4 * 32 + j * 8 + i % 4 * 2),
                        };
                    }
                    match bits {
                        5 => p.high.extend((high as u32).to_le_bytes()),
                        6 => p.high.extend(high.to_le_bytes()),
                        _ => {}
                    }
                }
                p.scale.extend(b.scale.as_flattened());
                p.top.extend(b.top);
            }
            p
        })
        .collect();
    let mut all = Planes { bits, ..Planes::default() };
    for p in parts {
        all.low.extend(p.low);
        all.high.extend(p.high);
        all.scale.extend(p.scale);
        all.top.extend(p.top);
    }
    Ok(all)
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
