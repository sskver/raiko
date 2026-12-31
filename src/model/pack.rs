//! Rearranges weights for the kernels. Only the places of the bits change, never a value, but in those with `quantize` in their name.

use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::model::quant::Type;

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

/// The two planes of 4 bit rows, as `coarse` in kernels/dense.rs takes them: of the scales around the largest value's, the one
/// that loses least.
pub fn quantize_q4(v: &[f32]) -> [Vec<u8>; 2] {
    const HALF: usize = 512;
    let (mut q, mut s) = (vec![0u8; v.len() / 2], vec![0; v.len() / 16]);
    v.par_chunks_exact(2 * HALF).zip(q.par_chunks_exact_mut(HALF)).zip(s.par_chunks_exact_mut(HALF / 8)).for_each(|((v, q), s)| {
        for (i, (v, s)) in v.chunks_exact(32).zip(s.chunks_exact_mut(2)).enumerate() {
            let most = v.iter().fold(0f32, |m, v| if v.abs() > m.abs() { *v } else { m });
            let to = |v: f32, scale: f32| (v / scale).round().clamp(-8.0, 7.0);
            let lost = |scale: f32| v.iter().map(|v| (v - to(*v, scale) * scale).powi(2)).sum::<f32>();
            let scale = if most == 0.0 { 0.0 } else { (0..12).map(|i| most / -(6.0 + i as f32 * 0.2)).min_by(|a, b| lost(*a).total_cmp(&lost(*b))).unwrap_or(0.0) };
            let kept = half::f16::from_f32(scale / 16.0);
            s.copy_from_slice(&kept.to_le_bytes());
            let (at, high) = (i * 32 % HALF, i * 32 < HALF);
            for (q, v) in q[at..at + 32].iter_mut().zip(v) {
                let value = if kept.to_f32() == 0.0 { 0 } else { to(*v, kept.to_f32() * 16.0) as i8 as u8 & 15 };
                *q |= if high { value << 4 } else { value };
            }
        }
    });
    [q, s]
}

/// 32 values as whole numbers from -32 to 31 and a quarter of their scale, for int8 has them times 4. Of a few scales that with the least
/// squared error; many more made no difference to the model.
fn six(v: &[f32]) -> (half::f16, [i32; 32]) {
    let peak = v.iter().fold(0f32, |m, x| if x.abs() > m.abs() { *x } else { m });
    let mut best = (f32::INFINITY, half::f16::ZERO, [0; 32]);
    // the largest value at the end of the range on either side, or a little beyond it and cut off
    for steps in [-32.0, 31.0, -33.5, 32.5] {
        let first = peak / steps;
        if first == 0.0 {
            continue;
        }
        let round = |x: f32, s: f32| (x / s).round().clamp(-32.0, 31.0);
        // the best scale for these whole numbers
        let (over, under) = v.iter().fold((0.0, 0.0), |(a, b), x| {
            let q = round(*x, first);
            (a + x * q, b + q * q)
        });
        let kept = half::f16::from_f32(over / under / 4.0);
        let s = kept.to_f32() * 4.0;
        if s == 0.0 {
            continue;
        }
        let q: [i32; 32] = std::array::from_fn(|i| round(v[i], s) as i32);
        let error = v.iter().zip(&q).map(|(x, q)| (x - *q as f32 * s).powi(2)).sum::<f32>();
        if error < best.0 {
            best = (error, kept, q);
        }
    }
    (best.1, best.2)
}
/// What `quantize_q6` makes of values, as floats again.
pub fn through_q6(v: &mut [f32]) {
    v.par_chunks_exact_mut(32).for_each(|v| {
        let (s, q) = six(v);
        v.iter_mut().zip(q).for_each(|(v, q)| *v = q as f32 * 4.0 * s.to_f32());
    });
}
/// Unpacks `quantize_q6`'s three planes back to floats, exact to the last bit of `through_q6`.
pub fn unpack_q6(low: &[u8], high: &[u8], scales: &[u8]) -> Vec<f32> {
    const HALF: usize = 512;
    let n = low.len() * 2;
    assert!(n.is_multiple_of(2 * HALF) && high.len() == n / 4 && scales.len() == n / 16);
    let mut out = vec![0f32; n];
    let planes = low.par_chunks_exact(HALF).zip(high.par_chunks_exact(HALF / 2)).zip(scales.par_chunks_exact(HALF / 8));
    out.par_chunks_exact_mut(2 * HALF).zip(planes).for_each(|(dst, ((low, high), scales))| {
        for (g, (dst, scale)) in dst.chunks_exact_mut(32).zip(scales.chunks_exact(2)).enumerate() {
            let s = half::f16::from_le_bytes([scale[0], scale[1]]).to_f32();
            let odd = g * 32 / HALF;
            for (i, d) in dst.iter_mut().enumerate() {
                let at = (g * 32 + i) % HALF;
                let lo = low[at] >> (4 - 4 * odd) & 15;
                let hi = high[at / 16 * 8 + odd * 4 + at % 4] >> (at / 4 % 4 * 2) & 3;
                *d = ((hi << 4 | lo) << 2) as i8 as f32 * s;
            }
        }
    });
    out
}

/// The three planes of 6 bits that kernels/dense.rs describes.
pub fn quantize_q6(v: &[f32]) -> [Vec<u8>; 3] {
    const HALF: usize = 512;
    let (mut low, mut high, mut scales) = (vec![0u8; v.len() / 2], vec![0u8; v.len() / 4], vec![0u8; v.len() / 16]);
    let planes = low.par_chunks_exact_mut(HALF).zip(high.par_chunks_exact_mut(HALF / 2)).zip(scales.par_chunks_exact_mut(HALF / 8));
    v.par_chunks_exact(2 * HALF).zip(planes).for_each(|(v, ((low, high), scales))| {
        for (g, (v, scale)) in v.chunks_exact(32).zip(scales.chunks_exact_mut(2)).enumerate() {
            let (s, q) = six(v);
            scale.copy_from_slice(&s.to_le_bytes());
            for (i, q) in q.iter().enumerate() {
                let (at, odd) = ((g * 32 + i) % HALF, g * 32 / HALF);
                low[at] |= (*q as u8 & 15) << (4 - 4 * odd);
                // a lane has 16 values: word `at / 4 % 4`, byte `at % 4`
                high[at / 16 * 8 + odd * 4 + at % 4] |= (*q as u8 >> 4 & 3) << (at / 4 % 4 * 2);
            }
        }
    });
    [low, high, scales]
}

/// The planes kernels/experts.rs describes.
pub struct Planes {
    pub bits: usize,
    pub low: Vec<u8>,
    pub high: Vec<u8>,
    pub scale: Vec<u8>,
    pub top: Vec<u8>,
}

/// An experiment: blocks of any type as Q6_K ones, to see how good a model is before there are kernels for it. Each 16 values get the
/// scale of 64 steps that loses least.
pub fn as_q6(ty: Type, data: &[u8]) -> Result<Vec<u8>> {
    let size = ty.bytes(256)?;
    let mut out = vec![0u8; data.len() / size * 210];
    data.par_chunks_exact(size).zip(out.par_chunks_exact_mut(210)).for_each(|(s, out)| {
        let mut v = [0f32; 256];
        ty.decode(s, &mut v);
        let most = |v: &[f32]| v.iter().fold(0f32, |m, v| m.max(v.abs()));
        let k = half::f16::from_f32(most(&v) / 31.0 / 100.0);
        out[208..].copy_from_slice(&k.to_le_bytes());
        let k = k.to_f32();
        for (g, v) in v.chunks_exact(16).enumerate() {
            let first = if k > 0.0 { (most(v) / 32.0 / k).floor().max(1.0) } else { 1.0 };
            let to = |v: f32, s: f32| if k > 0.0 { (v / (k * s)).round().clamp(-32.0, 31.0) } else { 0.0 };
            let lost = |s: f32| v.iter().map(|v| (v - to(*v, s) * s * k).powi(2)).sum::<f32>();
            let best = (0..16).map(|i| first + i as f32).filter(|s| *s <= 127.0).min_by(|a, b| lost(*a).total_cmp(&lost(*b))).unwrap_or(127.0);
            out[192 + g] = best as i8 as u8;
            for (i, v) in v.iter().enumerate() {
                let i = g * 16 + i;
                let (half, i7, q) = (i / 128, i % 128, (to(*v, best) + 32.0) as u8);
                out[half * 64 + i7 % 64] |= (q & 15) << (i7 / 64 * 4);
                out[128 + half * 32 + i7 % 32] |= (q >> 4) << (i7 / 32 * 2);
            }
        }
    });
    Ok(out)
}

/// IQ4_XS as `IQ4` in kernels/experts.rs takes it.
fn planes_iq4(data: &[u8]) -> Planes {
    let blocks = data.len() / 136;
    let mut p = Planes { bits: 14, low: vec![0; blocks * 128], high: vec![0; 4], scale: vec![0; blocks * 16], top: vec![0; blocks * 4] };
    data.par_chunks_exact(136).zip(p.low.par_chunks_exact_mut(128)).zip(p.scale.par_chunks_exact_mut(16).zip(p.top.par_chunks_exact_mut(4))).for_each(|((s, low), (scale, top))| {
        top[..2].copy_from_slice(&s[..2]);
        for g in 0..8 {
            let of = (s[4 + g / 2] >> (g % 2 * 4) & 15) as i32 | ((s[2 + g / 4] >> (g % 4 * 2) & 3) as i32) << 4;
            scale[g * 2] = (of - 32) as i8 as u8;
            for i in 0..32 {
                let c = s[8 + g * 16 + i % 16] >> (i / 16 * 4) & 15;
                let c = c & 3 | (c >> 3 & 1) << 2 | (c >> 2 & 1) << 3;
                low[g * 16 + i / 2] |= c << (i % 2 * 4);
            }
        }
    });
    p
}

/// Repacks Q4_K, Q5_K or Q6_K blocks.
pub fn planes(ty: Type, data: &[u8]) -> Result<Planes> {
    let bits = match ty {
        Type::IQ4_XS => return Ok(planes_iq4(data)),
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
                    let (scales, mins) = crate::model::quant::scales_k(&s[4..16]);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq4_as_six_bits() {
        // blocks as a model has them: codes from a bell curve, all scales
        let mut seed = 7u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 24) as f32 / 256.0 };
        let mut blocks = vec![];
        for _ in 0..64 {
            let mut b = vec![0u8; 136];
            b[..2].copy_from_slice(&half::f16::from_f32(1e-4).to_le_bytes());
            (2..8).for_each(|i| b[i] = (next() * 256.0) as u8);
            (8..136).for_each(|i| b[i] = (0..2).fold(0, |all, _| all << 4 | ((0..4).map(|_| next()).sum::<f32>() * 4.0) as u8));
            blocks.extend(b);
        }
        let (mut want, mut got) = (vec![0f32; 64 * 256], vec![0f32; 64 * 256]);
        Type::IQ4_XS.decode(&blocks, &mut want);
        Type::Q6_K.decode(&as_q6(Type::IQ4_XS, &blocks).unwrap(), &mut got);
        let rms = |v: &mut dyn Iterator<Item = f32>| v.map(|v| v * v).sum::<f32>().sqrt();
        let off = rms(&mut want.iter().zip(&got).map(|(a, b)| a - b)) / rms(&mut want.iter().copied());
        println!("off by {off:.4}");
        assert!(off < 0.03, "off by {off}");
    }

    #[test]
    fn four_bits_go_where_the_kernel_looks() {
        let v: Vec<f32> = (0..2048).map(|i| (i * 37 % 1001) as f32 / 500.0 - 1.0).collect();
        let [q, s] = quantize_q4(&v);
        for (i, v) in v.iter().enumerate() {
            let (pair, chunk, at) = (i / 1024, i / 512 % 2, i % 512);
            let byte = q[pair * 512 + at];
            let half = ((if chunk == 0 { byte } else { byte << 4 }) & 0xf0) as i8 as f32;
            let scale = half::f16::from_le_bytes([s[i / 32 * 2], s[i / 32 * 2 + 1]]).to_f32();
            assert!((half * scale - v).abs() < 0.13, "{i}: {} is not {v}", half * scale);
        }
    }

    #[test]
    fn six_bits_come_back_as_the_kernel_takes_them() {
        let v: Vec<f32> = (0..4096).map(|i| ((i * 73 + 19) % 2003) as f32 / 1000.0 - 1.0).collect();
        let [low, high, scales] = quantize_q6(&v);
        let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        for (i, want) in v.iter().enumerate() {
            let (pair, odd, at) = (i / 1024, i / 512 % 2, i % 512);
            let (lane, j) = (at / 16, at / 4 % 4);
            let (w, top) = (word(&low, pair * 512 + lane * 16 + j * 4), word(&high, pair * 256 + lane * 8 + odd * 4));
            let all = (if odd == 0 { w >> 2 } else { w << 2 }) & 0x3c3c_3c3c | (top << ((3 - j) * 2)) & 0xc0c0_c0c0;
            let got = all.to_le_bytes()[at % 4] as i8 as f32 * half::f16::from_le_bytes([scales[i / 32 * 2], scales[i / 32 * 2 + 1]]).to_f32();
            // 63 steps from -1 to 1
            assert!((got - want).abs() < 0.03, "{i}: {got}, not {want}");
        }
        let mut expected = v;
        through_q6(&mut expected);
        assert_eq!(unpack_q6(&low, &high, &scales), expected);
    }

    #[test]
    fn six_bits_unpack_like_tile_and_few() {
        const GAIN: f32 = crate::shape::TILE_GAIN;
        for (rows, width) in [(4usize, 2048usize), (2, 4096)] {
            let v: Vec<f32> = (0..rows * width).map(|i| ((i * 73 + 19) % 2003) as f32 / 1000.0 - 1.0).collect();
            let mut want = v.clone();
            through_q6(&mut want);
            let [low, high, scales] = quantize_q6(&v);
            let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at * 4..at * 4 + 4].try_into().unwrap());
            let scale = |g: usize| half::f16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]).to_f32();
            let stages = width / 64;
            let mut seen = vec![false; rows * width];
            for row in 0..rows {
                for stage in (0..stages).step_by(2) {
                    let col_even = stage / 16 * 16 + stage / 2 % 8;
                    for half_in_stage in 0..2 {
                        let group = row * (width / 32) + col_even * 2 + half_in_stage;
                        let (pair, in_half) = (group / 32, group % 16);
                        let raw_low: [u32; 8] = std::array::from_fn(|i| word(&low, pair * 128 + in_half * 8 + i));
                        let raw_more: [u32; 4] = std::array::from_fn(|i| word(&high, pair * 64 + in_half * 4 + i));
                        let s_even = half::f16::from_f32(scale(group) * (4.0 * GAIN)).to_f32();
                        let s_odd = half::f16::from_f32(scale(group + 16) * (4.0 * GAIN)).to_f32();
                        for (odd, col_stage, s_f16) in [(false, col_even, s_even), (true, col_even + 8, s_odd)] {
                            let h_pair = if odd {
                                [raw_more[1] ^ 0xaaaa_aaaa, raw_more[3] ^ 0xaaaa_aaaa]
                            } else {
                                [raw_more[0] ^ 0xaaaa_aaaa, raw_more[2] ^ 0xaaaa_aaaa]
                            };
                            for i in 0..8 {
                                let lo = (if odd { raw_low[i] } else { raw_low[i] >> 4 }) & 0x0f0f_0f0f;
                                let h = h_pair[i / 4];
                                let hi = match i % 4 { 0 => h << 4, 1 => h << 2, 2 => h, _ => h >> 2 } & 0x3030_3030;
                                let packed = lo | hi;
                                for (b, byte) in packed.to_le_bytes().into_iter().enumerate() {
                                    // exact `halves` math: f16(1024 + byte) - f16(1024 + 32) = q in -32..31
                                    let q_f16 = half::f16::from_bits(0x6400 | byte as u16).to_f32() - half::f16::from_bits(0x6420).to_f32();
                                    let got = half::f16::from_f32(q_f16 * s_f16).to_f32() / GAIN;
                                    let col = col_stage * 64 + half_in_stage * 32 + i * 4 + b;
                                    let idx = row * width + col;
                                    assert!(!seen[idx], "visited ({row}, {col}) twice");
                                    seen[idx] = true;
                                    // f16 rounding of scale*4*GAIN is <= 1e-3 relative
                                    assert!((got - want[idx]).abs() <= 1e-3 * want[idx].abs() + 1e-6, "({row}, {col}): {got} != {}", want[idx]);
                                }
                            }
                        }
                    }
                }
            }
            assert!(seen.into_iter().all(|s| s), "missed a weight in {rows}x{width}");
        }
    }
}
