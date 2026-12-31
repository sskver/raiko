//! Tensor types: block sizes and decoding to floats, as ggml writes them.

use anyhow::{Result, bail, ensure};
use half::{bf16, f16};

use crate::model::grids::{GRID_2S, GRID_3S, GRID_3XXS, LEVELS_2S, LEVELS_3XXS};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[allow(non_camel_case_types)]
pub enum Type {
    F32,
    F16,
    BF16,
    Q4_0,
    Q8_0,
    IQ4_NL,
    Q4_K,
    Q5_K,
    Q6_K,
    Q2_0,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ4_XS,
}
use Type::*;

const NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// v, or -v if the lowest bit is set.
fn signed(v: f32, bits: u8) -> f32 {
    if bits & 1 == 1 { -v } else { v }
}

fn half(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// The eight 6-bit scales and mins of a Q4_K or Q5_K block, packed in 12 bytes.
pub fn scales_k(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut mn) = ([0; 8], [0; 8]);
    for j in 0..4 {
        sc[j] = s[j] & 63;
        mn[j] = s[j + 4] & 63;
        sc[j + 4] = s[j + 8] & 15 | s[j] >> 6 << 4;
        mn[j + 4] = s[j + 8] >> 4 | s[j + 4] >> 6 << 4;
    }
    (sc, mn)
}

impl Type {
    pub fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            8 => Q8_0,
            12 => Q4_K,
            13 => Q5_K,
            14 => Q6_K,
            18 => IQ3_XXS,
            20 => IQ4_NL,
            21 => IQ3_S,
            22 => IQ2_S,
            23 => IQ4_XS,
            30 => BF16,
            42 => Q2_0,
            _ => bail!("tensor type {id} is not supported"),
        })
    }

    /// (values, bytes) of one block
    fn block(self) -> (usize, usize) {
        match self {
            F32 => (1, 4),
            F16 | BF16 => (1, 2),
            Q4_0 | IQ4_NL => (32, 18),
            Q8_0 => (32, 34),
            Q4_K => (256, 144),
            Q5_K => (256, 176),
            Q6_K => (256, 210),
            Q2_0 => (64, 18),
            IQ2_S => (256, 82),
            IQ3_XXS => (256, 98),
            IQ3_S => (256, 110),
            IQ4_XS => (256, 136),
        }
    }

    pub fn bytes(self, values: usize) -> Result<usize> {
        let (n, b) = self.block();
        ensure!(values.is_multiple_of(n), "{values} values are not whole {self:?} blocks");
        Ok(values / n * b)
    }

    pub fn decode(self, src: &[u8], out: &mut [f32]) {
        let (n, b) = self.block();
        debug_assert_eq!(src.len() / b, out.len() / n);
        for (s, d) in src.chunks_exact(b).zip(out.chunks_exact_mut(n)) {
            match self {
                F32 => d[0] = f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                F16 => d[0] = half(s),
                BF16 => d[0] = bf16::from_le_bytes([s[0], s[1]]).to_f32(),
                Q8_0 => {
                    let k = half(s);
                    for (d, &q) in d.iter_mut().zip(&s[2..]) {
                        *d = k * q as i8 as f32;
                    }
                }
                Q4_0 | IQ4_NL => {
                    let k = half(s);
                    let value = |q: u8| if self == Q4_0 { q as i8 - 8 } else { NL[q as usize] };
                    for (i, &q) in s[2..].iter().enumerate() {
                        d[i] = k * value(q & 15) as f32;
                        d[i + 16] = k * value(q >> 4) as f32;
                    }
                }
                Q4_K | Q5_K => {
                    let (ks, km) = (half(s), half(&s[2..]));
                    let (sc, mn) = scales_k(&s[4..16]);
                    let low = &s[b - 128..];
                    for (j, d) in d.chunks_exact_mut(32).enumerate() {
                        for (i, d) in d.iter_mut().enumerate() {
                            let mut q = low[j / 2 * 32 + i] >> (j % 2 * 4) & 15;
                            if self == Q5_K {
                                q |= (s[16 + i] >> j & 1) << 4;
                            }
                            *d = ks * sc[j] as f32 * q as f32 - km * mn[j] as f32;
                        }
                    }
                }
                Q6_K => {
                    let k = half(&s[208..]);
                    for (i, d) in d.iter_mut().enumerate() {
                        let (g, i7) = (i / 128, i % 128);
                        let low = s[g * 64 + i7 % 64] >> (i7 / 64 * 4) & 15;
                        let high = s[128 + g * 32 + i7 % 32] >> (i7 / 32 * 2) & 3;
                        *d = k * (s[192 + i / 16] as i8) as f32 * ((low | high << 4) as i32 - 32) as f32;
                    }
                }
                Q2_0 => {
                    let k = half(s);
                    for (i, d) in d.iter_mut().enumerate() {
                        *d = ((s[2 + i / 4] >> (i % 4 * 2) & 3) as i32 - 1) as f32 * k;
                    }
                }
                // eight values at a time: which entry of the book, and a bit for each sign
                IQ2_S => {
                    let k = half(s);
                    for (e, d) in d.chunks_exact_mut(8).enumerate() {
                        let entry = GRID_2S[s[2 + e] as usize | (s[66 + e / 4] as usize >> (e % 4 * 2) & 3) << 8];
                        let scale = k * (0.5 + (s[74 + e / 4] >> (e % 4 / 2 * 4) & 15) as f32) * 0.25;
                        for (i, d) in d.iter_mut().enumerate() {
                            *d = signed(scale * LEVELS_2S[(entry >> (i * 2) & 3) as usize] as f32, s[34 + e] >> i);
                        }
                    }
                }
                IQ3_XXS => {
                    let k = half(s);
                    for (e, d) in d.chunks_exact_mut(8).enumerate() {
                        let at = 66 + e / 4 * 4;
                        let more = u32::from_le_bytes([s[at], s[at + 1], s[at + 2], s[at + 3]]);
                        let scale = k * (0.5 + (more >> 28) as f32) * 0.5;
                        // the 8th sign makes their number even
                        let signs = (more >> (e % 4 * 7) & 127) as u8;
                        let signs = signs | (signs.count_ones() as u8 & 1) << 7;
                        for (i, d) in d.iter_mut().enumerate() {
                            let entry = GRID_3XXS[s[2 + e * 2 + i / 4] as usize];
                            *d = signed(scale * LEVELS_3XXS[(entry >> (i % 4 * 3) & 7) as usize] as f32, signs >> i);
                        }
                    }
                }
                IQ3_S => {
                    let k = half(s);
                    for (e, d) in d.chunks_exact_mut(8).enumerate() {
                        let scale = k * (1 + 2 * (s[106 + e / 8] >> (e / 4 % 2 * 4) & 15) as i32) as f32;
                        for (i, d) in d.iter_mut().enumerate() {
                            let four = e * 2 + i / 4;
                            let entry = GRID_3S[s[2 + four] as usize | (s[66 + four / 8] as usize >> (four % 8) & 1) << 8];
                            *d = signed(scale * (2 * (entry >> (i % 4 * 3) & 7) + 1) as f32, s[74 + e] >> i);
                        }
                    }
                }
                IQ4_XS => {
                    let k = half(s);
                    let high = u16::from_le_bytes([s[2], s[3]]);
                    for (g, d) in d.chunks_exact_mut(32).enumerate() {
                        let scale = (s[4 + g / 2] >> (g % 2 * 4) & 15) as i32 | ((high >> (g * 2) & 3) as i32) << 4;
                        let scale = k * (scale - 32) as f32;
                        for (i, d) in d.iter_mut().enumerate() {
                            *d = scale * NL[(s[8 + g * 16 + i % 16] >> (i / 16 * 4) & 15) as usize] as f32;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// testdata/quant.bin: 512 values of every type, decoded by llama.cpp's gguf-py, from Q2_0 on by its ggml-quants.c.
    /// Each record is the type id, the byte count, the blocks, then the floats.
    #[test]
    fn decodes_like_gguf_py() {
        let mut data = &include_bytes!("../../testdata/quant.bin")[..];
        let mut seen = 0;
        while !data.is_empty() {
            let id = u32::from_le_bytes(data[..4].try_into().unwrap());
            let n = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
            let (blocks, rest) = data[8..].split_at(n);
            let (want, rest) = rest.split_at(512 * 4);
            let ty = Type::from_id(id).unwrap();
            let mut got = [0.0; 512];
            ty.decode(blocks, &mut got);
            let exact = ty >= Type::Q2_0;
            for (i, (got, want)) in got.iter().zip(want.chunks_exact(4)).enumerate() {
                let want = f32::from_le_bytes(want.try_into().unwrap());
                assert!(!exact || got.to_bits() == want.to_bits(), "{ty:?} value {i}: {got}, not exactly {want}");
                assert!((got - want).abs() <= 1e-6 * want.abs().max(1e-3), "{ty:?} value {i}: {got}, not {want}");
            }
            data = rest;
            seen += 1;
        }
        assert_eq!(seen, 13);
    }
}
