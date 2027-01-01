//! y[t] = W x[t] for an int8 matrix and T int8 inputs.
//!
//! W is Q8_0 in two planes, the values [rows][width] and an f16 scale per 32 of them [rows][width / 32], so every load
//! is 16 aligned bytes: a warp reads four whole cache lines at once. The inputs are quantized the same way with f32
//! scales, and sit in shared memory. A row belongs to one warp, and a block goes on through the rows until none are
//! left. Every weight of R rows is asked for before the first one is used.

use crate::shape::N;
use crate::volta::*;

/// Bytes one warp loads at once.
const CHUNK: usize = 512;

/// P: R * T or the next power of two: so many sums over the lanes are made together.
/// This is block `at` of `of`. CHUNKS: the width in chunks. Width 256 is `half`: a warp takes two rows, 16 lanes each.
#[inline(always)]
pub unsafe fn dense<const CHUNKS: usize, const R: usize, const T: usize, const P: usize>(
    [at, of]: [usize; 2],
    half: bool,
    q: *const u32,
    d: *const u16,
    xq: *const u32,
    xd: *const f32,
    y: *mut f32,
    rows: u32,
) {
    unsafe {
        let (rows, width) = (rows as usize, if half { CHUNK / 2 } else { CHUNKS * CHUNK });
        let (t, x, step) = (thread(), shared(), threads());
        let scales = x + T * width;
        let n4 = T * width / 16;
        let mut e = t;
        while e + step < n4 {
            let a = load4(xq.add(e * 4));
            let b = load4(xq.add((e + step) * 4));
            put4(x + e * 16, a);
            put4(x + (e + step) * 16, b);
            e += step * 2;
        }
        if e < n4 {
            put4(x + e * 16, load4(xq.add(e * 4)));
        }
        let mut e = t;
        while e < T * width / 32 {
            put_f32(scales + e * 4, load_f32(xd.add(e)));
            e += step;
        }
        barrier();

        let (warp, lane) = (t / 32, t % 32);
        let per = if half { 2 } else { 1 };
        let lanes = 32 / per;
        // where this lane reads in a chunk: in `half` the chunk is two rows, and both read the same input
        let xl = lane % lanes;
        let xb = hidden(x + xl * 16);
        let sb = hidden(scales + (xl / 2) * 4);
        let mut row = (at * (step / 32) + warp) * R * per;
        while row < rows {
            let mut w = [[[0u32; 4]; CHUNKS]; R];
            let mut s = [[0f32; CHUNKS]; R];
            let mut r = 0;
            while r < R {
                let mut c = 0;
                while c < CHUNKS {
                    let at = (row + r * per) * width + c * CHUNK + lane * 16;
                    w[r][c] = load4(q.byte_add(at));
                    s[r][c] = load_half(d.add(at / 32));
                    c += 1;
                }
                r += 1;
            }
            let mut acc = [0f32; P]; // [R][T]
            let mut c = 0;
            while c < CHUNKS {
                let mut k = 0;
                while k < T {
                    let (v, vs) = (get4(xb + k * width + c * CHUNK), get_f32(sb + k * (width / 8) + c * 64));
                    let mut r = 0;
                    while r < R {
                        let w = w[r][c];
                        let sum = dot4(w[0], v[0], dot4(w[1], v[1], dot4(w[2], v[2], dot4(w[3], v[3], 0))));
                        acc[r * T + k] = fma(s[r][c] * vs, sum as f32, acc[r * T + k]);
                        r += 1;
                    }
                    k += 1;
                }
                c += 1;
            }
            let (i, v) = lane_sums(acc, lane, lanes);
            let (r, k) = (i / T, i % T);
            store_if(i < R * T && xl.is_multiple_of(lanes / P), y.add(k * rows + row + r * per + lane / lanes), v);
            row += of * (step / 32) * R * per;
        }
    }
}

macro_rules! dense {
    ($($name:ident: $chunks:literal, $r:literal, $t:literal, $half:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(q: *const u32, d: *const u16, xq: *const u32, xd: *const f32, y: *mut f32, rows: u32) {
            unsafe { dense::<$chunks, $r, $t, { usize::next_power_of_two($r * $t) }>([block(), blocks()], $half, q, d, xq, xd, y, rows) }
        }
    )*};
}

// dense_WIDTH_INPUTS; rows must be a multiple of R (of 2R at width 256)
#[cfg(not(feature = "flash"))]
dense! {
    dense_256_1: 1, 4, 1, true;
    dense_256_2: 1, 4, 2, true;
    dense_256_3: 1, 4, 3, true;
    dense_256_4: 1, 4, 4, true;
    dense_512_3: 1, 4, 3, false;
    dense_512_4: 1, 4, 4, false;
    dense_512_5: 1, 4, 5, false;
    dense_512_6: 1, 4, 6, false;
    dense_512_7: 1, 4, 7, false;
    dense_512_8: 1, 2, 8, false;
    dense_512_9: 1, 2, 9, false;
    dense_512_10: 1, 2, 10, false;
    dense_512_11: 1, 2, 11, false;
    dense_512_12: 1, 2, 12, false;
    dense_512_13: 1, 2, 13, false;
    dense_512_14: 1, 2, 14, false;
    dense1_2048_3: 4, 1, 3, false;
    dense1_2048_4: 4, 1, 4, false;
    dense1_2048_5: 4, 1, 5, false;
    dense1_2048_6: 4, 1, 6, false;
    dense1_2048_7: 4, 1, 7, false;
    dense_2048_1: 4, 2, 1, false;
    dense_2048_2: 4, 2, 2, false;
    dense_2048_3: 4, 2, 3, false;
    dense_2048_4: 4, 2, 4, false;
    dense_2048_5: 4, 2, 5, false;
    dense_2048_6: 4, 2, 6, false;
    dense_2048_7: 4, 2, 7, false;
    dense_2048_8: 4, 2, 8, false;
    dense_2048_10: 4, 2, 10, false;
    dense_2048_9: 4, 2, 9, false;
    dense_2048_11: 4, 2, 11, false;
    dense_2048_12: 4, 2, 12, false;
    dense_2048_13: 4, 2, 13, false;
    dense_2048_14: 4, 2, 14, false;
    dense_2048_15: 4, 2, 15, false;
    dense_2048_16: 4, 2, 16, false;
    dense_4096_1: 8, 1, 1, false;
    dense_4096_2: 8, 1, 2, false;
    dense_4096_3: 8, 1, 3, false;
    dense_4096_4: 8, 1, 4, false;
    dense_4096_5: 8, 1, 5, false;
    dense_4096_6: 8, 1, 6, false;
    dense_4096_7: 8, 1, 7, false;
    dense_4096_8: 8, 1, 8, false;
    dense_4096_9: 8, 1, 9, false;
    dense_4096_10: 8, 1, 10, false;
    dense_4096_11: 8, 1, 11, false;
    dense_4096_12: 8, 1, 12, false;
    dense_4096_13: 8, 1, 13, false;
    dense_4096_14: 8, 1, 14, false;
    dense_4096_15: 8, 1, 15, false;
    dense_4096_16: 8, 1, 16, false;
    dense_6144_4: 12, 1, 4, false;
    dense_6144_5: 12, 1, 5, false;
    dense_6144_7: 12, 1, 7, false;
    dense_8192_1: 16, 1, 1, false;
    dense_8192_2: 16, 1, 2, false;
    dense_8192_3: 16, 1, 3, false;
    dense_8192_4: 16, 1, 4, false;
}

#[cfg(feature = "flash")]
dense! {
    dense_2560_1: 5, 2, 1, false;
    dense_6144_1: 12, 1, 1, false;
    dense_2560_2: 5, 2, 2, false;
    dense_6144_2: 12, 1, 2, false;
    dense_2560_3: 5, 2, 3, false;
    dense_6144_3: 12, 1, 3, false;
    dense_2560_4: 5, 2, 4, false;
    dense_6144_4: 12, 1, 4, false;
    dense_2560_5: 5, 2, 5, false;
    dense_6144_5: 12, 1, 5, false;
    dense_2560_6: 5, 2, 6, false;
    dense_6144_6: 12, 1, 6, false;
    dense_2560_7: 5, 2, 7, false;
    dense_6144_7: 12, 1, 7, false;
    dense_2560_8: 5, 2, 8, false;
    dense_6144_8: 12, 1, 8, false;
}

/// `dense` for rows of 4 or 6 bits. In `q` a byte has the low four bits of a value of an even chunk above, and those of its neighbour of the
/// next chunk below. With 6 bits `high` has the other two: for a lane one word a chunk, for each of its 4 words of values a pair of bits in
/// every byte. Moved up to the top of a byte they are int8, 16 or 4 times the value, and the scales make up for it.
/// q: [rows][width / 2], high: [rows][width / 4] bytes, d: f16 [rows][width / 32].
#[inline(always)]
pub unsafe fn packed<const BITS: usize, const PAIRS: usize, const CHUNKS: usize, const R: usize, const T: usize, const P: usize>(
    [at, of]: [usize; 2],
    q: *const u32,
    high: *const u32,
    d: *const u16,
    xq: *const u32,
    xd: *const f32,
    y: *mut f32,
    rows: u32,
) {
    unsafe {
        let (rows, width) = (rows as usize, CHUNKS * CHUNK);
        let (t, x, step) = (thread(), shared(), threads());
        let scales = x + T * width;
        let n4 = T * width / 16;
        let mut e = t;
        while e + step < n4 {
            let a = load4(xq.add(e * 4));
            let b = load4(xq.add((e + step) * 4));
            put4(x + e * 16, a);
            put4(x + (e + step) * 16, b);
            e += step * 2;
        }
        if e < n4 {
            put4(x + e * 16, load4(xq.add(e * 4)));
        }
        let mut e = t;
        while e < T * width / 32 {
            put_f32(scales + e * 4, load_f32(xd.add(e)));
            e += step;
        }
        barrier();
        let (warp, lane) = (t / 32, t % 32);
        let xb = hidden(x + lane * 16);
        let sb = hidden(scales + (lane / 2) * 4);
        let mut row = (at * (step / 32) + warp) * R;
        while row < rows {
            let mut acc = [0f32; P]; // [R][T]
            if BITS == 4 && R == 1 && PAIRS >= 4 && T >= 4 {
                let load_pair = |p: usize| {
                    let w = load4(q.byte_add(row * width / 2 + p * CHUNK + lane * 16));
                    let s0 = load_half(d.add((row * width + p * 2 * CHUNK + lane * 16) / 32));
                    let s1 = load_half(d.add((row * width + (p * 2 + 1) * CHUNK + lane * 16) / 32));
                    (w, s0, s1)
                };
                let (mut cur, mut p, pairs) = (load_pair(0), 0, times(PAIRS));
                while p < pairs {
                    let (w, s0, s1) = cur;
                    if p + 1 < pairs {
                        cur = load_pair(p + 1);
                    }
                    let u0 = [w[0] & 0xf0f0_f0f0, w[1] & 0xf0f0_f0f0, w[2] & 0xf0f0_f0f0, w[3] & 0xf0f0_f0f0];
                    let u1 = [(w[0] << 4) & 0xf0f0_f0f0, (w[1] << 4) & 0xf0f0_f0f0, (w[2] << 4) & 0xf0f0_f0f0, (w[3] << 4) & 0xf0f0_f0f0];
                    let (xbp, sbp) = (xb + p * 2 * CHUNK, sb + p * 128);
                    let mut k = 0;
                    while k < T {
                        let (v0, vs0) = (get4(xbp + k * width), get_f32(sbp + k * (width / 8)));
                        let sum0 = dot4(u0[0], v0[0], dot4(u0[1], v0[1], dot4(u0[2], v0[2], dot4(u0[3], v0[3], 0))));
                        acc[k] = fma(s0 * vs0, sum0 as f32, acc[k]);
                        k += 1;
                    }
                    let mut k = 0;
                    while k < T {
                        let (v1, vs1) = (get4(xbp + k * width + CHUNK), get_f32(sbp + k * (width / 8) + 64));
                        let sum1 = dot4(u1[0], v1[0], dot4(u1[1], v1[1], dot4(u1[2], v1[2], dot4(u1[3], v1[3], 0))));
                        acc[k] = fma(s1 * vs1, sum1 as f32, acc[k]);
                        k += 1;
                    }
                    p += 1;
                }
            } else {
                let mut w = [[[0u32; 4]; PAIRS]; R];
                let mut top = [[[0u32; 2]; PAIRS]; R];
                let mut s = [[0f32; CHUNKS]; R];
                let mut r = 0;
                while r < R {
                    let mut c = 0;
                    while c < CHUNKS {
                        if c % 2 == 0 {
                            let p = c / 2;
                            w[r][p] = load4(q.byte_add((row + r) * width / 2 + p * CHUNK + lane * 16));
                            if BITS == 6 {
                                top[r][p] = load2(high.add(((row + r) * (width / 32) + p * 32 + lane) * 2));
                            }
                        }
                        s[r][c] = load_half(d.add(((row + r) * width + c * CHUNK + lane * 16) / 32));
                        c += 1;
                    }
                    r += 1;
                }
                let mut c = 0;
                while c < CHUNKS {
                    let (p, odd) = (c / 2, c % 2);
                    // once for all tokens
                    let mut u = [[0u32; 4]; R];
                    let mut r = 0;
                    while r < R {
                        let w = w[r][p];
                        let mut j = 0;
                        while j < 4 {
                            u[r][j] = if BITS == 4 {
                                (if odd == 0 { w[j] } else { w[j] << 4 }) & 0xf0f0_f0f0
                            } else {
                                (if odd == 0 { w[j] >> 2 } else { w[j] << 2 }) & 0x3c3c_3c3c | (top[r][p][odd] << ((3 - j) * 2)) & 0xc0c0_c0c0
                            };
                            j += 1;
                        }
                        r += 1;
                    }
                    let mut k = 0;
                    while k < T {
                        let (v, vs) = (get4(xb + k * width + c * CHUNK), get_f32(sb + k * (width / 8) + c * 64));
                        let mut r = 0;
                        while r < R {
                            let w = u[r];
                            let sum = dot4(w[0], v[0], dot4(w[1], v[1], dot4(w[2], v[2], dot4(w[3], v[3], 0))));
                            acc[r * T + k] = fma(s[r][c] * vs, sum as f32, acc[r * T + k]);
                            r += 1;
                        }
                        k += 1;
                    }
                    c += 1;
                }
            }
            let (i, v) = lane_sums(acc, lane, 32);
            let (r, k) = (i / T, i % T);
            store_if(i < R * T && lane.is_multiple_of(32 / P), y.add(k * rows + row + r), v);
            row += of * (step / 32) * R;
        }
    }
}

#[inline(always)]
unsafe fn coarse<const PAIRS: usize, const CHUNKS: usize, const R: usize, const T: usize, const P: usize>(
    q: *const u32, d: *const u16, xq: *const u32, xd: *const f32, y: *mut f32, rows: u32,
) {
    unsafe { packed::<4, PAIRS, CHUNKS, R, T, P>([block(), blocks()], q, core::ptr::null(), d, xq, xd, y, rows) }
}
macro_rules! coarse {
    ($($name:ident: $pairs:literal, $chunks:literal, $r:literal, $t:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(q: *const u32, d: *const u16, xq: *const u32, xd: *const f32, y: *mut f32, rows: u32) {
            unsafe { coarse::<$pairs, $chunks, $r, $t, { usize::next_power_of_two($r * $t) }>(q, d, xq, xd, y, rows) }
        }
    )*};
}
/// The same unless `before` is u32::MAX, see kernels/dspine.rs.
macro_rules! coarse_after {
    ($($name:ident: $pairs:literal, $chunks:literal, $r:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            before: *const u32, q: *const u32, d: *const u16, xq: *const u32, xd: *const f32, y: *mut f32, rows: u32,
        ) {
            unsafe {
                if load_u32(before) != u32::MAX {
                    coarse::<$pairs, $chunks, $r, 1, { usize::next_power_of_two($r) }>(q, d, xq, xd, y, rows)
                }
            }
        }
    )*};
}
#[cfg(not(feature = "flash"))]
coarse_after! {
    coarse_after_2048: 2, 4, 2;
    coarse_after_4096: 4, 8, 1;
}
#[cfg(not(feature = "flash"))]
coarse! {
    coarse_2048_1: 2, 4, 2, 1;
    coarse_2048_2: 2, 4, 2, 2;
    coarse_2048_3: 2, 4, 2, 3;
    coarse_2048_4: 2, 4, 2, 4;
    coarse_2048_5: 2, 4, 2, 5;
    coarse_2048_6: 2, 4, 2, 6;
    coarse_2048_7: 2, 4, 2, 7;
    coarse_2048_8: 2, 4, 2, 8;
    coarse_2048_9: 2, 4, 1, 9;
    coarse_2048_11: 2, 4, 1, 11;
    coarse_2048_12: 2, 4, 1, 12;
    coarse_2048_13: 2, 4, 1, 13;
    coarse_2048_14: 2, 4, 1, 14;
    coarse_2048_15: 2, 4, 1, 15;
    coarse_2048_16: 2, 4, 1, 16;
    coarse_2048_10: 2, 4, 2, 10;
    coarse_4096_1: 4, 8, 2, 1;
    coarse_4096_4: 4, 8, 1, 4;
    coarse_4096_5: 4, 8, 1, 5;
    coarse_4096_7: 4, 8, 1, 7;
    coarse_4096_8: 4, 8, 1, 8;
    coarse_4096_9: 4, 8, 1, 9;
    coarse_4096_10: 4, 8, 1, 10;
    coarse_4096_11: 4, 8, 1, 11;
    coarse_4096_12: 4, 8, 1, 12;
    coarse_4096_14: 4, 8, 1, 14;
    coarse_6144_4: 6, 12, 1, 4;
    coarse_6144_5: 6, 12, 1, 5;
    coarse_6144_7: 6, 12, 1, 7;
    coarse_6144_8: 6, 12, 1, 8;
    coarse_6144_9: 6, 12, 1, 9;
    coarse_6144_10: 6, 12, 1, 10;
    coarse_6144_11: 6, 12, 1, 11;
    coarse_6144_12: 6, 12, 1, 12;
    coarse_6144_14: 6, 12, 1, 14;
    coarse_10240_1: 10, 20, 1, 1;
    coarse_12288_1: 12, 24, 1, 1;
}

macro_rules! six {
    ($($name:ident: $pairs:literal, $chunks:literal, $r:literal, $t:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            q: *const u32, high: *const u32, d: *const u16, xq: *const u32, xd: *const f32, y: *mut f32, rows: u32,
        ) {
            unsafe { packed::<6, $pairs, $chunks, $r, $t, { usize::next_power_of_two($r * $t) }>([block(), blocks()], q, high, d, xq, xd, y, rows) }
        }
    )*};
}
#[cfg(not(feature = "flash"))]
six! {
    six_2048_1: 2, 4, 2, 1;
    six_2048_2: 2, 4, 2, 2;
    six_2048_3: 2, 4, 2, 3;
    six_2048_4: 2, 4, 2, 4;
    six_2048_5: 2, 4, 2, 5;
    six_2048_6: 2, 4, 2, 6;
    six_2048_7: 2, 4, 2, 7;
    six_2048_8: 2, 4, 2, 8;
    six_2048_9: 2, 4, 1, 9;
    six_2048_10: 2, 4, 1, 10;
    six_2048_11: 2, 4, 1, 11;
    six_2048_12: 2, 4, 1, 12;
    six_2048_13: 2, 4, 1, 13;
    six_2048_14: 2, 4, 1, 14;
    six_2048_15: 2, 4, 1, 15;
    six_2048_16: 2, 4, 1, 16;
    six_4096_1: 4, 8, 1, 1;
    six_4096_2: 4, 8, 1, 2;
    six_4096_3: 4, 8, 1, 3;
    six_4096_4: 4, 8, 1, 4;
    six_4096_5: 4, 8, 1, 5;
    six_4096_6: 4, 8, 1, 6;
    six_4096_7: 4, 8, 1, 7;
    six_4096_8: 4, 8, 1, 8;
    six_4096_9: 4, 8, 1, 9;
    six_4096_10: 4, 8, 1, 10;
    six_4096_11: 4, 8, 1, 11;
    six_4096_12: 4, 8, 1, 12;
    six_4096_13: 4, 8, 1, 13;
    six_4096_14: 4, 8, 1, 14;
    six_4096_15: 4, 8, 1, 15;
    six_4096_16: 4, 8, 1, 16;
}

/// One lane's part of a bf16 row of 2048 . a float input: 8 values in each of the row's 8 chunks.
#[cfg(lab)]
#[inline(always)]
unsafe fn bf16_row(w: [[u32; 4]; 8], x: *const f32, lane: usize) -> f32 {
    unsafe {
        let (mut sum, mut i) = (0.0, 0);
        while i < 8 {
            let mut j = 0;
            while j < 2 {
                let v = load4(x.add(i * 256 + lane * 8 + j * 4) as *const u32);
                let (a, b) = (w[i][j * 2], w[i][j * 2 + 1]);
                sum = fma(f32::from_bits(a << 16), f32::from_bits(v[0]), sum);
                sum = fma(f32::from_bits(a & 0xffff_0000), f32::from_bits(v[1]), sum);
                sum = fma(f32::from_bits(b << 16), f32::from_bits(v[2]), sum);
                sum = fma(f32::from_bits(b & 0xffff_0000), f32::from_bits(v[3]), sum);
                j += 1;
            }
            i += 1;
        }
        sum
    }
}
#[cfg(lab)]
#[inline(always)]
unsafe fn load_bf16_row(w: *const u32, row: usize, lane: usize) -> [[u32; 4]; 8] {
    unsafe {
        let mut v = [[0; 4]; 8];
        let mut i = 0;
        while i < 8 {
            v[i] = load4(w.byte_add(row * 4096 + i * CHUNK + lane * 16));
            i += 1;
        }
        v
    }
}

/// Threads of a block of `bf16_rows`, and bytes of its shared memory for a token.
pub const EXACT_THREADS: usize = N / 8;
pub const EXACT_PARTS: usize = 8 * EXACT_WARPS * 4;
const EXACT_WARPS: usize = EXACT_THREADS / 32;

/// The products of 8 bf16 rows of N from `first` on, if they are there, with the float inputs of T tokens: `done` gets the
/// token, the row and the sum. A block of EXACT_THREADS; `parts`: T * EXACT_PARTS bytes of its shared memory.
///
/// A thread has the same 8 inputs for all 8 rows. With a row a warp each warp reads all of the input, and that is more than the
/// L1 cache can give.
#[inline(always)]
pub unsafe fn bf16_rows<const T: usize>(w: *const u32, first: usize, there: impl Fn(usize) -> bool, x: *const f32, parts: usize, done: impl Fn(usize, usize, f32)) {
    const WIDTH: usize = N;
    unsafe {
        let (t, warp, lane) = (thread(), thread() / 32, thread() % 32);
        let (mut rows, mut r) = ([[0; 4]; 8], 0);
        while r < 8 {
            rows[r] = load4(w.byte_add(if there(first + r) { first + r } else { 0 } * 2 * WIDTH + t * 16));
            r += 1;
        }
        // a token's input is on its way while the one before is worked on
        let fetch = |k: usize| [load4(x.add(k * WIDTH + t * 8) as *const u32), load4(x.add(k * WIDTH + t * 8 + 4) as *const u32)];
        let (mut next, mut k, tokens) = (fetch(0), 0, times(T));
        while k < tokens {
            let x = next;
            next = fetch(if k + 1 < tokens { k + 1 } else { 0 });
            let (mut sums, mut r) = ([0f32; 8], 0);
            while r < 8 {
                let mut i = 0;
                while i < 4 {
                    let (w, x) = (rows[r][i], x[i / 2]);
                    sums[r] = fma(f32::from_bits(w << 16), f32::from_bits(x[i % 2 * 2]), sums[r]);
                    sums[r] = fma(f32::from_bits(w & 0xffff_0000), f32::from_bits(x[i % 2 * 2 + 1]), sums[r]);
                    i += 1;
                }
                r += 1;
            }
            let (r, sum) = lane_sums(sums, lane, 32);
            put_f32_if(lane % 4 == 0, parts + ((k * 8 + r) * EXACT_WARPS + warp) * 4, sum);
            k += 1;
        }
        barrier();
        if hidden(t) < T * 8 {
            if EXACT_WARPS == 8 {
                let (a, b) = (get4_f32(parts + t * 32), get4_f32(parts + t * 32 + 16));
                if there(first + t % 8) {
                    done(t / 8, first + t % 8, a[0] + a[1] + (a[2] + a[3]) + (b[0] + b[1] + (b[2] + b[3])));
                }
            } else {
                let (mut sum, mut i) = (0.0, 0);
                while i < EXACT_WARPS {
                    sum += get_f32(parts + (t * EXACT_WARPS + i) * 4);
                    i += 1;
                }
                if there(first + t % 8) {
                    done(t / 8, first + t % 8, sum);
                }
            }
        }
    }
}

/// y = W x in floats, for bf16 rows of 2048 and the few inputs that must not be rounded. A block for 8 rows.
#[inline(always)]
unsafe fn exact<const T: usize>(w: *const u32, x: *const f32, y: *mut f32, rows: u32) {
    let rows = rows as usize;
    unsafe { bf16_rows::<T>(w, block() * 8, |row| row < rows, x, shared(), |k, row, sum| store_if(true, y.add(k * rows + row), sum)) }
}

/// The same for any number of tokens, as long passes did it before tile.rs took f16 weights. CHUNK tokens a block: rows / 8 blocks of 256 threads for each chunk.
#[cfg(lab)]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn exact_read(w: *const u32, x: *const f32, y: *mut f32, rows: u32, tokens: u32) {
    const CHUNK: usize = 32;
    unsafe {
        let (warp, lane, rows, tokens) = (thread() / 32, thread() % 32, rows as usize, tokens as usize);
        let blocks = rows.div_ceil(8);
        core::hint::assert_unchecked(blocks > 0);
        let row = block() % blocks * 8 + warp;
        // a warp past the last row has nothing to store
        let live = row < rows;
        let w = load_bf16_row(w, if live { row } else { 0 }, lane);
        let mut k = block() / blocks * CHUNK;
        let end = if k + CHUNK < tokens { k + CHUNK } else { tokens };
        while k < end {
            store_if(live && lane == 0, y.add(k * rows + row), lane_sum(bf16_row(w, x.add(k * 2048), lane), 32));
            k += 1;
        }
    }
}

macro_rules! exact {
    ($($name:ident: $t:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(w: *const u32, x: *const f32, y: *mut f32, rows: u32) {
            unsafe { exact::<$t>(w, x, y, rows) }
        }
    )*};
}
exact! {
    exact_1: 1;
    exact_2: 2;
    exact_3: 3;
    exact_4: 4;
    exact_5: 5;
    exact_6: 6;
    exact_7: 7;
    exact_8: 8;
    exact_9: 9;
    exact_10: 10;
    exact_11: 11;
    exact_12: 12;
    exact_13: 13;
    exact_14: 14;
    exact_15: 15;
    exact_16: 16;
}
