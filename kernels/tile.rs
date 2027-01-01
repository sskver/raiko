//! Y = X W^T for many tokens on the tensor cores, for dense matrices and experts alike.
//!
//! The idea is that of skver's grouped expert kernel for Strata (iq_hmma_grouped.cuh): a block takes up to 192 tokens
//! and 128 rows of one matrix. 4 warps load, unpack to f16 and fill one half of shared memory while 8 warps multiply
//! what is in the other half, so a weight is unpacked once for 192 tokens and nobody waits for memory.

use core::arch::asm;

use crate::experts::{IQ4, iq4};
use crate::tensor::*;
use crate::shape::{TILE as TOKENS, TILE_GAIN as GAIN, TILE_PITCH as PITCH, TILE_ROWS as ROWS, TILE_STAGE as STAGE, TILE_VALUES as K};
use crate::volta::*;

const MAKERS: usize = 128; // threads, after the 256 that multiply
const THREADS: usize = 256 + MAKERS;
const INPUTS: usize = TOKENS * PITCH;
/// `BITS` for the three planes of `quantize_q6` (src/model/pack.rs: low, high, scales).
pub(crate) const SIX: usize = 60;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Matrices {
    /// Q8: the values; 16: f16, made GAIN times larger already; else the planes that experts.rs explains
    pub low: *const u32,
    pub high: *const u32,
    pub scale: *const u16,
    pub top: *const u32,
}

/// 32 weights as loaded.
#[derive(Clone, Copy)]
pub(crate) struct Raw {
    low: [u32; 8],
    /// the second half of f16 weights
    more: [u32; 8],
    high: [u32; 2],
    scale: u32,
    top: u32,
}
pub(crate) const NONE: Raw = Raw { low: [0; 8], more: [0; 8], high: [0; 2], scale: 0, top: 0 };

#[inline(always)]
pub(crate) unsafe fn load<const BITS: usize>(w: Matrices, group: usize) -> Raw {
    unsafe {
        let mut r = NONE;
        if BITS == 16 {
            let at = w.low.add(group * 16);
            let v = [load4(at), load4(at.add(4)), load4(at.add(8)), load4(at.add(12))];
            r.low = [v[0][0], v[0][1], v[0][2], v[0][3], v[1][0], v[1][1], v[1][2], v[1][3]];
            r.more = [v[2][0], v[2][1], v[2][2], v[2][3], v[3][0], v[3][1], v[3][2], v[3][3]];
            return r;
        }
        r.scale = load_u16(w.scale.add(group));
        if BITS == SIX {
            // `quantize_q6` packs two 512-value halves into 512 bytes of `low` and 256 bytes of `high`;
            // load both halves' `low`, `high`, and scales together from the even half's `group`.
            let (pair, in_half) = (group / 32, group % 16);
            let at = w.low.add(pair * 128 + in_half * 8);
            let (a, b) = (load4(at), load4(at.add(4)));
            r.low = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
            let h = load4(w.high.add(pair * 64 + in_half * 4));
            r.more = [h[0], h[1], h[2], h[3], 0, 0, 0, 0];
            r.top = load_u16(w.scale.add(group + 16));
            return r;
        }
        let a = load4(w.low.add(group * if BITS == 8 { 8 } else { 4 }));
        let b = if BITS == 8 { load4(w.low.add(group * 8 + 4)) } else { [0; 4] };
        r.low = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
        match BITS {
            5 => r.high[0] = load_u32(w.high.add(group)),
            6 => r.high = load2(w.high.add(group * 2)),
            _ => {}
        }
        if BITS != 8 {
            r.top = load_u32(w.top.add(group / 8));
        }
        r
    }
}

/// Two bytes of v as f16, less `bias`, times s, plus m.
#[inline(always)]
pub(crate) fn halves(v: u32, second: bool, bias: u32, s: u32, m: u32) -> u32 {
    let sel: u32 = if second { 0x4342 } else { 0x4140 };
    let out: u32;
    // the f16 with 0x64 as its high byte and v as its low one is 1024 + v
    unsafe {
        asm!(
            "{{ .reg .b32 t; prmt.b32 t, {v}, 0x64646464, {sel}; .reg .b32 u; sub.rn.f16x2 u, t, {bias}; fma.rn.f16x2 {out}, u, {s}, {m}; }}",
            v = in(reg32) v, sel = in(reg32) sel, bias = in(reg32) bias, s = in(reg32) s, m = in(reg32) m, out = lateout(reg32) out,
            options(pure, nomem, nostack)
        )
    };
    out
}
#[inline(always)]
fn twice(v: f32) -> u32 {
    let h: u32;
    unsafe {
        asm!("{{ .reg .f16 h; cvt.rn.f16.f32 h, {}; .reg .b16 b; mov.b16 b, h; mov.b32 {}, {{b, b}}; }}", in(reg32) v, lateout(reg32) h, options(pure, nomem, nostack))
    };
    h
}

/// 16 bytes to shared memory, SIZE at once.
#[inline(always)]
pub(crate) unsafe fn store<const SIZE: usize>(to: usize, v: [u32; 4]) {
    unsafe {
        match SIZE {
            4 => {
                put(to, v[0]);
                put(to + 4, v[1]);
                put(to + 8, v[2]);
                put(to + 12, v[3]);
            }
            8 => {
                put2(to, [v[0], v[1]]);
                put2(to + 8, [v[2], v[3]]);
            }
            _ => put4(to, v),
        }
    }
}

/// 32 weights as f16, to shared memory.
#[inline(always)]
pub(crate) unsafe fn unpack<const BITS: usize, const STORE: usize>(r: Raw, to: usize) {
    unsafe {
        if BITS == 16 {
            put4(to, [r.low[0], r.low[1], r.low[2], r.low[3]]);
            put4(to + 16, [r.low[4], r.low[5], r.low[6], r.low[7]]);
            put4(to + 32, [r.more[0], r.more[1], r.more[2], r.more[3]]);
            put4(to + 48, [r.more[4], r.more[5], r.more[6], r.more[7]]);
            return;
        }
        // f16 1024 + 128, 1024 + 32 and 1024
        let bias = match BITS {
            8 | IQ4 => 0x6480_6480,
            6 => 0x6420_6420,
            _ => 0x6400_6400,
        };
        let (s, m) = match BITS {
            8 => {
                let s = twice(half(r.scale) * GAIN);
                ([s, s], 0)
            }
            IQ4 => {
                let s = twice(half(r.top) * GAIN * r.scale as i8 as f32);
                ([s, s], 0)
            }
            6 => {
                let d = half(r.top) * GAIN;
                ([twice(d * (r.scale & 255) as i8 as f32), twice(d * (r.scale >> 8) as i8 as f32)], 0)
            }
            _ => {
                let s = twice(half(r.top) * GAIN * (r.scale & 255) as f32);
                ([s, s], twice(-half(r.top >> 16) * GAIN * (r.scale >> 8) as f32))
            }
        };
        let mut i = 0;
        while i < 8 {
            let v = match BITS {
                8 => r.low[i] ^ 0x8080_8080,
                IQ4 => iq4(r.low[i / 2], i) ^ 0x8080_8080,
                5 => r.low[i % 4] >> (i / 4 * 4) & 0x0f0f_0f0f | (r.high[0] >> i & 0x0101_0101) << 4,
                6 => r.low[i % 4] >> (i / 4 * 4) & 0x0f0f_0f0f | (r.high[i / 4] >> (i % 4 * 2) & 0x0303_0303) << 4,
                _ => r.low[i % 4] >> (i / 4 * 4) & 0x0f0f_0f0f,
            };
            let (a, b) = (halves(v, false, bias, s[i / 4], m), halves(v, true, bias, s[i / 4], m));
            if STORE == 4 {
                put(to + i * 8, a);
                put(to + i * 8 + 4, b);
            } else {
                put2(to + i * 8, [a, b]);
            }
            i += 1;
        }
    }
}

/// Unpacks one 32-weight half (`ODD == false`: even 512-value chunk, `ODD == true`: odd chunk) of `quantize_q6` planes
/// loaded by `load::<SIX>` into 32 f16 values in shared memory.
#[inline(always)]
pub(crate) unsafe fn unpack_six<const STORE: usize, const ODD: bool>(r: Raw, to: usize) {
    unsafe {
        // f16 1024 + 32; flipping every odd bit of `high` turns signed 6-bit (-32..31) into unsigned 0..63 (q + 32)
        const BIAS: u32 = 0x6420_6420;
        let s = twice(half(if ODD { r.top } else { r.scale }) * (4.0 * GAIN));
        let high = if ODD { [r.more[1] ^ 0xaaaa_aaaa, r.more[3] ^ 0xaaaa_aaaa] } else { [r.more[0] ^ 0xaaaa_aaaa, r.more[2] ^ 0xaaaa_aaaa] };
        let mut i = 0;
        while i < 8 {
            let lo = (if ODD { r.low[i] } else { r.low[i] >> 4 }) & 0x0f0f_0f0f;
            let h = high[i / 4];
            let hi = match i % 4 {
                0 => h << 4,
                1 => h << 2,
                2 => h,
                _ => h >> 2,
            } & 0x3030_3030;
            let v = lo | hi;
            let (a, b) = (halves(v, false, BIAS, s, 0), halves(v, true, BIAS, s, 0));
            if STORE == 4 {
                put(to + i * 8, a);
                put(to + i * 8 + 4, b);
            } else {
                put2(to + i * 8, [a, b]);
            }
            i += 1;
        }
    }
}

/// Named barriers for all threads of the block: `sync` waits, `arrive` only counts.
#[inline(always)]
fn sync(id: usize, threads: usize) {
    unsafe { asm!("bar.sync {}, {};", in(reg32) id as u32, in(reg32) threads as u32, options(nostack)) }
}
#[inline(always)]
fn arrive(id: usize) {
    unsafe { asm!("bar.arrive {}, {};", in(reg32) id as u32, in(reg32) THREADS as u32, options(nostack)) }
}

/// tasks: [..][matrix, first, count]: y rows first .. first + count of that matrix. A row of y is made from the row of x
/// that `index` names. MAKE and USE: experiments leave out one half of the work. `width` and `rows` of a matrix are multiples of 64 and 128. Grid: rows / 128 for each task.
#[inline(always)]
pub unsafe fn tile<const BITS: usize, const AP: usize, const BP: usize, const FULL: bool, const MAKE: bool, const USE: bool, const STORE: usize, const OUT_16: bool>(
    w: Matrices, width: usize, rows: usize, tasks: *const u32, index: *const u32, x: *const u32, x_width: usize, y: *mut f32,
) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let parts = rows / ROWS;
        core::hint::assert_unchecked(parts > 0);
        let (task, part) = (tasks.add(block() / parts * 3), block() % parts);
        let (matrix, first, count) = (load_u32(task) as usize, load_u32(task.add(1)) as usize, load_u32(task.add(2)) as usize);
        let stages = width / K;

        if hidden(t) >= 256 {
            let m = t - 256;
            const UNITS: usize = ROWS * 2 / MAKERS;
            const COPIES: usize = TOKENS * 4 / MAKERS;
            // where this thread's weights and inputs are, at the start of their rows
            let group = |u: usize| {
                let unit = m + u * MAKERS;
                ((matrix * rows + part * ROWS + unit / 2) * width / 32 + unit % 2, (unit / 2) * PITCH + unit % 2 * 64)
            };
            let mut from = [core::ptr::null::<u32>(); COPIES];
            let mut j = 0;
            while j < COPIES {
                let copy = m + j * MAKERS;
                let row = if copy / 4 < count { copy / 4 } else { 0 };
                from[j] = x.byte_add(load_u32(index.add(first + row)) as usize * x_width * 2 + copy % 4 * 32);
                j += 1;
            }
            if BITS == SIX {
                // Pair even and odd 512-value halves so each byte of `low` and `high` is loaded once.
                let mut stage = 0;
                while stage < stages {
                    if !MAKE {
                        if stage >= 2 {
                            sync(3, THREADS);
                        }
                        arrive(1);
                        if stage >= 2 {
                            sync(4, THREADS);
                        }
                        arrive(2);
                        stage += 2;
                        continue;
                    }
                    let col_even = stage / 16 * 16 + stage / 2 % 8;
                    let mut raw = [NONE; UNITS];
                    let mut u = 0;
                    while u < UNITS {
                        raw[u] = load::<SIX>(w, group(u).0 + col_even * 2);
                        u += 1;
                    }
                    let mut v = [[[0u32; 4]; 2]; COPIES];
                    let mut j = 0;
                    while j < COPIES {
                        let p = from[j].byte_add(col_even * K * 2);
                        v[j] = [load4(p), load4(p.add(4))];
                        j += 1;
                    }
                    if stage >= 2 {
                        sync(3, THREADS);
                    }
                    let mut u = 0;
                    while u < UNITS {
                        unpack_six::<STORE, false>(raw[u], sm + INPUTS + group(u).1);
                        u += 1;
                    }
                    let mut j = 0;
                    while j < COPIES {
                        let copy = m + j * MAKERS;
                        let to = sm + copy / 4 * PITCH + copy % 4 * 32;
                        store::<STORE>(to, v[j][0]);
                        store::<STORE>(to + 16, v[j][1]);
                        j += 1;
                    }
                    arrive(1);

                    let col_odd = col_even + 8;
                    let mut v = [[[0u32; 4]; 2]; COPIES];
                    let mut j = 0;
                    while j < COPIES {
                        let p = from[j].byte_add(col_odd * K * 2);
                        v[j] = [load4(p), load4(p.add(4))];
                        j += 1;
                    }
                    if stage >= 2 {
                        sync(4, THREADS);
                    }
                    let mut u = 0;
                    while u < UNITS {
                        unpack_six::<STORE, true>(raw[u], sm + STAGE + INPUTS + group(u).1);
                        u += 1;
                    }
                    let mut j = 0;
                    while j < COPIES {
                        let copy = m + j * MAKERS;
                        let to = sm + STAGE + copy / 4 * PITCH + copy % 4 * 32;
                        store::<STORE>(to, v[j][0]);
                        store::<STORE>(to + 16, v[j][1]);
                        j += 1;
                    }
                    arrive(2);
                    stage += 2;
                }
                return;
            }
            let mut stage = 0;
            while stage < stages {
                if !MAKE {
                    if stage >= 2 {
                        sync(3 + stage % 2, THREADS);
                    }
                    arrive(1 + stage % 2);
                    stage += 1;
                    continue;
                }
                let mut raw = [NONE; UNITS];
                let mut u = 0;
                while u < UNITS {
                    raw[u] = load::<BITS>(w, group(u).0 + stage * 2);
                    u += 1;
                }
                let mut v = [[[0u32; 4]; 2]; COPIES];
                let mut j = 0;
                while j < COPIES {
                    let p = from[j].byte_add(stage * K * 2);
                    v[j] = [load4(p), load4(p.add(4))];
                    j += 1;
                }
                // the half is free once the stage before the last is multiplied
                let at = sm + stage % 2 * STAGE;
                if stage >= 2 {
                    sync(3 + stage % 2, THREADS);
                }
                let mut u = 0;
                while u < UNITS {
                    unpack::<BITS, STORE>(raw[u], at + INPUTS + group(u).1);
                    u += 1;
                }
                let mut j = 0;
                while j < COPIES {
                    let copy = m + j * MAKERS;
                    let to = at + copy / 4 * PITCH + copy % 4 * 32;
                    store::<STORE>(to, v[j][0]);
                    store::<STORE>(to + 16, v[j][1]);
                    j += 1;
                }
                arrive(1 + stage % 2);
                stage += 1;
            }
            return;
        }

        // each of the 8 warps has AP pieces of 16 tokens by BP pieces of 16 rows. Neighbouring pieces of tokens go to
        // different warps, so that a tile with few tokens still keeps all of them busy
        let (warp, lane) = (t / 32, t % 32);
        let across = ROWS / 16 / BP; // warps by rows
        let down = TOKENS / 16 / AP; // and by tokens
        let (tokens, part_rows) = (warp / across, warp % across * BP * 16);
        let pieces = count.div_ceil(16);
        let mine = (pieces + down - 1 - tokens) / down;
        let mut sums = [[[0f32; 8]; BP]; AP];
        // a full tile needs no test for each piece
        let full = FULL && pieces == TOKENS / 16;
        let mut stage = 0;
        while stage < stages {
            sync(1 + stage % 2, THREADS);
            let at = sm + stage % 2 * STAGE;
            if full {
                let mut k = 0;
                while USE && k < K / 16 {
                    tile_round::<AP, BP, false, INPUTS>(at + k * 32, tokens, down, part_rows, mine, &mut sums);
                    k += 1;
                }
            } else {
                let mut k = 0;
                while USE && k < K / 16 {
                    tile_round::<AP, BP, true, INPUTS>(at + k * 32, tokens, down, part_rows, mine, &mut sums);
                    k += 1;
                }
            }
            if stage + 2 < stages {
                arrive(3 + stage % 2);
            }
            stage += 1;
        }
        // all are done with shared memory as it was
        sync(5, 256);
        let own = sm + warp * 16 * 20 * 4;
        let mut i = 0;
        while i < AP {
            let mut c = 0;
            while c < BP {
                if hidden(i) < mine {
                    store_sums(own, sums[i][c]);
                    warp_sync();
                    let mut h = 0;
                    while h < 2 {
                        let e = lane + h * 32;
                        let row = (tokens + down * i) * 16 + e / 4;
                        let v = get4_f32(own + e / 4 * 80 + e % 4 * 16);
                        let to = (first + row) * rows + part * ROWS + part_rows + c * 16 + e % 4 * 4;
                        let v = v.map(|v| v * (1.0 / GAIN));
                        if row < count && OUT_16 {
                            store2((y as *mut u16).add(to) as *mut u32, [pack(v[0], v[1]), pack(v[2], v[3])]);
                        } else if row < count {
                            store4(y.add(to), v);
                        }
                        h += 1;
                    }
                    warp_sync();
                }
                c += 1;
            }
            i += 1;
        }
    }
}

/// 16 of a stage's values, for all pieces of a warp.
#[inline(always)]
pub(crate) unsafe fn tile_round<const AP: usize, const BP: usize, const TEST: bool, const INPUTS: usize>(
    at: usize, tokens: usize, down: usize, rows: usize, mine: usize, sums: &mut [[[f32; 8]; BP]; AP],
) {
    unsafe {
        let mut b = [[0u32; 8]; BP];
        let mut c = 0;
        while c < BP {
            b[c] = load_weights(at + INPUTS + (rows + c * 16) * PITCH, PITCH / 2);
            c += 1;
        }
        let mut i = 0;
        while i < AP {
            if !TEST || hidden(i) < mine {
                let a = load_inputs(at + (tokens + down * i) * 16 * PITCH, PITCH / 2);
                let mut c = 0;
                while c < BP {
                    multiply(a, b[c], &mut sums[i][c]);
                    c += 1;
                }
            }
            i += 1;
        }
    }
}

macro_rules! tile {
    ($($name:ident: $bits:literal, $a:literal, $b:literal, $full:literal, $out_16:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            low: *const u32, high: *const u32, scale: *const u16, top: *const u32, width: u32, rows: u32,
            tasks: *const u32, index: *const u32, x: *const u32, x_width: u32, y: *mut f32,
        ) {
            unsafe { tile::<$bits, $a, $b, $full, true, true, 16, $out_16>(Matrices { low, high, scale, top }, width as usize, rows as usize, tasks, index, x, x_width as usize, y) }
        }
    )*};
}
// experts seldom fill a tile, and are faster without a second version of the loop
tile! {
    tile_4: 4, 6, 2, false, false;
    tile_5: 5, 6, 2, false, false;
    tile_6: 6, 6, 2, false, false;
    // IQ4_XS
    tile_14: 14, 6, 2, false, false;
    tile_8: 8, 3, 4, true, false;
    tile_16: 16, 3, 4, true, false;
    // y as f16
    tile_8_half: 8, 3, 4, true, true;
    // dense 6-bit mixers (`quantize_q6` planes)
    tile_six: 60, 3, 4, true, false;
}
