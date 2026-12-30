//! Y = X W^T for many tokens on the tensor cores, for dense matrices and experts alike.
//!
//! The idea is that of skver's grouped expert kernel for Strata (iq_hmma_grouped.cuh): a block takes up to 192 tokens
//! and 128 rows of one matrix. 4 warps load, unpack to f16 and fill one half of shared memory while 8 warps multiply
//! what is in the other half, so a weight is unpacked once for 192 tokens and nobody waits for memory.

use core::arch::asm;

use crate::volta::*;

const TOKENS: usize = 192;
const ROWS: usize = 128;
const K: usize = 64; // values of a row in a stage
const MAKERS: usize = 128; // threads, after the 256 that multiply
const THREADS: usize = 256 + MAKERS;
/// Bytes from a row to the next in shared memory: 8 halves more, so that the lanes read other banks.
const PITCH: usize = (K + 8) * 2;
const INPUTS: usize = TOKENS * PITCH;
pub const STAGE: usize = INPUTS + ROWS * PITCH;
/// 16-token pieces for each of the two warps that share 32 rows.
const PIECES: usize = TOKENS / 32;
/// Weights are made this much larger: small ones would lose bits as f16.
const GAIN: f32 = 64.0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Matrices {
    /// Q8: the values; else the planes that experts.rs explains
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    top: *const u32,
}

/// 32 weights as loaded.
#[derive(Clone, Copy)]
struct Raw {
    low: [u32; 8],
    high: [u32; 2],
    scale: u32,
    top: u32,
}

#[inline(always)]
unsafe fn load<const BITS: usize>(w: Matrices, group: usize) -> Raw {
    unsafe {
        let mut r = Raw { low: [0; 8], high: [0; 2], scale: load_u16(w.scale.add(group)), top: 0 };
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
fn halves(v: u32, second: bool, bias: u32, s: u32, m: u32) -> u32 {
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

/// 32 weights as f16, to shared memory.
#[inline(always)]
unsafe fn unpack<const BITS: usize>(r: Raw, to: usize) {
    unsafe {
        // f16 1024 + 128, 1024 + 32 and 1024
        let bias = match BITS {
            8 => 0x6480_6480,
            6 => 0x6420_6420,
            _ => 0x6400_6400,
        };
        let (s, m) = match BITS {
            8 => {
                let s = twice(half(r.scale) * GAIN);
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
                5 => r.low[i % 4] >> (i / 4 * 4) & 0x0f0f_0f0f | (r.high[0] >> i & 0x0101_0101) << 4,
                6 => r.low[i % 4] >> (i / 4 * 4) & 0x0f0f_0f0f | (r.high[i / 4] >> (i % 4 * 2) & 0x0303_0303) << 4,
                _ => r.low[i % 4] >> (i / 4 * 4) & 0x0f0f_0f0f,
            };
            let (a, b) = (halves(v, false, bias, s[i / 4], m), halves(v, true, bias, s[i / 4], m));
            put(to + i * 8, a);
            put(to + i * 8 + 4, b);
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

/// A warp's share of a 16 x 16 matrix.
type Piece = [u32; 8];
type Sums = [f32; 8];

macro_rules! load_piece {
    ($name:ident, $what:literal) => {
        #[inline(always)]
        unsafe fn $name(at: usize) -> Piece {
            let (a, b, c, d, e, f, g, h);
            unsafe {
                asm!(
                    concat!("wmma.load.", $what, ".m16n16k16.shared.f16 {{{}, {}, {}, {}, {}, {}, {}, {}}}, [{}], {};"),
                    out(reg32) a, out(reg32) b, out(reg32) c, out(reg32) d, out(reg32) e, out(reg32) f, out(reg32) g, out(reg32) h,
                    in(reg32) at as u32, in(reg32) (PITCH / 2) as u32, options(nostack)
                )
            };
            [a, b, c, d, e, f, g, h]
        }
    };
}
load_piece!(load_inputs, "a.sync.aligned.row");
load_piece!(load_weights, "b.sync.aligned.col");

#[inline(always)]
fn multiply(a: Piece, b: Piece, s: &mut Sums) {
    unsafe {
        asm!(
            "wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {{{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}}}, \
             {{{8}, {9}, {10}, {11}, {12}, {13}, {14}, {15}}}, {{{16}, {17}, {18}, {19}, {20}, {21}, {22}, {23}}}, \
             {{{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}}};",
            inout(reg32) s[0], inout(reg32) s[1], inout(reg32) s[2], inout(reg32) s[3],
            inout(reg32) s[4], inout(reg32) s[5], inout(reg32) s[6], inout(reg32) s[7],
            in(reg32) a[0], in(reg32) a[1], in(reg32) a[2], in(reg32) a[3], in(reg32) a[4], in(reg32) a[5], in(reg32) a[6], in(reg32) a[7],
            in(reg32) b[0], in(reg32) b[1], in(reg32) b[2], in(reg32) b[3], in(reg32) b[4], in(reg32) b[5], in(reg32) b[6], in(reg32) b[7],
            options(nostack)
        )
    }
}
/// To shared memory as rows of 20 floats, of which 16 count.
#[inline(always)]
unsafe fn store_sums(at: usize, s: Sums) {
    unsafe {
        asm!(
            "wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [{}], {{{}, {}, {}, {}, {}, {}, {}, {}}}, 20;",
            in(reg32) at as u32, in(reg32) s[0], in(reg32) s[1], in(reg32) s[2], in(reg32) s[3],
            in(reg32) s[4], in(reg32) s[5], in(reg32) s[6], in(reg32) s[7], options(nostack)
        )
    }
}

/// tasks: [..][matrix, first, count]: y rows first .. first + count of that matrix. A row of y is made from the row of x
/// that `index` names. `width` and `rows` of a matrix are multiples of 64 and 128. Grid: rows / 128 for each task.
#[inline(always)]
unsafe fn tile<const BITS: usize>(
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
            let mut stage = 0;
            while stage < stages {
                let mut raw = [Raw { low: [0; 8], high: [0; 2], scale: 0, top: 0 }; UNITS];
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
                    unpack::<BITS>(raw[u], at + INPUTS + group(u).1);
                    u += 1;
                }
                let mut j = 0;
                while j < COPIES {
                    let copy = m + j * MAKERS;
                    let to = at + copy / 4 * PITCH + copy % 4 * 32;
                    put4(to, v[j][0]);
                    put4(to + 16, v[j][1]);
                    j += 1;
                }
                arrive(1 + stage % 2);
                stage += 1;
            }
            return;
        }

        // 4 warps by 32 rows, twice; of the two each has every second piece of 16 tokens
        let (warp, lane) = (t / 32, t % 32);
        let (half, quarter) = (warp / 4, warp % 4);
        let pieces = count.div_ceil(16);
        let mine = (pieces + 1 - half) / 2;
        let mut sums = [[[0f32; 8]; 2]; PIECES];
        let mut stage = 0;
        while stage < stages {
            sync(1 + stage % 2, THREADS);
            let at = sm + stage % 2 * STAGE;
            let mut k = 0;
            while k < K / 16 {
                let b = |c: usize| load_weights(at + INPUTS + (quarter * 32 + c * 16) * PITCH + k * 32);
                let b = [b(0), b(1)];
                let mut i = 0;
                while i < PIECES {
                    if hidden(i) < mine {
                        let a = load_inputs(at + (half + 2 * i) * 16 * PITCH + k * 32);
                        multiply(a, b[0], &mut sums[i][0]);
                        multiply(a, b[1], &mut sums[i][1]);
                    }
                    i += 1;
                }
                k += 1;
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
        while i < PIECES {
            let mut c = 0;
            while c < 2 {
                if hidden(i) < mine {
                    store_sums(own, sums[i][c]);
                    warp_sync();
                    let mut h = 0;
                    while h < 2 {
                        let e = lane + h * 32;
                        let row = (half + 2 * i) * 16 + e / 4;
                        let v = get4_f32(own + e / 4 * 80 + e % 4 * 16);
                        let to = y.add((first + row) * rows + part * ROWS + quarter * 32 + c * 16 + e % 4 * 4);
                        let v = v.map(|v| v * (1.0 / GAIN));
                        if row < count {
                            store4(to, v);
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

macro_rules! tile {
    ($($name:ident: $bits:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            low: *const u32, high: *const u32, scale: *const u16, top: *const u32, width: u32, rows: u32,
            tasks: *const u32, index: *const u32, x: *const u32, x_width: u32, y: *mut f32,
        ) {
            unsafe { tile::<$bits>(Matrices { low, high, scale, top }, width as usize, rows as usize, tasks, index, x, x_width as usize, y) }
        }
    )*};
}
tile! {
    tile_4: 4;
    tile_5: 5;
    tile_6: 6;
    tile_8: 8;
}
