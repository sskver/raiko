//! The hyper-connection read, whole, in one launch of 64 (Qwen3.8-Flash-Next: 80) blocks of 1024 threads:
//!
//!   R += last output * 2 sigmoid(last inject / HC)        the write the last layer left to do
//!   xn = R * norm / rms of the stream
//!   low, inject = down xn;  low = silu(low / HC)
//!   mixed = mean over the streams of xn * sigmoid(up low)  as floats, and as int8 for the next matrix
//!
//! Down: a block takes 512 columns and 65 rows, and leaves its part of each sum in `parts`. All blocks meet, add up a
//! few rows each, and meet again. Up: a block makes 32 columns of the result. Each block asks for everything it will
//! need before it starts, so memory is waited for once.

use crate::shape::{D, HC, LR, N};
use crate::volta::*;

const ROWS: usize = LR + HC;

const SLICE: usize = 512;
const SLICES: usize = D / SLICE;
const GROUPS: usize = 4;
const BLOCKS: usize = SLICES * GROUPS;
const COLS: usize = 32;
const THREADS: usize = 1024;
/// Slices of a stream.
const PARTS: usize = SLICES / HC;
/// Rows of down for a block. A warp has two, and the first ones a third if there are more than 64.
const DOWN: usize = LR / GROUPS;
/// What a row of up has beyond 256 values: four lanes take it, 16 each.
const TAIL: usize = LR - 256;

/// Every block of the launch waits here for the others.
#[inline(always)]
unsafe fn meet(counter: *mut u32) {
    unsafe {
        if BLOCKS.is_power_of_two() {
            grid_barrier(counter, BLOCKS as u32);
        } else {
            grid_barrier_any(counter, BLOCKS as u32);
        }
    }
}

/// 16 weights . 16 inputs of `quantize_fine`.
#[inline(always)]
fn dot16(w: [u32; 4], high: [u32; 4], low: [u32; 4]) -> f32 {
    let dot = |x: [u32; 4]| dot4(w[0], x[0], dot4(w[1], x[1], dot4(w[2], x[2], dot4(w[3], x[3], 0))));
    ((dot(high) << 7) + dot(low)) as f32
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Args {
    r: *mut f32,           // [T][D]
    last: *const f32,      // [T][N], the last output
    last_inject: *const f32, // [T][HC]
    norm: *const f32,      // [D]
    down: *const u32,      // int8 [LR + HC][D], the inject rows last
    down_scale: *const u16, // f16 [LR + HC][D / 32]
    up: *const u32,        // int8 [D][LR]
    up_scale: *const u16,
    mixed: *mut f32,       // [T][N]
    mixed_q: *mut i8,
    mixed_scale: *mut f32, // [T][N / 32]
    inject: *mut f32,      // [T][HC]
    parts: *mut f32,       // [T][SLICES][LR], [T][SLICES][HC], the slices' square sums [T][SLICES], then low: scales [T][LR / 32], bytes [2][T][LR]
    counter: *mut u32,     // grid_barrier's
}

/// P: twice as many as the first batch of tokens (up to 8), rounded up to a power of two: a warp has two rows at a time.
/// P2: the same for the rest when T > 8.
#[inline(always)]
unsafe fn mix<const T: usize, const P: usize, const P2: usize>(a: Args) {
    unsafe {
        let (t, b) = (thread(), block());
        let (warp, lane) = (t / 32, t % 32);
        // shared memory. Where a pass covers more tokens than there are, the rest goes to unused room
        let even = T.next_multiple_of(2);
        let xq = shared(); // [2][even][SLICE]: high bytes, low bytes
        let xs = xq + 2 * even * SLICE; // [even][SLICE / 32]
        let sq = xs + even * SLICE / 8; // the same shape
        let rs = sq + even * SLICE / 8; // [T][HC]
        let lq = rs + T * HC * 4; // [2][T][LR]
        let ls = lq + 2 * T * LR; // [T][LR / 32]
        let gate = ls + (T * LR / 8).next_multiple_of(16); // [T][HC][COLS]
        let gain = gate + T * HC * COLS * 4; // [T][HC]: how much of the last output each stream takes
        let extra = gain + T * HC * 4; // the inject row: bytes [SLICE], scales [SLICE / 32]
        let tail = extra + SLICE + SLICE / 8; // [T][HC * COLS], if there is one: its part of `gate`
        let sums = a.parts.add(SLICES * T * ROWS);
        let low_s = sums.add(T * SLICES);
        let low_q = low_s.add((T * LR / 32).next_multiple_of(4)) as *mut i8;

        // all weights: two rows a warp of this block's down rows, then four half-chunk rows of up. An inject row for the
        // block, which one warp keeps out of the registers
        let (slice, group) = (b / GROUPS, b % GROUPS);
        let stream = slice / PARTS;
        let row = |l: usize| group * (LR / GROUPS) + l * 32 + warp;
        let place = |row: usize| row * D + slice * SLICE + lane * 16;
        stamp(1);
        let (mut dw, mut ds) = ([[0u32; 4]; 2], [0f32; 2]);
        let mut l = 0;
        while l < 2 {
            let at = place(row(l));
            dw[l] = load4(a.down.byte_add(at));
            ds[l] = load_half(a.down_scale.add(at / 32));
            l += 1;
        }
        let third = hidden(warp) < DOWN - 64;
        let (mut dw3, mut ds3) = ([0u32; 4], 0.0);
        if DOWN > 64 {
            let at = place(if third { row(2) } else { 0 });
            dw3 = load4(a.down.byte_add(at));
            ds3 = load_half(a.down_scale.add(at / 32));
        }
        // up row: column `i % COLS` of stream `i / COLS`
        let ups = |l: usize| warp * 4 + l * 2 + lane / 16;
        let (mut uw, mut us) = ([[0u32; 4]; 2], [0f32; 2]);
        let mut l = 0;
        while l < 2 {
            let i = ups(l);
            let at = (i / COLS * N + b * COLS + i % COLS) * LR + lane % 16 * 16;
            uw[l] = load4(a.up.byte_add(at));
            us[l] = load_half(a.up_scale.add(at / 32));
            l += 1;
        }

        let (mut uw3, mut us3) = ([0u32; 4], 0.0);
        if TAIL > 0 {
            let i = t / 4 % (HC * COLS);
            let at = (i / COLS * N + b * COLS + i % COLS) * LR + 256 + t % 4 * 16;
            uw3 = load4(a.up.byte_add(at));
            us3 = load_half(a.up_scale.add(at / 32));
        }

        // the streams and norms of this block's columns, a warp a token
        let aligned = T > 4;
        let (token, live, col) = (if aligned { if warp < T { warp } else { 0 } } else { warp % T }, warp < T, b * COLS + lane);
        let (mut new, mut streams, mut norm) = (0.0, [0f32; HC], [0f32; HC]);
        if hidden(warp) < T {
            new = load_f32(a.last.add(token * N + col));
            let mut c = 0;
            while c < HC {
                streams[c] = read(a.r.add(token * D + c * N + col));
                norm[c] = load_f32(a.norm.add(c * N + col));
                c += 1;
            }
        }

        if hidden(warp) == 0 {
            let at = place(LR + group);
            put4(extra + lane * 16, load4(a.down.byte_add(at)));
            put_f32(extra + SLICE + lane / 2 * 4, load_half(a.down_scale.add(at / 32)));
        }
        if hidden(t) < T * HC {
            put_f32(gain + t * 4, 2.0 * sigmoid(load_f32(a.last_inject.add(t)) * (1.0 / HC as f32)));
        }

        // this slice of the input (at most 4 pairs in registers at once, so 9..16 tokens do not spill)
        let from = |p: usize| {
            let k = (p * THREADS + t) / SLICE;
            (if k < T { k } else { 0 }, slice * SLICE + t % SLICE)
        };
        let first_batch = if even / 2 > 4 { 4 } else { even / 2 };
        let mut parts = [(0f32, 0f32); 4];
        let mut p = 0;
        while p < first_batch {
            let (k, i) = from(p);
            parts[p] = (read(a.r.add(k * D + i)), load_f32(a.last.add(k * N + i % N)));
            p += 1;
        }
        let slice_norm = load_f32(a.norm.add(slice * SLICE + t % SLICE));
        stamp_after(2, dw[0][0]);
        stamp_after(3, us[1].to_bits());
        stamp_after(4, slice_norm.to_bits());
        barrier();
        stamp(5);
        let mut c = 0;
        while c < HC {
            streams[c] = fma(new, get_f32(gain + (token * HC + c) * 4), streams[c]);
            c += 1;
        }
        let rest = if T > 8 { even / 2 - 4 } else { 0 };
        let (mut squares, mut p) = ([0f32; 4], 0);
        while p < first_batch {
            let e = p * THREADS + t;
            let r = fma(parts[p].1, get_f32(gain + (from(p).0 * HC + stream) * 4), parts[p].0);
            if T > 8 && p + rest >= 4 {
                let q = p + rest - 4;
                let (k, i) = from(4 + q);
                parts[q] = (read(a.r.add(k * D + i)), load_f32(a.last.add(k * N + i % N)));
            }
            let (high, low, s) = quantize_fine(r * slice_norm);
            put_byte(xq + e, high);
            put_byte(xq + even * SLICE + e, low);
            put_f32(xs + e / 32 * 4, s);
            squares[p] = r * r;
            p += 1;
        }
        // of all tokens together: 6 swaps between lanes, not 5 for each
        if T > 2 {
            let (p, sum) = lane_sums(squares, lane, 32);
            put_f32_if(p < first_batch && lane.is_multiple_of(8), sq + (p * THREADS + t) / 32 * 4, sum);
        } else {
            put_f32(sq + t / 32 * 4, lane_sum(squares[0], 32));
        }
        if T > 8 {
            let (mut squares, mut q) = ([0f32; 4], 0);
            while q < rest {
                let p = 4 + q;
                let e = p * THREADS + t;
                let r = fma(parts[q].1, get_f32(gain + (from(p).0 * HC + stream) * 4), parts[q].0);
                let (high, low, s) = quantize_fine(r * slice_norm);
                put_byte(xq + e, high);
                put_byte(xq + even * SLICE + e, low);
                put_f32(xs + e / 32 * 4, s);
                squares[q] = r * r;
                q += 1;
            }
            if rest > 1 {
                let (q, sum) = lane_sums(squares, lane, 32);
                put_f32_if(q < rest && lane.is_multiple_of(8), sq + ((4 + q) * THREADS + t) / 32 * 4, sum);
            } else {
                put_f32(sq + (4 * THREADS + t) / 32 * 4, lane_sum(squares[0], 32));
            }
        }
        barrier();
        stamp(6);
        if !aligned {
            let k = t % T;
            let (mut s, mut j) = (0.0, 0);
            while j < SLICE / 32 {
                s += get_f32(sq + (k * SLICE / 32 + j) * 4);
                j += 1;
            }
            store_if(t < T && group == 0, sums.add(k * SLICES + slice), s);
        } else if hidden(warp) == 0 && group == 0 {
            let k = if lane < T { lane } else { 0 };
            let (mut s, mut j) = (0.0, 0);
            while j < SLICE / 32 {
                s += get_f32(sq + (k * SLICE / 32 + j) * 4);
                j += 1;
            }
            store_if(lane < T, sums.add(k * SLICES + slice), s);
        }

        // down. The inputs are what shared memory is busiest with: both rows use them while they are here
        let input = |k: usize| {
            let at = k * SLICE + lane * 16;
            (get4(xq + at), get4(xq + even * SLICE + at), get_f32(xs + at / 32 * 4))
        };
        let part_at = |k: usize, r: usize| if aligned { (k * SLICES + slice) * LR + r } else { (slice * T + k) * ROWS + r };
        let inject_part_at = |k: usize, g: usize| if aligned { T * SLICES * LR + (k * SLICES + slice) * HC + g } else { (slice * T + k) * ROWS + LR + g };
        let first_t = if T > 8 { 8 } else { T };
        let mut v = [0f32; P];
        let mut k = 0;
        while k < first_t {
            let (high, low, s) = input(k);
            v[k] = ds[0] * s * dot16(dw[0], high, low);
            v[P / 2 + k] = ds[1] * s * dot16(dw[1], high, low);
            k += 1;
        }
        let (i, sum) = lane_sums(v, lane, 32);
        let (l, k) = (i / (P / 2), i % (P / 2));
        store_if(k < first_t && lane.is_multiple_of(32 / P), a.parts.add(part_at(k, row(l))), sum);
        if T > 8 {
            let mut v = [0f32; P2];
            let mut k = 0;
            while k < T - 8 {
                let (high, low, s) = input(8 + k);
                v[k] = ds[0] * s * dot16(dw[0], high, low);
                v[P2 / 2 + k] = ds[1] * s * dot16(dw[1], high, low);
                k += 1;
            }
            let (i, sum) = lane_sums(v, lane, 32);
            let (l, k) = (i / (P2 / 2), i % (P2 / 2));
            store_if(k < T - 8 && lane.is_multiple_of(32 / P2), a.parts.add(part_at(8 + k, row(l))), sum);
        }
        if DOWN > 64 {
            let mut k = 0;
            while k < T {
                let (high, low, s) = input(k);
                let sum = lane_sum(ds3 * s * dot16(dw3, high, low), 32);
                store_if(third && lane == 0, a.parts.add(part_at(k, if third { row(2) } else { 0 })), sum);
                k += 1;
            }
        }
        // the inject row, a warp a token: one warp for all of them kept the others waiting
        if hidden(warp) < T {
            let (w, scale) = (get4(extra + lane * 16), get_f32(extra + SLICE + lane / 2 * 4));
            let (high, low, s) = input(token);
            let sum = lane_sum(scale * s * dot16(w, high, low), 32);
            store_if(lane == 0, a.parts.add(inject_part_at(token, group)), sum);
        }
        stamp(7);
        meet(a.counter);
        stamp(8);

        // now everybody has read the old streams. What stays in registers are the normed ones
        let mut c = 0;
        while c < HC {
            store_if(live, a.r.add(token * D + c * N + col), streams[c]);
            streams[c] *= norm[c];
            c += 1;
        }

        // every block needs these, and one slice of the L2 cache has them: each number is asked for once a block
        let mut part_sums = [0f32; HC];
        if !aligned {
            let load_parts = |k: usize, r: usize| {
                let mut vals = [0f32; SLICES];
                let mut s = 0;
                while s < SLICES {
                    vals[s] = read_shared_l2(a.parts.add((s * T + k) * ROWS + r));
                    s += 1;
                }
                let mut out = [0f32; HC];
                let mut c = 0;
                while c < HC {
                    let (mut sum, mut j) = (0.0, 0);
                    while j < PARTS {
                        sum += vals[c * PARTS + j];
                        j += 1;
                    }
                    out[c] = sum;
                    c += 1;
                }
                out
            };
            if hidden(warp) == 0 && b < T * LR / 32 {
                let at = b * 32 + lane;
                part_sums = load_parts(at / LR, at % LR);
            }
            if hidden(warp) == 1 && lane < HC && b < T {
                part_sums = load_parts(b, LR + lane);
            }
            if hidden(warp) == 2 && lane < T * HC {
                let mut vals = [0f32; PARTS];
                let mut j = 0;
                while j < PARTS {
                    vals[j] = read_shared_l2(sums.add(lane / HC * SLICES + lane % HC * PARTS + j));
                    j += 1;
                }
                let (mut s, mut j) = (0.0, 0);
                while j < PARTS {
                    s += vals[j];
                    j += 1;
                }
                put_f32(rs + lane * 4, inverse_sqrt(fma(s, 1.0 / N as f32, 1e-6)));
            }
        } else if hidden(t) < T * HC {
            let i = t;
            let mut vals = [0f32; PARTS];
            let mut j = 0;
            while j < PARTS {
                vals[j] = read_shared_l2(sums.add(i / HC * SLICES + i % HC * PARTS + j));
                j += 1;
            }
            let (mut s, mut j) = (0.0, 0);
            while j < PARTS {
                s += vals[j];
                j += 1;
            }
            put_f32(rs + i * 4, inverse_sqrt(fma(s, 1.0 / N as f32, 1e-6)));
        }
        barrier();
        let sum_parts = |k: usize, ps: [f32; HC]| {
            let (mut sum, mut c) = (0.0, 0);
            while c < HC {
                sum = fma(get_f32(rs + (k * HC + c) * 4), ps[c], sum);
                c += 1;
            }
            sum
        };
        let sum_slices = |k: usize, vals: [f32; SLICES]| {
            let (mut sum, mut c) = (0.0, 0);
            while c < HC {
                let (mut s, mut j) = (0.0, 0);
                while j < PARTS {
                    s += vals[c * PARTS + j];
                    j += 1;
                }
                sum = fma(get_f32(rs + (k * HC + c) * 4), s, sum);
                c += 1;
            }
            sum
        };
        // 32 rows a block (64 for 9..16 tokens, across two warps): all of them doing all rows would jam the memory they share
        if !aligned {
            if hidden(warp) == 0 && b < T * LR / 32 {
                let at = b * 32 + lane;
                let v = sum_parts(at / LR, part_sums) * (1.0 / HC as f32);
                let (high, low, s) = quantize_fine(v * sigmoid(v));
                store_byte_if(true, low_q.add(at), high);
                store_byte_if(true, low_q.add(T * LR + at), low);
                store_if(lane == 0, low_s.add(b), s);
            }
            if hidden(warp) == 1 && lane < HC && b < T {
                store_if(true, a.inject.add(b * HC + lane), sum_parts(b, part_sums));
            }
        } else {
            let chunks = T * LR / 32;
            let warps = chunks.div_ceil(BLOCKS);
            let chunk = b + warp * BLOCKS;
            if hidden(warp) < warps && chunk < chunks {
                let at = chunk * 32 + lane;
                let (k, r) = (at / LR, at % LR);
                let mut vals = [0f32; SLICES];
                let mut s = 0;
                while s < SLICES {
                    vals[s] = read_shared_l2(a.parts.add((k * SLICES + s) * LR + r));
                    s += 1;
                }
                let v = sum_slices(k, vals) * (1.0 / HC as f32);
                let (high, low, s) = quantize_fine(v * sigmoid(v));
                store_byte_if(true, low_q.add(at), high);
                store_byte_if(true, low_q.add(T * LR + at), low);
                store_if(lane == 0, low_s.add(chunk), s);
            }
            if hidden(warp) == warps && lane < HC && b < T {
                let mut vals = [0f32; SLICES];
                let mut s = 0;
                while s < SLICES {
                    vals[s] = read_shared_l2(a.parts.add(T * SLICES * LR + (b * SLICES + s) * HC + lane));
                    s += 1;
                }
                store_if(true, a.inject.add(b * HC + lane), sum_slices(b, vals));
            }
        }
        stamp(9);
        meet(a.counter);
        stamp(10);
        if hidden(t) < T * LR / 8 {
            put4(lq + t * 16, read4_shared_l2(low_q.byte_add(t * 16) as *const u32));
        }
        if hidden(t) < T * LR / 32 {
            put_f32(ls + t * 4, read_shared_l2(low_s.add(t)));
        }
        barrier();
        stamp(11);

        // up
        let mut v = [0f32; P];
        let mut k = 0;
        while k < first_t {
            let at = k * LR + lane % 16 * 16;
            let (high, low, s) = (get4(lq + at), get4(lq + T * LR + at), get_f32(ls + at / 32 * 4));
            v[k] = us[0] * s * dot16(uw[0], high, low);
            v[P / 2 + k] = us[1] * s * dot16(uw[1], high, low);
            k += 1;
        }
        let (i, sum) = lane_sums(v, lane, 16);
        let (l, k) = (i / (P / 2), i % (P / 2));
        put_f32_if(k < first_t, gate + (k * HC * COLS + ups(l)) * 4, sum);
        if T > 8 {
            let mut v = [0f32; P2];
            let mut k = 0;
            while k < T - 8 {
                let at = (8 + k) * LR + lane % 16 * 16;
                let (high, low, s) = (get4(lq + at), get4(lq + T * LR + at), get_f32(ls + at / 32 * 4));
                v[k] = us[0] * s * dot16(uw[0], high, low);
                v[P2 / 2 + k] = us[1] * s * dot16(uw[1], high, low);
                k += 1;
            }
            let (i, sum) = lane_sums(v, lane, 16);
            let (l, k) = (i / (P2 / 2), i % (P2 / 2));
            put_f32_if(k < T - 8 && lane.is_multiple_of(16 / P2), gate + ((8 + k) * HC * COLS + ups(l)) * 4, sum);
        }
        if TAIL > 0 {
            let mut k = 0;
            while k < T {
                let at = k * LR + 256 + t % 4 * 16;
                let (high, low, s) = (get4(lq + at), get4(lq + T * LR + at), get_f32(ls + at / 32 * 4));
                let sum = lane_sum(us3 * s * dot16(uw3, high, low), 4);
                put_f32_if(t < HC * COLS * 4 && t % 4 == 0, tail + (k * HC * COLS + t / 4 % (HC * COLS)) * 4, sum);
                k += 1;
            }
        }
        barrier();
        stamp(12);
        if !aligned && !live {
            return;
        }

        let (mut sum, mut c) = (0.0, 0);
        while c < HC {
            let xn = streams[c] * get_f32(rs + (token * HC + c) * 4);
            let at = ((token * HC + c) * COLS + lane) * 4;
            let more = if TAIL > 0 { get_f32(tail + at) } else { 0.0 };
            sum = fma(xn, sigmoid(if TAIL > 0 { get_f32(gate + at) + more } else { get_f32(gate + at) }), sum);
            c += 1;
        }
        let v = sum * (1.0 / HC as f32);
        store_if(live, a.mixed.add(token * N + col), v);
        let (q, s) = quantize(v, 127.0);
        store_byte_if(live, a.mixed_q.add(token * N + col), q);
        store_if(live && lane == 0, a.mixed_scale.add((token * N + col) / 32), s);
        stamp(13);
    }
}

const fn batch_p1(t: usize) -> usize {
    2 * usize::next_power_of_two(if t > 8 { 8 } else { t })
}
const fn batch_p2(t: usize) -> usize {
    if t > 8 { 2 * usize::next_power_of_two(t - 8) } else { 2 }
}

macro_rules! mix {
    ($($name:ident: $t:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            r: *mut f32, last: *const f32, last_inject: *const f32, norm: *const f32,
            down: *const u32, down_scale: *const u16, up: *const u32, up_scale: *const u16,
            mixed: *mut f32, mixed_q: *mut i8, mixed_scale: *mut f32, inject: *mut f32, parts: *mut f32, counter: *mut u32,
            next_a: *const u32, next_b: *const u32, bytes_a: u32, bytes_b: u32,
        ) {
            unsafe {
                // the cores that `mix` leaves free. They wait until it has its own weights
                if hidden(block()) >= BLOCKS {
                    if bytes_a > 0 {
                        wait_for_others(counter, BLOCKS as u32);
                        fetch(BLOCKS, Next([next_a, next_b], [bytes_a as usize, bytes_b as usize]));
                    }
                    return;
                }
                mix::<$t, { batch_p1($t) }, { batch_p2($t) }>(Args {
                    r, last, last_inject, norm, down, down_scale, up, up_scale, mixed, mixed_q, mixed_scale, inject, parts, counter,
                })
            }
        }
    )*};
}
mix! {
    mix_1: 1;
    mix_2: 2;
    mix_3: 3;
    mix_4: 4;
    mix_5: 5;
    mix_6: 6;
    mix_7: 7;
    mix_8: 8;
    mix_9: 9;
    mix_10: 10;
    mix_11: 11;
    mix_12: 12;
    mix_13: 13;
    mix_14: 14;
    mix_15: 15;
    mix_16: 16;
}
