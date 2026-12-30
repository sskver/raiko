//! What the drafter does between its matrices (src/dflash.rs has the plain version). A draft is always 8 rows.

use core::hint::assert_unchecked;

use crate::dense::{bf16_row, load_bf16_row};
use crate::volta::*;

const N: usize = 2048;
const ROWS: usize = 8;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HD: usize = 128;
const GROUPS: usize = 128; // 16 values share a dynamic weight
const HIDDEN: usize = 6144;
const TAPS: usize = 5;
const MAXT: usize = 8;
/// Real tokens it can look back at, in a ring; after them come the draft's own rows.
const RING: usize = 2048;
const KEYS: usize = 128; // slots of the ring for one block
const SHARES: usize = RING / KEYS + 1;

/// y [T][N] = W x: W bf16 [N][TAPS][N], x [TAPS][stride][N]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn draft_fuse(w: *const u32, x: *const f32, y: *mut f32, t: u32, stride: u32) {
    unsafe {
        let (warp, lane) = (thread() / 32, thread() % 32);
        let row = block() * (threads() / 32) + warp;
        let mut sum = [0f32; MAXT];
        let (mut i, taps) = (0, times(TAPS));
        while i < taps {
            let w = load_bf16_row(w, row * TAPS + i, lane);
            let mut k = 0;
            while k < MAXT {
                if k < t as usize {
                    sum[k] += bf16_row(w, x.add((i * stride as usize + k) * N), lane);
                }
                k += 1;
            }
            i += 1;
        }
        let mut k = 0;
        while k < MAXT {
            let v = lane_sum(sum[k], 32);
            store_if(lane == 0 && k < t as usize, y.add(k * N + row), v);
            k += 1;
        }
    }
}

/// The RMS norm of a block's row, 8 values a thread, and its int8 version.
#[inline(always)]
unsafe fn norm_row(v: [f32; 8], gamma: *const f32, x: *mut f32, xq: *mut i8, xs: *mut f32) {
    unsafe {
        let (t, row, sm) = (thread(), block(), shared());
        let (mut sum, mut i) = (0.0, 0);
        while i < 8 {
            sum = fma(v[i], v[i], sum);
            i += 1;
        }
        put_f32(sm + t / 32 * 4, lane_sum(sum, 32));
        barrier();
        let (mut sum, mut i) = (0.0, 0);
        while i < 8 {
            sum += get_f32(sm + i * 4);
            i += 1;
        }
        let r = inverse_sqrt(fma(sum, 1.0 / N as f32, 1e-6));
        let mut i = 0;
        while i < 8 {
            let c = i * 256 + t;
            let v = v[i] * r * load_f32(gamma.add(c));
            let (q, s) = quantize(v, 127.0);
            let at = row * N + c;
            store_if(true, x.add(at), v);
            store_byte_if(true, xq.add(at), q);
            store_if(t % 32 == 0, xs.add(at / 32), s);
            i += 1;
        }
    }
}

/// Blocks: a row each, 256 threads, 32 bytes of shared memory.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn draft_norm(h: *const f32, gamma: *const f32, x: *mut f32, xq: *mut i8, xs: *mut f32) {
    unsafe {
        let mut v = [0f32; 8];
        let mut i = 0;
        while i < 8 {
            v[i] = load_f32(h.add(block() * N + i * 256 + thread()));
            i += 1;
        }
        norm_row(v, gamma, x, xq, xs)
    }
}

/// A value of the two-tap convolution. `dynamic`: [ROWS][4 GROUPS], of which this one uses 2 GROUPS; base: [2][N]
#[inline(always)]
unsafe fn convolve(x: *const f32, dynamic: *const f32, base: *const f32, row: usize, c: usize) -> f32 {
    unsafe {
        let d = dynamic.add(row * 4 * GROUPS + c / (N / GROUPS));
        let now = load_f32(x.add(row * N + c)) * (load_f32(base.add(c)) + load_f32(d));
        let before = load_f32(x.add(if row > 0 { row - 1 } else { 0 } * N + c)) * (load_f32(base.add(N + c)) + load_f32(d.add(GROUPS)));
        now + if row > 0 { before } else { 0.0 }
    }
}

/// Grid ROWS * 8, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn draft_conv(x: *const f32, dynamic: *const f32, base: *const f32, xq: *mut i8, xs: *mut f32) {
    unsafe {
        let at = block() * 256 + thread();
        let (q, s) = quantize(convolve(x, dynamic, base, at / N, at % N), 127.0);
        store_byte_if(true, xq.add(at), q);
        store_if(at % 32 == 0, xs.add(at / 32), s);
    }
}

/// h += convolution of y, then what the next part reads: the norm of h. Blocks as in `draft_norm`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn draft_add(
    y: *const f32, dynamic: *const f32, base: *const f32, h: *mut f32, gamma: *const f32, x: *mut f32, xq: *mut i8, xs: *mut f32,
) {
    unsafe {
        let mut v = [0f32; 8];
        let mut i = 0;
        while i < 8 {
            let c = i * 256 + thread();
            let at = h.add(block() * N + c);
            v[i] = read(at) + convolve(y, dynamic.add(2 * GROUPS), base.add(2 * N), block(), c);
            store_if(true, at, v[i]);
            i += 1;
        }
        norm_row(v, gamma, x, xq, xs)
    }
}

/// rows: [ROWS][gate HIDDEN | up HIDDEN]; grid ROWS * 24, block 256
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn draft_gate(rows: *const f32, xq: *mut i8, xs: *mut f32) {
    unsafe {
        let at = block() * 256 + thread();
        let row = rows.add(at / HIDDEN * 2 * HIDDEN + at % HIDDEN);
        let (q, s) = quantize(silu(load_f32(row)) * load_f32(row.add(HIDDEN)), 127.0);
        store_byte_if(true, xq.add(at), q);
        store_if(at % 32 == 0, xs.add(at / 32), s);
    }
}

/// One lane's 4 values of a head: normed, then turned by its position. `rope` is that position's cosines and sines.
#[inline(always)]
unsafe fn turn(x: *const f32, gamma: *const f32, rope: *const f32, lane: usize) -> [f32; 4] {
    unsafe {
        let four = |p: *const f32| load4(p as *const u32).map(f32::from_bits);
        let (at, i) = (lane * 4, lane % 16 * 4);
        // the other half of the pairs is 64 values away
        let other = at ^ (HD / 2);
        let (a, b, ga, gb) = (four(x.add(at)), four(x.add(other)), four(gamma.add(at)), four(gamma.add(other)));
        let (cos, sin) = (four(rope.add(i)), four(rope.add(HD / 2 + i)));
        let sum = lane_sum(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3], 32);
        let r = inverse_sqrt(fma(sum, 1.0 / HD as f32, 1e-6));
        let sign = if lane < 16 { -r } else { r };
        let mut v = [0f32; 4];
        let mut j = 0;
        while j < 4 {
            v[j] = a[j] * ga[j] * cos[j] * r + b[j] * gb[j] * sin[j] * sign;
            j += 1;
        }
        v
    }
}

/// Stores keys and values. rows: [T][stride], with [KV_HEADS][HD] keys and as many values for each layer; k, v: f16
/// [layer][RING + ROWS][KV_HEADS][HD]. Token t goes to slot first + (position + t) % slots. Grid T * layers, block 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn draft_remember(
    rows: *const f32, stride: u32, gammas: *const f32, rope: *const f32, k: *mut u16, v: *mut u16, layers: u32, first: u32,
    position: u32, slots: u32,
) {
    unsafe {
        // or the compiler wants to panic
        assert_unchecked(layers > 0 && slots > 0);
        let (layers, warp, lane) = (layers as usize, thread() / 32, thread() % 32);
        let (t, layer, head) = (block() / layers, block() % layers, warp % KV_HEADS);
        let row = rows.add(t * stride as usize + layer * 2 * KV_HEADS * HD + head * HD);
        let slot = first as usize + (position as usize + t) % slots as usize;
        let at = ((layer * (RING + ROWS) + slot) * KV_HEADS + head) * HD + lane * 4;
        let key = turn(row, gammas.add(layer * HD), rope.add(t * HD), lane);
        let value = load4(row.add(KV_HEADS * HD + lane * 4) as *const u32);
        let is_key = warp < KV_HEADS;
        let mut j = 0;
        while j < 4 {
            store_half_if(is_key, k.add(at + j), key[j]);
            store_half_if(!is_key, v.add(at + j), f32::from_bits(value[j]));
            j += 1;
        }
    }
}

/// One share of the keys for a row and the 8 heads of a key head, a warp each. rows: [ROWS][stride], queries first;
/// part: [ROWS][HEADS][SHARES][HD]; sums: [ROWS][HEADS][SHARES][2], the weights' sum and the largest score.
/// Grid ROWS * KV_HEADS * shares, block 256. The last share is the draft's own rows, the others are of the ring.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn draft_attend(
    rows: *const f32, stride: u32, gamma: *const f32, rope: *const f32, k: *const u16, v: *const u16, part: *mut f32, sums: *mut f32,
    shares: u32, position: u32,
) {
    unsafe {
        assert_unchecked(shares > 0);
        let (shares, start) = (shares as usize, position as usize);
        let (warp, lane) = (thread() / 32, thread() % 32);
        let (share, kv, row) = (block() % shares, block() / shares % KV_HEADS, block() / shares / KV_HEADS);
        let head = kv * (HEADS / KV_HEADS) + warp;
        let q = turn(rows.add(row * stride as usize + head * HD), gamma, rope.add(row * HD), lane);
        let own = share == shares - 1;
        let first = if own { RING } else { share * KEYS };
        let count = if own { ROWS } else { KEYS };

        const ROOT: f32 = 0.088_388_35; // 1 / sqrt(HD)
        let (mut most, mut sum, mut acc) = (-1e30, 0.0, [0f32; 4]);
        let mut e = 0;
        while e < count {
            // all are asked for before the first is used
            let (mut keys, mut values) = ([[0u32; 2]; 4], [[0u32; 2]; 4]);
            let mut i = 0;
            while i < 4 {
                let at = ((first + e + i) * KV_HEADS + kv) * HD + lane * 4;
                keys[i] = load2(k.add(at) as *const u32);
                values[i] = load2(v.add(at) as *const u32);
                i += 1;
            }
            let mut i = 0;
            while i < 4 {
                let slot = first + e + i;
                // the ring's slot holds the newest token of its number; later drafts stay unseen
                let back = (start + 2 * RING - 1 - slot % RING) % RING + 1;
                let seen = if own { slot - RING <= row } else { back <= start && back + row < RING };
                let (a, b) = (keys[i][0], keys[i][1]);
                let dot = fma(half(a), q[0], fma(half(a >> 16), q[1], fma(half(b), q[2], half(b >> 16) * q[3])));
                let score = lane_sum(dot, 32) * ROOT;
                let now = if seen { larger(most, score) } else { most };
                let (decay, weight) = (exp(most - now), if seen { exp(score - now) } else { 0.0 });
                most = now;
                sum = fma(sum, decay, weight);
                let (a, b) = (values[i][0], values[i][1]);
                acc[0] = fma(acc[0], decay, weight * half(a));
                acc[1] = fma(acc[1], decay, weight * half(a >> 16));
                acc[2] = fma(acc[2], decay, weight * half(b));
                acc[3] = fma(acc[3], decay, weight * half(b >> 16));
                i += 1;
            }
            e += 4;
        }
        let at = (row * HEADS + head) * SHARES + share;
        store4(part.add(at * HD + lane * 4), acc);
        store_if(lane == 0, sums.add(at * 2), sum);
        store_if(lane == 0, sums.add(at * 2 + 1), most);
    }
}

/// Puts the shares together. Grid ROWS * HEADS / 2, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn draft_gather(part: *const f32, sums: *const f32, y: *mut i8, y_scale: *mut f32, shares: u32) {
    unsafe {
        let at = block() * 256 + thread();
        let (head, c, shares) = (at / HD, at % HD, shares as usize);
        let (part, sums) = (part.add(head * SHARES * HD + c), sums.add(head * SHARES * 2));
        let (mut most, mut s) = (-1e30, 0);
        while s < shares {
            most = larger(most, load_f32(sums.add(s * 2 + 1)));
            s += 1;
        }
        let (mut sum, mut o, mut s) = (0.0, 0.0, 0);
        while s < shares {
            let w = exp(load_f32(sums.add(s * 2 + 1)) - most);
            sum = fma(w, load_f32(sums.add(s * 2)), sum);
            o = fma(w, load_f32(part.add(s * HD)), o);
            s += 1;
        }
        let (q, s) = quantize(o / sum, 127.0);
        store_byte_if(true, y.add(at), q);
        store_if(at % 32 == 0, y_scale.add(at / 32), s);
    }
}
