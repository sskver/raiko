//! The image part between its matrices, which kernels/tile.rs multiplies: norms, attention from every patch to every
//! other, and what is added up.

use crate::shape::{EYE_FF, EYE_HEAD, EYE_HEADS, EYE_ROOM, EYE_W as W};
use crate::tensor::*;
use crate::volta::*;

/// Layer norm: out = (x - mean) / deviation * w + b, as f16. Grid patches, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn eye_norm(x: *const f32, w: *const f32, b: *const f32, out: *mut u16) {
    unsafe {
        let (t, sm, patch) = (thread(), shared(), block());
        const EACH: usize = W.div_ceil(256);
        let mut v = [0f32; EACH];
        let mut i = 0;
        while i < EACH {
            let c = i * 256 + t;
            // the last round is a half one
            v[i] = if c < W { load_f32(x.add(patch * W + c)) } else { 0.0 };
            i += 1;
        }
        // the sum of what each thread has, over the block
        let total = |v: f32, at: usize| {
            put_f32(at + t / 32 * 4, lane_sum(v, 32));
            barrier();
            let (mut sum, mut i) = (0.0, 0);
            while i < 8 {
                sum += get_f32(at + i * 4);
                i += 1;
            }
            sum
        };
        let (mut sum, mut i) = (0.0, 0);
        while i < EACH {
            sum += v[i];
            i += 1;
        }
        let mean = total(sum, sm) * (1.0 / W as f32);
        let (mut sum, mut i) = (0.0, 0);
        while i < EACH {
            let d = if i * 256 + t < W { v[i] - mean } else { 0.0 };
            v[i] = d;
            sum = fma(d, d, sum);
            i += 1;
        }
        let by = inverse_sqrt(total(sum, sm + 32) * (1.0 / W as f32) + 1e-6);
        let mut i = 0;
        while i < EACH {
            let c = i * 256 + t;
            let at = if c < W { c } else { 0 };
            store_half_if(c < W, out.add(patch * W + at), fma(v[i] * by, load_f32(w.add(at)), load_f32(b.add(at))));
            i += 1;
        }
    }
}

/// x += y + b. Grid patches * W / 128, block 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn eye_add(x: *mut f32, y: *const f32, b: *const f32) {
    unsafe {
        let i = block() * 128 + thread();
        let at = x.add(i);
        store_if(true, at, read(at) + (load_f32(y.add(i)) + load_f32(b.add(i % W))));
    }
}

/// The two kinds of GELU, of y + b, as f16. `width` values a row. Grid rows * width / 128, block 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn eye_gelu(y: *const f32, b: *const f32, out: *mut u16, width: u32, exact: u32) {
    unsafe {
        let (i, width) = (block() * 128 + thread(), width as usize);
        core::hint::assert_unchecked(width > 0);
        let x = load_f32(y.add(i)) + load_f32(b.add(i % width));
        // half of 1 + tanh u is the sigmoid of 2 u
        let rough = x * sigmoid(1.595_769_1 * fma(0.044715 * x * x, x, x));
        // Abramowitz and Stegun 7.1.26, as in src/model/image.rs
        let z = larger(x, -x) * core::f32::consts::FRAC_1_SQRT_2;
        let k = inverse(fma(z, 0.3275911, 1.0));
        let poly = fma(fma(fma(fma(1.061_405_4, k, -1.453_152), k, 1.421_413_7), k, -0.284_496_72), k, 0.254_829_6) * k;
        let below = 0.5 * poly * exp(-z * z);
        let fine = x * if x > 0.0 { 1.0 - below } else { below };
        store_half_if(true, out.add(i), if exact != 0 { fine } else { rough });
    }
}

/// Takes the queries, keys and values of some patches apart, with their bias, turns the first two by the patch's place, and
/// makes the queries smaller by the root of a head's width. out: f16 [3][HEADS][room][EYE_ROOM]. turns: [patches][cosines,
/// sines]. Grid patches * 3, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn eye_split(qkv: *const f32, b: *const f32, turns: *const f32, out: *mut u16, first: u32, room: u32) {
    unsafe {
        let (t, row, which) = (thread(), block() / 3, block() % 3);
        let patch = first as usize + row;
        const HALF: usize = EYE_HEAD / 2;
        let mut i = 0;
        while i < W.div_ceil(256) {
            let c = i * 256 + t;
            let at = if c < W { c } else { 0 };
            let (head, j) = (at / EYE_HEAD, at % EYE_HEAD);
            let value = |j: usize| {
                let c = which * W + head * EYE_HEAD + j;
                load_f32(qkv.add(row * 3 * W + c)) + load_f32(b.add(c))
            };
            let (own, other) = (value(j), value((j + HALF) % EYE_HEAD));
            let turn = turns.add(patch * EYE_HEAD + j % HALF);
            let (cos, sin) = (load_f32(turn), load_f32(turn.add(HALF)));
            let turned = own * cos + if j < HALF { -other } else { other } * sin;
            let v = if which == 2 { own } else { turned };
            let v = if which == 0 { v * 0.117_851_13 } else { v };
            store_half_if(c < W, out.add(((which * EYE_HEADS + head) * room as usize + patch) * EYE_ROOM + j), v);
            i += 1;
        }
    }
}

/// Queries of a block, keys at a time.
const QUERIES: usize = 128;
const KEYS: usize = 64;
/// Values from a row to the next, 8 more than there are so that the lanes read other banks.
const PITCH: usize = EYE_ROOM + 8;
const WEIGHTS: usize = 16 + 8;
/// Pieces of 16 values in a row.
const ACROSS: usize = EYE_ROOM / 16;

/// Every patch looks at all `n`. A warp has 16 queries of a head, and goes through the keys 16 at a time: scores, their
/// weights, and the values' share, which gets smaller whenever a larger score than all before turns up.
/// qkv: as `eye_split` leaves them. out: f16 [patches][W]. Grid HEADS * n / QUERIES (rounded up), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn eye_attend(qkv: *const u16, out: *mut u16, n: u32, room: u32) {
    unsafe {
        let (t, sm, n, room) = (thread(), shared(), n as usize, room as usize);
        let (warp, lane) = (t / 32, t % 32);
        let (head, first) = (block() % EYE_HEADS, block() / EYE_HEADS * QUERIES);
        let part = |which: usize| qkv.add((which * EYE_HEADS + head) * room * EYE_ROOM);
        let (keys, values) = (part(1), part(2));

        let rows = sm; // f16 [2][KEYS][PITCH]: keys, values
        let queries = rows + 2 * KEYS * PITCH * 2; // f16 [QUERIES][PITCH], and then, for each warp:
        let own = queries + warp * 16 * PITCH * 2; // its scores, 16 rows of 20 floats
        let weights = own + 1280; // f16 [16][WEIGHTS]
        let scales = weights + 16 * WEIGHTS * 2; // [16]

        // 8 values for a thread each time
        let mut i = 0;
        while i < QUERIES * EYE_ROOM / 8 / 256 {
            let e = i * 256 + t;
            let (row, c) = (e / (EYE_ROOM / 8), e % (EYE_ROOM / 8));
            let from = if first + row < n { first + row } else { 0 };
            put4(queries + (row * PITCH + c * 8) * 2, load4(part(0).add(from * EYE_ROOM + c * 8) as *const u32));
            i += 1;
        }
        barrier();
        let mut a = [[0u32; 8]; ACROSS];
        let mut d = 0;
        while d < ACROSS {
            a[d] = load_inputs(own + d * 32, PITCH);
            d += 1;
        }
        warp_sync();
        // the sums stay in the registers the tensor cores use. Which rows those are for, one of their loads tells
        let mut i = 0;
        while i < 8 {
            let e = i * 32 + lane;
            put_f32(own + (e / 16 * 20 + e % 16) * 4, (e / 16) as f32);
            i += 1;
        }
        warp_sync();
        let row_of = load_sums(own).map(|r| scales + r as usize * 4);
        warp_sync();

        const LOADS: usize = 2 * KEYS * EYE_ROOM / 8 / 256;
        let place = |i: usize| {
            let e = i * 256 + t;
            let (row, c) = (e / (EYE_ROOM / 8), e % (EYE_ROOM / 8));
            (row, c)
        };
        let fetch = |from: usize| {
            let mut x = [[0u32; 4]; LOADS];
            let mut i = 0;
            while i < LOADS {
                let (row, c) = place(i);
                let key = from + row % KEYS;
                let key = if key < n { key } else { 0 };
                let of = if row < KEYS { keys } else { values };
                x[i] = load4(of.add(key * EYE_ROOM + c * 8) as *const u32);
                i += 1;
            }
            x
        };
        let mut next = fetch(0);
        // for this lane's row: the largest score so far, and the sum of the weights
        let (mut most, mut total) = (-1e30f32, 0f32);
        let mut sum = [[0f32; 8]; ACROSS];
        let (row, side) = (lane / 2, lane % 2);
        let mut from = 0;
        while from < n {
            barrier();
            let mut i = 0;
            while i < LOADS {
                let (row, c) = place(i);
                put4(rows + (row * PITCH + c * 8) * 2, next[i]);
                i += 1;
            }
            barrier();
            // on their way while these are multiplied
            next = fetch(from + KEYS);
            let mut c = 0;
            while c < KEYS / 16 {
                let at = rows + c * 16 * PITCH * 2;
                let mut s = [0f32; 8];
                let mut d = 0;
                while d < ACROSS {
                    multiply(a[d], load_weights(at + d * 32, PITCH), &mut s);
                    d += 1;
                }
                store_sums(own, s);
                warp_sync();
                // a row for two lanes
                let mine = own + (row * 20 + side * 8) * 4;
                let (x, y) = (get4_f32(mine), get4_f32(mine + 16));
                let mut v = [x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]];
                let mut top = -1e30;
                let mut j = 0;
                while j < 8 {
                    v[j] = if from + c * 16 + side * 8 + j < n { v[j] } else { -1e30 };
                    top = larger(top, v[j]);
                    j += 1;
                }
                let top = larger(most, larger(top, value_from_lane(top, 1)));
                let scale = exp(most - top);
                let mut more = 0.0;
                let mut j = 0;
                while j < 8 {
                    // 0 for those that are not there
                    v[j] = exp(v[j] - top);
                    more += v[j];
                    j += 1;
                }
                total = fma(total, scale, more + value_from_lane(more, 1));
                most = top;
                let to = weights + (row * WEIGHTS + side * 8) * 2;
                put4(to, [pack(v[0], v[1]), pack(v[2], v[3]), pack(v[4], v[5]), pack(v[6], v[7])]);
                put_f32(scales + row * 4, scale);
                warp_sync();
                let p = load_inputs(weights, WEIGHTS);
                let scale = row_of.map(|at| get_f32(at));
                let mut d = 0;
                while d < ACROSS {
                    let mut r = 0;
                    while r < 8 {
                        sum[d][r] *= scale[r];
                        r += 1;
                    }
                    multiply_values(p, load_values(at + (KEYS * PITCH + d * 16) * 2, PITCH), &mut sum[d]);
                    d += 1;
                }
                warp_sync();
                c += 1;
            }
            from += KEYS;
        }
        put_f32(scales + row * 4, inverse(total));
        let mut d = 0;
        while d < ACROSS {
            store_sums(own, sum[d]);
            warp_sync();
            let mut h = 0;
            while h < 2 {
                let e = lane + h * 32;
                let (row, c) = (e / 4, d * 16 + e % 4 * 4);
                let patch = first + warp * 16 + row;
                let there = patch < n && c < EYE_HEAD;
                let to = out.add(if there { patch * W + head * EYE_HEAD + c } else { 0 });
                let (v, by) = (get4_f32(own + (row * 20 + e % 4 * 4) * 4), get_f32(scales + row * 4));
                let mut j = 0;
                while j < 4 {
                    store_half_if(there, to.add(j), v[j] * by);
                    j += 1;
                }
                h += 1;
            }
            warp_sync();
            d += 1;
        }
    }
}

const _: () = {
    assert!(EYE_HEAD == 72 && EYE_ROOM == 80 && W == EYE_HEADS * EYE_HEAD, "eye_split has the root of 72 in it");
    assert!(EYE_FF.is_multiple_of(128) && W.is_multiple_of(128), "whole blocks");
};
