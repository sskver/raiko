//! The n-gram embedding, after its matrix: `gate` adds it to every stream as far as the stream asks for it, `conv` adds a
//! convolution over the tokens 9, 6, 3 and 0 before.

use crate::shape::{D, HC, N, RING};
use crate::volta::*;

pub const THREADS: usize = if N == 2048 { 1024 } else { 640 };
/// Values of a stream for each thread.
const EACH: usize = N / THREADS;

/// A block of THREADS for each token and stream. Also does the write the last layer left to do.
#[inline(always)]
unsafe fn gate(
    r: *mut f32,             // [T][D]
    last: *const f32,        // [T][N]
    last_inject: *const f32, // [T][HC]
    input: *const f32,       // [T][D + N]: keys, then the values
    key_norm: *const f32,    // [D]
    query_norm: *const f32,  // [D]
    conv_norm: *const f32,   // [D]
    history: *mut f32,       // [RING][D]
    position: usize,
) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let (token, stream) = (block() / HC, block() % HC);
        let gain = 2.0 * sigmoid(load_f32(last_inject.add(token * HC + stream)) * (1.0 / HC as f32));
        // the block's sum of a value a thread
        let sum = |v: f32, slot: usize| {
            put_f32(sm + slot * 128 + t / 32 * 4, lane_sum(v, 32));
            barrier();
            let (mut s, mut i) = (0.0, 0);
            while i < THREADS / 128 {
                let v = get4_f32(sm + slot * 128 + i * 16);
                s += v[0] + v[1] + v[2] + v[3];
                i += 1;
            }
            s
        };
        let input = input.add(token * (D + N));
        let (mut x, mut key, mut value) = ([0f32; EACH], [0f32; EACH], [0f32; EACH]);
        let mut i = 0;
        while i < EACH {
            let c = i * THREADS + t;
            x[i] = fma(load_f32(last.add(token * N + c)), gain, read(r.add(token * D + stream * N + c)));
            key[i] = load_f32(input.add(stream * N + c));
            value[i] = load_f32(input.add(D + c));
            i += 1;
        }
        let square = |v: &[f32; EACH]| {
            let (mut s, mut i) = (v[0] * v[0], 1);
            while i < EACH {
                s += v[i] * v[i];
                i += 1;
            }
            s
        };
        let rms = |v: f32| inverse_sqrt(fma(v, 1.0 / N as f32, 1e-6));
        let nk = rms(sum(square(&key), 0));
        let nx = rms(sum(square(&x), 1));
        let (mut dot, mut i) = (0.0, 0);
        while i < EACH {
            let c = stream * N + i * THREADS + t;
            dot = fma(key[i] * nk * load_f32(key_norm.add(c)), x[i] * nx * load_f32(query_norm.add(c)), dot);
            i += 1;
        }
        const ROOT: f32 = if N == 2048 { 0.022_097_087 } else { 0.019_764_235 }; // 1 / sqrt(N)
        let like = sum(dot, 2) * ROOT;
        let size = larger(abs(like), 1e-6);
        let root = size * inverse_sqrt(size);
        let open = sigmoid(if like < 0.0 { -root } else { root });
        let nv = rms(sum(square(&value) * open * open, 3));
        let mut i = 0;
        while i < EACH {
            let c = stream * N + i * THREADS + t;
            let v = value[i] * open;
            store_if(true, r.add(token * D + c), x[i] + v);
            store_if(true, history.add((position + token) % RING * D + c), v * nv * load_f32(conv_norm.add(c)));
            i += 1;
        }
    }
}

/// D / 256 blocks of 256 threads for each token, a value each.
#[inline(always)]
unsafe fn conv(r: *mut f32, history: *const f32, weights: *const f32, position: usize) {
    unsafe {
        let (token, c) = (block() / (D / 256), block() % (D / 256) * 256 + thread());
        let (mut sum, mut j) = (0.0, 0);
        while j < 4 {
            let row = (position + token + RING - (3 - j) * 3) % RING;
            sum = fma(load_f32(weights.add(c * 4 + j)), load_f32(history.add(row * D + c)), sum);
            j += 1;
        }
        let at = r.add(token * D + c);
        store_if(true, at, read(at) + silu(sum));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ngram_gate(
    r: *mut f32, last: *const f32, last_inject: *const f32, input: *const f32, key_norm: *const f32, query_norm: *const f32,
    conv_norm: *const f32, history: *mut f32, position: u32,
) {
    unsafe { gate(r, last, last_inject, input, key_norm, query_norm, conv_norm, history, position as usize) }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ngram_conv(r: *mut f32, history: *const f32, weights: *const f32, position: u32) {
    unsafe { conv(r, history, weights, position as usize) }
}
