//! The recurrent state for long passes, CHUNK tokens at a time on the tensor cores. Token after token (recurrent.rs) it is
//!   d = beta (v - keep k.s)    s = keep s + k d    y = q.s
//! and every token waits for the one before. Written out over a chunk, all that needs the state needs only the one before
//! the chunk, S:
//!   r = v - P K S    d = T r    y = P Q S + M r    S after it = P(all) S + (D K)^T d
//! P(i): what is kept of S up to token i, D(i): what is kept of token i to the end. T and M are lower triangles, made of
//! k.k, q.k, beta and keep alone: `chunk_solve` does that for all chunks at once, and `chunk_run` the rest in order.
//! The idea of doing it so on a V100 is from NInfer Volta (github.com/azg-dev/ninfer-volta); the code is not.

use crate::shape::{CHUNK, HS as S, LOG, NCH as CHANNELS, NKH as KEYS, NVH as VALUES};
use crate::tensor::*;
use crate::volta::*;

// a token's row in `ready`, see recurrent.rs
const READY: usize = CHANNELS + 128;
const BETA: usize = CHANNELS + KEYS;
const KEEP: usize = BETA + VALUES;

/// Values from a row to the next in shared memory: 8 more than there are, so that the lanes read other banks.
const PITCH: usize = S + 8;
const TRIANGLE: usize = CHUNK + 8;
/// Value heads that share a key head.
const HEADS: usize = VALUES / KEYS;
/// Columns of the state a block of `chunk_run` takes.
const COLUMNS: usize = 32;
const WIDE: usize = COLUMNS + 8;
/// A 16 x 16 matrix as `store_sums` leaves it.
const PIECE: usize = 16 * 20 * 4;

/// f32 [CHUNK][S] of `ready` as f16 to shared memory. 256 threads. Tokens that do not exist are zeros.
#[inline(always)]
unsafe fn put_rows(from: *const f32, first: usize, tokens: usize, to: usize) {
    unsafe {
        let t = thread();
        let mut i = 0;
        while i < CHUNK * S / 1024 {
            let e = i * 1024 + t * 4;
            let (row, c) = (e / S, e % S);
            let live = first + row < tokens;
            let v = load4(from.add(if live { first + row } else { 0 } * READY + c) as *const u32).map(f32::from_bits);
            let v = v.map(|v| if live { v } else { 0.0 });
            let at = to + (row * PITCH + c) * 2;
            put2(at, [pack(v[0], v[1]), pack(v[2], v[3])]);
            i += 1;
        }
    }
}

/// `rows` rows of `width` values f16, `pitch` apart in shared memory and without gaps in the other. 256 threads.
#[inline(always)]
unsafe fn flush(at: usize, pitch: usize, rows: usize, width: usize, to: *mut u16) {
    unsafe {
        let mut e = thread() * 8;
        while e < rows * width {
            let v = get4(at + (e / width * pitch + e % width) * 2);
            store4(to.add(e) as *mut f32, v.map(f32::from_bits));
            e += 256 * 8;
        }
    }
}

/// For every chunk and key head, and the two value heads that share it: k and q as f16, T and M, P and D.
/// Grid chunks * KEYS, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn chunk_solve(
    ready: *const f32,
    rows: *mut u16,   // [chunks][KEYS][2][CHUNK][S]: k, q
    solve: *mut u16,  // [chunks][VALUES][2][CHUNK][CHUNK]: T, M
    decay: *mut f32,  // [chunks][VALUES][2][CHUNK]: P, D
    tokens: u32,
) {
    unsafe {
        let (t, sm, tokens) = (thread(), shared(), tokens as usize);
        let (warp, lane) = (t / 32, t % 32);
        let (chunk, g) = (block() / KEYS, block() % KEYS);
        let first = chunk * CHUNK;
        let k = sm;
        let q = k + CHUNK * PITCH * 2;
        let out = sm; // when those are used up: f16 [HEADS][2][CHUNK][TRIANGLE], T and M
        let grams = out + HEADS * 2 * CHUNK * TRIANGLE * 2; // [2][4][4] pieces: k.k, then q.k, token by token
        let gates = grams + 2 * 16 * PIECE; // [HEADS][2][CHUNK]: beta, keep

        put_rows(ready.add((KEYS + g) * S), first, tokens, k);
        put_rows(ready.add(g * S), first, tokens, q);
        barrier();
        let place = rows.add((chunk * KEYS + g) * 2 * CHUNK * S);
        flush(k, PITCH, CHUNK, S, place);
        flush(q, PITCH, CHUNK, S, place.add(CHUNK * S));
        let mut i = 0;
        while i < 4 {
            let piece = i * 8 + warp;
            let (a, r, c) = (if piece < 16 { k } else { q }, piece % 16 / 4, piece % 4);
            let mut s = [0f32; 8];
            let mut d = 0;
            while d < S / 16 {
                multiply(load_inputs(a + (r * 16 * PITCH + d * 16) * 2, PITCH), load_weights(k + (c * 16 * PITCH + d * 16) * 2, PITCH), &mut s);
                d += 1;
            }
            store_sums(grams + piece * PIECE, s);
            i += 1;
        }
        barrier();

        let i = t % CHUNK;
        let live = first + i < tokens;
        let mut v = 0;
        while v < HEADS {
            let at = ready.add(if live { first + i } else { 0 } * READY + g + v * KEYS);
            put_f32_if(t < CHUNK, gates + (v * 2 * CHUNK + i) * 4, if live { load_f32(at.add(BETA)) } else { 0.0 });
            put_f32_if(t < CHUNK, gates + ((v * 2 + 1) * CHUNK + i) * 4, if live { load_f32(at.add(KEEP)) } else { 1.0 });
            v += 1;
        }
        barrier();

        // a column of T for 4 lanes, each with every fourth row, and for both heads: they need the same products
        let (j, part) = (t / 4, t % 4);
        // what is left of this column's earlier values when token i comes
        let mut u = [[0f32; CHUNK / 4]; HEADS];
        let mut i = 0;
        let steps = times(CHUNK);
        while i < steps {
            let gram = |which: usize| {
                let (mut v, mut n) = ([0f32; CHUNK / 4], 0);
                while n < CHUNK / 4 {
                    let j = n * 4 + part;
                    v[n] = get_f32(grams + (which * 16 + i / 16 * 4 + j / 16) * PIECE + (i % 16 * 20 + j % 16) * 4);
                    n += 1;
                }
                v
            };
            // in four parts that need not wait for each other
            let dot = |a: &[f32; CHUNK / 4], b: &[f32; CHUNK / 4]| {
                let (mut sum, mut n) = ([0f32; 4], 0);
                while n < CHUNK / 4 {
                    sum[n % 4] = fma(a[n], b[n], sum[n % 4]);
                    n += 1;
                }
                (sum[0] + sum[1]) + (sum[2] + sum[3])
            };
            let (kk, qk) = (gram(0), gram(1));
            let (mut x, mut v) = ([0f32; HEADS], 0);
            while v < HEADS {
                let (keep, mut n) = (get_f32(gates + ((v * 2 + 1) * CHUNK + i) * 4), 0);
                while n < CHUNK / 4 {
                    u[v][n] *= keep;
                    n += 1;
                }
                x[v] = dot(&u[v], &kk);
                v += 1;
            }
            let x = [lane_sum(x[0], 4), lane_sum(x[1], 4)];
            let (mut y, mut v) = ([0f32; HEADS], 0);
            while v < HEADS {
                let value = get_f32(gates + (v * 2 * CHUNK + i) * 4) * (if i == j { 1.0 } else { 0.0 } - x[v]);
                let mut n = 0;
                while n < CHUNK / 4 {
                    u[v][n] = if n * 4 + part == i { value } else { u[v][n] };
                    n += 1;
                }
                y[v] = dot(&u[v], &qk);
                put_half_if(part == 0, out + ((v * 2 * CHUNK + i) * TRIANGLE + j) * 2, value);
                v += 1;
            }
            let y = [lane_sum(y[0], 4), lane_sum(y[1], 4)];
            let mut v = 0;
            while v < HEADS {
                put_half_if(part == 0, out + (((v * 2 + 1) * CHUNK + i) * TRIANGLE + j) * 2, y[v]);
                v += 1;
            }
            i += 1;
        }
        barrier();
        let mut v = 0;
        while v < times(HEADS) {
            let place = chunk * VALUES + g + v * KEYS;
            let i = t % CHUNK;
            let (mut before, mut after, mut n) = (1.0, 1.0, 0);
            while n < times(CHUNK) {
                let keep = get_f32(gates + ((v * 2 + 1) * CHUNK + n) * 4);
                before *= if n <= i { keep } else { 1.0 };
                after *= if n > i { keep } else { 1.0 };
                n += 1;
            }
            let to = decay.add(place * 2 * CHUNK + i);
            store_if(t < CHUNK, to, before);
            store_if(t < CHUNK, to.add(CHUNK), after);
            flush(out + v * 2 * CHUNK * TRIANGLE * 2, TRIANGLE, 2 * CHUNK, CHUNK, solve.add(place * 2 * CHUNK * CHUNK));
            v += 1;
        }
    }
}

/// The state over all chunks, COLUMNS columns of a value head for a block of 256 threads. It stays in registers, 16 rows
/// for a warp. Grid VALUES * S / COLUMNS. y [tokens][VALUES * S] is not normed yet, as recurrent_read leaves it.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn chunk_run(
    ready: *const f32, rows: *const u16, solve: *const u16, decay: *const f32, state: *mut f32, y: *mut f32, log: *const f32, kept: u32,
    tokens: u32,
) {
    unsafe {
        let (t, sm, tokens) = (thread(), shared(), tokens as usize);
        let warp = t / 32;
        let (h, left) = (block() / (S / COLUMNS), block() % (S / COLUMNS) * COLUMNS);
        // 45 KB, so that two blocks fit a core
        let k = sm; // f16 [CHUNK][PITCH]
        let q = k + CHUNK * PITCH * 2; // the same; then T and M, f16 [2][CHUNK][TRIANGLE]
        let small = q + 2 * CHUNK * TRIANGLE * 2; // f16 [S][WIDE]: the state; then [CHUNK][WIDE]: r; then d
        // which of the 16 x 16 values of a piece this lane has, the hardware tells. (`hidden` below: the compiler would keep
        // every address made of them in registers, and there are too few.)
        put_f32(small + (t / 16 * 20 + t % 16) * 4, t as u32 as f32);
        barrier();
        let mine = load_sums(small).map(|v| v as u32 as usize);
        barrier();

        let mut s = [[0f32; 8]; 2];
        let place = |piece: usize, e: usize| {
            let e = hidden(mine[e]);
            state.add(hidden((h * S + left + piece * 16 + e % 16) * S + warp * 16 + e / 16))
        };
        let mut i = 0;
        while i < 16 {
            s[i / 8][i % 8] = read(place(i / 8, i % 8));
            i += 1;
        }
        let mut n = 0;
        while n < kept as usize {
            let log = log.add((n * VALUES + h) * LOG);
            let keep = read(log.add(2 * S));
            let mut i = 0;
            while i < 16 {
                let e = mine[i % 8];
                let (key, delta) = (read(log.add(warp * 16 + e / 16)), read(log.add(S + left + i / 8 * 16 + e % 16)));
                s[i / 8][i % 8] = fma(key, delta, s[i / 8][i % 8] * keep);
                i += 1;
            }
            n += 1;
        }

        let copy = |from: *const u16, to: usize| {
            let (mut v, mut i) = ([[0u32; 4]; CHUNK * S / 2048], 0);
            while i < CHUNK * S / 2048 {
                v[i] = load4(from.add(i * 2048 + hidden(t) * 8) as *const u32);
                i += 1;
            }
            let mut i = 0;
            while i < CHUNK * S / 2048 {
                let e = i * 2048 + hidden(t) * 8;
                put4(to + (e / S * PITCH + e % S) * 2, v[i]);
                i += 1;
            }
        };
        // a warp has 16 tokens by 16 columns of what is made for a chunk
        let (quarter, side) = (warp / 2, warp % 2);
        let chunks = tokens.div_ceil(CHUNK);
        let mut chunk = 0;
        while chunk < chunks {
            let keys = rows.add((chunk * KEYS + h % KEYS) * 2 * CHUNK * S);
            copy(keys, k);
            copy(keys.add(CHUNK * S), q);
            let mut i = 0;
            while i < 16 {
                let e = hidden(mine[i % 8]);
                put_half(small + ((warp * 16 + e / 16) * WIDE + i / 8 * 16 + e % 16) * 2, s[i / 8][i % 8]);
                i += 1;
            }
            barrier();

            let (mut ks, mut qs) = ([0f32; 8], [0f32; 8]);
            let mut d = 0;
            while d < S / 16 {
                let b = load_values(small + (d * 16 * WIDE + hidden(side) * 16) * 2, WIDE);
                let at = (hidden(quarter) * 16 * PITCH + d * 16) * 2;
                multiply_values(load_inputs(k + at, PITCH), b, &mut ks);
                multiply_values(load_inputs(q + at, PITCH), b, &mut qs);
                d += 1;
            }
            barrier();

            let decay = decay.add((chunk * VALUES + h) * 2 * CHUNK);
            let mut i = 0;
            while i < 8 {
                let e = hidden(mine[i]);
                let row = quarter * 16 + e / 16;
                let token = chunk * CHUNK + row;
                let live = token < tokens;
                let column = side * 16 + e % 16;
                let v = load_f32(ready.add(hidden(if live { token } else { 0 } * READY + (2 * KEYS + h) * S + left + column)));
                let before = load_f32(decay.add(row));
                put_half(small + (row * WIDE + column) * 2, if live { v - before * ks[i] } else { 0.0 });
                qs[i] *= before;
                i += 1;
            }
            let mut i = 0;
            let from = solve.add((chunk * VALUES + h) * 2 * CHUNK * CHUNK);
            while i < 2 * CHUNK * CHUNK / 2048 {
                let e = i * 2048 + hidden(t) * 8;
                put4(q + (e / CHUNK * TRIANGLE + e % CHUNK) * 2, load4(from.add(e) as *const u32));
                i += 1;
            }
            barrier();

            let mut delta = [0f32; 8];
            let mut d = 0;
            while d < CHUNK / 16 {
                // the rest of the triangles is zeros
                if d <= quarter {
                    let b = load_values(small + (d * 16 * WIDE + hidden(side) * 16) * 2, WIDE);
                    let at = q + (hidden(quarter) * 16 * TRIANGLE + d * 16) * 2;
                    multiply_values(load_inputs(at, TRIANGLE), b, &mut delta);
                    multiply_values(load_inputs(at + CHUNK * TRIANGLE * 2, TRIANGLE), b, &mut qs);
                }
                d += 1;
            }
            barrier();

            let mut i = 0;
            while i < 8 {
                let e = hidden(mine[i]);
                let row = quarter * 16 + e / 16;
                let (token, column) = (chunk * CHUNK + row, side * 16 + e % 16);
                let live = token < tokens;
                store_if(live, y.add(hidden((if live { token } else { 0 } * VALUES + h) * S + left + column)), qs[i]);
                put_half(small + (row * WIDE + column) * 2, delta[i] * load_f32(decay.add(CHUNK + row)));
                i += 1;
            }
            let all = load_f32(decay.add(CHUNK - 1));
            let mut i = 0;
            while i < 16 {
                s[i / 8][i % 8] *= all;
                i += 1;
            }
            barrier();

            let mut d = 0;
            while d < CHUNK / 16 {
                let a = load_turned(k + (d * 16 * PITCH + hidden(warp) * 16) * 2, PITCH);
                let b = small + hidden(d) * 16 * WIDE * 2;
                multiply_turned(a, load_values(b, WIDE), &mut s[0]);
                multiply_turned(a, load_values(b + 32, WIDE), &mut s[1]);
                d += 1;
            }
            barrier();
            chunk += 1;
        }
        let mut i = 0;
        while i < 16 {
            store_if(true, place(i / 8, i % 8), s[i / 8][i % 8]);
            i += 1;
        }
    }
}
