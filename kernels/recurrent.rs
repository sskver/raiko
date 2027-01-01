//! Gated DeltaNet, after its input matrix: the causal convolution, the state update and the normed, gated output. Two
//! blocks of 512 threads share a value head's 128 x 128 state, 64 columns each. A column belongs to 8 neighbouring lanes, 16
//! rows each: 4 of every 32, so that a warp's load is a single cache line.
//!
//! Drafts can be wrong, and a state cannot go back. So a pass does not store the state it ends with: it logs what each
//! token does to it, a factor and the two vectors of a rank-1 update. The next pass learns how many of those tokens were
//! kept, and applies their updates to the state it has to load anyway.

use crate::shape::{HISTORY as RING, HS as S, LOG, N, NCH as CHANNELS, NKH as KEYS, NVH as VALUES, RECURRENT_ROWS as INPUT};
use crate::volta::*;

/// Columns of the state in a block.
const COLUMNS: usize = S / 2;
/// Warps that share a row of beta or alpha, and the first of the 16 that does it.
const SHARE: usize = N / 512;
const FIRST: usize = 16 - 2 * SHARE;
const _: () = assert!(FIRST >= 6);
/// Floats of shared memory for a token's.
const GATES: usize = (2 * SHARE).next_multiple_of(4);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Args {
    input: *const f32,     // [T][INPUT]
    x: *const f32,         // [T][N], for alpha and beta
    gates_q: *const u32,   // int8 [2 VALUES][N]: beta rows, then alpha rows
    gates_s: *const u16,
    conv: *const f32,      // [CHANNELS][4]
    a: *const f32,         // [VALUES]
    dt: *const f32,        // [VALUES]
    norm: *const f32,      // [S]
    history: *mut f32,     // [RING][CHANNELS]
    state: *mut f32,       // [VALUES][S columns][S rows]
    y: *mut i8,            // [T][VALUES * S]
    y_scale: *mut f32,
    log: *mut f32,         // [tokens][VALUES][LOG], of the pass before, then of this one
    squares: *mut f32,     // [T][VALUES][4], for the two halves of a head to add up
    counter: *mut u32,     // grid_barrier's, with more than 32 value heads one for each
    kept: usize,           // logged tokens that the state has yet to learn of
    first: usize,          // the second half of a pass starts there, and leaves the state as it was before the pass
    position: usize,       // of the first token
}

#[inline(always)]
fn four(at: usize) -> f32 {
    unsafe { get_f32(at) + get_f32(at + 4) + get_f32(at + 8) + get_f32(at + 12) }
}

#[inline(always)]
pub fn keep_factor(x: f32, a: f32) -> f32 {
    // softplus
    let plus = if x > 20.0 { x } else { log2(1.0 + exp(x)) * core::f32::consts::LN_2 };
    exp(plus * a)
}

/// The thread's part of the state, after the kept tokens of the pass before.
#[inline(always)]
unsafe fn load_state(state: *const f32, log: *const f32, kept: usize, h: usize, column: usize) -> [[f32; 4]; 4] {
    unsafe {
        let part = thread() % 8;
        let at = state.add((h * S + column) * S + part * 4);
        let mut s = [[0f32; 4]; 4];
        let mut i = 0;
        while i < 4 {
            s[i] = read4(at.add(i * 32));
            i += 1;
        }
        let mut k = 0;
        while k < kept {
            let log = log.add((k * VALUES + h) * LOG);
            let (delta, keep) = (read(log.add(S + column)), read(log.add(2 * S)));
            let mut i = 0;
            while i < 4 {
                let key = read4(log.add(part * 4 + i * 32));
                let mut j = 0;
                while j < 4 {
                    s[i][j] = fma(key[j], delta, s[i][j] * keep);
                    j += 1;
                }
                i += 1;
            }
            k += 1;
        }
        s
    }
}
#[inline(always)]
unsafe fn store_state(state: *mut f32, h: usize, column: usize, s: &[[f32; 4]; 4]) {
    unsafe {
        let at = state.add((h * S + column) * S + thread() % 8 * 4);
        let mut i = 0;
        while i < 4 {
            store4(at.add(i * 32), s[i]);
            i += 1;
        }
    }
}

/// What `recurrent_prepare` leaves of a token: q (normed, and divided by the root of S), k (normed) and v of all heads,
/// then k . q of each key head, beta and the keep factor of each value head.
const READY: usize = CHANNELS + 128;
/// Blocks of `recurrent_prepare` that share the heads.
const PREPARE: usize = (KEYS + VALUES / 2) / 8;
const BETA: usize = CHANNELS + KEYS;
const KEEP: usize = BETA + VALUES;
const ROOT: f32 = 0.088_388_35; // 1 / sqrt(S)

/// Everything of a long pass that no token has to wait for: the convolution, silu, the norms of q and k, the gates. A
/// warp takes q and k of a key head, or v of two value heads, a lane 4 values of each. Grid PREPARE for every CHUNK tokens,
/// block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn recurrent_prepare(
    input: *const f32, // [tokens][INPUT]
    gates: *const f32, // [tokens][128]: beta, alpha, nothing
    conv: *const f32, a: *const f32, dt: *const f32, history: *mut f32,
    old: *const f32, // a copy of the history: the last tokens may write where the first ones still read
    ready: *mut f32, // [tokens][READY]
    position: u32, tokens: u32,
) {
    const CHUNK: usize = 32;
    unsafe {
        let (unit, lane) = (block() % PREPARE * 8 + thread() / 32, thread() % 32);
        let (tokens, position, first) = (tokens as usize, position as usize, block() / PREPARE * CHUNK);
        let end = if first + CHUNK < tokens { first + CHUNK } else { tokens };
        let keys = unit < KEYS;
        let head = if keys { 0 } else { (unit - KEYS) * 2 };
        let from = if keys { [unit, KEYS + unit] } else { [2 * KEYS + head, 2 * KEYS + head + 1] };
        let channel = [from[0] * S + lane * 4, from[1] * S + lane * 4];
        // a token's 4 values of a row; those before this pass are in the ring
        let row = |token: usize, back: usize, r: usize| {
            let old = old.add((position + RING + token - back) % RING * CHANNELS + channel[r]);
            let new = input.wrapping_add(token.wrapping_sub(back).wrapping_mul(INPUT).wrapping_add(channel[r]));
            read4(if token >= back { new } else { old })
        };
        let weights = |r: usize, i: usize| load4(conv.add((channel[r] + i) * 4) as *const u32).map(f32::from_bits);
        let w = [
            [weights(0, 0), weights(0, 1), weights(0, 2), weights(0, 3)],
            [weights(1, 0), weights(1, 1), weights(1, 2), weights(1, 3)],
        ];
        let mut x = [[row(first, 3, 0), row(first, 2, 0), row(first, 1, 0)], [row(first, 3, 1), row(first, 2, 1), row(first, 1, 1)]];
        let (a, dt) = ([load_f32(a.add(head)), load_f32(a.add(head + 1))], [load_f32(dt.add(head)), load_f32(dt.add(head + 1))]);
        let mut token = first;
        while token < end {
            let mut v = [[0f32; 4]; 2];
            let mut size = [0f32; 2];
            let mut r = 0;
            while r < 2 {
                let now = row(token, 0, r);
                let mut i = 0;
                while i < 4 {
                    let w = w[r][i];
                    v[r][i] = silu(fma(w[0], x[r][0][i], fma(w[1], x[r][1][i], fma(w[2], x[r][2][i], w[3] * now[i]))));
                    size[r] = fma(v[r][i], v[r][i], size[r]);
                    i += 1;
                }
                x[r] = [x[r][1], x[r][2], now];
                r += 1;
            }
            let (nq, nk) = (inverse_sqrt(lane_sum(size[0], 32) + 1e-6) * ROOT, inverse_sqrt(lane_sum(size[1], 32) + 1e-6));
            let scale = if keys { [nq, nk] } else { [1.0, 1.0] };
            let mut both = 0.0;
            let mut i = 0;
            while i < 4 {
                v[0][i] *= scale[0];
                v[1][i] *= scale[1];
                both = fma(v[0][i], v[1][i], both);
                i += 1;
            }
            let both = lane_sum(both, 32);
            let ready = ready.add(token * READY);
            store4(ready.add(channel[0]), v[0]);
            store4(ready.add(channel[1]), v[1]);
            store_if(keys && lane == 0, ready.add(CHANNELS + unit % KEYS), both);
            // the two value heads' gates, a lane each
            let (h, one) = (head + lane % 2, !keys && lane < 2);
            let gate = gates.add(token * 128 + h);
            let (a, dt) = (if lane % 2 == 0 { a[0] } else { a[1] }, if lane % 2 == 0 { dt[0] } else { dt[1] });
            store_if(one, ready.add(BETA + h), sigmoid(load_f32(gate)));
            store_if(one, ready.add(KEEP + h), keep_factor(load_f32(gate.add(VALUES)) + dt, a));
            token += 1;
        }
        // the last three tokens' inputs are the next pass's history
        let mut back = 1;
        while back <= 3 {
            let token = tokens.wrapping_sub(back);
            let mine = token >= first && token < end;
            let mut r = 0;
            while r < 2 {
                let v = read4(input.add(if mine { token } else { 0 } * INPUT + channel[r]));
                let to = history.add((position + tokens - back) % RING * CHANNELS + channel[r]);
                let mut i = 0;
                while i < 4 {
                    store_if(mine, to.add(i), v[i]);
                    i += 1;
                }
                r += 1;
            }
            back += 1;
        }
    }
}

/// The state, token after token, for a whole long pass. It is stored at the end, and nothing of it can be taken back. Two
/// blocks of 512 threads share a head, 64 columns each; a column belongs to 8 lanes, 16 rows each: 4 of every 32, so
/// that a warp's load is a single cache line. y is not normed yet.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn recurrent_read(
    ready: *const f32, state: *mut f32,
    y: *mut f32, // [tokens][VALUES * S]
    log: *const f32, kept: u32, tokens: u32,
) {
    unsafe {
        let (t, h, tokens) = (thread(), block() / 2, tokens as usize);
        let (column, part) = (block() % 2 * (S / 2) + t / 8, t % 8);
        let mut s = load_state(state, log, kept as usize, h, column);
        let four = |p: *const f32| load4(p as *const u32).map(f32::from_bits);
        let fetch = |token: usize| {
            let ready = ready.add(token * READY);
            let (q, k) = (ready.add(h % KEYS * S + part * 4), ready.add((KEYS + h % KEYS) * S + part * 4));
            (
                [four(q), four(q.add(32)), four(q.add(64)), four(q.add(96))],
                [four(k), four(k.add(32)), four(k.add(64)), four(k.add(96))],
                load_f32(ready.add((2 * KEYS + h) * S + column)),
                [load_f32(ready.add(CHANNELS + h % KEYS)), load_f32(ready.add(BETA + h)), load_f32(ready.add(KEEP + h))],
            )
        };
        // the next token is on its way while this one is worked on
        let mut next = fetch(0);
        let mut token = 0;
        while token < tokens {
            let (q, key, v, [both, beta, keep]) = next;
            next = fetch(if token + 1 < tokens { token + 1 } else { token });
            // k . s and q . s, each in two halves that need not wait for each other
            let (mut ks, mut qs) = ([0f32; 2], [0f32; 2]);
            let mut i = 0;
            while i < 4 {
                let mut j = 0;
                while j < 4 {
                    ks[i % 2] = fma(s[i][j], key[i][j], ks[i % 2]);
                    qs[i % 2] = fma(s[i][j], q[i][j], qs[i % 2]);
                    j += 1;
                }
                i += 1;
            }
            let (ks, qs) = (lane_sum(ks[0] + ks[1], 8), lane_sum(qs[0] + qs[1], 8));
            let delta = (v - ks * keep) * beta;
            // q . the new state, without waiting for it
            store_if(part == 0, y.add((token * VALUES + h) * S + column), fma(qs, keep, delta * both));
            let mut i = 0;
            while i < 4 {
                let mut j = 0;
                while j < 4 {
                    s[i][j] = fma(key[i][j], delta, s[i][j] * keep);
                    j += 1;
                }
                i += 1;
            }
            token += 1;
        }
        store_state(state, h, column, &s);
    }
}

/// The norm and the gate that `recurrent_read` leaves out, y as f16. Grid tokens * VALUES / 2, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn recurrent_out(x: *const f32, input: *const f32, norm: *const f32, y: *mut u16) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let at = block() * 256 + t;
        let (token, i) = (at / (VALUES * S), at % (VALUES * S));
        let v = load_f32(x.add(at));
        put_f32(sm + t / 32 * 4, lane_sum(v * v, 32));
        barrier();
        let r = inverse_sqrt(fma(four(sm + t / S * 16), 1.0 / S as f32, 1e-6));
        let gate = sigmoid(load_f32(input.add(token * INPUT + CHANNELS + i)));
        store_half_if(true, y.add(at), v * r * load_f32(norm.add(t % S)) * gate);
    }
}

#[inline(always)]
unsafe fn recurrent<const T: usize, const W: usize>(g: Args) {
    unsafe {
        let (t, h, half, sm) = (thread(), block() / 2, block() % 2, shared());
        let (warp, lane) = (t / 32, t % 32);
        let (column, part) = (half * COLUMNS + t / 8, t % 8);
        let qk = sm; // [T][2][S]
        let v = qk + T * 2 * S * 4; // [T][COLUMNS]
        let sums = v + T * COLUMNS * 4; // [T][4][4]: a warp's part of q.q, k.k and q.k
        let gates = sums + T * 64; // [T][GATES]: beta in parts, then alpha
        let each = gates + T * GATES * 4; // [T][8]: what scales q.s, k.s and the change, and the factor
        let out = each + T * 32; // [T][COLUMNS]

        stamp(1);
        let mut s = load_state(g.state, g.log, g.kept, h, column);
        stamp_after(2, s[3][3].to_bits());
        if g.first == 0 {
            store_state(g.state, h, column, &s);
        }
        // where this launch's tokens go
        let logs_at = g.log.add(g.first * VALUES * LOG);

        // all that needs no state, for all tokens. First the convolution and silu: warps 0 .. 4 a channel of q and one of k
        // a lane, warps 4 .. 6 one of v
        let keys = uniform(warp < 4);
        if uniform(warp < 6) {
            let channel = if keys { [h % KEYS * S + t, (KEYS + h % KEYS) * S + t] } else { [(2 * KEYS + h) * S + half * COLUMNS + t % COLUMNS; 2] };
            // the three tokens before the pass, then its own
            let row = |i: usize, r: usize| {
                let old = g.history.add((g.position + RING + i - 3) % RING * CHANNELS + channel[r]);
                let new = g.input.add(i.wrapping_sub(3).wrapping_mul(INPUT).wrapping_add(channel[r]));
                read(if i >= 3 { new } else { old })
            };
            let w = [load4(g.conv.add(channel[0] * 4) as *const u32).map(f32::from_bits), load4(g.conv.add(channel[1] * 4) as *const u32).map(f32::from_bits)];
            let mut x = [[0f32; W]; 2];
            let mut i = 0;
            while i < T + 3 {
                x[0][i] = row(i, 0);
                x[1][i] = row(i, 1);
                i += 1;
            }
            let mut k = 0;
            while k < T {
                let mut o = [0f32; 2];
                let mut r = 0;
                while r < 2 {
                    let (x, w) = (&x[r], w[r]);
                    o[r] = silu(fma(w[3], x[k + 3], fma(w[2], x[k + 2], fma(w[1], x[k + 1], w[0] * x[k]))));
                    // two value heads, two halves each, read the same q and k; one of the four keeps those
                    store_if(if keys { h < KEYS && half == 0 } else { r == 0 }, g.history.add((g.position + k) % RING * CHANNELS + channel[r]), x[k + 3]);
                    r += 1;
                }
                put_f32(if keys { qk + (k * 2 * S + t) * 4 } else { v + (k * COLUMNS + t % COLUMNS) * 4 }, o[0]);
                put_f32_if(keys, qk + ((k * 2 + 1) * S + t % S) * 4, o[1]);
                let (i, sum) = lane_sums([o[0] * o[0], o[1] * o[1], o[0] * o[1], 0.0], lane, 32);
                put_f32_if(keys && lane.is_multiple_of(8), sums + (k * 16 + warp % 4 * 4 + i) * 4, sum);
                k += 1;
            }
        } else if uniform(warp >= FIRST) {
            // beta and alpha of this head, a warp for 512 values of a row
            let at = (h + (warp - FIRST) / SHARE * VALUES) * N + (warp - FIRST) % SHARE * 512 + lane * 16;
            let (w, s) = (load4(g.gates_q.byte_add(at)), load_half(g.gates_s.add(at / 32)));
            let fetch = |k: usize| {
                let x = |i: usize| load4(g.x.add(k * N + at % N + i * 4) as *const u32).map(f32::from_bits);
                [x(0), x(1), x(2), x(3)]
            };
            let mut next = fetch(0);
            let (mut k, tokens) = (0, times(T));
            while k < tokens {
                let x = next;
                next = fetch(if k + 1 < T { k + 1 } else { k });
                let (mut sum, mut i) = (0.0, 0);
                while i < 4 {
                    let mut j = 0;
                    while j < 4 {
                        sum = fma((w[i] >> (j * 8)) as i8 as f32, x[i][j], sum);
                        j += 1;
                    }
                    i += 1;
                }
                put_f32(gates + (k * GATES + warp - FIRST) * 4, lane_sum(sum * s, 32));
                k += 1;
            }
        }
        stamp(3);
        barrier();
        stamp(4);
        if hidden(t) < T {
            let (a, dt) = (load_f32(g.a.add(h)), load_f32(g.dt.add(h)));
            let parts = |at: usize| if SHARE == 4 { four(at) } else { four(at) + get_f32(at + 16) };
            let beta = sigmoid(parts(gates + t * GATES * 4));
            let keep = keep_factor(parts(gates + (t * GATES + SHARE) * 4) + dt, a);
            let sum = |i: usize| {
                let at = sums + (t * 16 + i) * 4;
                get_f32(at) + get_f32(at + 16) + get_f32(at + 32) + get_f32(at + 48)
            };
            let nq = inverse_sqrt(sum(0) + 1e-6) * ROOT;
            let nk = inverse_sqrt(sum(1) + 1e-6);
            let at = each + t * 32;
            put4(at, [nq * keep, nk * keep, beta * nk, keep].map(f32::to_bits));
            put_f32(at + 16, sum(2) * nq);
        }
        barrier();
        stamp(5);

        // the state, token after token
        let (mut k, tokens) = (0, times(T));
        while k < tokens {
            let [scale_q, scale_k, scale, keep] = get4_f32(each + k * 32);
            let both = get_f32(each + k * 32 + 16);
            let value = get_f32(v + (k * COLUMNS + t / 8) * 4);
            let at = qk + (k * 2 * S + part * 4) * 4;
            let mut q = [[0f32; 4]; 4];
            let mut key = [[0f32; 4]; 4];
            let mut i = 0;
            while i < 4 {
                q[i] = get4_f32(at + i * 128);
                key[i] = get4_f32(at + S * 4 + i * 128);
                i += 1;
            }
            // k . s and q . s, each in two halves that need not wait for each other
            let (mut ks, mut qs) = ([0f32; 2], [0f32; 2]);
            let mut i = 0;
            while i < 4 {
                let mut j = 0;
                while j < 4 {
                    ks[i % 2] = fma(s[i][j], key[i][j], ks[i % 2]);
                    qs[i % 2] = fma(s[i][j], q[i][j], qs[i % 2]);
                    j += 1;
                }
                i += 1;
            }
            let (ks, qs) = (lane_sum(ks[0] + ks[1], 8), lane_sum(qs[0] + qs[1], 8));
            let delta = (value - ks * scale_k) * scale;
            // q . the new state, without waiting for it
            put_f32_if(part == 0, out + (k * COLUMNS + t / 8) * 4, fma(qs, scale_q, delta * both));
            store_if(part == 0, logs_at.add((k * VALUES + h) * LOG + S + column), delta);
            // as load_state does it, or taking tokens back would leave a trace
            let mut i = 0;
            while i < 4 {
                let mut j = 0;
                while j < 4 {
                    s[i][j] = fma(key[i][j], delta, s[i][j] * keep);
                    j += 1;
                }
                i += 1;
            }
            k += 1;
        }
        barrier();
        stamp(6);

        // the norm is over both halves of the head
        let first_t = if T > 8 { 8 } else { T };
        let live = t < first_t * COLUMNS;
        let (k, c) = (if live { t / COLUMNS } else { 0 }, t % COLUMNS);
        let o = get_f32(out + (k * COLUMNS + c) * 4);
        let sum = lane_sum(o * o, 32);
        let squares = g.squares.add((k * VALUES + h) * 4);
        store_if(live && lane == 0, squares.add(half * 2 + c / 32), sum);
        let (live2, k2, o2, squares2) = if T > 8 {
            let live2 = t < (T - 8) * COLUMNS;
            let k2 = if live2 { 8 + t / COLUMNS } else { 0 };
            let o2 = get_f32(out + (k2 * COLUMNS + c) * 4);
            let sum2 = lane_sum(o2 * o2, 32);
            let squares2 = g.squares.add((k2 * VALUES + h) * 4);
            store_if(live2 && lane == 0, squares2.add(half * 2 + c / 32), sum2);
            (live2, k2, o2, squares2)
        } else {
            (false, 0, 0.0, squares)
        };
        if VALUES == 32 {
            grid_barrier(g.counter, blocks() as u32);
        } else {
            // not all blocks fit the card at once, but the two of a head do: they are started one after the other
            grid_barrier(g.counter.add(h * 2), 2);
        }
        stamp(7);
        // and the other half has read the old log
        if T <= 8 {
            let logs = half == 0 && t < T * 64;
            let (token, i) = (if logs { t / 64 } else { 0 }, t % 64);
            let log = logs_at.add((token * VALUES + h) * LOG);
            store_if(logs, log.add(i), get_f32(qk + ((token * 2 + 1) * S + i) * 4));
            store_if(logs, log.add(64 + i), get_f32(qk + ((token * 2 + 1) * S + 64 + i) * 4));
            store_if(logs && i == 0, log.add(2 * S), get_f32(each + token * 32 + 12));
        } else if half == 0 && uniform(warp < T) {
            let log = logs_at.add((warp * VALUES + h) * LOG);
            store4(log.add(lane * 4), get4_f32(qk + ((warp * 2 + 1) * S + lane * 4) * 4));
            store_if(lane == 0, log.add(2 * S), get_f32(each + warp * 32 + 12));
        }

        let c = half * COLUMNS + c;
        let norm_c = load_f32(g.norm.add(c));
        let sum = read4_shared_l2(squares as *const u32).map(f32::from_bits);
        let gate = load_f32(g.input.add(k * INPUT + CHANNELS + h * S + c));
        let r = inverse_sqrt(fma((sum[0] + sum[1]) + (sum[2] + sum[3]), 1.0 / S as f32, 1e-6));
        let (q, s) = quantize(o * r * norm_c * sigmoid(gate), 127.0);
        let at = (k * VALUES + h) * S + c;
        store_byte_if(live, g.y.add(at), q);
        store_if(live && lane == 0, g.y_scale.add(at / 32), s);
        if T > 8 {
            let sum2 = read4_shared_l2(squares2 as *const u32).map(f32::from_bits);
            let gate2 = load_f32(g.input.add(k2 * INPUT + CHANNELS + h * S + c));
            let r2 = inverse_sqrt(fma((sum2[0] + sum2[1]) + (sum2[2] + sum2[3]), 1.0 / S as f32, 1e-6));
            let (q2, s2) = quantize(o2 * r2 * norm_c * sigmoid(gate2), 127.0);
            let at2 = (k2 * VALUES + h) * S + c;
            store_byte_if(live2, g.y.add(at2), q2);
            store_if(live2 && lane == 0, g.y_scale.add(at2 / 32), s2);
        }
        stamp(8);
    }
}

const fn conv_window(t: usize) -> usize {
    if t > 8 { t + 3 } else { 11 }
}

macro_rules! recurrent {
    ($($name:ident: $t:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            input: *const f32, x: *const f32, gates_q: *const u32, gates_s: *const u16, conv: *const f32, a: *const f32,
            dt: *const f32, norm: *const f32, history: *mut f32, state: *mut f32, y: *mut i8, y_scale: *mut f32, log: *mut f32,
            squares: *mut f32, counter: *mut u32, kept: u32, first: u32, position: u32,
        ) {
            unsafe {
                recurrent::<$t, { conv_window($t) }>(Args {
                    input, x, gates_q, gates_s, conv, a, dt, norm, history, state, y, y_scale, log, squares, counter, kept: kept as usize, first: first as usize, position: position as usize,
                })
            }
        }
    )*};
}
recurrent! {
    recurrent_1: 1;
    recurrent_2: 2;
    recurrent_3: 3;
    recurrent_4: 4;
    recurrent_5: 5;
    recurrent_6: 6;
    recurrent_7: 7;
    recurrent_8: 8;
    recurrent_9: 9;
    recurrent_10: 10;
    recurrent_11: 11;
    recurrent_12: 12;
    recurrent_13: 13;
    recurrent_14: 14;
    recurrent_15: 15;
    recurrent_16: 16;
}
