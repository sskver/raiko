//! Gated DeltaNet, after its input matrix: the causal convolution, the state update and the normed, gated output. A
//! block of 1024 threads takes one value head with its whole 128 x 128 state. A column of the state belongs to 8
//! neighbouring lanes, 16 rows each.
//!
//! Drafts can be wrong, and a state cannot go back. So a pass does not store the state it ends with: it logs what each
//! token does to it, a factor and the two vectors of a rank-1 update. The next pass learns how many of those tokens were
//! kept, and applies their updates to the state it has to load anyway.

use crate::volta::*;

const N: usize = 2048;
const KEYS: usize = 16; // key heads
const VALUES: usize = 32; // value heads, and as many blocks
const S: usize = 128; // head size
const CHANNELS: usize = (2 * KEYS + VALUES) * S; // q, k, v
const INPUT: usize = CHANNELS + VALUES * S; // and the output's gate
/// Rows of the convolution's history. A token's row is its position's, so nothing has to move, and dropping the last few
/// tokens takes no work.
const RING: usize = 16;
const THREADS: usize = 1024;
/// A token's update of a head: its key, delta for every column, and the factor.
const LOG: usize = 2 * S + 4;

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
    log: *mut f32,         // [T][VALUES][LOG], of the pass before, then of this one
    kept: usize,           // tokens of the pass before that stay
    position: usize,       // of the first token
}

/// Where a block keeps what it knows of its tokens: [k][3][S] and a sum of squares for each 32 of those, then the output
/// [k][S], and the sums of its squares.
#[derive(Clone, Copy)]
struct Shared {
    qkv: usize,
    squares: usize,
    out: usize,
    out_squares: usize,
}

#[inline(always)]
fn four(at: usize) -> f32 {
    unsafe { get_f32(at) + get_f32(at + 4) + get_f32(at + 8) + get_f32(at + 12) }
}

#[inline(always)]
fn keep_factor(x: f32, a: f32) -> f32 {
    // softplus
    let plus = if x > 20.0 { x } else { log2(1.0 + exp(x)) * core::f32::consts::LN_2 };
    exp(plus * a)
}

/// Token k changes the thread's part of the state and gets its output. Gives the change's column vector.
#[inline(always)]
unsafe fn step(s: &mut [[f32; 4]; 4], at: Shared, k: usize, beta: f32, keep: f32) -> f32 {
    unsafe {
        let (t, warp) = (thread(), thread() / 32);
        let (column, part) = (t / 8, t % 8);
        let nq = inverse_sqrt(four(at.squares + k * 48) + 1e-6);
        let nk = inverse_sqrt(four(at.squares + k * 48 + 16) + 1e-6);
        let (at_q, at_k) = (at.qkv + (k * 3 * S + part * 16) * 4, at.qkv + (k * 3 * S + S + part * 16) * 4);

        let (mut old, mut i) = (0.0, 0);
        while i < 4 {
            let key = get4_f32(at_k + i * 16);
            let mut j = 0;
            while j < 4 {
                s[i][j] *= keep;
                old = fma(s[i][j], key[j] * nk, old);
                j += 1;
            }
            i += 1;
        }
        let v = get_f32(at.qkv + (k * 3 * S + 2 * S + column) * 4);
        let delta = (v - lane_sum(old, 8)) * beta * nk;
        let (mut o, mut i) = (0.0, 0);
        while i < 4 {
            let (key, q) = (get4_f32(at_k + i * 16), get4_f32(at_q + i * 16));
            let mut j = 0;
            while j < 4 {
                s[i][j] = fma(key[j], delta, s[i][j]);
                o = fma(s[i][j], q[j], o);
                j += 1;
            }
            i += 1;
        }
        const ROOT: f32 = 0.088_388_35; // 1 / sqrt(S)
        let o = lane_sum(o, 8) * nq * ROOT;
        put_f32(at.out + (k * S + column) * 4, o);
        // each column is there 8 times
        put_f32(at.out_squares + (k * 32 + warp) * 4, lane_sum(o * o * 0.125, 32));
        delta
    }
}

/// The thread's part of the state, after the kept tokens of the pass before.
#[inline(always)]
unsafe fn load_state(state: *const f32, log: *const f32, kept: usize, h: usize) -> [[f32; 4]; 4] {
    unsafe {
        let (column, part) = (thread() / 8, thread() % 8);
        let at = state.add((h * S + column) * S + part * 16);
        let mut s = [[0f32; 4]; 4];
        let mut i = 0;
        while i < 4 {
            s[i] = read4(at.add(i * 4));
            i += 1;
        }
        let mut k = 0;
        while k < kept {
            let log = log.add((k * VALUES + h) * LOG);
            let (delta, keep) = (read(log.add(S + column)), read(log.add(2 * S)));
            let mut i = 0;
            while i < 4 {
                let key = read4(log.add(part * 16 + i * 4));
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
unsafe fn store_state(state: *mut f32, h: usize, s: &[[f32; 4]; 4]) {
    unsafe {
        let at = state.add((h * S + thread() / 8) * S + thread() % 8 * 16);
        let mut i = 0;
        while i < 4 {
            store4(at.add(i * 4), s[i]);
            i += 1;
        }
    }
}

/// What `recurrent_prepare` leaves of a token: q (normed, and divided by the root of S), k (normed) and v of all heads,
/// then k . q of each key head, beta and the keep factor of each value head.
const READY: usize = CHANNELS + 128;
const BETA: usize = CHANNELS + KEYS;
const KEEP: usize = BETA + VALUES;
const ROOT: f32 = 0.088_388_35; // 1 / sqrt(S)

/// Everything of a long pass that no token has to wait for: the convolution, silu, the norms of q and k, the gates. A
/// warp takes q and k of a key head, or v of two value heads, a lane 4 values of each. Grid 4 for every CHUNK tokens,
/// block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn recurrent_prepare(
    input: *const f32, // [tokens][INPUT]
    gates: *const f32, // [tokens][128]: beta, alpha, nothing
    conv: *const f32, a: *const f32, dt: *const f32, history: *mut f32,
    ready: *mut f32, // [tokens][READY]
    position: u32, tokens: u32,
) {
    const CHUNK: usize = 32;
    unsafe {
        let (unit, lane) = (block() % 4 * 8 + thread() / 32, thread() % 32);
        let (tokens, position, first) = (tokens as usize, position as usize, block() / 4 * CHUNK);
        let end = if first + CHUNK < tokens { first + CHUNK } else { tokens };
        let keys = unit < KEYS;
        let head = if keys { 0 } else { (unit - KEYS) * 2 };
        let from = if keys { [unit, KEYS + unit] } else { [2 * KEYS + head, 2 * KEYS + head + 1] };
        let channel = [from[0] * S + lane * 4, from[1] * S + lane * 4];
        // a token's 4 values of a row; those before this pass are in the ring
        let row = |token: usize, back: usize, r: usize| {
            let old = history.add((position + RING + token - back) % RING * CHANNELS + channel[r]) as *const f32;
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
        let at = state.add((h * S + column) * S + part * 4);
        let mut s = [[0f32; 4]; 4];
        let mut i = 0;
        while i < 4 {
            s[i] = read4(at.add(i * 32));
            i += 1;
        }
        let mut k = 0;
        while k < kept as usize {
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
        let mut i = 0;
        while i < 4 {
            store4(at.add(i * 32), s[i]);
            i += 1;
        }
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
unsafe fn recurrent<const T: usize>(g: Args) {
    unsafe {
        let (t, h, sm) = (thread(), block(), shared());
        let (warp, lane) = (t / 32, t % 32);
        let passes = (T * 3 * S).div_ceil(THREADS);
        let qkv = sm; // [T][3][S], with room for whole passes
        let squares = qkv + passes * THREADS * 4; // a sum for each 32 of them
        let gates = squares + passes * THREADS / 8; // [T][8]: beta in 4 parts, alpha in 4
        let out = gates + T * 32; // [T][S]
        let out_squares = out + T * S * 4; // [T][32]

        let (column, part) = (t / 8, t % 8);
        let mut s = load_state(g.state, g.log, g.kept, h);
        store_state(g.state, h, &s);

        // beta and alpha of this head, a warp for a quarter row
        if hidden(warp) < 8 {
            let at = (h + warp / 4 * VALUES) * N + warp % 4 * 512 + lane * 16;
            let (w, s) = (load4(g.gates_q.byte_add(at)), load_half(g.gates_s.add(at / 32)));
            let (mut k, tokens) = (0, times(T));
            while k < tokens {
                let (mut sum, mut i) = (0.0, 0);
                while i < 4 {
                    let x = load4(g.x.add(k * N + at % N + i * 4) as *const u32).map(f32::from_bits);
                    let mut j = 0;
                    while j < 4 {
                        sum = fma((w[i] >> (j * 8)) as i8 as f32, x[j], sum);
                        j += 1;
                    }
                    i += 1;
                }
                put_f32(gates + (k * 8 + warp) * 4, lane_sum(sum * s, 32));
                k += 1;
            }
        }

        // convolution and silu of the head's q, k and v
        let (mut p, passes) = (0, times(passes));
        while p < passes {
            let e = p * THREADS + t;
            let (k, i) = (e / (3 * S), e % (3 * S));
            let live = k < T;
            let k = if live { k } else { 0 };
            let channel = match i / S {
                0 => h % KEYS * S,
                1 => (KEYS + h % KEYS) * S,
                _ => (2 * KEYS + h) * S,
            } + i % S;
            let (mut sum, mut j, mut now) = (0.0, 0, 0.0);
            while j < 4 {
                // j = 3 is this token, 0 the one three before it
                let old = g.history.add((g.position + RING + k + j - 3) % RING * CHANNELS + channel);
                let new = g.input.add((k + j).wrapping_sub(3).wrapping_mul(INPUT).wrapping_add(channel));
                now = read(if k + j >= 3 { new } else { old });
                sum = fma(load_f32(g.conv.add(channel * 4 + j)), now, sum);
                j += 1;
            }
            // two value heads read the same q and k; one of them keeps those
            store_if(live && (i >= 2 * S || h < KEYS), g.history.add((g.position + k) % RING * CHANNELS + channel), now);
            let v = silu(sum);
            put_f32(qkv + e * 4, v);
            put_f32(squares + e / 32 * 4, lane_sum(v * v, 32));
            p += 1;
        }
        barrier();

        // everyone has read the old log
        let live = t < T * S;
        let k = if live { t / S } else { 0 };
        store_if(live, g.log.add((k * VALUES + h) * LOG + t % S), get_f32(qkv + ((k * 3 + 1) * S + t % S) * 4));

        // the state, token after token
        let (a, dt) = (load_f32(g.a.add(h)), load_f32(g.dt.add(h)));
        let (mut k, tokens) = (0, times(T));
        while k < tokens {
            let beta = sigmoid(four(gates + k * 32));
            let keep = keep_factor(four(gates + k * 32 + 16) + dt, a);
            let delta = step(&mut s, Shared { qkv, squares, out, out_squares }, k, beta, keep);
            let log = g.log.add((k * VALUES + h) * LOG + S);
            store_if(part == 0, log.add(column), delta);
            store_if(t == 0, log.add(S), keep);
            k += 1;
        }
        barrier();

        if hidden(warp) < T * S / 32 {
            let (k, c) = (t / S, t % S);
            let (mut sum, mut i) = (0.0, 0);
            while i < 32 {
                sum += get_f32(out_squares + (k * 32 + i) * 4);
                i += 1;
            }
            let gate = load_f32(g.input.add(k * INPUT + CHANNELS + h * S + c));
            let r = inverse_sqrt(fma(sum, 1.0 / S as f32, 1e-6));
            let (q, s) = quantize(get_f32(out + t * 4) * r * load_f32(g.norm.add(c)) * sigmoid(gate), 127.0);
            let at = (k * VALUES + h) * S + c;
            store_byte_if(true, g.y.add(at), q);
            store_if(lane == 0, g.y_scale.add(at / 32), s);
        }
    }
}

macro_rules! recurrent {
    ($($name:ident: $t:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            input: *const f32, x: *const f32, gates_q: *const u32, gates_s: *const u16, conv: *const f32, a: *const f32,
            dt: *const f32, norm: *const f32, history: *mut f32, state: *mut f32, y: *mut i8, y_scale: *mut f32, log: *mut f32, kept: u32, position: u32,
        ) {
            unsafe {
                recurrent::<$t>(Args {
                    input, x, gates_q, gates_s, conv, a, dt, norm, history, state, y, y_scale, log, kept: kept as usize, position: position as usize,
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
}
