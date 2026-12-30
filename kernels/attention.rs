//! Attention, after its input matrices: `prepare` norms and rotates the heads and adds the tokens to the cache, `attend`
//! does the softmax over a share of the cached tokens, `gather` puts the shares together and applies the gate.

use crate::volta::*;

const Q: usize = 16; // query heads
const KV: usize = 2; // key and value heads
const S: usize = 256; // head size
const ROTATED: usize = 64;
const INPUT: usize = Q * 2 * S + 2 * KV * S; // a query and a gate for each head; keys; values

// the index that picks blocks of tokens: query heads, their size, tokens a block
const IQ: usize = 4;
const IS: usize = 128;
const POOL: usize = 4;
const RING: usize = 2048; // rows of raw index keys kept, a position's at position % RING

/// Shares of the tokens for each query and key/value head.
const SHARES: usize = 32;
/// Tokens a block of `attend` takes at once.
const CELLS: usize = 32;
const HEADS: usize = Q / KV; // query heads for each key/value head

/// Blocks of `prepare` for each token: a head each, then the raw index key, and the pooled one.
const ROLES: usize = Q + KV + IQ + 2;

/// 256 threads.
#[inline(always)]
unsafe fn prepare(
    input: *const f32,   // [T][INPUT]
    index: *const f32,   // [T][IQ * IS + IS]: index queries, raw index key
    q_norm: *const f32,  // [S]
    k_norm: *const f32,  // [S]
    iq_norm: *const f32, // [IS]
    ik_norm: *const f32, // [IS]
    rope: *const f32,    // [context][ROTATED]: cosines, then sines
    q: *mut f32,         // [T][Q][S]
    k: *mut u16,         // f16 [context][KV][S]
    v: *mut u16,
    iq: *mut f32,        // [T][IQ][IS]
    raw: *mut f32,       // [RING][IS]
    pooled: *mut u16,    // f16 [context / POOL][IS]
    position: usize,
) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let (token, role) = (block() / ROLES, block() % ROLES);
        let p = position + token;
        let input = input.add(token * INPUT);
        const STRIDE: usize = IQ * IS + IS;
        // the head's values, their number and norm weights, and the position it is rotated to
        let (x, size, norm, at);
        if role < Q {
            (x, size, norm, at) = (load_f32(input.add(role * 2 * S + t)), S, q_norm, p);
        } else if role < Q + KV {
            let h = role - Q;
            (x, size, norm, at) = (load_f32(input.add(Q * 2 * S + h * S + t)), S, k_norm, p);
            store_half_if(true, v.add((p * KV + h) * S + t), load_f32(input.add(Q * 2 * S + (KV + h) * S + t)));
        } else if role < Q + KV + IQ {
            (x, size, norm, at) = (load_f32(index.add(token * STRIDE + (role - Q - KV) * IS + t % IS)), IS, iq_norm, p);
        } else if role == ROLES - 2 {
            store_if(t < IS, raw.add(p % RING * IS + t % IS), load_f32(index.add(token * STRIDE + IQ * IS + t % IS)));
            return;
        } else {
            if (p + 1) % POOL != 0 {
                return;
            }
            // the mean of the block's four keys, from this launch's tokens or from before
            let (mut sum, mut j) = (0.0, 0);
            while j < POOL {
                let new = index.wrapping_add(token.wrapping_sub(j).wrapping_mul(STRIDE).wrapping_add(IQ * IS + t % IS));
                let old = raw.add((p + RING - j) % RING * IS + t % IS);
                sum += read(if token >= j { new } else { old });
                j += 1;
            }
            (x, size, norm, at) = (sum * (1.0 / POOL as f32), IS, ik_norm, p + 1 - POOL);
        }

        let (squares, values) = (sm, sm + 32);
        put_f32(squares + t / 32 * 4, lane_sum(x * x, 32));
        barrier();
        let (mut sum, mut i) = (0.0, 0);
        while i < 8 {
            sum += if i * 32 < size { get_f32(squares + i * 4) } else { 0.0 };
            i += 1;
        }
        let x = x * inverse_sqrt(sum * inverse(size as u32 as f32) + 1e-6) * load_f32(norm.add(t % size));
        put_f32(values + t * 4, x);
        barrier();
        let pair = t % (ROTATED / 2);
        let (a, b) = (get_f32(values + pair * 4), get_f32(values + (pair + ROTATED / 2) * 4));
        let (cos, sin) = (load_f32(rope.add(at * ROTATED + pair)), load_f32(rope.add(at * ROTATED + ROTATED / 2 + pair)));
        let turned = if t < ROTATED / 2 { a * cos - b * sin } else { a * sin + b * cos };
        let x = if t < ROTATED { turned } else { x };
        if role < Q {
            store_if(true, q.add((token * Q + role) * S + t), x);
        } else if role < Q + KV {
            store_half_if(true, k.add((p * KV + role - Q) * S + t), x);
        } else if role < Q + KV + IQ {
            store_if(t < IS, iq.add((token * IQ + role - Q - KV) * IS + t % IS), x);
        } else {
            store_half_if(t < IS, pooled.add(p / POOL * IS + t % IS), x);
        }
    }
}

/// One share of the cached tokens, for one token and key/value head: the HEADS softmaxes over it, unfinished. A thread
/// has one of the 256 places of the values; for the scores a warp has a query head and a lane a cached token.
#[inline(always)]
unsafe fn attend(
    q: *const f32,
    k: *const u16,
    v: *const u16,
    part: *mut f32, // [T][KV][SHARES][HEADS][S]
    sums: *mut f32, // [T][KV][SHARES][HEADS][2]: the largest score, the sum of the exponentials
    list: *const u32, // [T][keep]: the blocks of POOL tokens it may look at, if there are more than that
    keep: usize,
    position: usize,
) {
    unsafe {
        let (t, b, sm) = (thread(), block(), shared());
        let (warp, lane) = (t / 32, t % 32);
        let (token, kv, share) = (b / (KV * SHARES), b / SHARES % KV, b % SHARES);
        // the chosen blocks, then the tokens of the unfinished one
        let blocks = (position + token + 1) / POOL;
        let chosen = blocks > keep;
        let kept = if chosen { keep } else { blocks } * POOL;
        let cells = kept + (position + token + 1) % POOL;
        let list = list.add(token * keep);
        let size = cells.div_ceil(SHARES * CELLS) * CELLS;
        let (start, end) = (share * size, (share + 1) * size);
        let end = if end < cells { end } else { cells };

        let queries = sm; // [HEADS][S]
        let keys = queries + HEADS * S * 4; // [CELLS][S], a row 16 bytes longer, so that the lanes read other banks
        const ROW: usize = S * 4 + 16;
        let weights = keys + CELLS * ROW; // [HEADS][CELLS]
        let scales = weights + HEADS * CELLS * 4; // [HEADS]
        let mut h = 0;
        while h < HEADS {
            put_f32(queries + (h * S + t) * 4, load_f32(q.add((token * Q + kv * HEADS + h) * S + t)));
            h += 1;
        }
        // no infinities: a score is never near this
        const LOWEST: f32 = -1e30;
        let (mut most, mut total) = (LOWEST, 0.0);
        let mut sum = [0f32; HEADS];
        let mut at = start;
        while at < end {
            let mut values = [0f32; CELLS];
            let mut c = 0;
            while c < CELLS {
                let cell = if at + c < end { at + c } else { at };
                let cell = if cell >= kept {
                    blocks * POOL + cell - kept
                } else if chosen {
                    load_u32(list.add(cell / POOL)) as usize * POOL + cell % POOL
                } else {
                    cell
                };
                put_f32(keys + c * ROW + t * 4, load_half(k.add((cell * KV + kv) * S + t)));
                values[c] = load_half(v.add((cell * KV + kv) * S + t));
                c += 1;
            }
            barrier();
            let (mut score, mut d) = (0.0, 0);
            while d < S / 4 {
                let (a, b) = (get4_f32(queries + warp * S * 4 + d * 16), get4_f32(keys + lane * ROW + d * 16));
                score = fma(a[0], b[0], fma(a[1], b[1], fma(a[2], b[2], fma(a[3], b[3], score))));
                d += 1;
            }
            let live = at + lane < end;
            let score = if live { score * (1.0 / 16.0) } else { LOWEST };
            let top = larger(most, lane_max(score));
            let w = if live { exp(score - top) } else { 0.0 };
            let scale = exp(most - top);
            total = total * scale + lane_sum(w, 32);
            most = top;
            put_f32(weights + (warp * CELLS + lane) * 4, w);
            put_f32(scales + warp * 4, scale);
            barrier();
            let mut h = 0;
            while h < HEADS {
                let mut s = sum[h] * get_f32(scales + h * 4);
                let mut c = 0;
                while c < CELLS {
                    s = fma(get_f32(weights + (h * CELLS + c) * 4), values[c], s);
                    c += 1;
                }
                sum[h] = s;
                h += 1;
            }
            barrier();
            at += CELLS;
        }
        let mut h = 0;
        while h < HEADS {
            store_if(true, part.add((b * HEADS + h) * S + t), sum[h]);
            h += 1;
        }
        store_if(lane == 0, sums.add((b * HEADS + warp) * 2), most);
        store_if(lane == 0, sums.add((b * HEADS + warp) * 2 + 1), total);
    }
}

/// A block of 256 threads for each token and head.
#[inline(always)]
unsafe fn gather<const HALF: bool>(part: *const f32, sums: *const f32, input: *const f32, y: *mut i8, y_scale: *mut f32) {
    unsafe {
        let (t, b, sm) = (thread(), block(), shared());
        let (token, head) = (b / Q, b % Q);
        let place = |share: usize| ((token * KV + head / HEADS) * SHARES + share) * HEADS + head % HEADS;
        if hidden(t) < SHARES {
            put_f32(sm + t * 8, load_f32(sums.add(place(t) * 2)));
            put_f32(sm + t * 8 + 4, load_f32(sums.add(place(t) * 2 + 1)));
        }
        barrier();
        let (mut most, mut i) = (-1e30, 0);
        while i < SHARES {
            most = larger(most, get_f32(sm + i * 8));
            i += 1;
        }
        let (mut total, mut sum, mut i) = (0.0, 0.0, 0);
        while i < SHARES {
            let w = exp(get_f32(sm + i * 8) - most);
            total = fma(w, get_f32(sm + i * 8 + 4), total);
            sum = fma(w, load_f32(part.add(place(i) * S + t)), sum);
            i += 1;
        }
        let gate = load_f32(input.add(token * INPUT + (head * 2 + 1) * S + t));
        let v = sum * inverse(total) * sigmoid(gate);
        if HALF {
            store_half_if(true, (y as *mut u16).add(b * S + t), v);
            return;
        }
        let (q, s) = quantize(v, 127.0);
        store_byte_if(true, y.add(b * S + t), q);
        store_if(t % 32 == 0, y_scale.add((b * S + t) / 32), s);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prepare(
    input: *const f32, index: *const f32, q_norm: *const f32, k_norm: *const f32, iq_norm: *const f32, ik_norm: *const f32,
    rope: *const f32, q: *mut f32, k: *mut u16, v: *mut u16, iq: *mut f32, raw: *mut f32, pooled: *mut u16, position: u32,
) {
    unsafe { prepare(input, index, q_norm, k_norm, iq_norm, ik_norm, rope, q, k, v, iq, raw, pooled, position as usize) }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_attend(
    q: *const f32, k: *const u16, v: *const u16, part: *mut f32, sums: *mut f32, list: *const u32, keep: u32, position: u32,
) {
    unsafe { attend(q, k, v, part, sums, list, keep as usize, position as usize) }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_gather(part: *const f32, sums: *const f32, input: *const f32, y: *mut i8, y_scale: *mut f32) {
    unsafe { gather::<false>(part, sums, input, y, y_scale) }
}
/// The same with y as f16.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_gather_read(part: *const f32, sums: *const f32, input: *const f32, y: *mut u16) {
    unsafe { gather::<true>(part, sums, input, y as *mut i8, core::ptr::null_mut()) }
}
