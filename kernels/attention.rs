//! Attention, after its input matrices: `prepare` norms and rotates the heads and adds the tokens to the cache, `attend`
//! does the softmax over a share of the cached tokens, `gather` puts the shares together and applies the gate.

use crate::both::PAIR_SHARES;
use crate::tensor::*;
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
const SHARES: usize = 33;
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
        let (t, sm) = (thread(), shared());
        let (warp, lane) = (t / 32, t % 32);
        // blocks run in about this order: all tokens look at the same share of the past together, and neighbours want
        // mostly the same of it, so that it comes from the L2 cache
        let tokens = blocks() / (KV * SHARES);
        core::hint::assert_unchecked(tokens > 0);
        let (share, kv, token) = (block() / tokens / KV, block() / tokens % KV, block() % tokens);
        let b = (token * KV + kv) * SHARES + share;
        // the chosen blocks, then the tokens of the unfinished one
        let finished = (position + token + 1) / POOL;
        let chosen = finished > keep;
        let kept = if chosen { keep } else { finished } * POOL;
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
                    finished * POOL + cell - kept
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

/// `attend` on the tensor cores: a share is 64 cells, all worked on at once. Shared memory is what limits `attend`, which
/// reads every key for each of the 8 heads; here a matrix instruction reads it once.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_attend_read(
    q: *const f32, k: *const u16, v: *const u16, part: *mut f32, sums: *mut f32, list: *const u32, keep: u32, position: u32,
) {
    const CELLS: usize = 64;
    const LOADS: usize = CELLS * S / 8 / 256; // of 8 values, for each thread
    const PITCH: usize = S + 8; // values from a row to the next
    const WEIGHTS: usize = CELLS + 8; // the same for the weights
    unsafe {
        let (t, sm, keep) = (thread(), shared(), keep as usize);
        let (warp, lane) = (t / 32, t % 32);
        let tokens = blocks() / (KV * SHARES);
        core::hint::assert_unchecked(tokens > 0);
        let (share, kv, token) = (block() / tokens / KV, block() / tokens % KV, block() % tokens);
        let place = ((token * KV + kv) * SHARES + share) * HEADS;

        let finished = (position as usize + token + 1) / POOL;
        let chosen = finished > keep;
        let kept = if chosen { keep } else { finished } * POOL;
        let cells = kept + (position as usize + token + 1) % POOL;
        let list = list.add(token * keep);
        let first = share * CELLS;
        if first >= cells {
            // nothing in it: no weight, and numbers that do no harm
            store_if(true, sums.add((place + t % HEADS) * 2), -1e30);
            store_if(true, sums.add((place + t % HEADS) * 2 + 1), 0.0);
            let mut h = 0;
            while h < HEADS {
                store_if(true, part.add((place + h) * S + t), 0.0);
                h += 1;
            }
            return;
        }
        let count = if cells - first < CELLS { cells - first } else { CELLS };

        let queries = sm; // f16 [16][PITCH], half of the rows empty
        // a warp's 16 rows of 20 floats, where the queries were: so two blocks fit a core
        let results = sm;
        let rows = results + 8 * 1280; // f16 [CELLS][PITCH]: the keys, then the values
        let weights = rows + CELLS * PITCH * 2; // f16 [16][WEIGHTS], half empty

        // everything is asked for at once
        let (mut keys, mut values) = ([[0u32; 4]; LOADS], [[0u32; 4]; LOADS]);
        let mut i = 0;
        while i < LOADS {
            let e = i * 256 + t;
            let row = if e / (S / 8) < count { e / (S / 8) } else { 0 };
            let cell = first + row;
            let cell = if cell >= kept {
                finished * POOL + cell - kept
            } else if chosen {
                load_u32(list.add(cell / POOL)) as usize * POOL + cell % POOL
            } else {
                cell
            };
            let at = (cell * KV + kv) * S + e % (S / 8) * 8;
            keys[i] = load4(k.add(at) as *const u32);
            values[i] = load4(v.add(at) as *const u32);
            i += 1;
        }
        let q = q.add((token * Q + kv * HEADS) * S);
        let mut i = 0;
        while i < HEADS * S / 1024 {
            let e = i * 1024 + t * 4;
            let x = load4(q.add(e) as *const u32).map(f32::from_bits);
            let to = queries + (e / S * PITCH + e % S) * 2;
            put(to, pack(x[0], x[1]));
            put(to + 4, pack(x[2], x[3]));
            put(to + HEADS * PITCH * 2, 0);
            put(to + HEADS * PITCH * 2 + 4, 0);
            i += 1;
        }
        if t < HEADS * CELLS / 2 {
            put(weights + ((HEADS + t / (CELLS / 2)) * WEIGHTS + t % (CELLS / 2) * 2) * 2, 0);
        }
        let to = |i: usize| rows + ((i * 256 + t) / (S / 8) * PITCH + (i * 256 + t) % (S / 8) * 8) * 2;
        let mut i = 0;
        while i < LOADS {
            put4(to(i), keys[i]);
            i += 1;
        }
        barrier();

        // the scores: 16 cells for a warp, and half of the sum
        let mut s = [0f32; 8];
        let mut d = 0;
        while d < S / 32 {
            let at = (warp / 4 * (S / 32) + d) * 32;
            let a = load_inputs(queries + at, PITCH);
            multiply(a, load_weights(rows + warp % 4 * 16 * PITCH * 2 + at, PITCH), &mut s);
            d += 1;
        }
        barrier();
        let own = results + warp * 1280;
        store_sums(own, s);
        barrier();

        // a warp a head, 2 cells a lane
        let cell = lane * 2;
        let score = |c: usize| {
            let at = results + c / 16 * 1280 + (warp * 20 + c % 16) * 4;
            if c < count { (get_f32(at) + get_f32(at + 4 * 1280)) * (1.0 / 16.0) } else { -1e30 }
        };
        let (a, b) = (score(cell), score(cell + 1));
        let most = lane_max(larger(a, b));
        let weight = |c: usize, s: f32| if c < count { exp(s - most) } else { 0.0 };
        let (a, b) = (weight(cell, a), weight(cell + 1, b));
        let total = lane_sum(a + b, 32);
        put(weights + (warp * WEIGHTS + cell) * 2, pack(a, b));
        store_if(lane == 0, sums.add((place + warp) * 2), most);
        store_if(lane == 0, sums.add((place + warp) * 2 + 1), total);
        let mut i = 0;
        while i < LOADS {
            put4(to(i), values[i]);
            i += 1;
        }
        barrier();

        // the weighted sums: 32 of the 256 places for a warp
        let mut s = [[0f32; 8]; 2];
        let mut c = 0;
        while c < CELLS / 16 {
            let a = load_inputs(weights + c * 32, WEIGHTS);
            let b = rows + (c * 16 * PITCH + warp * 32) * 2;
            multiply_values(a, load_values(b, PITCH), &mut s[0]);
            multiply_values(a, load_values(b + 32, PITCH), &mut s[1]);
            c += 1;
        }
        let mut i = 0;
        while i < 2 {
            store_sums(own, s[i]);
            warp_sync();
            let v = get4_f32(own + lane / 4 * 80 + lane % 4 * 16);
            store4(part.add((place + lane / 4) * S + warp * 32 + i * 16 + lane % 4 * 4), v);
            warp_sync();
            i += 1;
        }
    }
}

/// Cells a GPU block of `attention_pair` works on.
const PAIR_CELLS: usize = 64;

/// How many finished blocks a pair looks at, and whether the second token may look at the one after those.
#[inline(always)]
unsafe fn pair_count(counts: *const u32, pair: usize, listed: bool, first: usize) -> (usize, bool) {
    unsafe {
        let c = load_u32(counts.add(pair));
        if listed { ((c & 0x7fff_ffff) as usize, c >> 31 != 0) } else { (first, true) }
    }
}

/// Two neighbouring tokens on the tensor cores: their 8 heads each fill the 16 rows, and most of what they look at is
/// the same. A pair walks the blocks that either token picked, and each sees only its own. The block the first token
/// stands in comes last, and is looked at cell by cell: the second token may see more of it.
/// part: [pairs][KV][PARTS][2 HEADS][S]; sums the same with [2]. `listed`: is there a list (choose.rs), or do
/// both look at everything? Grid pairs * KV * PARTS, block 256.
/// PARTS, AHEAD and TWO are for experiments: GPU blocks for a pair, whether to fetch the next cells early, and pairs at all.
#[inline(always)]
pub unsafe fn attend_pair<const PARTS: usize, const AHEAD: bool, const TWO: bool, const SPLIT: bool>(
    q: *const f32, k: *const u16, v: *const u16, part: *mut f32, sums: *mut f32, list: *const u32, counts: *const u32, keep: u32,
    position: u32, tokens: u32, listed: u32, starts: *const u32,
) {
    const CELLS: usize = PAIR_CELLS;
    const LOADS: usize = CELLS * S / 8 / 256; // of 8 values, for each thread
    const PITCH: usize = S + 8; // values from a row to the next
    const WEIGHTS: usize = CELLS + 8; // the same for the weights
    unsafe {
        let (t, sm, listed) = (thread(), shared(), listed != 0);
        let (warp, lane) = (t / 32, t % 32);
        let pairs = blocks() / (KV * PARTS);
        core::hint::assert_unchecked(pairs > 0);
        // neighbours look at the same share of the past at the same time, and find it in the L2 cache
        let (share, kv, pair) = (block() / pairs / KV, block() / pairs % KV, block() % pairs);
        let place = ((pair * KV + kv) * PARTS + share) * 2 * HEADS;
        let each = if TWO { 2 } else { 1 };
        let two = TWO && pair * 2 + 1 < tokens as usize;
        let at_a = position as usize + pair * each;
        let finished = (at_a + 1) / POOL;
        let (count, open) = pair_count(counts, pair, listed, finished);
        let list = list.add(pair * each * keep as usize);
        let (mut first, cells, next) = if SPLIT {
            // all pairs of a group have the same stretch of the past for a share, so what one loads the others find in L2
            let at = starts.add(pair * (PARTS + 1) + share);
            (load_u32(at) as usize * POOL, load_u32(at.add(1)) as usize * POOL, CELLS)
        } else {
            (share * CELLS, (count + 1) * POOL, PARTS * CELLS)
        };
        if first >= cells {
            return;
        }
        // of the block the first token stands in, how many cells each may see
        let own_a = at_a + 1 - finished * POOL;
        let own_b = if two && open { if own_a + 1 < POOL { own_a + 1 } else { POOL } } else { 0 };
        // a block of the walk: its first cell, and how many of its cells each may see
        let visit = |j: usize| {
            if j * POOL >= cells {
                (finished * POOL, 0, 0)
            } else if j < count {
                let entry = if listed { load_u32(list.add(j)) } else { j as u32 | 3 << 30 };
                let sees = |yes: bool| if yes { POOL } else { 0 };
                ((entry & 0x3fff_ffff) as usize * POOL, sees(entry >> 30 & 1 != 0), sees(two && entry >> 31 != 0))
            } else {
                (finished * POOL, own_a, own_b)
            }
        };

        // 44 KB, so that two blocks fit a core
        let queries = sm; // f16 [16][PITCH]
        let rows = queries + 16 * PITCH * 2; // f16 [CELLS][PITCH]: the keys, then the values
        let results = rows; // between those: a warp's 16 rows of 20 floats
        let weights = rows + CELLS * PITCH * 2; // f16 [16][WEIGHTS]
        let scales = weights + 16 * WEIGHTS * 2; // [16], what a new largest score does to a row's sums so far

        // a warp takes 8 rows, so two blocks, and a lane 8 values of each
        let fetch = |from: *const u16, first: usize| {
            let at = |half: usize| from.add((visit(first / POOL + warp * 2 + half).0 * KV + kv) * S + lane * 8) as *const u32;
            let at = [at(0), at(1)];
            let mut x = [[0u32; 4]; LOADS];
            let mut i = 0;
            while i < LOADS {
                x[i] = load4(at[i / POOL].add(i % POOL * KV * S / 2));
                i += 1;
            }
            x
        };
        let mut keys = fetch(k, first);
        let mut i = 0;
        while i < 2 * HEADS * S / 1024 {
            let e = i * 1024 + t * 4;
            let (row, c) = (e / S, e % S);
            let token = pair * each + if two { row / HEADS } else { 0 };
            let x = load4(q.add(((token * Q + kv * HEADS) + row % HEADS) * S + c) as *const u32).map(f32::from_bits);
            let to = queries + (row * PITCH + c) * 2;
            put(to, pack(x[0], x[1]));
            put(to + 4, pack(x[2], x[3]));
            i += 1;
        }
        // the sums stay in the registers the tensor cores use. Which rows those are for, one of their loads tells
        put_f32(results + (t / 16 * 20 + t % 16) * 4, (t / 16) as f32);
        barrier();
        let row_of = load_sums(results).map(|r| scales + r as usize * 4);
        barrier();

        let to = |i: usize| rows + ((warp * 8 + i) * PITCH + lane * 8) * 2;
        let own = results + warp * 1280;
        // for this warp's row of each token: the largest score so far, and the sum of the weights
        let (mut most, mut total) = ([-1e30f32; 2], [0f32; 2]);
        let mut sum = [[0f32; 8]; 2];
        while first < cells {
            if !AHEAD {
                keys = fetch(k, first);
            }
            let mut i = 0;
            while i < LOADS {
                put4(to(i), keys[i]);
                i += 1;
            }
            barrier();

            // the values are on their way while the scores are made: 16 cells for a warp, and half of the sum
            let mut values = if AHEAD { fetch(v, first) } else { [[0; 4]; LOADS] };
            let mut s = [0f32; 8];
            let mut d = 0;
            while d < S / 32 {
                let at = (warp / 4 * (S / 32) + d) * 32;
                multiply(load_inputs(queries + at, PITCH), load_weights(rows + warp % 4 * 16 * PITCH * 2 + at, PITCH), &mut s);
                d += 1;
            }
            barrier();
            store_sums(own, s);
            barrier();

            // a warp has the same head of both tokens, a lane 2 cells
            let c = lane * 2;
            let (_, a, b) = visit((first + c) / POOL);
            let sees = [[c % POOL < a, c % POOL + 1 < a], [c % POOL < b, c % POOL + 1 < b]];
            let mut who = 0;
            while who < 2 {
                let row = who * HEADS + warp;
                let score = |i: usize| {
                    let at = results + (c + i) / 16 * 1280 + (row * 20 + (c + i) % 16) * 4;
                    // no infinities: a token that sees nothing here gets no weight, and no NaN
                    if sees[who][i] { (get_f32(at) + get_f32(at + 4 * 1280)) * (1.0 / 16.0) } else { -1e30 }
                };
                let (a, b) = (score(0), score(1));
                let top = larger(most[who], lane_max(larger(a, b)));
                let scale = exp(most[who] - top);
                let weight = |i: usize, s: f32| if sees[who][i] { exp(s - top) } else { 0.0 };
                let (a, b) = (weight(0, a), weight(1, b));
                put(weights + (row * WEIGHTS + c) * 2, pack(a, b));
                total[who] = total[who] * scale + lane_sum(a + b, 32);
                most[who] = top;
                put_f32(scales + row * 4, scale);
                who += 1;
            }
            barrier();
            if !AHEAD {
                values = fetch(v, first);
            }
            let mut i = 0;
            while i < LOADS {
                put4(to(i), values[i]);
                i += 1;
            }
            // the next keys are on their way while these are summed
            first += next;
            if AHEAD {
                keys = fetch(k, first);
            }
            barrier();

            // the weighted sums: 32 of the 256 places for a warp
            let mut i = 0;
            while i < 8 {
                let scale = get_f32(row_of[i]);
                sum[0][i] *= scale;
                sum[1][i] *= scale;
                i += 1;
            }
            let mut c = 0;
            while c < CELLS / 16 {
                let a = load_inputs(weights + c * 32, WEIGHTS);
                let b = rows + (c * 16 * PITCH + warp * 32) * 2;
                multiply_values(a, load_values(b, PITCH), &mut sum[0]);
                multiply_values(a, load_values(b + 32, PITCH), &mut sum[1]);
                c += 1;
            }
            barrier();
        }
        let mut i = 0;
        while i < 2 {
            store_sums(own, sum[i]);
            warp_sync();
            let mut who = 0;
            while who < 2 {
                let row = who * HEADS + lane / 4;
                let v = get4_f32(own + row * 80 + lane % 4 * 16);
                store4(part.add((place + row) * S + warp * 32 + i * 16 + lane % 4 * 4), v);
                who += 1;
            }
            warp_sync();
            i += 1;
        }
        let mut who = 0;
        while who < 2 {
            let row = who * HEADS + warp;
            store_if(lane == 0, sums.add((place + row) * 2), most[who]);
            store_if(lane == 0, sums.add((place + row) * 2 + 1), total[who]);
            who += 1;
        }
    }
}

macro_rules! pair {
    ($($name:ident: $parts:expr, $ahead:literal, $two:literal, $split:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            q: *const f32, k: *const u16, v: *const u16, part: *mut f32, sums: *mut f32, list: *const u32, counts: *const u32,
            keep: u32, position: u32, tokens: u32, listed: u32, starts: *const u32,
        ) {
            unsafe { attend_pair::<{ $parts }, $ahead, $two, $split>(q, k, v, part, sums, list, counts, keep, position, tokens, listed, starts) }
        }
    )*};
}
pair! {
    attention_pair: PAIR_SHARES, false, true, false;
}
#[cfg(lab)]
pair! {
    lab_pair_4: 4, false, true, false;
    lab_pair_8: 8, false, true, false;
    lab_pair_16: 16, false, true, false;
    lab_pair_ahead: 16, true, true, false;
    lab_solo: 16, false, false, false;
    lab_solo_ahead: 16, true, false, false;
    lab_split: 8, false, true, true;
}

/// `gather` for those pairs, y as f16. Grid tokens * Q, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_gather_pair(
    part: *const f32, sums: *const f32, input: *const f32, y: *mut u16, counts: *const u32, position: u32, listed: u32,
) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let (token, head) = (block() / Q, block() % Q);
        let (pair, row) = (token / 2, token % 2 * HEADS + head % HEADS);
        let (count, _) = pair_count(counts, pair, listed != 0, (position as usize + pair * 2 + 1) / POOL);
        let shares = ((count + 1) * POOL).div_ceil(PAIR_CELLS);
        let shares = if shares < PAIR_SHARES { shares } else { PAIR_SHARES };
        let place = |share: usize| ((pair * KV + head / HEADS) * PAIR_SHARES + share) * 2 * HEADS + row;
        if hidden(t) < shares {
            put_f32(sm + t * 8, load_f32(sums.add(place(t) * 2)));
            put_f32(sm + t * 8 + 4, load_f32(sums.add(place(t) * 2 + 1)));
        }
        barrier();
        let (mut most, mut i) = (-1e30, 0);
        while i < shares {
            most = larger(most, get_f32(sm + i * 8));
            i += 1;
        }
        let (mut total, mut sum, mut i) = (0.0, 0.0, 0);
        while i < shares {
            let w = exp(get_f32(sm + i * 8) - most);
            total = fma(w, get_f32(sm + i * 8 + 4), total);
            sum = fma(w, load_f32(part.add(place(i) * S + t)), sum);
            i += 1;
        }
        let gate = sigmoid(load_f32(input.add(token * INPUT + (head * 2 + 1) * S + t)));
        store_half_if(true, y.add((token * Q + head) * S + t), sum * inverse(total) * gate);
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
