//! Beyond a few thousand tokens attention looks only at the blocks of POOL tokens that suit the token best: `score`
//! rates them all, `choose` lists the best ones in their own order.

use crate::tensor::*;
use crate::shape::{IXD as S, IXH as HEADS, POOL};
use crate::volta::*;

/// Tokens a GPU block of `score` takes, a warp each, and index blocks at once, a lane each.
const TOKENS: usize = 8;
const AT_ONCE: usize = 32;

/// scores: [tokens][stride], the sum over the heads of what is positive of query . key. Grid: `parts` for every 8
/// tokens, 256 threads. A key is loaded once for all heads, and the next ones are on their way meanwhile.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_score(
    iq: *const f32, pooled: *const u16, scores: *mut f32, stride: u32, tokens: u32, blocks: u32, parts: u32,
) {
    const ROW: usize = S * 4 + 16;
    const ROUNDS: usize = AT_ONCE * S / 1024;
    unsafe {
        core::hint::assert_unchecked(parts > 0);
        let (t, sm, stride, blocks, parts) = (thread(), shared(), stride as usize, blocks as usize, parts as usize);
        let (warp, lane) = (t / 32, t % 32);
        let first = block() / parts * TOKENS;
        let live = first + warp < tokens as usize;
        let keys = sm + TOKENS * HEADS * S * 4;
        let mut i = 0;
        while i < HEADS * S / 32 {
            let c = i * 32 + lane;
            put_f32(sm + (warp * HEADS * S + c) * 4, load_f32(iq.add((if live { first + warp } else { first }) * HEADS * S + c)));
            i += 1;
        }
        let fetch = |at: usize| {
            let mut v = [[0u32; 2]; ROUNDS];
            let mut i = 0;
            while i < ROUNDS {
                let e = i * 1024 + t * 4;
                let b = at + e / S;
                v[i] = load2(pooled.add(if b < blocks { b } else { 0 } * S + e % S) as *const u32);
                i += 1;
            }
            v
        };
        let mut at = block() % parts * AT_ONCE;
        let mut next = fetch(at);
        while at < blocks {
            let mut i = 0;
            while i < ROUNDS {
                let (e, v) = (i * 1024 + t * 4, next[i]);
                put4(keys + e / S * ROW + e % S * 4, [half(v[0]), half(v[0] >> 16), half(v[1]), half(v[1] >> 16)].map(f32::to_bits));
                i += 1;
            }
            next = fetch(at + parts * AT_ONCE);
            barrier();
            if live {
                let mut dot = [0f32; HEADS];
                let mut d = 0;
                while d < S / 4 {
                    let b = get4_f32(keys + lane * ROW + d * 16);
                    let mut h = 0;
                    while h < HEADS {
                        let a = get4_f32(sm + ((warp * HEADS + h) * S + d * 4) * 4);
                        dot[h] = fma(a[0], b[0], fma(a[1], b[1], fma(a[2], b[2], fma(a[3], b[3], dot[h]))));
                        h += 1;
                    }
                    d += 1;
                }
                let (mut sum, mut h) = (0.0, 0);
                while h < HEADS {
                    sum += larger(dot[h], 0.0);
                    h += 1;
                }
                store_if(at + lane < blocks, scores.add((first + warp) * stride + at + lane), sum);
            }
            barrier();
            at += parts * AT_ONCE;
        }
    }
}

/// `choose_score` on the tensor cores, for long passes. A GPU block takes 32 tokens, and `parts` of them share the index
/// blocks. The queries stay in registers: 16 rows, so 4 tokens with their heads, for a warp.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_score_read(
    iq: *const f32, pooled: *const u16, scores: *mut f32, stride: u32, tokens: u32, blocks: u32, parts: u32,
) {
    const TOKENS: usize = 32;
    const PITCH: usize = S + 8;
    const STEPS: usize = S / 16;
    unsafe {
        core::hint::assert_unchecked(parts > 0);
        let (t, sm, stride, blocks, parts) = (thread(), shared(), stride as usize, blocks as usize, parts as usize);
        let (warp, lane) = (t / 32, t % 32);
        let first = block() / parts * TOKENS;
        let tokens = tokens as usize - first;
        let keys = sm + TOKENS * HEADS * PITCH * 2;
        let (mut i, copies) = (0, times(TOKENS * HEADS * S / 1024));
        while i < copies {
            let e = i * 1024 + t * 4;
            let row = e / S;
            let x = load4(iq.add((first + if row / HEADS < tokens { row / HEADS } else { 0 }) * HEADS * S + row % HEADS * S + e % S) as *const u32);
            let to = sm + (row * PITCH + e % S) * 2;
            put(to, pack(f32::from_bits(x[0]), f32::from_bits(x[1])));
            put(to + 4, pack(f32::from_bits(x[2]), f32::from_bits(x[3])));
            i += 1;
        }
        barrier();
        let mut q = [[0u32; 8]; STEPS];
        let mut d = 0;
        while d < STEPS {
            q[d] = load_inputs(sm + warp * 16 * PITCH * 2 + d * 32, PITCH);
            d += 1;
        }
        barrier();

        // now the queries' place is free for the results
        let own = sm + warp * 1280;
        let fetch = |at: usize| {
            let row = |i: usize| {
                let e = i * 256 + t;
                let b = at + e / (S / 8);
                load4(pooled.add(if b < blocks { b } else { 0 } * S + e % (S / 8) * 8) as *const u32)
            };
            [row(0), row(1)]
        };
        let mut at = block() % parts * AT_ONCE;
        let mut next = fetch(at);
        while at < blocks {
            let mut i = 0;
            while i < 2 {
                let e = i * 256 + t;
                put4(keys + (e / (S / 8) * PITCH + e % (S / 8) * 8) * 2, next[i]);
                i += 1;
            }
            next = fetch(at + parts * AT_ONCE);
            barrier();
            let mut piece = 0;
            while piece < 2 {
                let mut s = [0f32; 8];
                let mut d = 0;
                while d < STEPS {
                    multiply(q[d], load_weights(keys + piece * 16 * PITCH * 2 + d * 32, PITCH), &mut s);
                    d += 1;
                }
                store_sums(own, s);
                warp_sync();
                // a lane has two index blocks for one of the 4 tokens
                let mut i = 0;
                while i < 2 {
                    let (token, b) = (warp * 4 + lane / 8, lane % 8 * 2 + i);
                    let (mut sum, mut h) = (0.0, 0);
                    while h < HEADS {
                        sum += larger(get_f32(own + ((lane / 8 * HEADS + h) * 20 + b) * 4), 0.0);
                        h += 1;
                    }
                    let b = at + piece * 16 + b;
                    let live = token < tokens && b < blocks;
                    store_if(live, scores.add(if live { (first + token) * stride + b } else { 0 }), sum);
                    i += 1;
                }
                warp_sync();
                piece += 1;
            }
            barrier();
            at += parts * AT_ONCE;
        }
    }
}

/// Finds the `keep` best of more scores than that, and gives them to `keep_it` in their own order: if a thread has one, its
/// place among them, its number and its score. A GPU block of 256 threads. The scores are not negative, so their bits
/// sort like the numbers: four rounds, a byte each, find the last one kept.
#[inline(always)]
unsafe fn best(scores: *const u32, blocks: usize, keep: usize, keep_it: impl Fn(bool, usize, usize, u32)) {
    const AHEAD: usize = 8;
    unsafe {
        let (t, sm) = (thread(), shared());
        let warp = t / 32;
        let counters = sm; // [256]
        let sums = counters + 1024; // [8][2], floats
        let found = sums + 64; // the byte, and how many are still to be kept in it
        let fetch = |start: usize| {
            let mut v = [0u32; AHEAD];
            let mut i = 0;
            while i < AHEAD {
                let b = start + i * 256 + t;
                v[i] = load_u32(scores.add(if b < blocks { b } else { 0 }));
                i += 1;
            }
            v
        };
        let (mut last, mut left) = (0u32, keep as f32);
        let mut shift = 32;
        while shift > 0 {
            shift -= 8;
            put(counters + t * 4, 0);
            barrier();
            let mut start = 0;
            while start < blocks {
                let v = fetch(start);
                let mut i = 0;
                while i < AHEAD {
                    let same = start + i * 256 + t < blocks && (shift == 24 || v[i] >> (shift + 8) == last);
                    count_if(same, counters + (v[i] >> shift & 255) as usize * 4);
                    i += 1;
                }
                start += AHEAD * 256;
            }
            barrier();
            // how many are in higher bytes
            let own = get(counters + t * 4) as f32;
            let (below, all) = lanes_below(own);
            put_f32(sums + warp * 4, all);
            barrier();
            let (mut above, mut w) = (all - below - own, 0);
            while w < 8 {
                above += if w > warp { get_f32(sums + w * 4) } else { 0.0 };
                w += 1;
            }
            let here = above < left && left <= above + own;
            put_f32_if(here, found, t as f32);
            put_f32_if(here, found + 4, left - above);
            barrier();
            last = last << 8 | get_f32(found) as u32;
            left = get_f32(found + 4);
            barrier();
        }

        // all that are better, and of those just as good the first ones
        let (mut better, mut equal) = (0.0, 0.0);
        let mut start = 0;
        while start < blocks {
            let v = fetch(start);
            let mut i = 0;
            while i < AHEAD {
                let b = start + i * 256 + t;
                let live = b < blocks;
                let (is_better, is_equal) = (live && v[i] > last, live && v[i] == last);
                let (below_better, all_better) = lanes_below(if is_better { 1.0 } else { 0.0 });
                let (below_equal, all_equal) = lanes_below(if is_equal { 1.0 } else { 0.0 });
                put_f32(sums + warp * 8, all_better);
                put_f32(sums + warp * 8 + 4, all_equal);
                barrier();
                let (mut before, mut before_equal, mut w) = (better + below_better, equal + below_equal, 0);
                while w < 8 {
                    let (x, y) = (get_f32(sums + w * 8), get_f32(sums + w * 8 + 4));
                    before += if w < warp { x } else { 0.0 };
                    before_equal += if w < warp { y } else { 0.0 };
                    better += x;
                    equal += y;
                    w += 1;
                }
                let kept = is_better || is_equal && before_equal < left;
                let place = before + if before_equal < left { before_equal } else { left };
                keep_it(kept, if kept { place as usize } else { 0 }, b, v[i]);
                barrier();
                i += 1;
            }
            start += AHEAD * 256;
        }
    }
}

/// list: [tokens][keep]. A GPU block a token; nothing to do for those with no more than `keep` blocks.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_best(scores: *const f32, stride: u32, list: *mut u32, keep: u32, position: u32) {
    unsafe {
        let (token, keep) = (block(), keep as usize);
        let blocks = (position as usize + token + 1) / POOL;
        if blocks <= keep {
            return;
        }
        let list = list.add(token * keep);
        best(scores.add(token * stride as usize) as *const u32, blocks, keep, |yes, place, b, _| store_int_if(yes, list.add(place) as *mut i32, b as i32));
    }
}

/// The same on many cores, first half: each of a token's `parts` GPU blocks finds the best of its share of the scores. All
/// that `choose_best` would keep are among them, of equal ones too. some: [tokens][parts][keep] scores, then as many
/// numbers. A share must have more than `keep`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_some(scores: *const f32, stride: u32, some: *mut u32, tokens: u32, keep: u32, position: u32, parts: u32) {
    unsafe {
        let (keep, parts) = (keep as usize, parts as usize);
        core::hint::assert_unchecked(parts > 0);
        let (token, part) = (block() / parts, block() % parts);
        let blocks = (position as usize + token + 1) / POOL;
        let (first, end) = (blocks * part / parts, blocks * (part + 1) / parts);
        let to = some.add(block() * keep);
        let numbers = to.add(tokens as usize * parts * keep);
        best(scores.add(token * stride as usize + first) as *const u32, end - first, keep, |yes, place, b, v| {
            store_int_if(yes, to.add(place) as *mut i32, v as i32);
            store_int_if(yes, numbers.add(place) as *mut i32, (first + b) as i32);
        });
    }
}

/// `choose_best`, or `choose_some` with more than one part, for a block of the kernels below. With one part `to` is the list.
#[cfg(not(feature = "flash"))]
#[inline(always)]
unsafe fn choose_part<const T: usize>(scores: *const f32, stride: u32, to: *mut u32, keep: u32, position: u32, parts: u32) {
    unsafe {
        let (keep, parts) = (keep as usize, parts as usize);
        core::hint::assert_unchecked(parts > 0);
        let (token, part) = (block() / parts, block() % parts);
        let blocks = (position as usize + token + 1) / POOL;
        if blocks <= keep {
            return;
        }
        let (first, end) = (blocks * part / parts, blocks * (part + 1) / parts);
        let to = to.add(block() * keep);
        let scores_to = if parts > 1 { to } else { to.add(T * keep) };
        let numbers = if parts > 1 { to.add(T * parts * keep) } else { to };
        best(scores.add(token * stride as usize + first) as *const u32, end - first, keep, |yes, place, b, v| {
            store_int_if(yes, scores_to.add(place) as *mut i32, v as i32);
            store_int_if(yes, numbers.add(place) as *mut i32, (first + b) as i32);
        });
    }
}
/// That beside a matrix of 8 or 6 bits: the first tokens * parts blocks choose, the others do the matrix. Alone, choosing leaves most cores
/// without work. Shared memory: the matrix's, or 1104 bytes.
#[cfg(not(feature = "flash"))]
macro_rules! choose_beside {
    ($($dense:ident, $six:ident: $t:literal, $r:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $dense(
            scores: *const f32, stride: u32, to: *mut u32, keep: u32, position: u32, parts: u32,
            q: *const u32, d: *const u16, xq: *const u32, xd: *const f32, y: *mut f32, rows: u32,
        ) {
            let choosers = $t * parts as usize;
            unsafe {
                if block() < choosers {
                    return choose_part::<$t>(scores, stride, to, keep, position, parts);
                }
                crate::dense::dense::<4, 2, $t, { usize::next_power_of_two(2 * $t) }>([block() - choosers, blocks() - choosers], false, q, d, xq, xd, y, rows)
            }
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $six(
            scores: *const f32, stride: u32, to: *mut u32, keep: u32, position: u32, parts: u32,
            q: *const u32, high: *const u32, d: *const u16, xq: *const u32, xd: *const f32, y: *mut f32, rows: u32,
        ) {
            let choosers = $t * parts as usize;
            unsafe {
                if block() < choosers {
                    return choose_part::<$t>(scores, stride, to, keep, position, parts);
                }
                crate::dense::packed::<6, 2, 4, $r, $t, { usize::next_power_of_two($r * $t) }>([block() - choosers, blocks() - choosers], q, high, d, xq, xd, y, rows)
            }
        }
    )*};
}
#[cfg(not(feature = "flash"))]
choose_beside! {
    choose_dense_1, choose_six_1: 1, 2;
    choose_dense_2, choose_six_2: 2, 2;
    choose_dense_3, choose_six_3: 3, 2;
    choose_dense_4, choose_six_4: 4, 2;
    choose_dense_5, choose_six_5: 5, 2;
    choose_dense_6, choose_six_6: 6, 2;
    choose_dense_7, choose_six_7: 7, 2;
    choose_dense_8, choose_six_8: 8, 2;
    choose_dense_9, choose_six_9: 9, 1;
    choose_dense_10, choose_six_10: 10, 1;
    choose_dense_11, choose_six_11: 11, 1;
    choose_dense_12, choose_six_12: 12, 1;
    choose_dense_13, choose_six_13: 13, 1;
    choose_dense_14, choose_six_14: 14, 1;
    choose_dense_15, choose_six_15: 15, 1;
    choose_dense_16, choose_six_16: 16, 1;
}

/// Second half: the best of those, as `choose_best` lists them. If `out_scores` is non-null, writes each kept block's score there.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_final(some: *const u32, list: *mut u32, out_scores: *mut u32, tokens: u32, keep: u32, parts: u32) {
    unsafe {
        let (token, keep) = (block(), keep as usize);
        let all = parts as usize * keep;
        let from = some.add(token * all);
        let numbers = from.add(tokens as usize * all);
        let list = list.add(token * keep);
        let has_scores = !out_scores.is_null();
        let out_scores = if has_scores { out_scores.add(token * keep) } else { out_scores };
        best(from, all, keep, |yes, place, b, v| {
            store_int_if(yes, list.add(place) as *mut i32, load_u32(numbers.add(if yes { b } else { 0 })) as i32);
            store_int_if(yes && has_scores, out_scores.add(place) as *mut i32, v as i32);
        });
    }
}

/// Picks the `out_keep` best blocks from `in_keep` already-sorted `(id, score)` entries that are `< before`, keeping ascending
/// block-id order and lowest-id tie-breaking. Grid: layers, block: 256, shared: `1024 + 64 + 8 + in_keep * 8` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_narrow(
    in_lists: *const u32, out_lists: *mut u32, in_layer_stride: u32, out_layer_stride: u32,
    token_offset: u32, score_offset: u32, in_keep: u32, out_keep: u32, before: u32,
) {
    unsafe {
        let (t, warp, sm) = (thread(), thread() / 32, shared());
        let layer = block();
        let ids = in_lists.add(layer * in_layer_stride as usize + token_offset as usize);
        let scores = in_lists.add(layer * in_layer_stride as usize + score_offset as usize);
        let out = out_lists.add(layer * out_layer_stride as usize);
        let in_keep = in_keep as usize;
        let (counters, sums, found) = (sm, sm + 1024, sm + 1024 + 64);
        let sm_ids = sm + 1024 + 64 + 8;
        let sm_scores = sm_ids + in_keep * 4;

        let mut j = t;
        while j < in_keep {
            put(sm_ids + j * 4, load_u32(ids.add(j)));
            put(sm_scores + j * 4, load_u32(scores.add(j)));
            j += 256;
        }
        barrier();

        let (mut last, mut left) = (0u32, out_keep);
        for shift in [24u32, 16, 8, 0] {
            put(counters + t * 4, 0);
            barrier();
            let mut j = t;
            while j < in_keep {
                let id = get(sm_ids + j * 4);
                let s = get(sm_scores + j * 4);
                let same = id < before && (shift == 24 || s >> (shift + 8) == last);
                count_if(same, counters + ((s >> shift) & 255) as usize * 4);
                j += 256;
            }
            barrier();
            let own = get(counters + t * 4);
            let (below, all) = lanes_below_u32(own);
            put_if(t % 32 == 0, sums + warp * 4, all);
            barrier();
            let (mut above, mut w) = (all - below - own, 0);
            while w < 8 {
                above += if w > warp { get(sums + w * 4) } else { 0 };
                w += 1;
            }
            let here = above < left && left <= above + own;
            put_if(here, found, t as u32);
            put_if(here, found + 4, left - above);
            barrier();
            last = last << 8 | get(found);
            left = get(found + 4);
            barrier();
        }

        let (mut better, mut equal, mut start) = (0u32, 0u32, 0usize);
        while start < in_keep {
            let j = start + t;
            let live = j < in_keep;
            let id = if live { get(sm_ids + j * 4) } else { 0 };
            let s = if live { get(sm_scores + j * 4) } else { 0 };
            let valid = live && id < before;
            let (is_better, is_equal) = (valid && s > last, valid && s == last);
            let (below_b, all_b) = lanes_below_bool(is_better);
            let (below_e, all_e) = lanes_below_bool(is_equal);
            put_if(t % 32 == 0, sums + warp * 8, all_b);
            put_if(t % 32 == 0, sums + warp * 8 + 4, all_e);
            barrier();
            let (mut rank_b, mut rank_e, mut w) = (better + below_b, equal + below_e, 0);
            while w < 8 {
                let (x, y) = (get(sums + w * 8), get(sums + w * 8 + 4));
                rank_b += if w < warp { x } else { 0 };
                rank_e += if w < warp { y } else { 0 };
                better += x;
                equal += y;
                w += 1;
            }
            let kept = is_better || is_equal && rank_e < left;
            let place = rank_b + if rank_e < left { rank_e } else { left };
            store_int_if(kept, out.add(if kept { place as usize } else { 0 }) as *mut i32, id as i32);
            barrier();
            start += 256;
        }
    }
}

/// The last score a token keeps, as bits, and how many with just that score it keeps. Four rounds, a byte each.
#[inline(always)]
unsafe fn threshold(scores: *const u32, blocks: usize, keep: usize) -> (u32, f32) {
    unsafe {
        if blocks <= keep {
            // everything is at least as good
            return (0, 1e9);
        }
        let (t, sm) = (thread(), shared());
        let warp = t / 32;
        let (sums, found) = (sm + 1024, sm + 1024 + 64);
        let (mut last, mut left) = (0u32, keep as f32);
        let mut shift = 32;
        while shift > 0 {
            shift -= 8;
            put(sm + t * 4, 0);
            barrier();
            let mut b = t;
            while b < blocks {
                let v = load_u32(scores.add(b));
                let same = if shift == 24 { true } else { v >> (shift + 8) == last };
                count_if(same, sm + (v >> shift & 255) as usize * 4);
                b += 256;
            }
            barrier();
            let own = get(sm + t * 4) as f32;
            let (below, all) = lanes_below(own);
            put_f32(sums + warp * 4, all);
            barrier();
            let (mut above, mut w) = (all - below - own, 0);
            while w < 8 {
                above += if w > warp { get_f32(sums + w * 4) } else { 0.0 };
                w += 1;
            }
            let here = above < left && left <= above + own;
            put_f32_if(here, found, t as f32);
            put_f32_if(here, found + 4, left - above);
            barrier();
            last = last << 8 | get_f32(found) as u32;
            left = get_f32(found + 4);
            barrier();
        }
        (last, left)
    }
}

/// Picks for two neighbouring tokens and lists what either wants, in order: list [pairs][2 keep], a block's number with
/// bit 30 if the first token picked it and bit 31 if the second did. The block the first token stands in is not in the
/// list: counts [pairs] has the list's length, and bit 31 if the second token may look at that block. A GPU block of
/// 256 threads a pair.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_pair(
    scores: *const f32, stride: u32, list: *mut u32, counts: *mut u32, keep: u32, position: u32, tokens: u32,
) {
    unsafe {
        let (t, sm, keep, pair) = (thread(), shared(), keep as usize, block());
        let warp = t / 32;
        let two = pair * 2 + 1 < tokens as usize;
        let first = (position as usize + pair * 2 + 1) / POOL;
        let second = (position as usize + pair * 2 + 2) / POOL;
        let of = |i: usize| scores.add((pair * 2 + i) * stride as usize) as *const u32;
        let (last_a, left_a) = threshold(of(0), first, keep);
        // without a second token its rounds are done for the first one, and its picks ignored
        let (last_b, left_b) = threshold(of(two as usize), if two { second } else { first }, keep);

        let list = list.add(pair * 2 * keep);
        let sums = sm; // [8][2]
        let open = sm + 64;
        put_f32_if(t == 0, open, if two && second == first { 1.0 } else { 0.0 });
        barrier();
        let (mut equal_a, mut equal_b, mut total) = (0.0, 0.0, 0.0);
        let mut start = 0;
        while start < second {
            let b = start + t;
            let (live_a, live_b) = (b < first, two && b < second);
            let a = load_u32(of(0).add(if live_a { b } else { 0 }));
            let c = load_u32(of(two as usize).add(if live_b { b } else { 0 }));
            let (same_a, same_b) = (live_a && a == last_a, live_b && c == last_b);
            let (below_a, all_a) = lanes_below(if same_a { 1.0 } else { 0.0 });
            let (below_b, all_b) = lanes_below(if same_b { 1.0 } else { 0.0 });
            put_f32(sums + warp * 8, all_a);
            put_f32(sums + warp * 8 + 4, all_b);
            barrier();
            let (mut rank_a, mut rank_b, mut w) = (equal_a + below_a, equal_b + below_b, 0);
            while w < 8 {
                let (x, y) = (get_f32(sums + w * 8), get_f32(sums + w * 8 + 4));
                rank_a += if w < warp { x } else { 0.0 };
                rank_b += if w < warp { y } else { 0.0 };
                equal_a += x;
                equal_b += y;
                w += 1;
            }
            let pick_a = live_a && a > last_a || same_a && rank_a < left_a;
            let pick_b = live_b && c > last_b || same_b && rank_b < left_b;
            put_f32_if(pick_b && b == first, open, 1.0);
            let either = b < first && (pick_a || pick_b);
            let (below, all) = lanes_below(if either { 1.0 } else { 0.0 });
            barrier();
            put_f32(sums + warp * 4, all);
            barrier();
            let (mut place, mut w) = (total + below, 0);
            while w < 8 {
                let x = get_f32(sums + w * 4);
                place += if w < warp { x } else { 0.0 };
                total += x;
                w += 1;
            }
            let entry = b as u32 | (pick_a as u32) << 30 | (pick_b as u32) << 31;
            store_int_if(either, list.add(if either { place as usize } else { 0 }) as *mut i32, entry as i32);
            barrier();
            start += 256;
        }
        let count = total as u32 | if get_f32(open) > 0.0 { 1 << 31 } else { 0 };
        store_int_if(t == 0, counts.add(pair) as *mut i32, count as i32);
    }
}
