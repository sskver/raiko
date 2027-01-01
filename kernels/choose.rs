//! Beyond a few thousand tokens attention looks only at the blocks of POOL tokens that suit the token best: `score`
//! rates them all, `choose` lists the best ones in their own order.

use crate::tensor::*;
use crate::shape::{IXD as S, IXH as HEADS, POOL};
use crate::volta::*;

/// Index blocks a warp of `choose_score` handles at once, one per lane.
const AT_ONCE: usize = 32;

/// scores: [tokens][stride], the sum over the heads of what is positive of query . key. Grid: `parts` for every `WARPS`
/// tokens, `WARPS * 32` threads. A key is loaded once for all heads via `load4`, and the next ones are on their way meanwhile.
#[inline(always)]
unsafe fn choose_score_impl<const WARPS: usize, const ROUNDS: usize>(
    iq: *const f32, pooled: *const u16, scores: *mut f32, stride: u32, tokens: u32, blocks: u32, parts: u32,
) {
    const ROW: usize = S * 4 + 16;
    unsafe {
        core::hint::assert_unchecked(parts > 0);
        let (t, sm, stride, blocks, parts) = (thread(), shared(), stride as usize, blocks as usize, parts as usize);
        let (warp, lane) = (t / 32, t % 32);
        let first = block() / parts * WARPS;
        let live = first + warp < tokens as usize;
        let keys = sm + WARPS * HEADS * S * 4;
        let mut i = 0;
        while i < HEADS * S / 128 {
            let c = i * 128 + lane * 4;
            put4(sm + (warp * HEADS * S + c) * 4, load4(iq.add((if live { first + warp } else { first }) * HEADS * S + c) as *const u32));
            i += 1;
        }
        let fetch = |at: usize| {
            let mut v = [[0u32; 4]; ROUNDS];
            let mut i = 0;
            while i < ROUNDS {
                let e = i * (WARPS * 32 * 8) + t * 8;
                let b = at + e / S;
                v[i] = load4(pooled.add(if b < blocks { b } else { 0 } * S + e % S) as *const u32);
                i += 1;
            }
            v
        };
        let kb = hidden(keys + lane * ROW);
        let qb = hidden(sm + warp * HEADS * S * 4);
        if WARPS == 1 {
            // 1 warp (0 barriers, 4-5 blocks/SM): stream 4 load4s at a time in 4 rolled iterations to stay spill-free
            let mut at = block() % parts * AT_ONCE;
            while at < blocks {
                let (mut g, groups) = (0usize, times(ROUNDS / 4));
                while g < groups {
                    let mut v = [[0u32; 4]; 4];
                    let mut k = 0;
                    while k < 4 {
                        let e = (g * 4 + k) * 256 + t * 8;
                        let b = at + e / S;
                        v[k] = load4(pooled.add(if b < blocks { b } else { 0 } * S + e % S) as *const u32);
                        k += 1;
                    }
                    let mut k = 0;
                    while k < 4 {
                        let e = (g * 4 + k) * 256 + t * 8;
                        let dst = keys + e / S * ROW + e % S * 4;
                        put4(dst, [half(v[k][0]), half(v[k][0] >> 16), half(v[k][1]), half(v[k][1] >> 16)].map(f32::to_bits));
                        put4(dst + 16, [half(v[k][2]), half(v[k][2] >> 16), half(v[k][3]), half(v[k][3] >> 16)].map(f32::to_bits));
                        k += 1;
                    }
                    g += 1;
                }
                warp_sync();
                let mut dot = [0f32; HEADS];
                let (mut step, steps) = (0usize, times(S / 8));
                while step < steps {
                    let b0 = get4_f32(kb + step * 32);
                    let b1 = get4_f32(kb + step * 32 + 16);
                    let mut h = 0;
                    while h < HEADS {
                        let a0 = get4_f32(qb + h * S * 4 + step * 32);
                        let a1 = get4_f32(qb + h * S * 4 + step * 32 + 16);
                        dot[h] = fma(a0[0], b0[0], fma(a0[1], b0[1], fma(a0[2], b0[2], fma(a0[3], b0[3], dot[h]))));
                        dot[h] = fma(a1[0], b1[0], fma(a1[1], b1[1], fma(a1[2], b1[2], fma(a1[3], b1[3], dot[h]))));
                        h += 1;
                    }
                    step += 1;
                }
                let (mut sum, mut h) = (0.0, 0);
                while h < HEADS {
                    sum += larger(dot[h], 0.0);
                    h += 1;
                }
                store_if(at + lane < blocks, scores.add(first * stride + at + lane), sum);
                warp_sync();
                at += parts * AT_ONCE;
            }
            return;
        }
        let mut at = block() % parts * AT_ONCE;
        let mut next = fetch(at);
        while at < blocks {
            let mut i = 0;
            while i < ROUNDS {
                let (e, v) = (i * (WARPS * 32 * 8) + t * 8, next[i]);
                let dst = keys + e / S * ROW + e % S * 4;
                put4(dst, [half(v[0]), half(v[0] >> 16), half(v[1]), half(v[1] >> 16)].map(f32::to_bits));
                put4(dst + 16, [half(v[2]), half(v[2] >> 16), half(v[3]), half(v[3] >> 16)].map(f32::to_bits));
                i += 1;
            }
            next = fetch(at + parts * AT_ONCE);
            if WARPS == 1 {
                warp_sync();
            } else {
                barrier();
            }
            if live {
                let mut dot = [0f32; HEADS];
                let (mut step, steps) = (0usize, times(S / 8));
                while step < steps {
                    let b0 = get4_f32(kb + step * 32);
                    let b1 = get4_f32(kb + step * 32 + 16);
                    let mut h = 0;
                    while h < HEADS {
                        let a0 = get4_f32(qb + h * S * 4 + step * 32);
                        let a1 = get4_f32(qb + h * S * 4 + step * 32 + 16);
                        dot[h] = fma(a0[0], b0[0], fma(a0[1], b0[1], fma(a0[2], b0[2], fma(a0[3], b0[3], dot[h]))));
                        dot[h] = fma(a1[0], b1[0], fma(a1[1], b1[1], fma(a1[2], b1[2], fma(a1[3], b1[3], dot[h]))));
                        h += 1;
                    }
                    step += 1;
                }
                let (mut sum, mut h) = (0.0, 0);
                while h < HEADS {
                    sum += larger(dot[h], 0.0);
                    h += 1;
                }
                store_if(at + lane < blocks, scores.add((first + warp) * stride + at + lane), sum);
            }
            if WARPS == 1 {
                warp_sync();
            } else {
                barrier();
            }
            at += parts * AT_ONCE;
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_score_1(
    iq: *const f32, pooled: *const u16, scores: *mut f32, stride: u32, tokens: u32, blocks: u32, parts: u32,
) {
    unsafe { choose_score_impl::<1, { AT_ONCE * S / 256 }>(iq, pooled, scores, stride, tokens, blocks, parts) }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_score_4(
    iq: *const f32, pooled: *const u16, scores: *mut f32, stride: u32, tokens: u32, blocks: u32, parts: u32,
) {
    unsafe { choose_score_impl::<4, { AT_ONCE * S / 1024 }>(iq, pooled, scores, stride, tokens, blocks, parts) }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_score(
    iq: *const f32, pooled: *const u16, scores: *mut f32, stride: u32, tokens: u32, blocks: u32, parts: u32,
) {
    unsafe { choose_score_impl::<8, { AT_ONCE * S / 2048 }>(iq, pooled, scores, stride, tokens, blocks, parts) }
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
    const AHEAD: usize = 4;
    unsafe {
        let (t, sm) = (thread(), shared());
        let warp = t / 32;
        let counters = sm; // [256]
        let sums = counters + 1024; // [8]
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
        let (mut last, mut left) = (0u32, keep as u32);
        let (mut round, rounds) = (0u32, times(4) as u32);
        while round < rounds {
            let shift = 24 - round * 8;
            let prev_shift = if round == 0 { 0 } else { shift + 8 };
            put(counters + t * 4, 0);
            barrier();
            let mut start = 0usize;
            while start < blocks {
                let v = fetch(start);
                let mut i = 0;
                while i < AHEAD {
                    let same = start + i * 256 + t < blocks && (round == 0 || v[i] >> prev_shift == last);
                    count_if(same, counters + ((v[i] >> shift) & 255) as usize * 4);
                    i += 1;
                }
                start += AHEAD * 256;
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
            round += 1;
        }

        // all that are better, and of those just as good the first ones; `counters` (1024 B) is now free for warp sums
        let (mut better, mut equal) = (0u32, 0u32);
        let mut start = 0usize;
        while start < blocks {
            let v = fetch(start);
            let (mut is_b, mut is_e) = ([false; AHEAD], [false; AHEAD]);
            let (mut bel_b, mut bel_e) = ([0u32; AHEAD], [0u32; AHEAD]);
            let mut i = 0;
            while i < AHEAD {
                let b = start + i * 256 + t;
                let live = b < blocks;
                is_b[i] = live && v[i] > last;
                is_e[i] = live && v[i] == last;
                let (bb, ab) = lanes_below_bool(is_b[i]);
                let (be, ae) = lanes_below_bool(is_e[i]);
                bel_b[i] = bb;
                bel_e[i] = be;
                put_if(t % 32 == 0, sm + (warp * AHEAD + i) * 8, ab);
                put_if(t % 32 == 0, sm + (warp * AHEAD + i) * 8 + 4, ae);
                i += 1;
            }
            barrier();
            let mut i = 0;
            while i < AHEAD {
                let (mut before, mut before_eq, mut w) = (better + bel_b[i], equal + bel_e[i], 0);
                while w < 8 {
                    let (x, y) = (get(sm + (w * AHEAD + i) * 8), get(sm + (w * AHEAD + i) * 8 + 4));
                    before += if w < warp { x } else { 0 };
                    before_eq += if w < warp { y } else { 0 };
                    better += x;
                    equal += y;
                    w += 1;
                }
                let kept = is_b[i] || is_e[i] && before_eq < left;
                let place = before + if before_eq < left { before_eq } else { left };
                keep_it(kept, if kept { place as usize } else { 0 }, start + i * 256 + t, v[i]);
                i += 1;
            }
            barrier();
            start += AHEAD * 256;
        }
    }
}

/// Finds the exact `left`-th smallest block id among `0..n` whose score equals `target`, where all ids are distinct.
#[inline(always)]
unsafe fn tie_cut_id(
    n: usize,
    target: u32,
    left: u32,
    counters: usize,
    sums: usize,
    found: usize,
    read_pair: impl Fn(usize) -> (u32, u32),
) -> u32 {
    unsafe {
        let (t, warp) = (thread(), thread() / 32);
        let (mut eq_cnt, mut eq_max) = (0u32, 0u32);
        let mut j = t;
        while j < n {
            let (s, id) = read_pair(j);
            if s == target {
                eq_cnt += 1;
                if id > eq_max {
                    eq_max = id;
                }
            }
            j += 256;
        }
        let (_, warp_cnt) = lanes_below_u32(eq_cnt);
        let warp_max = lane_max_u32(eq_max);
        put_if(t % 32 == 0, sums + warp * 8, warp_cnt);
        put_if(t % 32 == 0, sums + warp * 8 + 4, warp_max);
        barrier();
        let (mut n_eq, mut max_eq, mut w) = (0u32, 0u32, 0);
        while w < 8 {
            n_eq += get(sums + w * 8);
            let m = get(sums + w * 8 + 4);
            if m > max_eq {
                max_eq = m;
            }
            w += 1;
        }
        barrier();
        if n_eq <= left {
            return max_eq;
        }
        let (mut cut_id, mut rem) = (0u32, left);
        let (mut round, rounds) = (0u32, times(4) as u32);
        while round < rounds {
            let shift = 24 - round * 8;
            let prev_shift = if round == 0 { 0 } else { shift + 8 };
            put(counters + t * 4, 0);
            barrier();
            let mut j = t;
            while j < n {
                let (s, id) = read_pair(j);
                let same = s == target && (round == 0 || id >> prev_shift == cut_id);
                count_if(same, counters + ((id >> shift) & 255) as usize * 4);
                j += 256;
            }
            barrier();
            let own = get(counters + t * 4);
            let (below, all) = lanes_below_u32(own);
            put_if(t % 32 == 0, sums + warp * 4, all);
            barrier();
            let (mut below_all, mut w) = (below, 0);
            while w < 8 {
                below_all += if w < warp { get(sums + w * 4) } else { 0 };
                w += 1;
            }
            let here = below_all < rem && rem <= below_all + own;
            put_if(here, found, t as u32);
            put_if(here, found + 4, rem - below_all);
            barrier();
            cut_id = cut_id << 8 | get(found);
            rem = get(found + 4);
            barrier();
            round += 1;
        }
        cut_id
    }
}

/// Evaluates up to `2 * keep` distinct seed blocks (`prev` union `[blocks - keep .. blocks)`, or `[blocks - 2*keep .. blocks)`
/// when `prev` is null) to compute an exact lower bound `(lb, b_cut)` for the top `keep` blocks under `(score DESC, id ASC)`,
/// and zeroes the survivor count. Grid: `tokens`, block: 256, shared: `1024 + 64 + 8 + 128 + 1024 * 8` bytes (`keep <= 512`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_seed(
    scores: *const f32, stride: u32, prev: *const u32, prev_keep: u32, bounds: *mut u32, keep: u32, position: u32,
) {
    unsafe {
        let (t, warp, sm) = (thread(), thread() / 32, shared());
        let token = block();
        let keep = keep as usize;
        let blocks = (position as usize + token + 1) / POOL;
        if blocks <= keep {
            return;
        }
        let scores = scores.add(token * stride as usize) as *const u32;
        let m = (2 * keep).min(blocks);
        let recent_base = blocks - keep;
        let (counters, sums, found) = (sm, sm + 1024, sm + 1024 + 64);
        let bits = found + 8; // 64..128 B bitmap for [recent_base .. blocks)
        let sm_ids = bits + 128; // [2 * keep] u32 (u32::MAX = unused)
        let sm_scores = sm_ids + 1024 * 4; // [2 * keep] u32

        if t < 32 {
            put(bits + t * 4, 0);
        }
        barrier();

        if prev.is_null() {
            let base = blocks - m;
            let mut j = t;
            while j < m {
                let id = base + j;
                put(sm_ids + j * 4, id as u32);
                put(sm_scores + j * 4, load_u32(scores.add(id)));
                j += 256;
            }
        } else {
            let prev_keep = (prev_keep as usize).min(keep);
            let mut j = t;
            while j < keep {
                let live = j < prev_keep;
                let id = load_u32(prev.add(if live { j } else { 0 }));
                let prev_id = load_u32(prev.add(if live && j > 0 { j - 1 } else { 0 }));
                let ok = live && (id as usize) < blocks && (j == 0 || id > prev_id);
                put(sm_ids + j * 4, if ok { id } else { u32::MAX });
                put(sm_scores + j * 4, if ok { load_u32(scores.add(id as usize)) } else { 0 });
                let in_recent = ok && (id as usize) >= recent_base;
                let bit = if in_recent { id as usize - recent_base } else { 0 };
                or_shared_if(in_recent, bits + (bit / 32) * 4, 1u32 << (bit % 32));
                j += 256;
            }
            barrier();
            let mut r = t;
            while r < m - keep {
                let ok = ((get(bits + (r / 32) * 4) >> (r % 32)) & 1) == 0;
                let id = recent_base + r;
                put(sm_ids + (keep + r) * 4, if ok { id as u32 } else { u32::MAX });
                put(sm_scores + (keep + r) * 4, if ok { load_u32(scores.add(id)) } else { 0 });
                r += 256;
            }
        }
        barrier();

        let (mut lb, mut left) = (0u32, keep as u32);
        let (mut round, rounds) = (0u32, times(4) as u32);
        while round < rounds {
            let shift = 24 - round * 8;
            let prev_shift = if round == 0 { 0 } else { shift + 8 };
            put(counters + t * 4, 0);
            barrier();
            let mut j = t;
            while j < m {
                let id = get(sm_ids + j * 4);
                let s = get(sm_scores + j * 4);
                let same = id != u32::MAX && (round == 0 || s >> prev_shift == lb);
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
            lb = lb << 8 | get(found);
            left = get(found + 4);
            barrier();
            round += 1;
        }

        let b_cut = tie_cut_id(m, lb, left, counters, sums, found, |j| {
            let id = get(sm_ids + j * 4);
            (if id != u32::MAX { get(sm_scores + j * 4) } else { !lb }, id)
        });
        store_int_if(t == 0, bounds.add(token * 4) as *mut i32, lb as i32);
        store_int_if(t == 0, bounds.add(token * 4 + 1) as *mut i32, b_cut as i32);
        store_int_if(t == 0, bounds.add(token * 4 + 2) as *mut i32, 0);
    }
}

/// 1-pass exact filter for one part of a token's blocks, keeping every block with `(score, -id) >= (lb, -b_cut)`.
#[inline(always)]
unsafe fn filter_part(
    scores: *const f32, stride: u32, some: *mut u32, bounds: *mut u32, tokens: usize, keep: usize, position: u32, parts: usize, cap: usize,
) {
    const AHEAD: usize = 4;
    unsafe {
        let (t, lane) = (thread(), thread() % 32);
        let (token, part) = (block() / parts, block() % parts);
        let blocks = (position as usize + token + 1) / POOL;
        if blocks <= keep {
            return;
        }
        let (first, end) = (blocks * part / parts, blocks * (part + 1) / parts);
        let lb = load_u32(bounds.add(token * 4));
        let b_cut = load_u32(bounds.add(token * 4 + 1));
        let counter = bounds.add(token * 4 + 2);
        let scores = scores.add(token * stride as usize) as *const u32;
        let out_scores = some.add(token * cap);
        let out_ids = some.add((tokens + token) * cap);
        let mut start = first;
        while start < end {
            let mut v = [0u32; AHEAD];
            let mut i = 0;
            while i < AHEAD {
                let b = start + i * 256 + t;
                v[i] = load_u32(scores.add(if b < end { b } else { 0 }));
                i += 1;
            }
            let mut i = 0;
            while i < AHEAD {
                let b = start + i * 256 + t;
                let yes = b < end && (v[i] > lb || v[i] == lb && (b as u32) <= b_cut);
                let (below, all) = lanes_below_bool(yes);
                if all > 0 {
                    let mut base = 0u32;
                    if lane == 0 {
                        base = atomic_add_u32(counter, all);
                    }
                    let pos = (shfl_idx_u32(base, 0) + below) as usize;
                    let write = yes && pos < cap;
                    let at = if write { pos } else { 0 };
                    store_int_if(write, out_scores.add(at) as *mut i32, v[i] as i32);
                    store_int_if(write, out_ids.add(at) as *mut i32, b as i32);
                }
                i += 1;
            }
            start += AHEAD * 256;
        }
    }
}

/// Standalone 1-pass exact filter. Grid: `tokens * parts`, block: 256, shared: 0.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_filter(
    scores: *const f32, stride: u32, some: *mut u32, bounds: *mut u32, tokens: u32, keep: u32, position: u32, parts: u32, cap: u32,
) {
    unsafe {
        core::hint::assert_unchecked(parts > 0);
        filter_part(scores, stride, some, bounds, tokens as usize, keep as usize, position, parts as usize, cap as usize);
    }
}

/// Selects the exact `keep` best blocks from filtered survivors (or falls back to exact radix on `scores` if `count > cap`),
/// returning them in strictly ascending block-id order with optional `out_scores`.
/// Grid: `tokens`, block: 256, shared: `1024 + 64 + 8 + keep.next_power_of_two() * 8` bytes (`keep <= 512`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_filter_final(
    scores: *const f32, stride: u32, some: *const u32, bounds: *const u32, list: *mut u32, out_scores: *mut u32,
    tokens: u32, keep: u32, position: u32, cap: u32,
) {
    unsafe {
        let (t, warp, sm) = (thread(), thread() / 32, shared());
        let (token, keep, cap) = (block(), keep as usize, cap as usize);
        let blocks = (position as usize + token + 1) / POOL;
        if blocks <= keep {
            return;
        }
        let list = list.add(token * keep);
        let has_scores = !out_scores.is_null();
        let out_scores = if has_scores { out_scores.add(token * keep) } else { out_scores };
        let count = load_u32(bounds.add(token * 4 + 2)) as usize;
        if count > cap || count < keep {
            return best(scores.add(token * stride as usize) as *const u32, blocks, keep, |yes, place, b, v| {
                store_int_if(yes, list.add(place) as *mut i32, b as i32);
                store_int_if(yes && has_scores, out_scores.add(place) as *mut i32, v as i32);
            });
        }
        let surv_scores = some.add(token * cap);
        let surv_ids = some.add((tokens as usize + token) * cap);
        let (counters, sums, found) = (sm, sm + 1024, sm + 1024 + 64);
        let p = keep.next_power_of_two();
        let sm_ids = found + 8;
        let sm_scores = sm_ids + p * 4;

        let (mut last, mut left) = (0u32, keep as u32);
        let (mut round, rounds) = (0u32, times(4) as u32);
        while round < rounds {
            let shift = 24 - round * 8;
            let prev_shift = if round == 0 { 0 } else { shift + 8 };
            put(counters + t * 4, 0);
            barrier();
            let mut j = t;
            while j < count {
                let s = load_u32(surv_scores.add(j));
                let same = round == 0 || s >> prev_shift == last;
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
            round += 1;
        }

        let cut_id = tie_cut_id(count, last, left, counters, sums, found, |j| (load_u32(surv_scores.add(j)), load_u32(surv_ids.add(j))));

        // pad unused slots with u32::MAX so bitonic sort places all `keep` real ids at 0..keep
        let mut j = t;
        while j < p {
            put(sm_ids + j * 4, u32::MAX);
            put(sm_scores + j * 4, 0);
            j += 256;
        }
        barrier();

        let (mut total, mut start) = (0u32, 0usize);
        while start < count {
            let j = start + t;
            let live = j < count;
            let s = load_u32(surv_scores.add(if live { j } else { 0 }));
            let id = load_u32(surv_ids.add(if live { j } else { 0 }));
            let kept = live && (s > last || s == last && id <= cut_id);
            let (below, all) = lanes_below_bool(kept);
            put_if(t % 32 == 0, sums + warp * 4, all);
            barrier();
            let (mut place, mut w) = (total + below, 0);
            while w < 8 {
                let c = get(sums + w * 4);
                place += if w < warp { c } else { 0 };
                total += c;
                w += 1;
            }
            let at = if kept { place as usize } else { 0 };
            put_if(kept, sm_ids + at * 4, id);
            put_if(kept, sm_scores + at * 4, s);
            barrier();
            start += 256;
        }

        // bitonic sort `p` (<= 512) `(id, score)` pairs in ascending `id` order; steps with j <= 16 stay within a warp's 64-element tile
        let half = p / 2;
        let mut k = 2usize;
        while k <= p {
            let mut j = k / 2;
            while j > 0 {
                if t < half {
                    let a = ((t & !(j - 1)) << 1) | (t & (j - 1));
                    let b = a + j;
                    let asc = (a & k) == 0;
                    let (ia, ib) = (get(sm_ids + a * 4), get(sm_ids + b * 4));
                    let (sa, sb) = (get(sm_scores + a * 4), get(sm_scores + b * 4));
                    if (ia > ib) == asc {
                        put(sm_ids + a * 4, ib);
                        put(sm_ids + b * 4, ia);
                        put(sm_scores + a * 4, sb);
                        put(sm_scores + b * 4, sa);
                    }
                }
                if j >= 32 {
                    barrier();
                } else {
                    warp_sync();
                }
                j /= 2;
            }
            if k >= 64 {
                barrier();
            }
            k *= 2;
        }
        barrier();

        let mut j = t;
        while j < keep {
            store_int_if(true, list.add(j) as *mut i32, get(sm_ids + j * 4) as i32);
            store_int_if(has_scores, out_scores.add(j) as *mut i32, get(sm_scores + j * 4) as i32);
            j += 256;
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
/// numbers. A share must have more than `keep`; nothing to do for a token with no more blocks than that.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_some(scores: *const f32, stride: u32, some: *mut u32, tokens: u32, keep: u32, position: u32, parts: u32) {
    unsafe {
        let (keep, parts) = (keep as usize, parts as usize);
        core::hint::assert_unchecked(parts > 0);
        let (token, part) = (block() / parts, block() % parts);
        let blocks = (position as usize + token + 1) / POOL;
        if blocks <= keep {
            return;
        }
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
unsafe fn choose_part<const T: usize>(scores: *const f32, stride: u32, to: *mut u32, save_scores: bool, keep: u32, position: u32, parts: u32) {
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
        let write_scores = parts > 1 || save_scores;
        best(scores.add(token * stride as usize + first) as *const u32, end - first, keep, |yes, place, b, v| {
            store_int_if(yes && write_scores, scores_to.add(place) as *mut i32, v as i32);
            store_int_if(yes, numbers.add(place) as *mut i32, (first + b) as i32);
        });
    }
}
/// That beside a matrix of 8 or 6 bits: the first tokens * parts blocks choose (or filter if `bounds` is non-null), the others do the matrix.
#[cfg(not(feature = "flash"))]
macro_rules! choose_beside {
    ($($dense:ident, $six:ident: $t:literal, $r:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $dense(
            scores: *const f32, stride: u32, to: *mut u32, bounds: *mut u32, cap: u32, keep: u32, position: u32, parts: u32,
            q: *const u32, d: *const u16, xq: *const u32, xd: *const f32, y: *mut f32, rows: u32,
        ) {
            let choosers = $t * parts as usize;
            unsafe {
                if block() < choosers {
                    if !bounds.is_null() {
                        core::hint::assert_unchecked(parts > 0);
                        return filter_part(scores, stride, to, bounds, $t, keep as usize, position, parts as usize, cap as usize);
                    }
                    return choose_part::<$t>(scores, stride, to, cap != 0, keep, position, parts);
                }
                crate::dense::dense::<4, 2, $t, { usize::next_power_of_two(2 * $t) }>([block() - choosers, blocks() - choosers], false, q, d, xq, xd, y, rows)
            }
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $six(
            scores: *const f32, stride: u32, to: *mut u32, bounds: *mut u32, cap: u32, keep: u32, position: u32, parts: u32,
            q: *const u32, high: *const u32, d: *const u16, xq: *const u32, xd: *const f32, y: *mut f32, rows: u32,
        ) {
            let choosers = $t * parts as usize;
            unsafe {
                if block() < choosers {
                    if !bounds.is_null() {
                        core::hint::assert_unchecked(parts > 0);
                        return filter_part(scores, stride, to, bounds, $t, keep as usize, position, parts as usize, cap as usize);
                    }
                    return choose_part::<$t>(scores, stride, to, cap != 0, keep, position, parts);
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
