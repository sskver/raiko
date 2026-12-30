//! Beyond a few thousand tokens attention looks only at the blocks of POOL tokens that suit the token best: `score`
//! rates them all, `choose` lists the best ones in their own order.

use crate::volta::*;

const POOL: usize = 4;
const HEADS: usize = 4;
const S: usize = 128;
/// Tokens a GPU block of `score` takes, a warp each, and index blocks at once, a lane each.
const TOKENS: usize = 8;
const AT_ONCE: usize = 32;

/// scores: [tokens][stride], the sum over the heads of what is positive of query . key. Grid: `parts` for every 8
/// tokens, 256 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_score(
    iq: *const f32,     // [tokens][HEADS][S]
    pooled: *const u16, // f16 [..][S]
    scores: *mut f32, stride: u32, tokens: u32, blocks: u32, parts: u32,
) {
    unsafe {
        core::hint::assert_unchecked(parts > 0);
        let (t, sm, stride, blocks, parts) = (thread(), shared(), stride as usize, blocks as usize, parts as usize);
        let (warp, lane) = (t / 32, t % 32);
        let first = block() / parts * TOKENS;
        let live = first + warp < tokens as usize;
        // a row 16 bytes longer, so that the lanes read other banks
        const ROW: usize = S * 4 + 16;
        let keys = sm + TOKENS * HEADS * S * 4;
        let mut i = 0;
        while i < HEADS * S / 32 {
            let c = i * 32 + lane;
            put_f32(sm + (warp * HEADS * S + c) * 4, load_f32(iq.add((if live { first + warp } else { first }) * HEADS * S + c)));
            i += 1;
        }
        let mut at = block() % parts * AT_ONCE;
        while at < blocks {
            // a thread copies 4 values each time
            let mut i = 0;
            while i < AT_ONCE * S / 1024 {
                let e = i * 1024 + t * 4;
                let b = at + e / S;
                let v = load2(pooled.add(if b < blocks { b } else { at } * S + e % S) as *const u32);
                put4(keys + e / S * ROW + e % S * 4, [half(v[0]), half(v[0] >> 16), half(v[1]), half(v[1] >> 16)].map(f32::to_bits));
                i += 1;
            }
            barrier();
            let (mut sum, mut h) = (0.0, 0);
            while h < HEADS {
                let (mut dot, mut d) = (0.0, 0);
                while d < S / 4 {
                    let (a, b) = (get4_f32(sm + ((warp * HEADS + h) * S + d * 4) * 4), get4_f32(keys + lane * ROW + d * 16));
                    dot = fma(a[0], b[0], fma(a[1], b[1], fma(a[2], b[2], fma(a[3], b[3], dot))));
                    d += 1;
                }
                sum += larger(dot, 0.0);
                h += 1;
            }
            store_if(live && at + lane < blocks, scores.add((first + warp) * stride + at + lane), sum);
            barrier();
            at += parts * AT_ONCE;
        }
    }
}

/// list: [tokens][keep]. A GPU block of 256 threads a token; nothing to do for those with no more than `keep` blocks.
/// The scores are not negative, so their bits sort like the numbers: four rounds, a byte each, find the last one kept.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn choose_best(scores: *const f32, stride: u32, list: *mut u32, keep: u32, position: u32) {
    unsafe {
        let (t, token, sm, keep) = (thread(), block(), shared(), keep as usize);
        let warp = t / 32;
        let blocks = (position as usize + token + 1) / POOL;
        if blocks <= keep {
            return;
        }
        let scores = scores.add(token * stride as usize) as *const u32;
        let counters = sm; // [256]
        let sums = counters + 1024; // [8][2], floats
        let found = sums + 64; // the byte, and how many are still to be kept in it
        let (mut last, mut left) = (0u32, keep as f32);
        let mut shift = 32;
        while shift > 0 {
            shift -= 8;
            put(counters + t * 4, 0);
            barrier();
            let mut b = t;
            while b < blocks {
                let v = load_u32(scores.add(b));
                let same = if shift == 24 { true } else { v >> (shift + 8) == last };
                count_if(same, counters + (v >> shift & 255) as usize * 4);
                b += 256;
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
        let mut b = t;
        // every thread goes through every round, live or not
        let mut start = 0;
        while start < blocks {
            let live = b < blocks;
            let v = load_u32(scores.add(if live { b } else { 0 }));
            let (is_better, is_equal) = (live && v > last, live && v == last);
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
            store_int_if(kept, list.add(token * keep + if kept { place as usize } else { 0 }) as *mut i32, b as i32);
            barrier();
            b += 256;
            start += 256;
        }
    }
}
