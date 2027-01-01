//! The largest logits. A lane looks at 64 values of a row and gives its two largest and the third's size. The host picks
//! among those pairs, and knows that nothing is missing when its smallest pick is no smaller than every third.

use crate::shape::{CANDIDATES, LANES, N, SPINE_SPECIAL as SPECIAL, SPINE_WORDS as WORDS, VOCAB};
use crate::volta::*;

/// out: [T][5][LANES], the values and indices of the first and the second, then the third value.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn top(logits: *const f32, out: *mut f32) {
    unsafe {
        let (k, at) = (block() / (LANES / 256), block() % (LANES / 256) * 256 + thread());
        let row = logits.add(k * VOCAB);
        let (mut a, mut b, mut c) = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        let (mut ia, mut ib) = (0u32, 0u32);
        // likely tokens have numbers close to each other, so a lane's are far apart
        let mut e = at;
        while e < 64 * LANES {
            let mut v = [0f32; 4];
            let mut i = 0;
            while i < 4 {
                let e = e + i * LANES;
                v[i] = load_f32(row.add(if e < VOCAB { e } else { 0 }));
                i += 1;
            }
            let mut i = 0;
            while i < 4 {
                let ix = e + i * LANES;
                let (x, ix) = (if ix < VOCAB { v[i] } else { f32::NEG_INFINITY }, ix as u32);
                let (first, second) = (x > a, x > b);
                c = if second { b } else { larger(c, x) };
                (b, ib) = if first { (a, ia) } else if second { (x, ix) } else { (b, ib) };
                (a, ia) = if first { (x, ix) } else { (a, ia) };
                i += 1;
            }
            e += 4 * LANES;
        }
        let out = out.add(k * 5 * LANES + at);
        store_if(true, out, a);
        store_if(true, out.add(LANES), f32::from_bits(ia));
        store_if(true, out.add(2 * LANES), b);
        store_if(true, out.add(3 * LANES), f32::from_bits(ib));
        store_if(true, out.add(4 * LANES), c);
    }
}

/// The same of only the first SPINE_WORDS tokens and the last SPINE_SPECIAL, whose logits are apart.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn top_words(words: *const f32, special: *const f32, out: *mut f32) {
    unsafe {
        let (k, at) = (block() / (LANES / 256), block() % (LANES / 256) * 256 + thread());
        let (row, last) = (words.add(k * WORDS), special.add(k * SPECIAL));
        let (mut a, mut b, mut c) = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        let (mut ia, mut ib) = (0u32, 0u32);
        let mut see = |x: f32, ix: u32| {
            let (first, second) = (x > a, x > b);
            c = if second { b } else { larger(c, x) };
            (b, ib) = if first { (a, ia) } else if second { (x, ix) } else { (b, ib) };
            (a, ia) = if first { (x, ix) } else { (a, ia) };
        };
        const { assert!(WORDS.is_multiple_of(4 * LANES) && (VOCAB - SPECIAL) / LANES == (VOCAB - 1) / LANES) };
        let mut e = at;
        while e < WORDS {
            let v = [load_f32(row.add(e)), load_f32(row.add(e + LANES)), load_f32(row.add(e + 2 * LANES)), load_f32(row.add(e + 3 * LANES))];
            let mut i = 0;
            while i < 4 {
                see(v[i], (e + i * LANES) as u32);
                i += 1;
            }
            e += 4 * LANES;
        }
        let i = at.wrapping_sub((VOCAB - SPECIAL) % LANES);
        let live = i < SPECIAL;
        let v = load_f32(last.add(if live { i } else { 0 }));
        see(if live { v } else { f32::NEG_INFINITY }, (VOCAB - SPECIAL + if live { i } else { 0 }) as u32);
        let out = out.add(k * 5 * LANES + at);
        store_if(true, out, a);
        store_if(true, out.add(LANES), f32::from_bits(ia));
        store_if(true, out.add(2 * LANES), b);
        store_if(true, out.add(3 * LANES), f32::from_bits(ib));
        store_if(true, out.add(4 * LANES), c);
    }
}

/// The candidates' logits as `dense` has them for all tokens, to the last bit. A warp a candidate; grid rows * CANDIDATES / 8, block
/// 256. tokens: [T][CANDIDATES], u32::MAX where there is none. y: the same shape.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn judge(q: *const u32, d: *const u16, xq: *const u32, xs: *const f32, tokens: *const u32, y: *mut f32) {
    unsafe {
        let (i, lane) = (block() * 8 + thread() / 32, thread() % 32);
        let token = load_u32(tokens.add(i));
        let live = token != u32::MAX;
        let row = if live { token as usize } else { 0 } * N;
        let x = i / CANDIDATES * N;
        const CHUNKS: usize = N / 512;
        let (mut w, mut v, mut s, mut c) = ([[0; 4]; CHUNKS], [[0; 4]; CHUNKS], [(0.0, 0.0); CHUNKS], 0);
        while c < CHUNKS {
            let at = c * 512 + lane * 16;
            w[c] = load4(q.byte_add(row + at));
            v[c] = load4(xq.byte_add(x + at));
            s[c] = (load_half(d.add((row + at) / 32)), load_f32(xs.add((x + at) / 32)));
            c += 1;
        }
        let mut sum = 0.0;
        c = 0;
        while c < CHUNKS {
            let (w, v) = (w[c], v[c]);
            let dot = dot4(w[0], v[0], dot4(w[1], v[1], dot4(w[2], v[2], dot4(w[3], v[3], 0))));
            sum = fma(s[c].0 * s[c].1, dot as f32, sum);
            c += 1;
        }
        let sum = lane_sum(sum, 32);
        store_if(lane == 0, y.add(i), if live { sum } else { f32::NEG_INFINITY });
    }
}
