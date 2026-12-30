//! The largest logits. A lane looks at 64 values of a row and gives its two largest and the third's size. The host picks
//! among those pairs, and knows that nothing is missing when its smallest pick is no smaller than every third.

use crate::volta::*;

const VOCAB: usize = 248320;
/// Lanes a row, 8 blocks of 256 threads twice over.
const LANES: usize = 4096;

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
