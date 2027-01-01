//! Keys and values of a token in an attention layer, a row for each: f16, or int8 with a scale for the values of a head. Keys and
//! values lie apart, and a row has both key/value heads.

use crate::shape::{HD, KV_ROW, KV_ROW_8, NKV};
use crate::tile::halves;
use crate::volta::*;

/// 8 values as loaded: f16, or int8 and their scale.
pub type Eight = [u32; 4];

const fn row<const INT8: bool>() -> usize {
    if INT8 { KV_ROW_8 } else { KV_ROW }
}

/// The 8 values of head `kv` from `d` on.
#[inline(always)]
pub unsafe fn load<const INT8: bool>(from: *const u16, cell: usize, kv: usize, d: usize) -> Eight {
    unsafe {
        let from = (from as *const u8).add(cell * row::<INT8>());
        if INT8 {
            let [a, b] = load2(from.add(kv * HD + d) as *const u32);
            [a, b, load_u16(from.add(NKV * HD + kv * 2) as *const u16), 0]
        } else {
            load4(from.add((kv * HD + d) * 2) as *const u32)
        }
    }
}
/// Same as `load`, without `.nc` so ptxas does not sink it past a barrier.
#[inline(always)]
pub unsafe fn load_early<const INT8: bool>(from: *const u16, cell: usize, kv: usize, d: usize) -> Eight {
    unsafe {
        let from = (from as *const u8).add(cell * row::<INT8>());
        if INT8 {
            let [a, b] = read2_u32(from.add(kv * HD + d) as *const u32);
            [a, b, read_u16(from.add(NKV * HD + kv * 2) as *const u16), 0]
        } else {
            read4_u32(from.add((kv * HD + d) * 2) as *const u32)
        }
    }
}
/// The same as f16.
#[inline(always)]
pub fn open<const INT8: bool>(v: Eight) -> [u32; 4] {
    if !INT8 {
        return v;
    }
    // f16 1024 + 128
    let (bias, scale) = (0x6480_6480, v[2] | v[2] << 16);
    let half = |v: u32, second: bool| halves(v ^ 0x8080_8080, second, bias, scale, 0);
    [half(v[0], false), half(v[0], true), half(v[1], false), half(v[1], true)]
}

/// A head's values, one for each of 256 threads. sm: 8 floats of shared memory, nobody else's until the next barrier.
#[inline(always)]
pub unsafe fn store<const INT8: bool>(to: *mut u16, cell: usize, kv: usize, x: f32, sm: usize) {
    unsafe {
        let t = thread();
        let to = (to as *mut u8).add(cell * row::<INT8>());
        if !INT8 {
            store_half_if(true, to.add((kv * HD + t) * 2) as *mut u16, x);
            return;
        }
        put_f32(sm + t / 32 * 4, lane_max(if x < 0.0 { -x } else { x }));
        barrier();
        let (mut most, mut i) = (0.0, 0);
        while i < 8 {
            most = larger(most, get_f32(sm + i * 4));
            i += 1;
        }
        barrier();
        // the values are for the scale as it is stored
        let scale = half(pack(most * (1.0 / 127.0), 0.0) & 0xffff);
        let v = if scale > 0.0 { round(x * inverse(scale)) } else { 0 };
        store_byte_if(true, to.add(kv * HD + t) as *mut i8, if v > 127 { 127 } else if v < -127 { -127 } else { v });
        store_half_if(t == 0, to.add(NKV * HD + kv * 2) as *mut u16, scale);
    }
}
