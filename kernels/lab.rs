//! Experiments, compiled into a program of their own (`raiko lab`). This part measures what the card can do at best:
//! loops of one thing, with nothing else in the way.

use crate::tensor::*;
use crate::tile::{Matrices, tile};
use crate::volta::*;

/// Makes the assembler believe that a result is needed: it cannot know that no pointer is odd.
#[inline(always)]
unsafe fn keep(v: f32, out: *mut f32) {
    unsafe { store_if(out as usize & 1 == 1, out, v) }
}

/// Matrix instructions with everything in registers: `n` rounds of 4 independent sums, 4096 products each.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lab_tensor(out: *mut f32, n: u32) {
    unsafe {
        let v = thread() as u32;
        let (a, b) = ([v; 8], [v + 1; 8]);
        let mut s = [[0f32; 8]; 4];
        let mut i = 0;
        while i < n {
            let mut j = 0;
            while j < 4 {
                multiply(a, b, &mut s[j]);
                j += 1;
            }
            i += 1;
        }
        keep(s[0][0] + s[1][1] + s[2][2] + s[3][3], out);
    }
}

/// The same with matrices from shared memory. A round loads INPUTS + 2 of them for INPUTS * 2 products.
#[inline(always)]
unsafe fn tensor_shared<const INPUTS: usize>(out: *mut f32, n: u32) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let mut e = t;
        while e < 32 * 1024 / 4 {
            put(sm + e * 4, e as u32);
            e += threads();
        }
        barrier();
        let mut s = [[[0f32; 8]; 2]; INPUTS];
        let warp = t / 32;
        let mut i = 0;
        while i < n as usize {
            // other addresses each time, a row of 72 values apart
            let at = |k: usize| sm + ((i * 5 + warp * 3 + k) % 13) * 16 * 144 + i % 4 * 32;
            let b = [load_weights(at(0), 72), load_weights(at(1), 72)];
            let mut j = 0;
            while j < INPUTS {
                let a = load_inputs(at(2 + j), 72);
                multiply(a, b[0], &mut s[j][0]);
                multiply(a, b[1], &mut s[j][1]);
                j += 1;
            }
            i += 1;
        }
        let (mut v, mut j) = (0.0, 0);
        while j < INPUTS {
            v += s[j][0][0] + s[j][1][3];
            j += 1;
        }
        keep(v, out);
    }
}

/// int8 products, 8 chains.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lab_int8(out: *mut f32, n: u32) {
    unsafe {
        let (a, b) = (thread() as u32, block() as u32);
        let mut s = [0i32; 8];
        let mut i = 0;
        while i < n {
            let mut r = 0;
            while r < 4 {
                let mut j = 0;
                while j < 8 {
                    s[j] = dot4(a, b, s[j]);
                    j += 1;
                }
                r += 1;
            }
            i += 1;
        }
        keep((s[0] ^ s[1] ^ s[2] ^ s[3] ^ s[4] ^ s[5] ^ s[6] ^ s[7]) as f32, out);
    }
}
/// f32 products, 8 chains.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lab_float(out: *mut f32, n: u32) {
    unsafe {
        let (a, b) = (thread() as u32 as f32, block() as u32 as f32);
        let mut s = [0f32; 8];
        let mut i = 0;
        while i < n {
            let mut r = 0;
            while r < 4 {
                let mut j = 0;
                while j < 8 {
                    s[j] = fma(a, s[j], b);
                    j += 1;
                }
                r += 1;
            }
            i += 1;
        }
        keep(s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7], out);
    }
}

/// Swaps between lanes, 8 a round, with or without an addition after each.
#[inline(always)]
unsafe fn shuffles<const ADD: bool>(out: *mut f32, n: u32) {
    unsafe {
        let mut v = [0f32; 8];
        let mut j = 0;
        while j < 8 {
            v[j] = (thread() * 8 + j) as f32;
            j += 1;
        }
        let mut i = 0;
        while i < n as usize {
            let mut j = 0;
            while j < 8 {
                let other = value_from_lane(v[j], 1 << (j % 5));
                v[j] = if ADD { v[j] + other } else { other };
                j += 1;
            }
            i += 1;
        }
        keep(v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7], out);
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lab_shuffle(out: *mut f32, n: u32) {
    unsafe { shuffles::<false>(out, n) }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lab_shuffle_add(out: *mut f32, n: u32) {
    unsafe { shuffles::<true>(out, n) }
}

/// Reads shared memory, 16 bytes a lane or 4.
#[inline(always)]
unsafe fn read_shared<const SIZE: usize>(out: *mut f32, n: u32) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let mut sum = [0f32; 4];
        let mut i = 0;
        while i < n as usize {
            let mut j = 0;
            while j < 4 {
                let e = (i * 4 + j) * 7 + t;
                sum[j] += match SIZE {
                    16 => get4_f32(sm + e % 2048 * 16)[3],
                    8 => f32::from_bits(get2(sm + e % 4096 * 8)[1]),
                    _ => get_f32(sm + e % 8192 * 4),
                };
                j += 1;
            }
            i += 1;
        }
        keep(sum[0] + sum[1] + sum[2] + sum[3], out);
    }
}

/// The same 8 KB of global memory again and again, from the L1 cache.
#[inline(always)]
unsafe fn read_l1<const SIZE: usize>(from: *const u32, out: *mut f32, n: u32) {
    unsafe {
        let t = thread();
        let mut sum = [0f32; 4];
        let mut i = 0;
        while i < n as usize {
            let mut j = 0;
            while j < 4 {
                let e = (i * 4 + j) * 32 + t;
                sum[j] += match SIZE {
                    16 => f32::from_bits(load4(from.byte_add(e % 512 * 16))[3]),
                    8 => f32::from_bits(load2(from.byte_add(e % 1024 * 8))[1]),
                    4 => load_f32(from.byte_add(e % 2048 * 4).cast()),
                    _ => load_half(from.byte_add(e % 4096 * 2).cast()),
                };
                j += 1;
            }
            i += 1;
        }
        keep(sum[0] + sum[1] + sum[2] + sum[3], out);
    }
}

/// The same for stores.
#[inline(always)]
unsafe fn write_shared<const SIZE: usize>(out: *mut f32, n: u32) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let v = t as u32;
        let mut i = 0;
        while i < n as usize * 4 {
            let e = i * 7 + t;
            match SIZE {
                16 => put4(sm + e % 2048 * 16, [v; 4]),
                8 => put2(sm + e % 4096 * 8, [v; 2]),
                _ => put(sm + e % 8192 * 4, v),
            }
            i += 1;
        }
        barrier();
        keep(get_f32(sm + t * 4), out);
    }
}

/// Reads `bytes` of memory in all blocks together, `rounds` times. LINES: cache lines a warp's load touches; each thread
/// has 8 loads on their way at once. `apart`: chunks of 4 KB are visited in steps of so many, so that the next one is
/// on another page.
#[inline(always)]
unsafe fn read_memory<const LINES: usize>(from: *const u8, bytes: u64, rounds: u32, apart: u32, out: *mut f32) {
    unsafe {
        let (warp, lane) = (thread() / 32 + block() * (threads() / 32), thread() % 32);
        let chunks = (bytes / 4096) as usize;
        core::hint::assert_unchecked(chunks > 0);
        let warps = blocks() * (threads() / 32);
        let mut sum = 0.0;
        let mut i = warp;
        while i < chunks * rounds as usize {
            let at = from.add(i * apart as usize % chunks * 4096);
            let mut v = [[0u32; 4]; 8];
            let mut j = 0;
            while j < 8 {
                if LINES == 4 {
                    v[j] = load4(at.add(j * 512 + lane * 16) as *const u32);
                } else {
                    // 4 bytes a lane, 4 loads for 512 bytes
                    let mut k = 0;
                    while k < 4 {
                        v[j][k] = load_u32(at.add(j * 512 + k * 128 + lane * 4) as *const u32);
                        k += 1;
                    }
                }
                j += 1;
            }
            let mut j = 0;
            while j < 8 {
                sum += f32::from_bits(v[j][0] ^ v[j][1] ^ v[j][2] ^ v[j][3]);
                j += 1;
            }
            i += warps;
        }
        keep(sum, out);
    }
}

macro_rules! lab {
    ($($name:ident($($a:ident: $t:ty),*) = $f:expr;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name($($a: $t),*) {
            unsafe { $f($($a),*) }
        }
    )*};
}
lab! {
    lab_tensor_1(out: *mut f32, n: u32) = tensor_shared::<1>;
    lab_tensor_2(out: *mut f32, n: u32) = tensor_shared::<2>;
    lab_tensor_4(out: *mut f32, n: u32) = tensor_shared::<4>;
    lab_tensor_6(out: *mut f32, n: u32) = tensor_shared::<6>;
    lab_l1_16(from: *const u32, out: *mut f32, n: u32) = read_l1::<16>;
    lab_l1_8(from: *const u32, out: *mut f32, n: u32) = read_l1::<8>;
    lab_l1_4(from: *const u32, out: *mut f32, n: u32) = read_l1::<4>;
    lab_l1_2(from: *const u32, out: *mut f32, n: u32) = read_l1::<2>;
    lab_shared_16(out: *mut f32, n: u32) = read_shared::<16>;
    lab_shared_8(out: *mut f32, n: u32) = read_shared::<8>;
    lab_shared_4(out: *mut f32, n: u32) = read_shared::<4>;
    lab_shared_store_16(out: *mut f32, n: u32) = write_shared::<16>;
    lab_shared_store_8(out: *mut f32, n: u32) = write_shared::<8>;
    lab_shared_store_4(out: *mut f32, n: u32) = write_shared::<4>;
    lab_memory_4(from: *const u8, bytes: u64, rounds: u32, apart: u32, out: *mut f32) = read_memory::<4>;
    lab_memory_1(from: *const u8, bytes: u64, rounds: u32, apart: u32, out: *mut f32) = read_memory::<1>;
}

macro_rules! lab_tile {
    ($($name:ident: $bits:literal, $a:literal, $b:literal, $full:literal, $make:literal, $use:literal, $store:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            low: *const u32, high: *const u32, scale: *const u16, top: *const u32, width: u32, rows: u32,
            tasks: *const u32, index: *const u32, x: *const u32, x_width: u32, y: *mut f32,
        ) {
            unsafe { tile::<$bits, $a, $b, $full, $make, $use, $store, false>(Matrices { low, high, scale, top }, width as usize, rows as usize, tasks, index, x, x_width as usize, y) }
        }
    )*};
}
lab_tile! {
    lab_tile_8_make_16: 8, 3, 4, true, true, false, 16;
    lab_tile_8_make_8: 8, 3, 4, true, true, false, 8;
    lab_tile_8_make_4: 8, 3, 4, true, true, false, 4;
    lab_tile_8_store_16: 8, 3, 4, true, true, true, 16;
    lab_tile_8_store_8: 8, 3, 4, true, true, true, 8;
    lab_tile_8_store_4: 8, 3, 4, true, true, true, 4;
    lab_tile_5_store_16: 5, 6, 2, false, true, true, 16;
    lab_tile_5_store_8: 5, 6, 2, false, true, true, 8;
    lab_tile_5_store_4: 5, 6, 2, false, true, true, 4;
}

/// Only what `mix` loads of its weights, 4 times 16 bytes a thread, in one of the orders of src/lab/mod.rs. Block 1024.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lab_load(w: *const u32, scales: *const u16, order: u32, more: *const f32, out: *mut f32) {
    unsafe {
        let (t, b) = (thread(), block());
        let (warp, lane) = (t / 32, t % 32);
        const LOADS: usize = 4;
        let mut v = [[0u32; 4]; LOADS];
        let mut s = [0f32; LOADS];
        let mut x = [0f32; 9];
        if order & 4 != 0 {
            // as many floats as the streams and inputs of one token
            let mut i = 0;
            while i < 9 {
                x[i] = load_f32(more.add(i * 65536 + (b % 64) * 1024 + t));
                i += 1;
            }
        }
        let mut i = 0;
        while i < LOADS {
            let at = if order & 3 == 0 {
                // as mix.rs has it: down's rows [260][8192] in parts of 512, then up's [8192][256]
                if i < 2 {
                    (b % 4 * 64 + i * 32 + warp) * 8192 + b / 4 * 512 + lane * 16
                } else {
                    let r = warp * 4 + (i - 2) * 2 + lane / 16;
                    260 * 8192 + (r / 32 * 2048 + b * 32 + r % 32) * 256 + lane % 16 * 16
                }
            } else if order & 3 == 1 {
                // one after the other
                ((b * LOADS + i) * threads() + t) * 16
            } else {
                // each block's lie together, but its loads take turns over the whole of it
                ((b * LOADS + (i + warp) % LOADS) * threads() + t) * 16
            };
            v[i] = load4(w.byte_add(at));
            if order & 8 != 0 {
                s[i] = load_half(scales.add(at / 32));
            }
            i += 1;
        }
        let (mut sum, mut i) = (0u32, 0);
        while i < LOADS {
            sum ^= v[i][0] ^ v[i][1] ^ v[i][2] ^ v[i][3] ^ s[i].to_bits();
            i += 1;
        }
        let mut i = 0;
        while i < 9 {
            sum ^= x[i].to_bits();
            i += 1;
        }
        store_if(sum == 0x1234_5678, out, 1.0);
    }
}

/// Copies keys and values of blocks from anywhere, pinned RAM too, one KV block a block of threads: 4 KB of keys and 4 KB of values,
/// 16 bytes a lane, all loads started before the first store. RAM as cache.rs has it: 256 blocks' keys (1 MB), then their values.
/// Grid: blocks in the list, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lab_gather(list: *const u32, from: *const u32, to: *mut f32) {
    unsafe {
        let (b, t) = (block(), thread());
        let n = load_u32(list.add(b)) as usize;
        let at = n / 256 * (2 << 20) + n % 256 * 4096 + t * 16;
        let keys = load4(from.byte_add(at));
        let values = load4(from.byte_add(at + (1 << 20)));
        let to = to.byte_add(b * 8192 + t * 16);
        store4(to, keys.map(f32::from_bits));
        store4(to.byte_add(4096), values.map(f32::from_bits));
    }
}
