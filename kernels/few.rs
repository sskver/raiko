//! kernels/tile.rs for few tokens of a matrix, as short prompts have them for an expert. There most of the time goes into
//! getting weights, so fewer warps multiply, and the warps that load and unpack come in groups that take turns: while one
//! waits for memory another fills its part of shared memory. Results are those of tile.rs to the bit.

use core::arch::asm;

use crate::shape::{SPLIT, TILE_GAIN as GAIN, TILE_PITCH as PITCH, TILE_VALUES as K};
use crate::tensor::*;
use crate::tile::*;
use crate::volta::*;

const USERS: usize = 128; // threads that multiply
const MAKERS: usize = 128; // and those of a group that load

/// Named barriers for the threads of a group of loaders and those that multiply.
#[inline(always)]
fn sync(id: usize, threads: usize) {
    unsafe { asm!("bar.sync {}, {};", in(reg32) id as u32, in(reg32) threads as u32, options(nostack)) }
}
#[inline(always)]
fn arrive(id: usize) {
    unsafe { asm!("bar.arrive {}, {};", in(reg32) id as u32, in(reg32) (USERS + MAKERS) as u32, options(nostack)) }
}

/// The parameters are tile.rs's. A block has BP * 64 of a matrix's rows, BP pieces of 16 for each of the 4 warps that multiply, and UNITS
/// halves of a row for each thread that loads: BP * 128 / MAKERS. A task has at most AP * 16 tokens.
/// With WIDTHS of 2 a block has half of the columns, and somebody has to add up the two results: y, and y after SPLIT tokens. Threads: 128 + 128 for each of the GROUPS; one group has
/// two parts of shared memory, else each has its own.
#[inline(always)]
unsafe fn few<
    const BITS: usize, const AP: usize, const BP: usize, const UNITS: usize, const WIDTHS: usize, const GROUPS: usize, const SLOTS: usize, const INPUTS: usize, const COPIES: usize,
>(
    w: Matrices, width: usize, rows: usize, tasks: *const u32, index: *const u32, x: *const u32, x_width: usize, y: *mut f32,
) {
    unsafe {
        const { assert!(UNITS * MAKERS == BP * 128) };
        let rows_here = BP * 64;
        let (t, sm) = (thread(), shared());
        let size = INPUTS + rows_here * PITCH;
        let parts = rows / rows_here;
        core::hint::assert_unchecked(parts > 0);
        let (share, side) = (block() / WIDTHS, block() % WIDTHS);
        let (task, part) = (tasks.add(share / parts * 3), share % parts);
        let (matrix, first, count) = (load_u32(task) as usize, load_u32(task.add(1)) as usize, load_u32(task.add(2)) as usize);
        let stages = width / K / WIDTHS;
        // the first stage of this block's columns
        let skip = side * stages;
        let y = y.add(side * SPLIT * rows);

        if hidden(t) >= USERS {
            let (m, own) = ((t - USERS) % MAKERS, (t - USERS) / MAKERS);
            let group = |u: usize| {
                let unit = m + u * MAKERS;
                ((matrix * rows + part * rows_here + unit / 2) * width / 32 + unit % 2, unit / 2 * PITCH + unit % 2 * 64)
            };
            // Wrap `copy` into `INPUTS` (`AP == 1` has room for 16 tokens = 64 copies while `MAKERS` is 128)
            // and point spare copies at row 0 so loads and stores need no `if` around barriers.
            let all_copies = INPUTS / PITCH * 4;
            let mut from = [core::ptr::null::<u32>(); COPIES];
            let mut j = 0;
            while j < COPIES {
                let copy = (m + j * MAKERS) % all_copies;
                let row = if copy / 4 < count { copy / 4 } else { 0 };
                from[j] = x.byte_add(load_u32(index.add(first + row)) as usize * x_width * 2 + copy % 4 * 32);
                j += 1;
            }
            if BITS == SIX {
                const { assert!(BITS != SIX || (GROUPS == 1 && SLOTS == 2 && WIDTHS == 1)) };
                // Pair even and odd 512-value halves in the exact same order as `tile_six`.
                let mut stage = 0;
                while stage < stages {
                    let col_even = stage / 16 * 16 + stage / 2 % 8;
                    let mut raw = [NONE; UNITS];
                    let mut u = 0;
                    while u < UNITS {
                        raw[u] = load::<SIX>(w, group(u).0 + col_even * 2);
                        u += 1;
                    }
                    let mut v = [[[0u32; 4]; 2]; COPIES];
                    let mut j = 0;
                    while j < COPIES {
                        let p = from[j].byte_add(col_even * K * 2);
                        v[j] = [load4(p), load4(p.add(4))];
                        j += 1;
                    }
                    if stage >= 2 {
                        sync(3, USERS + MAKERS);
                    }
                    let mut u = 0;
                    while u < UNITS {
                        unpack_six::<16, false>(raw[u], sm + INPUTS + group(u).1);
                        u += 1;
                    }
                    let mut j = 0;
                    while j < COPIES {
                        let copy = (m + j * MAKERS) % all_copies;
                        let to = sm + copy / 4 * PITCH + copy % 4 * 32;
                        store::<16>(to, v[j][0]);
                        store::<16>(to + 16, v[j][1]);
                        j += 1;
                    }
                    arrive(1);

                    let col_odd = col_even + 8;
                    let mut v = [[[0u32; 4]; 2]; COPIES];
                    let mut j = 0;
                    while j < COPIES {
                        let p = from[j].byte_add(col_odd * K * 2);
                        v[j] = [load4(p), load4(p.add(4))];
                        j += 1;
                    }
                    if stage >= 2 {
                        sync(4, USERS + MAKERS);
                    }
                    let mut u = 0;
                    while u < UNITS {
                        unpack_six::<16, true>(raw[u], sm + size + INPUTS + group(u).1);
                        u += 1;
                    }
                    let mut j = 0;
                    while j < COPIES {
                        let copy = (m + j * MAKERS) % all_copies;
                        let to = sm + size + copy / 4 * PITCH + copy % 4 * 32;
                        store::<16>(to, v[j][0]);
                        store::<16>(to + 16, v[j][1]);
                        j += 1;
                    }
                    arrive(2);
                    stage += 2;
                }
                return;
            }
            let mut stage = own;
            while stage < stages {
                let mut raw = [NONE; UNITS];
                let mut u = 0;
                while u < UNITS {
                    raw[u] = load::<BITS>(w, group(u).0 + (skip + stage) * 2);
                    u += 1;
                }
                let mut v = [[[0u32; 4]; 2]; COPIES];
                let mut j = 0;
                while j < COPIES {
                    let p = from[j].byte_add((skip + stage) * K * 2);
                    v[j] = [load4(p), load4(p.add(4))];
                    j += 1;
                }
                let slot = stage % SLOTS;
                let at = sm + slot * size;
                if stage >= SLOTS {
                    sync(1 + SLOTS + slot, USERS + MAKERS);
                }
                let mut u = 0;
                while u < UNITS {
                    unpack::<BITS, 16>(raw[u], at + INPUTS + group(u).1);
                    u += 1;
                }
                let mut j = 0;
                while j < COPIES {
                    let copy = (m + j * MAKERS) % all_copies;
                    let to = at + copy / 4 * PITCH + copy % 4 * 32;
                    store::<16>(to, v[j][0]);
                    store::<16>(to + 16, v[j][1]);
                    j += 1;
                }
                arrive(1 + slot);
                stage += GROUPS;
            }
            return;
        }

        let (warp, lane) = (t / 32, t % 32);
        let part_rows = warp * BP * 16;
        let mine = count.div_ceil(16);
        let mut sums = [[[0f32; 8]; BP]; AP];
        let mut stage = 0;
        while stage < stages {
            let slot = stage % SLOTS;
            sync(1 + slot, USERS + MAKERS);
            let mut k = 0;
            while k < K / 16 {
                tile_round::<AP, BP, true, INPUTS>(sm + slot * size + k * 32, 0, 1, part_rows, mine, &mut sums);
                k += 1;
            }
            if stage + SLOTS < stages {
                arrive(1 + SLOTS + slot);
            }
            stage += 1;
        }
        // all are done with shared memory as it was
        sync(0, USERS);
        let own = sm + warp * 16 * 20 * 4;
        let mut i = 0;
        while i < AP {
            let mut c = 0;
            while c < BP {
                if hidden(i) < mine {
                    store_sums(own, sums[i][c]);
                    warp_sync();
                    let mut h = 0;
                    while h < 2 {
                        let e = lane + h * 32;
                        let row = i * 16 + e / 4;
                        let v = get4_f32(own + e / 4 * 80 + e % 4 * 16);
                        if row < count {
                            store4(y.add((first + row) * rows + part * rows_here + part_rows + c * 16 + e % 4 * 4), v.map(|v| v * (1.0 / GAIN)));
                        }
                        h += 1;
                    }
                    warp_sync();
                }
                c += 1;
            }
            i += 1;
        }
    }
}

macro_rules! few {
    ($($name:ident: $bits:literal, $a:literal, $b:literal, $widths:literal, $groups:literal, $slots:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            low: *const u32, high: *const u32, scale: *const u16, top: *const u32, width: u32, rows: u32,
            tasks: *const u32, index: *const u32, x: *const u32, x_width: u32, y: *mut f32,
        ) {
            unsafe {
                few::<$bits, $a, $b, $b, $widths, $groups, $slots, { $a * 16 * PITCH }, { ($a as usize * 64).div_ceil(MAKERS) }>(
                    Matrices { low, high, scale, top }, width as usize, rows as usize, tasks, index, x, x_width as usize, y)
            }
        }
    )*};
}
// experts, by the bits of their weights: `gate` and `up` have long rows, and there a second group of loaders helps
few! {
    few_4_long: 4, 2, 2, 1, 2, 2;
    few_5_long: 5, 2, 2, 1, 2, 2;
    few_6_long: 6, 2, 2, 1, 2, 2;
    few_4: 4, 2, 2, 1, 1, 2;
    few_5: 5, 2, 2, 1, 1, 2;
    few_6: 6, 2, 2, 1, 1, 2;
    few_14_long: 14, 2, 2, 1, 2, 2;
    few_14: 14, 2, 2, 1, 1, 2;
    // dense matrices, 16 or 32 tokens at a time
    few_8_16: 8, 1, 2, 1, 1, 2;
    few_8_32: 8, 2, 2, 1, 1, 2;
    few_16_16: 16, 1, 2, 1, 1, 2;
    few_16_32: 16, 2, 2, 1, 1, 2;
    few_six_16: 60, 1, 2, 1, 1, 2;
    few_six_32: 60, 2, 2, 1, 1, 2;
    // half as many rows a block, for narrow matrices that have fewer blocks than the GPU has cores
    few_8_16_half: 8, 1, 1, 1, 1, 2;
    few_8_32_half: 8, 2, 1, 1, 1, 2;
    few_16_16_half: 16, 1, 1, 1, 1, 2;
    few_six_16_half: 60, 1, 1, 1, 1, 2;
    // and half of the columns, for the widest
    few_8_16_split: 8, 1, 2, 2, 1, 2;
    few_8_16_half_split: 8, 1, 1, 2, 1, 2;
}
