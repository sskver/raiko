//! Keys and values of old blocks live in RAM, and those that attention wants in slots on the card. A layer has `slots` of them, and
//! a ring for the newest `ring` blocks, which starts `base` blocks after its first slot. All in one launch each, so nothing here waits for the CPU.
//!
//! table: [blocks], the slot of a block or NONE. owner: [slots], the block in a slot or NONE. used: [slots], the launch that last wanted
//! it times 2, and 1 if nobody has passed by since (a clock gives up slots that it meets twice).
//! state: where the clock's hand is, how many blocks are missing now, how many have been so far, if there were too few slots, and three
//! counters that are 0 between launches: blocks claimed, rows that wait for one, blocks of threads that are done.

use crate::shape::{KV_ROW, KV_ROW_8, POOL};
use crate::volta::*;

pub const NONE: u32 = u32::MAX;
const CLAIMED: u32 = NONE - 1;
const THREADS: usize = 256;

/// Where the listed blocks are, after making room for those that are not on the card: `missing` gets them, each once, with their new
/// slots. Never gives up a slot that this launch wants. Block `own` is the first in the ring, those before have a slot of their own.
/// `top`: one more than the highest block ever written, for undone drafts have overwritten older ones too.
/// The rows are shared by all blocks of threads, for a single core would take 4 us for 1024 of them; the last to be done hands out slots.
/// lists, places: [rows]. missing, late: [rows][2]. Grid rows / 256, rounded up, block 256, 40 bytes. At least 256 slots.
/// PAIRS: the lists are those of choose.rs's `choose_pair`, `each` rows for a pair and `counts` says how many of them are used. Their two
/// highest bits stay what they are.
#[inline(always)]
unsafe fn find<const PAIRS: bool>(
    table: *mut u32, owner: *mut u32, used: *mut u32, state: *mut u32, lists: *const u32, places: *mut u32, missing: *mut u32, late: *mut u32,
    rows: u32, slots: u32, ring: u32, own: u32, top: u32, launch: u32, base: u32, counts: *const u32, each: u32,
) {
    unsafe {
        core::hint::assert_unchecked(slots > 0 && ring > 0);
        let (t, sm) = (thread(), shared());
        let (sums, cut) = (sm, sm + 32);
        let warp = t / 32;
        let fresh = (launch * 2 + 1) as i32;

        // those that are here are wanted now, and of each other one a single thread takes note
        let i = block() * THREADS + t;
        let mut live = i < rows as usize;
        if PAIRS {
            core::hint::assert_unchecked(each > 0);
            let (pair, row) = (i / each as usize, i % each as usize);
            live = live && row < (load_u32(counts.add(if live { pair } else { 0 })) & 0x7fff_ffff) as usize;
        }
        const BITS: u32 = 3 << 30;
        let entry = load_u32(lists.add(if live { i } else { 0 }));
        let (b, bits) = if PAIRS { (entry & !BITS, entry & BITS) } else { (entry, 0) };
        let newest = live && b >= own && b + ring > top;
        let slot = read_u32(table.add(b as usize));
        let here = live && !newest && slot < CLAIMED;
        store_int_if(here, used.add(if here { slot as usize } else { 0 }) as *mut i32, fresh);
        let place = if newest { base + (b - own) % ring } else { slot };
        store_int_if(newest || here, places.add(if live { i } else { 0 }) as *mut i32, (place | bits) as i32);
        let waits = live && !newest && !here;
        let first = claim_if(waits && slot == NONE, table.add(b as usize), NONE, CLAIMED);
        let n = next_global_if(first, state.add(4)) as usize;
        store_int_if(first, missing.add(if first { n * 2 } else { 0 }) as *mut i32, b as i32);
        let n = next_global_if(waits, state.add(5)) as usize;
        store_int_if(waits, late.add(if waits { n * 2 } else { 0 }) as *mut i32, i as i32);
        store_int_if(waits, late.add(if waits { n * 2 + 1 } else { 0 }) as *mut i32, entry as i32);
        if !last_block(state.add(6), cut, blocks()) {
            return;
        }

        // the hand goes over 256 slots at once and stops behind the last it takes
        let (need, waiting) = (read_again(state.add(4)), read_again(state.add(5)) as usize);
        let (mut hand, mut got, mut seen) = (read_again(state), 0u32, 0u32);
        while got < need && seen < 3 * slots {
            let j = ((hand + t as u32) % slots) as usize;
            let last = read_again(used.add(j));
            let wanted = last >> 1 == launch;
            let free = !wanted && last & 1 == 0;
            let (below, all) = lanes_below(if free { 1.0 } else { 0.0 });
            put_if(t.is_multiple_of(32), sums + warp * 4, all as u32);
            put_if(t == 0, cut, THREADS as u32);
            barrier();
            let (mut rank, mut total, mut w) = (below as u32, 0, 0);
            while w < THREADS / 32 {
                let n = get(sums + w * 4);
                rank += if w < warp { n } else { 0 };
                total += n;
                w += 1;
            }
            let left = need - got;
            put_if(free && rank == left - 1, cut, t as u32 + 1);
            barrier();
            let end = get(cut);
            let taken = free && rank < left;
            let passed = !taken && !wanted && (t as u32) < end;
            store_int_if(taken, missing.add(if taken { (got + rank) as usize * 2 + 1 } else { 0 }) as *mut i32, j as i32);
            store_int_if(taken || passed, used.add(j) as *mut i32, if taken { fresh } else { (last & !1) as i32 });
            got += if total < left { total } else { left };
            hand = (hand + end) % slots;
            seen += end;
            barrier();
        }

        let mut i = t;
        while i < got as usize {
            let (b, slot) = (read_again(missing.add(i * 2)), read_again(missing.add(i * 2 + 1)) as usize);
            let old = read_again(owner.add(slot));
            store_int_if(old != NONE, table.add(if old != NONE { old as usize } else { 0 }) as *mut i32, NONE as i32);
            store_int_if(true, owner.add(slot) as *mut i32, b as i32);
            store_int_if(true, table.add(b as usize) as *mut i32, slot as i32);
            i += THREADS;
        }
        barrier();
        i = t;
        while i < waiting {
            let (row, entry) = (read_again(late.add(i * 2)) as usize, read_again(late.add(i * 2 + 1)));
            let (b, bits) = if PAIRS { (entry & !BITS, entry & BITS) } else { (entry, 0) };
            store_int_if(true, places.add(row) as *mut i32, (read_again(table.add(b as usize)) | bits) as i32);
            i += THREADS;
        }
        let before = read_again(state.add(2));
        store_int_if(t == 0, state as *mut i32, hand as i32);
        store_int_if(t == 0, state.add(1) as *mut i32, got as i32);
        store_int_if(t == 0, state.add(2) as *mut i32, (before + got) as i32);
        store_int_if(t == 0 && got < need, state.add(3) as *mut i32, 1);
        store_int_if(t == 0, state.add(4) as *mut i32, 0);
        store_int_if(t == 0, state.add(5) as *mut i32, 0);
    }
}

/// For short passes: a list for each token, all of it used.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn slots_find(
    table: *mut u32, owner: *mut u32, used: *mut u32, state: *mut u32, lists: *const u32, places: *mut u32, missing: *mut u32, late: *mut u32,
    rows: u32, slots: u32, ring: u32, own: u32, top: u32, launch: u32, base: u32,
) {
    unsafe { find::<false>(table, owner, used, state, lists, places, missing, late, rows, slots, ring, own, top, launch, base, core::ptr::null(), 0) }
}
/// For long ones.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn slots_find_pairs(
    table: *mut u32, owner: *mut u32, used: *mut u32, state: *mut u32, lists: *const u32, places: *mut u32, missing: *mut u32, late: *mut u32,
    rows: u32, slots: u32, ring: u32, own: u32, top: u32, launch: u32, base: u32, counts: *const u32, each: u32,
) {
    unsafe { find::<true>(table, owner, used, state, lists, places, missing, late, rows, slots, ring, own, top, launch, base, counts, each) }
}

/// Copies the missing blocks from RAM into their slots. chunks: the addresses of pinned memory with the rows of 1024 tokens each, in which
/// this layer's keys start `keys` bytes in, and its values `values`. BLOCK: bytes of keys. Grid up to the blocks that may be missing, block 256.
#[inline(always)]
unsafe fn phoenix<const BLOCK: usize>(state: *const u32, missing: *const u32, chunks: *const u32, keys: usize, values: usize, k: *mut f32, v: *mut f32) {
    const EACH: usize = 1024 / POOL;
    unsafe {
        let need = load_u32(state.add(1)) as usize;
        core::hint::assert_unchecked(blocks() > 0);
        let mut i = block();
        // a smaller block has less than 16 bytes for each thread
        while i < need && thread() * 16 < BLOCK {
            let [b, slot] = load2(missing.add(i * 2));
            let (b, slot) = (b as usize, slot as usize);
            let [low, high] = load2(chunks.add(b / EACH * 2));
            let from = ((high as u64) << 32 | low as u64) as usize as *const u32;
            let at = b % EACH * BLOCK + thread() * 16;
            let (a, c) = (load4(from.byte_add(keys + at)), load4(from.byte_add(values + at)));
            let to = slot * BLOCK + thread() * 16;
            store4(k.byte_add(to), a.map(f32::from_bits));
            store4(v.byte_add(to), c.map(f32::from_bits));
            i += blocks();
        }
    }
}
macro_rules! phoenix {
    ($($name:ident: $row:expr;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(state: *const u32, missing: *const u32, chunks: *const u32, keys: usize, values: usize, k: *mut f32, v: *mut f32) {
            unsafe { phoenix::<{ $row * POOL }>(state, missing, chunks, keys, values, k, v) }
        }
    )*};
}
phoenix! {
    phoenix_fetch: KV_ROW;
    phoenix_fetch_8: KV_ROW_8;
}

/// Where a new block goes, and the newest are: each of the first `own` at its own number, those after in the ring.
#[inline(always)]
pub fn home(b: usize, own: u32, ring: u32, base: u32) -> usize {
    unsafe { core::hint::assert_unchecked(ring > 0) };
    let (b, own) = (b as u32, own);
    (if b < own { b } else { base + (b - own) % ring }) as usize
}
