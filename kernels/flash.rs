//! The experts of Qwen3.8-Flash-Next: `flash_plan` picks 10 of 512 for each token and lists them, `flash_gate_up` makes
//! h = silu(gate x) * (up x) for every pick, `flash_down` the weighted sum of all picks and the shared expert. The weights
//! stay in the file's formats, laid out by src/lab/books.rs.

use crate::books::*;
use crate::experts::{Plan, pick, picks_of};
use crate::shape::{FF, N, NEXP as EXPERTS, TOPK, WIDE};
use crate::volta::*;

/// No slot, or nobody in it.
const NONE: u32 = u32::MAX;
/// Jobs of 8 tokens at most, and slots of a layer.
const JOBS: usize = 8 * TOPK;
const SLOTS: usize = EXPERTS;

/// Lists what up to 8 tokens pick, and finds each expert's slot on the card. One block of 256 threads. logits: [T][EXPERTS + 1], the
/// shared expert's gate last; weight: [T][TOPK], then the shared expert's [T].
///
/// table: [EXPERTS], the slot of each or NONE. owner: [slots], who is in it or NONE. used: [slots], the last launch that wanted it: who
/// is not here takes the slot nobody has wanted for longest, never one that this launch wants, so there must be 10 for each token.
/// missing: how many are to be fetched, how many have been so far, two spare, then expert and slot of each. names: the jobs' experts,
/// while the plan has their slots. launch: counts up from 1, below 2^23.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn flash_plan(
    logits: *const f32, weight: *mut f32, plan: *mut i32, tokens: u32, table: *mut u32, owner: *mut u32, used: *mut u32, slots: u32,
    launch: u32, missing: *mut u32, names: *mut u32,
) {
    unsafe {
        let (t, sm, tokens, slots, plan) = (thread(), shared(), tokens as usize, slots as usize, plan as *mut Plan);
        let (token, lane) = (t / 32, t % 32);
        let wanted = sm; // a bit for each expert somebody wants
        let ids = wanted + EXPERTS / 8; // [JOBS], the tokens' picks
        let experts = ids + JOBS * 4; // [JOBS]
        let places = experts + JOBS * 4; // [JOBS]
        let ages = places + JOBS * 4; // [SLOTS]: used
        let oldest = ages + SLOTS * 4; // [8], a warp's
        if hidden(t) < EXPERTS / 32 {
            put(wanted + t * 4, 0);
        }
        let mut i = t;
        while i < SLOTS {
            put(ages + i * 4, if i < slots { read_u32(used.add(i)) } else { NONE });
            i += threads();
        }
        let mut i = t;
        while i < WIDE * TOPK * WIDE {
            store_int_if(true, (&raw mut (*plan).pick).cast::<i32>().add(i), -1);
            i += threads();
        }
        barrier();
        if hidden(token) < tokens {
            let logits = logits.add(token * (EXPERTS + 1));
            pick(logits, weight.add(token * TOPK), |k, id| {
                put_if(lane == 0, ids + (token * TOPK + k) * 4, id);
                put_bits_if(lane == 0, wanted + id as usize / 32 * 4, 1 << (id % 32));
            });
            store_if(lane == 0, weight.add(tokens * TOPK + token), sigmoid(read_shared_l2(logits.add(EXPERTS))));
        }
        barrier();
        // a job for each different expert, in the experts' order: then a token adds up its picks in the same order whatever else
        // is in the pass
        let (mut jobs, mut i) = (0, 0);
        while i < EXPERTS / 32 {
            jobs += get(wanted + i * 4).count_ones() as usize;
            i += 1;
        }
        if hidden(t) < tokens * TOPK {
            let id = get(ids + t * 4) as usize;
            let (mut job, mut i) = (0, 0);
            while i < EXPERTS / 32 {
                let bits = get(wanted + i * 4);
                let below = if i < id / 32 { bits } else if i == id / 32 { bits & ((1 << (id % 32)) - 1) } else { 0 };
                job += below.count_ones() as usize;
                i += 1;
            }
            put(experts + job * 4, id as u32);
            store_int_if(true, (&raw mut (*plan).pick).cast::<i32>().add(job * WIDE + t / TOPK), t as i32);
        }
        store_int_if(t == 0, &raw mut (*plan).jobs, jobs as i32);
        barrier();

        // who is here is wanted now
        if hidden(t) < jobs {
            let slot = read_u32(table.add(get(experts + t * 4) as usize));
            put(places + t * 4, slot);
            put_if(slot != NONE, ages + if slot != NONE { slot as usize } else { 0 } * 4, launch);
        }
        barrier();
        let (mut job, mut count) = (0, 0);
        while job < jobs {
            if get(places + job * 4) == NONE {
                // the slot with the smallest age, of equal ones the first
                let key = |i: usize| if i < slots { get(ages + i * 4) << 9 | i as u32 } else { NONE };
                let least = |a: u32, b: u32| if a < b { a } else { b };
                let mut best = least(key(t), key(256 + t));
                let mut o = 16;
                while o > 0 {
                    best = least(best, index_from_lane(best, o));
                    o /= 2;
                }
                put_if(lane == 0, oldest + t / 32 * 4, best);
                barrier();
                if hidden(t) == 0 {
                    let (mut best, mut i) = (NONE, 0);
                    while i < 8 {
                        best = least(best, get(oldest + i * 4));
                        i += 1;
                    }
                    let (slot, expert) = (best & 511, get(experts + job * 4));
                    let old = read_again(owner.add(slot as usize));
                    store_int_if(old != NONE, table.add(if old != NONE { old as usize } else { 0 }) as *mut i32, NONE as i32);
                    store_int_if(true, table.add(expert as usize) as *mut i32, slot as i32);
                    store_int_if(true, owner.add(slot as usize) as *mut i32, expert as i32);
                    store_int_if(true, missing.add(4 + count * 2) as *mut i32, expert as i32);
                    store_int_if(true, missing.add(5 + count * 2) as *mut i32, slot as i32);
                    put(places + job * 4, slot);
                    put(ages + slot as usize * 4, launch);
                }
                barrier();
                count += 1;
            }
            job += 1;
        }
        if hidden(t) < jobs {
            store_int_if(true, (&raw mut (*plan).expert).cast::<i32>().add(t), get(places + t * 4) as i32);
            store_int_if(true, names.add(t) as *mut i32, get(experts + t * 4) as i32);
        }
        let mut i = t;
        while i < SLOTS {
            store_int_if(i < slots, used.add(if i < slots { i } else { 0 }) as *mut i32, get(ages + i * 4) as i32);
            i += threads();
        }
        if hidden(t) == 0 {
            store_int_if(true, missing as *mut i32, count as i32);
            store_int_if(true, missing.add(1) as *mut i32, read_u32(missing.add(1)) as i32 + count as i32);
        }
    }
}

/// A plane of a layer's experts: where they all are, one after the other, where the slots are, and the bytes of one.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Piece {
    from: *const u32,
    to: *mut f32,
    bytes: u64,
    /// so that one can be loaded at once
    pad: u64,
}
const PIECES: usize = 8;

/// Copies the missing experts from pinned RAM into their slots. Any number of blocks of 256 threads, that take 4 KB each at a time.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn flash_fetch(missing: *const u32, pieces: *const Piece) {
    const CHUNK: usize = 4096;
    unsafe {
        let count = load_u32(missing) as usize;
        if count == 0 {
            return;
        }
        let piece = |i: usize| {
            let [a, b, c, d] = load4(pieces.add(i) as *const u32);
            let bytes = load_u32((pieces.add(i) as *const u32).add(4)) as usize;
            ((a as u64 | (b as u64) << 32) as *const u32, (c as u64 | (d as u64) << 32) as *mut f32, bytes)
        };
        let (mut each, mut i) = (0, 0);
        while i < times(PIECES) {
            each += piece(i).2.div_ceil(CHUNK);
            i += 1;
        }
        core::hint::assert_unchecked(each > 0);
        let mut item = block();
        while item < count * each {
            let [expert, slot] = load2(missing.add(4 + item / each * 2));
            // which plane, and where in it
            let (mut chunk, mut i) = (item % each, 0);
            let (mut from, mut to, mut bytes) = piece(0);
            while chunk >= bytes.div_ceil(CHUNK) && i < PIECES {
                chunk -= bytes.div_ceil(CHUNK);
                i += 1;
                (from, to, bytes) = piece(i);
            }
            let at = chunk * CHUNK + thread() * 16;
            if at < bytes {
                let v = load4(from.byte_add(expert as usize * bytes + at));
                store4(to.byte_add(slot as usize * bytes + at), v.map(f32::from_bits));
            }
            item += blocks();
        }
    }
}

#[inline(always)]
unsafe fn stage_table<const KIND: usize>(table: *const u32, to: usize) {
    unsafe {
        let mut i = thread();
        while i < table_words::<KIND>() / 4 {
            put4(to + i * 16, load4(table.add(i * 4)));
            i += threads();
        }
    }
}

/// 32 values of h, a warp's work, to pick p's row.
#[inline(always)]
unsafe fn store_h(v: f32, h: *mut i8, hs: *mut f32, p: usize, first: usize) {
    unsafe {
        let (q, s) = quantize(v, 127.0);
        store_byte_if(true, h.add(p * FF + first + thread() % 32), q);
        store_if(thread() % 32 == 0, hs.add((p * FF + first) / 32), s);
    }
}

/// h of every pick. An item is 32 gate rows of an expert and the same 32 up rows; blocks of 320 threads share them out: 8 rows
/// at a time, 40 threads each, and a thread has two such rows. The first blocks (T * FF / 32 of them) also do the shared expert's.
#[inline(always)]
unsafe fn gate_up<const KIND: usize, const T: usize>(
    w: Planes, // [EXPERTS][2 FF][N], an expert's gate rows first
    table: *const u32,
    xq: *const u32,
    xs: *const f32,
    shared_rows: *const f32, // [T][2 FF], the shared expert's gate x, then its up x
    h: *mut i8,              // [T * TOPK + T][FF]: the picks, then the shared expert's
    hs: *mut f32,
    plan: *const Plan,
) {
    const ITEMS: usize = FF / 32;
    const UNITS: usize = N / 64;
    const HELD: usize = 2;
    unsafe {
        let (t, sm) = (thread(), shared());
        let (warp, lane) = (t / 32, t % 32);
        let scales = sm + T * N; // [T][N / 32]
        let results = scales + T * N / 8; // [T][64][8]: gate rows, then up rows; the parts of a sum, of which UNITS / 8 count
        let book = results + T * 64 * 8 * 4;
        let tokens = times(T);
        let mut i = t;
        while i < T * N / 16 {
            put4(sm + i * 16, load4(xq.add(i * 4)));
            i += threads();
        }
        let mut i = t;
        while i < T * N / 32 {
            put_f32(scales + i * 4, load_f32(xs.add(i)));
            i += threads();
        }
        stage_table::<KIND>(table, book);
        if hidden(warp) == 0 && block() < T * ITEMS {
            let (token, first) = (block() / ITEMS, block() % ITEMS * 32);
            let at = shared_rows.add(token * 2 * FF + first + lane);
            let (gate, up) = (load_f32(at), load_f32(at.add(FF)));
            store_h(gate * sigmoid(gate) * up, h, hs, T * TOPK + token, first);
        }
        barrier();
        let items = load_u32((&raw const (*plan).jobs).cast()) as usize * ITEMS;
        let mut item = block();
        while item < items {
            let (job, first) = (item / ITEMS, item % ITEMS * 32);
            let expert = load_u32((&raw const (*plan).expert).cast::<u32>().add(job)) as usize;
            let picks = picks_of::<T>(plan, job);
            let u = t % UNITS;
            let (mut pass, passes) = (0, times(64 / 8 / HELD));
            while pass < passes {
                let place = |r: usize| (pass * HELD + r) * 8 + t / UNITS;
                let fetch = |r: usize| {
                    let i = place(r);
                    unit::<KIND>(w, book, ((expert * 2 + i / 32) * FF + first + i % 32) * UNITS + u)
                };
                let units = [fetch(0), fetch(1)];
                let mut k = 0;
                while k < T {
                    if picks[k] >= 0 {
                        let mut sums = [0f32; HELD];
                        let mut j = 0;
                        while j < 4 {
                            let v = get4(sm + k * N + u * 64 + j * 16);
                            let s = get_f32(scales + (k * N / 32 + u * 2 + j / 2) * 4);
                            let mut r = 0;
                            while r < HELD {
                                let w = &units[r].w;
                                let dot = dot4(w[j * 4], v[0], dot4(w[j * 4 + 1], v[1], dot4(w[j * 4 + 2], v[2], dot4(w[j * 4 + 3], v[3], 0))));
                                sums[r] = fma(units[r].scale[j] * s, dot as f32, sums[r]);
                                r += 1;
                            }
                            j += 1;
                        }
                        let mut r = 0;
                        while r < HELD {
                            let sum = lane_sum(sums[r], 8);
                            put_f32_if(t.is_multiple_of(8), results + ((k * 64 + place(r)) * 8 + u / 8) * 4, sum);
                            r += 1;
                        }
                    }
                    k += 1;
                }
                pass += 1;
            }
            barrier();
            if hidden(warp) < T {
                let pick = load_u32((&raw const (*plan).pick).cast::<u32>().add(job * WIDE + warp)) as i32;
                if pick >= 0 {
                    let sum = |row: usize| {
                        let (mut s, mut i) = (0.0, 0);
                        while i < UNITS / 8 {
                            s += get_f32(results + ((warp * 64 + row) * 8 + i) * 4);
                            i += 1;
                        }
                        s
                    };
                    let (gate, up) = (sum(lane), sum(32 + lane));
                    store_h(gate * sigmoid(gate) * up, h, hs, pick as usize, first);
                }
            }
            barrier();
            item += blocks();
        }
    }
}

/// Lanes that share a row of `down`, and how many groups of 32 weights each has.
const LANES: usize = 4;
const GROUPS: usize = FF / 32 / LANES;
/// 32 weights as they lie in memory, and their scale.
#[derive(Clone, Copy)]
struct Packed([u32; 4], f32);
#[inline(always)]
unsafe fn load_packed<const KIND: usize>(w: Planes, g: usize) -> Packed {
    unsafe {
        if KIND == Q2 {
            let [a, b] = load2(w.main.add(g * 2));
            Packed([a, b, 0, 0], half(load_u16(w.d.add(g / 2))))
        } else {
            Packed(load4(w.main.add(g * 4)), half(load_u16((w.more as *const u16).add(g))))
        }
    }
}
#[inline(always)]
unsafe fn open<const KIND: usize>(v: [u32; 4], table: usize) -> [u32; 8] {
    unsafe {
        let (mut w, mut i) = ([0u32; 8], 0);
        while i < 8 {
            w[i] = if KIND == Q2 {
                let v = v[i / 4] >> (i % 4 * 8) & 255;
                let v = (v | v << 12) & 0x000f_000f;
                (v | v << 6) & 0x0303_0303
            } else {
                // a byte is two neighbours
                let v = v[i / 2] >> (i % 2 * 16);
                get(table + (v & 255) as usize * 4) | get(table + (v >> 8 & 255) as usize * 4) << 16
            };
            i += 1;
        }
        w
    }
}

/// y = the weighted sum of all picks and the shared expert. N / 32 blocks of 128 threads: 32 rows, 4 lanes each.
#[inline(always)]
unsafe fn down<const KIND: usize, const T: usize>(
    w: Planes, // [EXPERTS][N][FF]
    table: *const u32,
    shared_q: *const u32, // int8 [N][FF]
    shared_s: *const u16,
    h: *const i8,
    hs: *const f32,
    weight: *const f32,
    plan: *const Plan,
    y: *mut f32, // [T][N]
) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let (row, l) = (block() * 32 + t / LANES, t % LANES);
        let all = T * TOPK + T;
        let scales = sm + all * FF; // [all][FF / 32]
        let sums = scales + all * FF / 8; // the same: what 32 values add up to
        let weights = sums + all * FF / 8;
        let book = (weights + all * 4).next_multiple_of(16);
        let mut i = t;
        while i < all * FF / 32 {
            let at = h.add(i * 32) as *const u32;
            let (a, b) = (load4(at), load4(at.add(4)));
            put4(sm + i * 32, a);
            put4(sm + i * 32 + 16, b);
            let sum = |v: [u32; 4], s: i32| dot4(v[0], ONES, dot4(v[1], ONES, dot4(v[2], ONES, dot4(v[3], ONES, s))));
            put(sums + i * 4, sum(a, sum(b, 0)) as u32);
            put_f32(scales + i * 4, load_f32(hs.add(i)));
            i += threads();
        }
        if hidden(t) < all {
            put_f32(weights + t * 4, load_f32(weight.add(t)));
        }
        stage_table::<KIND>(table, book);
        barrier();
        let jobs = load_u32((&raw const (*plan).jobs).cast()) as usize;
        // the next expert's weights are on their way while this one's are used
        let fetch = |job: usize| {
            let job = if job < jobs { job } else { 0 };
            let expert = load_u32((&raw const (*plan).expert).cast::<u32>().add(job)) as usize;
            let mut p = [Packed([0; 4], 0.0); GROUPS];
            let mut c = 0;
            while c < GROUPS {
                p[c] = load_packed::<KIND>(w, (expert * N + row) * (FF / 32) + c * LANES + l);
                c += 1;
            }
            (p, picks_of::<T>(plan, job))
        };
        let mut sum = [0f32; T];
        let mut job = 0;
        let mut next = fetch(0);
        while job < jobs {
            let (packed, picks) = next;
            next = fetch(job + 1);
            let mut c = 0;
            while c < GROUPS {
                let w = open::<KIND>(packed[c].0, book);
                let mut k = 0;
                while k < T {
                    if picks[k] >= 0 {
                        let p = picks[k] as usize;
                        let g = p * (FF / 32) + c * LANES + l;
                        let (a, b) = (get4(sm + g * 32), get4(sm + g * 32 + 16));
                        let mut dot = dot4(w[0], a[0], dot4(w[1], a[1], dot4(w[2], a[2], dot4(w[3], a[3], 0))));
                        dot = dot4(w[4], b[0], dot4(w[5], b[1], dot4(w[6], b[2], dot4(w[7], b[3], dot))));
                        if KIND == Q2 {
                            dot -= get(sums + g * 4) as i32;
                        }
                        sum[k] = fma(get_f32(weights + p * 4) * packed[c].1 * get_f32(scales + g * 4), dot as f32, sum[k]);
                    }
                    k += 1;
                }
                c += 1;
            }
            job += 1;
        }
        // the shared expert's row is int8
        let mut c = 0;
        while c < GROUPS {
            let g = c * LANES + l;
            let at = row * FF + g * 32;
            let (qa, qb, s) = (load4(shared_q.byte_add(at)), load4(shared_q.byte_add(at + 16)), load_half(shared_s.add(at / 32)));
            let mut k = 0;
            while k < T {
                let p = T * TOPK + k;
                let g = p * (FF / 32) + g;
                let (a, b) = (get4(sm + g * 32), get4(sm + g * 32 + 16));
                let mut dot = dot4(qa[0], a[0], dot4(qa[1], a[1], dot4(qa[2], a[2], dot4(qa[3], a[3], 0))));
                dot = dot4(qb[0], b[0], dot4(qb[1], b[1], dot4(qb[2], b[2], dot4(qb[3], b[3], dot))));
                sum[k] = fma(get_f32(weights + p * 4) * s * get_f32(scales + g * 4), dot as f32, sum[k]);
                k += 1;
            }
            c += 1;
        }
        let mut k = 0;
        while k < T {
            store_if(l == 0, y.add(k * N + row), lane_sum(sum[k], LANES));
            k += 1;
        }
    }
}
const ONES: u32 = 0x0101_0101;

macro_rules! kernels {
    ($(gate_up $name:ident: $kind:ident, $t:literal;)* $(down $down:ident: $dkind:ident, $dt:literal;)*) => {
        $(#[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            main: *const u32, signs: *const u32, more: *const u32, d: *const u16, table: *const u32, xq: *const u32, xs: *const f32,
            shared_rows: *const f32, h: *mut i8, hs: *mut f32, plan: *const i32,
        ) {
            unsafe { gate_up::<$kind, $t>(Planes { main, signs, more, d }, table, xq, xs, shared_rows, h, hs, plan.cast()) }
        })*
        $(#[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $down(
            main: *const u32, signs: *const u32, more: *const u32, d: *const u16, table: *const u32, shared_q: *const u32,
            shared_s: *const u16, h: *const i8, hs: *const f32, weight: *const f32, plan: *const i32, y: *mut f32,
        ) {
            unsafe { down::<$dkind, $dt>(Planes { main, signs, more, d }, table, shared_q, shared_s, h, hs, weight, plan.cast(), y) }
        })*
    };
}
kernels! {
    gate_up flash_gate_up_2s_1: BOOK_2S, 1;
    gate_up flash_gate_up_2s_2: BOOK_2S, 2;
    gate_up flash_gate_up_2s_3: BOOK_2S, 3;
    gate_up flash_gate_up_2s_4: BOOK_2S, 4;
    gate_up flash_gate_up_2s_5: BOOK_2S, 5;
    gate_up flash_gate_up_2s_6: BOOK_2S, 6;
    gate_up flash_gate_up_2s_7: BOOK_2S, 7;
    gate_up flash_gate_up_2s_8: BOOK_2S, 8;
    gate_up flash_gate_up_3xxs_1: BOOK_3XXS, 1;
    gate_up flash_gate_up_3xxs_2: BOOK_3XXS, 2;
    gate_up flash_gate_up_3xxs_3: BOOK_3XXS, 3;
    gate_up flash_gate_up_3xxs_4: BOOK_3XXS, 4;
    gate_up flash_gate_up_3xxs_5: BOOK_3XXS, 5;
    gate_up flash_gate_up_3xxs_6: BOOK_3XXS, 6;
    gate_up flash_gate_up_3xxs_7: BOOK_3XXS, 7;
    gate_up flash_gate_up_3xxs_8: BOOK_3XXS, 8;
    gate_up flash_gate_up_3s_1: BOOK_3S, 1;
    gate_up flash_gate_up_3s_2: BOOK_3S, 2;
    gate_up flash_gate_up_3s_3: BOOK_3S, 3;
    gate_up flash_gate_up_3s_4: BOOK_3S, 4;
    gate_up flash_gate_up_3s_5: BOOK_3S, 5;
    gate_up flash_gate_up_3s_6: BOOK_3S, 6;
    gate_up flash_gate_up_3s_7: BOOK_3S, 7;
    gate_up flash_gate_up_3s_8: BOOK_3S, 8;
    gate_up flash_gate_up_nl_1: NL, 1;
    gate_up flash_gate_up_nl_2: NL, 2;
    gate_up flash_gate_up_nl_3: NL, 3;
    gate_up flash_gate_up_nl_4: NL, 4;
    gate_up flash_gate_up_nl_5: NL, 5;
    gate_up flash_gate_up_nl_6: NL, 6;
    gate_up flash_gate_up_nl_7: NL, 7;
    gate_up flash_gate_up_nl_8: NL, 8;
    down flash_down_nl_1: NL, 1;
    down flash_down_nl_2: NL, 2;
    down flash_down_nl_3: NL, 3;
    down flash_down_nl_4: NL, 4;
    down flash_down_nl_5: NL, 5;
    down flash_down_nl_6: NL, 6;
    down flash_down_nl_7: NL, 7;
    down flash_down_nl_8: NL, 8;
    down flash_down_q2_1: Q2, 1;
    down flash_down_q2_2: Q2, 2;
    down flash_down_q2_3: Q2, 3;
    down flash_down_q2_4: Q2, 4;
    down flash_down_q2_5: Q2, 5;
    down flash_down_q2_6: Q2, 6;
    down flash_down_q2_7: Q2, 7;
    down flash_down_q2_8: Q2, 8;
}
