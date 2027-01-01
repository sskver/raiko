//! The mixture of experts in three launches: `route` picks 8 of 256 experts for each token and lists them, `gate_up`
//! makes h = silu(gate x) * (up x) for every pick, `down` makes the output, the weighted sum of all picks and the shared
//! expert.
//!
//! Q4_K, Q5_K and Q6_K weights share one layout, made in src/model/pack.rs without changing a value. 32 values of a row are a
//! group, and a lane takes a whole one:
//!   low    16 bytes: byte i has the low 4 bits of value i, and above them those of value i + 16
//!   high   the bits above: 1 (Q5) or 2 (Q6) a value, so that a shift and a mask give those of 4 values as 4 bytes
//!   scale  2 bytes: Q4 and Q5 the group's scale and min, Q6 a scale for each half
//!   top    4 bytes for 8 groups: the f16 scale of the scales, and that of the mins

use crate::dense::bf16_rows;
use crate::shape::{DOWN_ROWS, FF, N, NEXP as EXPERTS, PLAN, TOPK, WIDE};
use crate::volta::*;

/// IQ4_XS in place of a number of bits. low: 32 codes of 4 bits in their order, the two highest bits of each in the other's place;
/// scale: the group's as i8; top: the f16 scale of 256 values.
///
/// A code stands for one of 16 values. `permute` finds one of 8, and with a code of 8 more the sign of the one it would have been. In the
/// codes' new order the two that share a place have the same sign, so one table's sign is known where the other one's value is wanted,
/// and is taken off again: LEVELS[1] has what is left. A code's top bit says which table has it.
const LEVELS: [[u32; 2]; 2] = [[0xbfad_9881, 0x2619_0d01], [0x0915_2230, 0x7159_4535]];
pub const IQ4: usize = 14;
/// Weights 4i .. 4i + 4 of a group, a signed byte each.
#[inline(always)]
pub fn iq4(codes: u32, i: usize) -> u32 {
    let of = |c: u32, table: [u32; 2]| permute(table[0], table[1], if i % 2 == 0 { c } else { c >> 16 });
    of(codes, LEVELS[0]) ^ of(codes ^ 0x8888_8888, LEVELS[1])
}

/// Rows of gate_up a warp holds at once.
const ROWS: usize = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Weights {
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    top: *const u32,
}

/// What `route` leaves for the others, in ints.
#[repr(C)]
pub struct Plan {
    pub jobs: i32,
    /// so that four picks can be loaded at once
    pad: [i32; PLAN - 1],
    pub expert: [i32; WIDE * TOPK],
    /// [job][token]: which pick of that token it is, as token * TOPK + pick, or -1
    pub pick: [[i32; WIDE]; WIDE * TOPK],
}

/// One group of weights, a byte a value. Unpacked as soon as it is loaded: unpacked again for each token, the compiler
/// would keep both forms in registers.
#[derive(Clone, Copy)]
struct Group {
    q: [u32; 8],
    scale: [f32; 2],
    min: f32,
}
const NONE: Group = Group { q: [0; 8], scale: [0.0; 2], min: 0.0 };

/// The picks of a job, one for each token, -1 if it has none. At once: one after the other, each is a wait.
#[inline(always)]
pub unsafe fn picks_of<const T: usize>(plan: *const Plan, job: usize) -> [i32; WIDE] {
    unsafe {
        let at = (&raw const (*plan).pick).cast::<u32>().add(job * WIDE);
        let mut picks = [-1; WIDE];
        let mut i = 0;
        while i < T.div_ceil(4) {
            let four = load4(at.add(i * 4));
            let mut k = 0;
            while k < 4 {
                picks[i * 4 + k] = four[k] as i32;
                k += 1;
            }
            i += 1;
        }
        picks
    }
}

/// A group as it lies in memory.
#[derive(Clone, Copy)]
struct Packed {
    low: [u32; 4],
    high: [u32; 2],
    scale: u32,
    top: u32,
}

#[inline(always)]
unsafe fn load_packed<const BITS: usize>(w: Weights, g: usize) -> Packed {
    unsafe {
        let high = match BITS {
            5 => [load_u32(w.high.add(g)), 0],
            6 => load2(w.high.add(g * 2)),
            _ => [0; 2],
        };
        Packed { low: load4(w.low.add(g * 4)), high, scale: load_u16(w.scale.add(g)), top: load_u32(w.top.add(g / 8)) }
    }
}
#[inline(always)]
unsafe fn load_group<const BITS: usize>(w: Weights, g: usize) -> Group {
    unsafe { unpack::<BITS>(load_packed::<BITS>(w, g)) }
}
#[inline(always)]
fn unpack<const BITS: usize>(p: Packed) -> Group {
    {
        let Packed { low, high, scale: s, top } = p;
        let mut q = [0; 8];
        let mut i = 0;
        while BITS == IQ4 && i < 8 {
            q[i] = iq4(low[i / 2], i);
            i += 1;
        }
        while i < 8 {
            // values 4i .. 4i + 4: the low 4 bits, then those above
            q[i] = low[i % 4] >> (i / 4 * 4) & 0x0f0f_0f0f
                | match BITS {
                    5 => (high[0] >> i & 0x0101_0101) << 4,
                    6 => (high[i / 4] >> (i % 4 * 2) & 0x0303_0303) << 4,
                    _ => 0,
                };
            i += 1;
        }
        let (a, b) = (s & 255, s >> 8);
        if BITS == 6 {
            let d = half(top);
            Group { q, scale: [d * a as i8 as f32, d * b as i8 as f32], min: 0.0 }
        } else if BITS == IQ4 {
            Group { q, scale: [half(top) * a as i8 as f32; 2], min: 0.0 }
        } else {
            let d = half(top) * a as f32;
            Group { q, scale: [d, d], min: half(top >> 16) * b as f32 }
        }
    }
}

/// An int8 input vector in shared memory: bytes, a scale for each 32, the sum of each 16. In
/// 16 bits, as 144 vectors of FF would not fit otherwise; `quantize` gives 127 at most, so a sum is 2032 at most.
#[derive(Clone, Copy)]
struct Input {
    q: usize,
    s: usize,
    sum: usize,
}
/// Bytes of shared memory for a vector of `width`.
const fn input_bytes(width: usize) -> usize {
    width + width / 8 + width / 8
}
#[inline(always)]
fn input_at(at: usize, width: usize) -> Input {
    Input { q: at, s: at + width, sum: at + width + width / 8 }
}
/// Thread t's share of copying it in: 16 bytes, for t < width / 16.
#[inline(always)]
unsafe fn stage(x: Input, q: *const i8, s: *const f32, t: usize) {
    unsafe {
        let v = load4(q.add(t * 16) as *const u32);
        put4(x.q + t * 16, v);
        const ONES: u32 = 0x0101_0101;
        put_short(x.sum + t * 2, dot4(v[0], ONES, dot4(v[1], ONES, dot4(v[2], ONES, dot4(v[3], ONES, 0)))));
        put_f32(x.s + t / 2 * 4, load_f32(s.add(t / 2)));
    }
}

/// w . x for one group; g is its number in the row.
#[inline(always)]
unsafe fn dot_group<const BITS: usize>(w: Group, x: Input, g: usize) -> f32 {
    unsafe {
        let (a, b) = (get4(x.q + g * 32), get4(x.q + g * 32 + 16));
        let both = get(x.sum + g * 4);
        let (sa, sb) = (both as i16 as i32, both as i32 >> 16);
        let (mut p, mut q, mut i) = (0, 0, 0);
        while i < 4 {
            p = dot4(w.q[i], a[i], p);
            q = dot4(w.q[i + 4], b[i], q);
            i += 1;
        }
        let sum = if BITS == 6 {
            fma(w.scale[0], (p - 32 * sa) as f32, w.scale[1] * (q - 32 * sb) as f32)
        } else if BITS == IQ4 {
            w.scale[0] * (p + q) as f32
        } else {
            fma(w.scale[0], (p + q) as f32, -w.min * (sa + sb) as f32)
        };
        sum * get_f32(x.s + g * 4)
    }
}

/// 32 values of h, a warp's work, to pick p's row.
#[inline(always)]
unsafe fn store_h(v: f32, h: *mut i8, hs: *mut f32, p: usize, at: usize) {
    unsafe {
        let (q, s) = quantize(v, 127.0);
        store_byte_if(true, h.add(p * FF + at + thread() % 32), q);
        store_if(thread().is_multiple_of(32), hs.add((p * FF + at) / 32), s);
    }
}

/// A token's 8 best experts, a warp's work: `found` gets each by its rank, `weight` how much each counts.
#[inline(always)]
pub unsafe fn pick(logits: *const f32, weight: *mut f32, found: impl Fn(usize, u32)) {
    unsafe {
        let lane = thread() % 32;
        let mut v = [0f32; EXPERTS / 32];
        let mut i = 0;
        while i < EXPERTS / 32 {
            v[i] = read_shared_l2(logits.add(i * 32 + lane));
            i += 1;
        }
        let (mut most, mut sum, mut mine, mut k) = (0.0, 0.0, 0.0, 0);
        let picks = times(TOPK);
        let best = |(va, ia): (f32, u32), (vb, ib): (f32, u32)| {
            let b = vb > va;
            (if b { vb } else { va }, if b { ib } else { ia })
        };
        while k < picks {
            // two and two, then the winners: of equal ones the first stays
            let (mut tree, mut i) = ([(0.0, 0); EXPERTS / 32], 0);
            while i < EXPERTS / 32 {
                tree[i] = (v[i], (i * 32 + lane) as u32);
                i += 1;
            }
            let mut apart = 1;
            while apart < EXPERTS / 32 {
                let mut i = 0;
                while i + apart < EXPERTS / 32 {
                    tree[i] = best(tree[i], tree[i + apart]);
                    i += 2 * apart;
                }
                apart *= 2;
            }
            let (mut top, mut id) = tree[0];
            let mut o = 16;
            while o > 0 {
                let (v, i) = (value_from_lane(top, o), index_from_lane(id, o));
                let better = (v > top) | ((v == top) & (i < id));
                top = if better { v } else { top };
                id = if better { i } else { id };
                o /= 2;
            }
            // no expert where the numbers are none: long passes stop there, and do not go on with nonsense
            id = if top > f32::NEG_INFINITY { id } else { EXPERTS as u32 };
            let mut i = 0;
            while i < EXPERTS / 32 {
                v[i] = if id == (i * 32 + lane) as u32 { f32::NEG_INFINITY } else { v[i] };
                i += 1;
            }
            most = if k == 0 { top } else { most };
            let e = exp2((top - most) * core::f32::consts::LOG2_E);
            sum += e;
            mine = if lane == k { e } else { mine };
            found(k, id);
            k += 1;
        }
        store_if(lane < TOPK, weight.add(lane), mine * inverse(sum));
    }
}

/// `pick` for many tokens, 8 a block of 256 threads. ids: [tokens][TOPK]; weight: [tokens][TOPK + 1], the shared
/// expert's last. `stride`: from a token's logits to the next.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn read_pick(logits: *const f32, stride: u32, ids: *mut i32, weight: *mut f32, tokens: u32) {
    unsafe {
        let (token, lane) = (block() * 8 + thread() / 32, thread() % 32);
        if hidden(token) < tokens as usize {
            let logits = logits.add(token * stride as usize);
            pick(logits, weight.add(token * (TOPK + 1)), |k, id| store_int_if(lane == 0, ids.add(token * TOPK + k), id as i32));
            store_if(lane == 0, weight.add(token * (TOPK + 1) + TOPK), sigmoid(read(logits.add(EXPERTS))));
        }
    }
}

/// Blocks 0..33 do the router and the shared expert's gate, 8 rows each; blocks 33..97 its gate and up rows (Q8_0
/// planes), 8 of each; the last to finish picks and plans. 256 threads.
#[inline(always)]
unsafe fn route<const T: usize>(
    router: *const u32,      // bf16 [EXPERTS + 1][N], the shared expert's gate last
    shared_q: *const u32,    // [2 FF][N], gate rows first
    shared_s: *const u16,
    x: *const f32,           // [T][N]
    xq: *const i8,           // the same as int8
    xs: *const f32,
    logits: *mut f32,        // [T][EXPERTS + 1]
    weight: *mut f32,        // [T][TOPK], then the shared expert's [T]
    shared_h: *mut f32,      // [T][FF]: the shared expert's h, which gate_up rounds
    plan: *mut Plan,
    counter: *mut u32,
) {
    unsafe {
        let (t, b, sm) = (thread(), block(), shared());
        let (warp, lane) = (t / 32, t % 32);
        const ROUTER: usize = EXPERTS / 8 + 1;
        stamp(1);
        if b < ROUTER {
            bf16_rows::<T>(router, b * 8, |row| row <= EXPERTS, x, sm + 1024, |k, row, sum| store_if(true, logits.add(k * (EXPERTS + 1) + row), sum));
        } else {
            // each warp has a gate row and the same up row, for all tokens
            let row = (b - ROUTER) * 8 + warp;
            let mut w = [[[0u32; 4]; 4]; 2];
            let mut s = [[0f32; 4]; 2];
            let mut i = 0;
            while i < 8 {
                let at = (i / 4 * FF + row) * N + i % 4 * 512 + lane * 16;
                w[i / 4][i % 4] = load4(shared_q.byte_add(at));
                s[i / 4][i % 4] = load_half(shared_s.add(at / 32));
                i += 1;
            }
            stamp_after(2, w[0][0][0]);
            stamp_after(3, s[1][3].to_bits());
            let (mut k, tokens) = (0, times(T));
            while k < tokens {
                let mut v = [0f32; 2];
                let mut i = 0;
                while i < 4 {
                    let at = k * N + i * 512 + lane * 16;
                    let (q, d) = (load4(xq.add(at) as *const u32), load_f32(xs.add(at / 32)));
                    let mut half = 0;
                    while half < 2 {
                        let w = w[half][i];
                        let dot = dot4(w[0], q[0], dot4(w[1], q[1], dot4(w[2], q[2], dot4(w[3], q[3], 0))));
                        v[half] = fma(s[half][i] * d, dot as f32, v[half]);
                        half += 1;
                    }
                    i += 1;
                }
                let gate = lane_sum(v[0], 32);
                let up = lane_sum(v[1], 32);
                store_if(lane == 0, shared_h.add(k * FF + row), gate * sigmoid(gate) * up);
                k += 1;
            }
            // the picks need none of it: the last of the router's blocks makes them meanwhile
            stamp(4);
            return;
        }
        stamp(4);
        // the experts somebody wants, a bit each
        let wanted = sm + 16;
        let ids = wanted + EXPERTS / 8; // [T * TOPK]
        put_if(t < EXPERTS / 32, wanted + t % (EXPERTS / 32) * 4, 0);
        if !last_block(counter, sm, ROUTER) {
            return;
        }

        stamp(5);
        // no pick yet
        let mut i = t;
        while i < T * TOPK * WIDE {
            store_int_if(true, (&raw mut (*plan).pick).cast::<i32>().add(i), -1);
            i += threads();
        }
        // picks: a warp a token, lane l holds experts l + 32 i. The lower number wins a tie
        let mut round = 0;
        while round < T.div_ceil(8) {
            let token = round * 8 + warp;
            if token < T {
                let logits = logits.add(token * (EXPERTS + 1));
                let ids = ids + token * TOPK * 4;
                let shared_logit = read_shared_l2(logits.add(EXPERTS));
                pick(logits, weight.add(token * TOPK), |k, id| {
                    put(ids + k * 4, id);
                    put_bits_if(lane == 0, wanted + id as usize / 32 * 4, 1 << (id % 32));
                });
                store_if(lane == 0, weight.add(T * TOPK + token), sigmoid(shared_logit));
            }
            round += 1;
        }
        barrier();
        stamp(6);

        // the plan: one job for each different expert, in the experts' order: then a token adds up its picks in the same
        // order whatever else is in the pass, and the result is the same to the last bit
        if hidden(t) < T * TOPK {
            let id = get(ids + t * 4) as usize;
            let (mut job, mut jobs, mut i) = (0, 0, 0);
            while i < EXPERTS / 32 {
                let bits = get(wanted + i * 4);
                let below = if i < id / 32 { bits } else if i == id / 32 { bits & ((1 << (id % 32)) - 1) } else { 0 };
                job += below.count_ones() as usize;
                jobs += bits.count_ones();
                i += 1;
            }
            store_int_if(true, (&raw mut (*plan).expert).cast::<i32>().add(job), id as i32);
            store_int_if(true, (&raw mut (*plan).pick).cast::<i32>().add(job * WIDE + t / TOPK), t as i32);
            store_int_if(t == 0, &raw mut (*plan).jobs, jobs as i32);
        }
        stamp(7);
    }
}

/// h of every pick. An item is 32 gate rows and the same 32 up rows of a job; blocks of 256 threads share them out. The
/// first 16 T blocks (there must be so many) also round 32 values of the shared expert's.
#[inline(always)]
unsafe fn gate_up<const BITS: usize, const R: usize, const T: usize>(
    w: Weights, // [EXPERTS][2 FF][N], an expert's gate rows first
    xq: *const i8,
    xs: *const f32,
    shared_h: *const f32,
    h: *mut i8, // [T * TOPK + T][FF]: the picks, then the shared expert's
    hs: *mut f32, // [T * TOPK + T][FF / 32]
    plan: *const Plan,
) {
    const ITEMS: usize = FF / 32;
    let passes = 8 / R; // a warp has 4 gate rows and 4 up rows, and holds R at once
    const G: usize = N / 1024; // chunks of 32 groups in a row
    unsafe {
        let (t, sm) = (thread(), shared());
        let (warp, lane) = (t / 32, t % 32);
        let x = |k: usize| input_at(sm + k * input_bytes(N), N);
        let results = sm + T * input_bytes(N); // [T][64]: gate, up
        let tokens = times(T);
        let mut k = 0;
        while k < tokens {
            stage(x(k), xq.add(k * N), xs.add(k * N / 32), t % (N / 16));
            k += 1;
        }
        let items = load_u32((&raw const (*plan).jobs).cast()) as usize * ITEMS;
        if hidden(warp) == 0 && block() < T * ITEMS {
            let (token, first) = (block() / ITEMS, block() % ITEMS * 32);
            store_h(load_f32(shared_h.add(token * FF + first + lane)), h, hs, T * TOPK + token, first);
        }
        barrier();
        let mut item = block();
        while item < items {
            let (job, first) = (item / ITEMS, item % ITEMS * 32);
            let expert = load_u32((&raw const (*plan).expert).cast::<u32>().add(job)) as usize;
            let picks = picks_of::<T>(plan, job);
            let (mut some, mut k) = (0u32, 0);
            while k < T {
                some |= ((picks[k] >= 0) as u32) << k;
                k += 1;
            }
            let (mut pass, passes) = (0, times(passes));
            while pass < passes {
                // gate rows are 0 .. 32 of the item, up rows 32 .. 64
                let place = |r: usize| {
                    let i = pass * R + r;
                    i / 4 * 32 + warp * 4 + i % 4
                };
                let mut g = [[NONE; G]; R];
                let mut r = 0;
                while r < R {
                    let row = (expert * 2 + place(r) / 32) * FF + first + place(r) % 32;
                    let mut c = 0;
                    while c < G {
                        g[r][c] = load_group::<BITS>(w, row * (N / 32) + c * 32 + lane);
                        c += 1;
                    }
                    r += 1;
                }
                let mut k = 0;
                while k < tokens {
                    if some >> k & 1 != 0 {
                        let mut v = [0f32; R];
                        let mut r = 0;
                        while r < R {
                            let mut c = 0;
                            while c < G {
                                v[r] += dot_group::<BITS>(g[r][c], x(k), c * 32 + lane);
                                c += 1;
                            }
                            r += 1;
                        }
                        let (r, v) = lane_sums(v, lane, 32);
                        put_f32_if(lane.is_multiple_of(32 / R), results + (k * 64 + place(r)) * 4, v);
                    }
                    k += 1;
                }
                pass += 1;
            }
            barrier();
            let mut round = 0;
            while round < T.div_ceil(8) {
                let token = round * 8 + hidden(warp);
                if token < T {
                    let pick = load_u32((&raw const (*plan).pick).cast::<u32>().add(job * WIDE + token)) as i32;
                    if pick >= 0 {
                        let at = results + (token * 64 + lane) * 4;
                        let (gate, up) = (get_f32(at), get_f32(at + 32 * 4));
                        store_h(gate * sigmoid(gate) * up, h, hs, pick as usize, first);
                    }
                }
                round += 1;
            }
            barrier();
            item += blocks();
        }
    }
}

/// y = the weighted sum of all picks and the shared expert. A block makes DOWN_ROWS values, half a warp each: then every
/// core has one block and the same work, whatever the experts are. A lane keeps its part of a row's sum over all the experts, so the lanes are added up only once.
#[inline(always)]
unsafe fn down<const BITS: usize, const T: usize>(
    w: Weights,           // [EXPERTS][N][FF]
    shared_q: *const u32, // Q8_0 planes [N][FF]
    shared_s: *const u16,
    h: *const i8,
    hs: *const f32,
    weight: *const f32,
    plan: *const Plan,
    y: *mut f32, // [T][N]
) {
    const LANES: usize = FF / 32;
    unsafe {
        let (t, sm) = (thread(), shared());
        let l = t % LANES;
        let row = block() * DOWN_ROWS + t / LANES;
        // the last block has a few rows too many
        let live = row < N;
        let row = if live { row } else { 0 };
        let x = |p: usize| input_at(sm + p * input_bytes(FF), FF);
        let weights = sm + (T * TOPK + T) * input_bytes(FF);
        let mut i = t;
        while i < (T * TOPK + T) * FF / 16 {
            let p = i / (FF / 16);
            stage(x(p), h.add(p * FF), hs.add(p * FF / 32), i % (FF / 16));
            i += threads();
        }
        if hidden(t) < T * TOPK + T {
            put_f32(weights + t * 4, load_f32(weight.add(t)));
        }
        let jobs = load_u32((&raw const (*plan).jobs).cast()) as usize;
        // the shared expert's row is int8, twice as long: two pieces a lane
        let mut q = [[0u32; 4]; 2];
        let mut s = [0f32; 2];
        let mut i = 0;
        while i < 2 {
            let at = row * FF + l * 32 + i * 16;
            q[i] = load4(shared_q.byte_add(at));
            s[i] = load_half(shared_s.add(at / 32));
            i += 1;
        }
        barrier();

        let mut sum = [0f32; T];
        let mut job = 0;
        // the next expert's weights are on their way while this one's are used
        let fetch = |job: usize| {
            let expert = load_u32((&raw const (*plan).expert).cast::<u32>().add(if job < jobs { job } else { 0 })) as usize;
            (load_packed::<BITS>(w, (expert * N + row) * LANES + l), picks_of::<T>(plan, if job < jobs { job } else { 0 }))
        };
        let mut next = fetch(0);
        while job < jobs {
            let (g, picks) = (unpack::<BITS>(next.0), next.1);
            next = fetch(job + 1);
            let mut k = 0;
            while k < T {
                if picks[k] >= 0 {
                    let p = picks[k] as usize;
                    sum[k] = fma(get_f32(weights + p * 4), dot_group::<BITS>(g, x(p), l), sum[k]);
                }
                k += 1;
            }
            job += 1;
        }
        let mut k = 0;
        while k < T {
            let p = T * TOPK + k;
            let mut i = 0;
            while i < 2 {
                let v = get4(x(p).q + l * 32 + i * 16);
                let dot = dot4(q[i][0], v[0], dot4(q[i][1], v[1], dot4(q[i][2], v[2], dot4(q[i][3], v[3], 0))));
                sum[k] = fma(get_f32(weights + p * 4) * s[i] * get_f32(x(p).s + l * 4), dot as f32, sum[k]);
                i += 1;
            }
            store_if(live && l == 0, y.add(k * N + row), lane_sum(sum[k], LANES));
            k += 1;
        }
    }
}

macro_rules! kernels {
    ($($t:literal: $route:ident $gu4:ident $gu5:ident $gu6:ident $gu14:ident $down4:ident $down5:ident $down6:ident;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $route(
            router: *const u32, shared_q: *const u32, shared_s: *const u16, x: *const f32, xq: *const i8, xs: *const f32,
            logits: *mut f32, weight: *mut f32, shared_h: *mut f32, plan: *mut i32, counter: *mut u32,
        ) {
            unsafe { route::<$t>(router, shared_q, shared_s, x, xq, xs, logits, weight, shared_h, plan.cast(), counter) }
        }
        kernels!(gate_up $gu4, 4, $t);
        kernels!(gate_up $gu5, 5, $t);
        kernels!(gate_up $gu6, 6, $t);
        kernels!(gate_up $gu14, IQ4, $t);
        kernels!(down $down4, 4, $t);
        kernels!(down $down5, 5, $t);
        kernels!(down $down6, 6, $t);
    )*};
    (gate_up $name:ident, $bits:expr, $t:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            low: *const u32, high: *const u32, scale: *const u16, top: *const u32,
            xq: *const i8, xs: *const f32, shared_h: *const f32, h: *mut i8, hs: *mut f32, plan: *const i32,
        ) {
            unsafe { gate_up::<{ $bits }, ROWS, $t>(Weights { low, high, scale, top }, xq, xs, shared_h, h, hs, plan.cast()) }
        }
    };
    (down $name:ident, $bits:literal, $t:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            low: *const u32, high: *const u32, scale: *const u16, top: *const u32, shared_q: *const u32, shared_s: *const u16,
            h: *const i8, hs: *const f32, weight: *const f32, plan: *const i32, y: *mut f32,
        ) {
            unsafe { down::<$bits, $t>(Weights { low, high, scale, top }, shared_q, shared_s, h, hs, weight, plan.cast(), y) }
        }
    };
}
#[cfg(not(feature = "flash"))]
kernels! {
    1: route_1 gate_up_4_1 gate_up_5_1 gate_up_6_1 gate_up_14_1 down_4_1 down_5_1 down_6_1;
    2: route_2 gate_up_4_2 gate_up_5_2 gate_up_6_2 gate_up_14_2 down_4_2 down_5_2 down_6_2;
    3: route_3 gate_up_4_3 gate_up_5_3 gate_up_6_3 gate_up_14_3 down_4_3 down_5_3 down_6_3;
    4: route_4 gate_up_4_4 gate_up_5_4 gate_up_6_4 gate_up_14_4 down_4_4 down_5_4 down_6_4;
    5: route_5 gate_up_4_5 gate_up_5_5 gate_up_6_5 gate_up_14_5 down_4_5 down_5_5 down_6_5;
    6: route_6 gate_up_4_6 gate_up_5_6 gate_up_6_6 gate_up_14_6 down_4_6 down_5_6 down_6_6;
    7: route_7 gate_up_4_7 gate_up_5_7 gate_up_6_7 gate_up_14_7 down_4_7 down_5_7 down_6_7;
    8: route_8 gate_up_4_8 gate_up_5_8 gate_up_6_8 gate_up_14_8 down_4_8 down_5_8 down_6_8;
    9: route_9 gate_up_4_9 gate_up_5_9 gate_up_6_9 gate_up_14_9 down_4_9 down_5_9 down_6_9;
    10: route_10 gate_up_4_10 gate_up_5_10 gate_up_6_10 gate_up_14_10 down_4_10 down_5_10 down_6_10;
    11: route_11 gate_up_4_11 gate_up_5_11 gate_up_6_11 gate_up_14_11 down_4_11 down_5_11 down_6_11;
    12: route_12 gate_up_4_12 gate_up_5_12 gate_up_6_12 gate_up_14_12 down_4_12 down_5_12 down_6_12;
    13: route_13 gate_up_4_13 gate_up_5_13 gate_up_6_13 gate_up_14_13 down_4_13 down_5_13 down_6_13;
    14: route_14 gate_up_4_14 gate_up_5_14 gate_up_6_14 gate_up_14_14 down_4_14 down_5_14 down_6_14;
    15: route_15 gate_up_4_15 gate_up_5_15 gate_up_6_15 gate_up_14_15 down_4_15 down_5_15 down_6_15;
    16: route_16 gate_up_4_16 gate_up_5_16 gate_up_6_16 gate_up_14_16 down_4_16 down_5_16 down_6_16;
}
