//! The mixture of experts in three launches: `route` picks 8 of 256 experts for each token and lists them, `gate_up`
//! makes h = silu(gate x) * (up x) for every pick, `down` makes the output, the weighted sum of all picks and the shared
//! expert.
//!
//! Q4_K, Q5_K and Q6_K weights share one layout, made in src/pack.rs without changing a value. 32 values of a row are a
//! group, and a lane takes a whole one:
//!   low    16 bytes: byte i has the low 4 bits of value i, and above them those of value i + 16
//!   high   the bits above: 1 (Q5) or 2 (Q6) a value, so that a shift and a mask give those of 4 values as 4 bytes
//!   scale  2 bytes: Q4 and Q5 the group's scale and min, Q6 a scale for each half
//!   top    4 bytes for 8 groups: the f16 scale of the scales, and that of the mins

use crate::dense::{bf16_row, load_bf16_row};
use crate::volta::*;

const N: usize = 2048;
const FF: usize = 512;
const EXPERTS: usize = 256;
const TOPK: usize = 8;
const MAXT: usize = 8;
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
struct Plan {
    jobs: i32,
    expert: [i32; MAXT * TOPK],
    /// [job][token]: which pick of that token it is, as token * TOPK + pick, or -1
    pick: [[i32; MAXT]; MAXT * TOPK],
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

#[inline(always)]
unsafe fn load_group<const BITS: usize>(w: Weights, g: usize) -> Group {
    unsafe {
        let low = load4(w.low.add(g * 4));
        let high = match BITS {
            5 => [load_u32(w.high.add(g)), 0],
            6 => load2(w.high.add(g * 2)),
            _ => [0; 2],
        };
        let mut q = [0; 8];
        let mut i = 0;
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
        let (s, top) = (load_u16(w.scale.add(g)), load_u32(w.top.add(g / 8)));
        let (a, b) = (s & 255, s >> 8);
        if BITS == 6 {
            let d = half(top);
            Group { q, scale: [d * a as i8 as f32, d * b as i8 as f32], min: 0.0 }
        } else {
            let d = half(top) * a as f32;
            Group { q, scale: [d, d], min: half(top >> 16) * b as f32 }
        }
    }
}

/// An int8 input vector in shared memory: bytes, a scale for each 32, the sum of each 16.
#[derive(Clone, Copy)]
struct Input {
    q: usize,
    s: usize,
    sum: usize,
}
/// Bytes of shared memory for a vector of `width`.
const fn input_bytes(width: usize) -> usize {
    width + width / 8 + width / 4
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
        put(x.sum + t * 4, dot4(v[0], ONES, dot4(v[1], ONES, dot4(v[2], ONES, dot4(v[3], ONES, 0)))) as u32);
        put_f32(x.s + t / 2 * 4, load_f32(s.add(t / 2)));
    }
}

/// w . x for one group; g is its number in the row.
#[inline(always)]
unsafe fn dot_group<const BITS: usize>(w: Group, x: Input, g: usize) -> f32 {
    unsafe {
        let (a, b) = (get4(x.q + g * 32), get4(x.q + g * 32 + 16));
        let (sa, sb) = (get(x.sum + g * 8) as i32, get(x.sum + g * 8 + 4) as i32);
        let (mut p, mut q, mut i) = (0, 0, 0);
        while i < 4 {
            p = dot4(w.q[i], a[i], p);
            q = dot4(w.q[i + 4], b[i], q);
            i += 1;
        }
        let sum = if BITS == 6 {
            fma(w.scale[0], (p - 32 * sa) as f32, w.scale[1] * (q - 32 * sb) as f32)
        } else {
            fma(w.scale[0], (p + q) as f32, -w.min * (sa + sb) as f32)
        };
        sum * get_f32(x.s + g * 4)
    }
}

/// 32 values of h from gate and up results, a warp's work, to pick p's row.
#[inline(always)]
unsafe fn store_h(gate: f32, up: f32, h: *mut i8, hs: *mut f32, p: usize, at: usize) {
    unsafe {
        let (q, s) = quantize(gate * sigmoid(gate) * up, 127.0);
        store_byte_if(true, h.add(p * FF + at + thread() % 32), q);
        store_if(thread().is_multiple_of(32), hs.add((p * FF + at) / 32), s);
    }
}

/// A token's 8 best experts, a warp's work: `found` gets each by its rank, `weight` how much each counts.
#[inline(always)]
unsafe fn pick(logits: *const f32, weight: *mut f32, found: impl Fn(usize, u32)) {
    unsafe {
        let lane = thread() % 32;
        let mut v = [0f32; EXPERTS / 32];
        let mut i = 0;
        while i < EXPERTS / 32 {
            v[i] = read_shared_l2(logits.add(i * 32 + lane));
            i += 1;
        }
        let (mut taken, mut most, mut sum, mut mine, mut k) = (0u32, 0.0, 0.0, 0.0, 0);
        let picks = times(TOPK);
        while k < picks {
            let (mut top, mut id, mut i) = (f32::NEG_INFINITY, EXPERTS as u32, 0);
            while i < EXPERTS / 32 {
                let better = taken >> i & 1 == 0 && v[i] > top;
                top = if better { v[i] } else { top };
                id = if better { (i * 32 + lane) as u32 } else { id };
                i += 1;
            }
            let mut o = 16;
            while o > 0 {
                let (v, i) = (value_from_lane(top, o), index_from_lane(id, o));
                let better = v > top || v == top && i < id;
                top = if better { v } else { top };
                id = if better { i } else { id };
                o /= 2;
            }
            taken |= if id as usize % 32 == lane { 1 << (id / 32) } else { 0 };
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

/// Blocks 0..33 do the router and the shared expert's gate, 8 rows each; blocks 33..49 its gate and up rows (Q8_0
/// planes), 32 of each; the last to finish picks and plans. 256 threads.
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
    h: *mut i8,              // [T * TOPK + T][FF]: the picks, then the shared expert's
    hs: *mut f32,            // [T * TOPK + T][FF / 32]
    plan: *mut Plan,
    counter: *mut u32,
) {
    unsafe {
        let (t, b, sm) = (thread(), block(), shared());
        let (warp, lane) = (t / 32, t % 32);
        const ROUTER: usize = EXPERTS / 8 + 1;
        if b < ROUTER {
            let row = b * 8 + warp;
            let live = row <= EXPERTS;
            let from = if live { row } else { EXPERTS };
            let w = load_bf16_row(router, from, lane);
            let (mut k, tokens) = (0, times(T));
            while k < tokens {
                store_if(live && lane == 0, logits.add(k * (EXPERTS + 1) + row), lane_sum(bf16_row(w, x.add(k * N), lane), 32));
                k += 1;
            }
        } else {
            // each warp has 4 gate rows and the same 4 up rows
            let first = (b - ROUTER) * 32;
            let results = sm + 16; // [2][32]
            let mut w = [[[0u32; 4]; 4]; 2];
            let mut s = [[0f32; 4]; 2];
            let row = |r: usize, half: usize| half * FF + first + warp * 4 + r;
            let (mut k, tokens) = (0, times(T));
            while k < tokens {
                let mut half = 0;
                while half < 2 {
                    let mut pass = 0;
                    let mut v = [0f32; 4];
                    while pass < 4 {
                        let mut r = 0;
                        while r < 4 {
                            let at = row(r, half) * N + pass * 512 + lane * 16;
                            w[half][r] = load4(shared_q.byte_add(at));
                            s[half][r] = load_half(shared_s.add(at / 32));
                            r += 1;
                        }
                        let at = k * N + pass * 512 + lane * 16;
                        let (q, d) = (load4(xq.add(at) as *const u32), load_f32(xs.add(at / 32)));
                        let mut r = 0;
                        while r < 4 {
                            let w = w[half][r];
                            let dot = dot4(w[0], q[0], dot4(w[1], q[1], dot4(w[2], q[2], dot4(w[3], q[3], 0))));
                            v[r] = fma(s[half][r] * d, dot as f32, v[r]);
                            r += 1;
                        }
                        pass += 1;
                    }
                    let (r, v) = lane_sums(v, lane, 32);
                    put_f32_if(lane.is_multiple_of(8), results + (half * 32 + warp * 4 + r) * 4, v);
                    half += 1;
                }
                barrier();
                if hidden(warp) == 0 {
                    let (g, u) = (get_f32(results + lane * 4), get_f32(results + (32 + lane) * 4));
                    store_h(g, u, h, hs, T * TOPK + k, first);
                }
                barrier();
                k += 1;
            }
        }
        if !last_block(counter, sm) {
            return;
        }

        // picks: a warp a token, lane l holds experts l + 32 i. The lower number wins a tie
        let ids = sm + 16; // [T * TOPK]
        if hidden(warp) < T {
            let first_weight = weight;
            let (ids, weight) = (ids + warp * TOPK * 4, weight.add(warp * TOPK));
            pick(logits.add(warp * (EXPERTS + 1)), weight, |k, id| put(ids + k * 4, id));
            let gate = read_shared_l2(logits.add(warp * (EXPERTS + 1) + EXPERTS));
            store_if(lane == 0, first_weight.add(T * TOPK + warp), sigmoid(gate));
        }
        barrier();

        // the plan: one job for each different expert
        let first = ids + T * TOPK * 4; // [T * TOPK]: the first pick of the same expert
        if hidden(t) < T * TOPK {
            let id = get(ids + t * 4);
            let (mut f, mut i) = (t, times(T * TOPK));
            while i > 0 {
                i -= 1;
                f = if get(ids + i * 4) == id { i } else { f };
            }
            put(first + t * 4, f as u32);
        }
        // no pick yet
        let mut i = t;
        while i < T * TOPK * MAXT {
            store_int_if(true, (&raw mut (*plan).pick).cast::<i32>().add(i), -1);
            i += threads();
        }
        barrier();
        if hidden(t) < T * TOPK {
            // jobs are in the experts' order: then a token adds up its picks in the same order whatever else is in the
            // pass, and the result is the same to the last bit
            let (f, id) = (get(first + t * 4) as usize, get(ids + t * 4));
            let (mut job, mut jobs, mut i, picks) = (0, 0, 0, times(T * TOPK));
            while i < picks {
                let new = (get(first + i * 4) as usize == i) as usize;
                job += if get(ids + i * 4) < id { new } else { 0 };
                jobs += new;
                i += 1;
            }
            store_int_if(f == t, (&raw mut (*plan).expert).cast::<i32>().add(job), id as i32);
            store_int_if(true, (&raw mut (*plan).pick).cast::<i32>().add(job * MAXT + t / TOPK), t as i32);
            store_int_if(t == 0, &raw mut (*plan).jobs, jobs as i32);
        }
    }
}

/// h of every pick. An item is 32 gate rows and the same 32 up rows of a job; blocks of 256 threads share them out.
#[inline(always)]
unsafe fn gate_up<const BITS: usize, const R: usize, const T: usize>(
    w: Weights, // [EXPERTS][2 FF][N], an expert's gate rows first
    xq: *const i8,
    xs: *const f32,
    h: *mut i8,
    hs: *mut f32,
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
        barrier();
        let mut item = block();
        while item < items {
            let (job, first) = (item / ITEMS, item % ITEMS * 32);
            let expert = load_u32((&raw const (*plan).expert).cast::<u32>().add(job)) as usize;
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
                    if load_u32((&raw const (*plan).pick).cast::<u32>().add(job * MAXT + k)) as i32 >= 0 {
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
            if hidden(warp) < T {
                let pick = load_u32((&raw const (*plan).pick).cast::<u32>().add(job * MAXT + warp)) as i32;
                if pick >= 0 {
                    let at = results + (warp * 64 + lane) * 4;
                    store_h(get_f32(at), get_f32(at + 32 * 4), h, hs, pick as usize, first);
                }
            }
            barrier();
            item += blocks();
        }
    }
}

/// y = the weighted sum of all picks and the shared expert. 128 blocks of 256 threads make 16 values each: half a warp a
/// row. A lane keeps its part of a row's sum over all the experts, so the lanes are added up only once.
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
        let row = block() * 16 + t / LANES;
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
        while job < jobs {
            let expert = load_u32((&raw const (*plan).expert).cast::<u32>().add(job)) as usize;
            let g = load_group::<BITS>(w, (expert * N + row) * LANES + l);
            let mut k = 0;
            while k < T {
                let pick = load_u32((&raw const (*plan).pick).cast::<u32>().add(job * MAXT + k)) as i32;
                if pick >= 0 {
                    let p = pick as usize;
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
            store_if(l == 0, y.add(k * N + row), lane_sum(sum[k], LANES));
            k += 1;
        }
    }
}

macro_rules! kernels {
    ($($t:literal: $route:ident $gu4:ident $gu5:ident $down5:ident $down6:ident;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $route(
            router: *const u32, shared_q: *const u32, shared_s: *const u16, x: *const f32, xq: *const i8, xs: *const f32,
            logits: *mut f32, weight: *mut f32, h: *mut i8, hs: *mut f32, plan: *mut i32, counter: *mut u32,
        ) {
            unsafe { route::<$t>(router, shared_q, shared_s, x, xq, xs, logits, weight, h, hs, plan.cast(), counter) }
        }
        kernels!(gate_up $gu4, 4, $t);
        kernels!(gate_up $gu5, 5, $t);
        kernels!(down $down5, 5, $t);
        kernels!(down $down6, 6, $t);
    )*};
    (gate_up $name:ident, $bits:literal, $t:literal) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            low: *const u32, high: *const u32, scale: *const u16, top: *const u32,
            xq: *const i8, xs: *const f32, h: *mut i8, hs: *mut f32, plan: *const i32,
        ) {
            unsafe { gate_up::<$bits, ROWS, $t>(Weights { low, high, scale, top }, xq, xs, h, hs, plan.cast()) }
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
kernels! {
    1: route_1 gate_up_4_1 gate_up_5_1 down_5_1 down_6_1;
    2: route_2 gate_up_4_2 gate_up_5_2 down_5_2 down_6_2;
    3: route_3 gate_up_4_3 gate_up_5_3 down_5_3 down_6_3;
    4: route_4 gate_up_4_4 gate_up_5_4 down_5_4 down_6_4;
    5: route_5 gate_up_4_5 gate_up_5_5 down_5_5 down_6_5;
    6: route_6 gate_up_4_6 gate_up_5_6 down_5_6 down_6_6;
    7: route_7 gate_up_4_7 gate_up_5_7 down_5_7 down_6_7;
    8: route_8 gate_up_4_8 gate_up_5_8 down_5_8 down_6_8;
}
