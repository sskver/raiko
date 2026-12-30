//! DSpine 2, step by step in f32, as src/dspine.rs has it on the CPU: right first, fast later. What is said of the steps
//! there is not said again here. ROWS rows, one for each token it drafts.

use crate::recurrent::keep_factor;
use crate::shape::{D, DRAFT_GROUP as GROUP, DRAFT_GROUPS as GROUPS, HC, HD, HS, LOG, N, NKH, NKV, NQH, NROT, NVH, SPINE_CORE as CORE, SPINE_PICKS as PICKS, SPINE_ROWS as ROWS, spine_head};
use crate::volta::*;

const _: () = assert!(D == HC * N);

#[inline(always)]
fn wide(v: u32) -> [f32; 2] {
    // two bf16
    [f32::from_bits(v << 16), f32::from_bits(v & 0xffff_0000)]
}
/// A value of each warp to shared memory at `at` (32 bytes), and what `join` makes of all of them. Has two barriers.
#[inline(always)]
unsafe fn whole_block(at: usize, v: f32, join: impl Fn(f32, f32) -> f32) -> f32 {
    unsafe {
        barrier();
        put_f32_if(thread().is_multiple_of(32), at + thread() / 32 * 4, v);
        barrier();
        let (mut all, mut i) = (get_f32(at), 1);
        while i < threads() / 32 {
            all = join(all, get_f32(at + i * 4));
            i += 1;
        }
        all
    }
}

/// y = gain (W x) for T rows, W bf16 [rows][width], width a multiple of 128. Without `gain`: 1. Grid rows / 8, block 256.
#[inline(always)]
unsafe fn dense<const T: usize>(w: *const u32, gain: *const f32, x: *const f32, y: *mut f32, width: u32, rows: u32) {
    unsafe {
        let (row, lane, width, rows) = (block() * 8 + thread() / 32, thread() % 32, width as usize, rows as usize);
        let live = row < rows;
        let w = w.byte_add(if live { row } else { 0 } * width * 2);
        let mut sum = [0f32; T];
        let mut i = lane * 4;
        while i < width {
            let [a, b] = load2(w.byte_add(i * 2));
            let ([a, b], [c, d]) = (wide(a), wide(b));
            let mut k = 0;
            while k < T {
                let v = load4(x.add(k * width + i) as *const u32).map(f32::from_bits);
                sum[k] = fma(a, v[0], fma(b, v[1], fma(c, v[2], fma(d, v[3], sum[k]))));
                k += 1;
            }
            i += 128;
        }
        let gain = if gain.is_null() || !live { 1.0 } else { load_f32(gain.add(row)) };
        let mut k = 0;
        while k < T {
            let v = lane_sum(sum[k], 32);
            store_if(live && lane == 0, y.add(k * rows + row), v * gain);
            k += 1;
        }
    }
}
macro_rules! dense {
    ($($name:ident: $t:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(w: *const u32, gain: *const f32, x: *const f32, y: *mut f32, width: u32, rows: u32) {
            unsafe { dense::<$t>(w, gain, x, y, width, rows) }
        }
    )*};
}
dense! {
    spine_dense_1: 1;
    spine_dense_5: 5;
    spine_dense_6: 6;
    spine_dense_7: 7;
    spine_dense_10: 10;
}

/// The RMS norm of rows of N. `step`: from a row's weights to the next's. Grid rows, block 256, 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_norm(x: *const f32, gamma: *const f32, y: *mut f32, step: u32) {
    unsafe {
        let (t, row) = (thread(), block());
        let mut v = [0f32; N / 256];
        let (mut sum, mut i) = (0.0, 0);
        while i < N / 256 {
            v[i] = load_f32(x.add(row * N + i * 256 + t));
            sum = fma(v[i], v[i], sum);
            i += 1;
        }
        let r = inverse_sqrt(fma(whole_block(shared(), lane_sum(sum, 32), |a, b| a + b), 1.0 / N as f32, 1e-6));
        let mut i = 0;
        while i < N / 256 {
            let c = i * 256 + t;
            store_if(true, y.add(row * N + c), v[i] * r * load_f32(gamma.add(row * step as usize + c)));
            i += 1;
        }
    }
}

/// The two-tap convolution of dflash.rs, added to `rest` if there is one. Grid ROWS * 8, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_conv(x: *const f32, dynamic: *const f32, base: *const f32, rest: *const f32, y: *mut f32) {
    unsafe {
        let at = block() * 256 + thread();
        let (row, c) = (at / N, at % N);
        let d = dynamic.add(row * 4 * GROUPS + c / GROUP);
        let now = load_f32(x.add(at)) * (load_f32(base.add(c)) + load_f32(d));
        let before = load_f32(x.add(if row > 0 { at - N } else { at })) * (load_f32(base.add(N + c)) + load_f32(d.add(GROUPS)));
        let v = now + if row > 0 { before } else { 0.0 };
        store_if(true, y.add(at), if rest.is_null() { v } else { v + load_f32(rest.add(at)) });
    }
}

/// y = silu(gate) up, or without `up` silu(gate). Grid n / 256, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_gate(gate: *const f32, up: *const f32, y: *mut f32) {
    unsafe {
        let at = block() * 256 + thread();
        let v = silu(load_f32(gate.add(at)));
        store_if(true, y.add(at), if up.is_null() { v } else { v * load_f32(up.add(at)) });
    }
}
/// y += by x, x again from its start after `every` values. Grid n / 256, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_add(x: *const f32, y: *mut f32, every: u32, by: f32) {
    unsafe {
        let at = block() * 256 + thread();
        core::hint::assert_unchecked(every > 0);
        store_if(true, y.add(at), fma(by, load_f32(x.add(at % every as usize)), read(y.add(at))));
    }
}

/// The rows after the first: size (slot + low up). Grid (ROWS - 1) * 8, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_slots(low: *const f32, up: *const u16, slot: *const f32, y: *mut f32, size: f32) {
    unsafe {
        let at = block() * 256 + thread();
        let (row, c) = (at / N, at % N);
        let (mut sum, mut r) = (0.0, 0);
        while r < 512 {
            let u = f32::from_bits(load_u16(up.add((row * 512 + r) * N + c)) << 16);
            sum = fma(load_f32(low.add(row * 512 + r)), u, sum);
            r += 1;
        }
        store_if(true, y.add(at), size * (load_f32(slot.add(at)) + sum));
    }
}
/// For each layer: base + its shares of the six inputs. Grid 5 * 8, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_context(base: *const f32, six: *const f32, share: *const f32, y: *mut f32) {
    unsafe {
        let at = block() * 256 + thread();
        let (layer, c) = (at / N, at % N);
        let (mut sum, mut i) = (load_f32(base.add(c)), 0);
        while i < 6 {
            sum = fma(load_f32(share.add(layer * 6 + i)), load_f32(six.add(i * N + c)), sum);
            i += 1;
        }
        store_if(true, y.add(at), sum);
    }
}

/// Queries or keys, `heads` a row and `step` values apart: normed by 1 + gamma, turned by the row's position, and scaled
/// by 1 + scale if there is one. rope: [ROWS][cosines, sines]. Grid ROWS * heads, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_turn(
    x: *const f32, gamma: *const f32, scale: *const f32, rope: *const f32, y: *mut f32, heads: u32, step: u32,
) {
    unsafe {
        core::hint::assert_unchecked(heads > 0);
        let (t, at, sm) = (thread(), block(), shared());
        let (row, head) = (at / heads as usize, at % heads as usize);
        let v = load_f32(x.add(at * step as usize + t));
        let r = inverse_sqrt(fma(whole_block(sm, lane_sum(v * v, 32), |a, b| a + b), 1.0 / HD as f32, 1e-6));
        let v = v * r * (1.0 + load_f32(gamma.add(t)));
        put_f32(sm + 32 + t * 4, v);
        barrier();
        const PAIRS: usize = NROT / 2;
        let pair = t % PAIRS;
        let (a, b) = (get_f32(sm + 32 + pair * 4), get_f32(sm + 32 + (pair + PAIRS) * 4));
        let (cos, sin) = (load_f32(rope.add(row * NROT + pair)), load_f32(rope.add(row * NROT + PAIRS + pair)));
        let turned = if t < PAIRS { a * cos - b * sin } else { b * cos + a * sin };
        let v = if t < NROT { turned } else { v };
        store_if(true, y.add(at * HD + t), if scale.is_null() { v } else { v * (1.0 + load_f32(scale.add(head * HD + t))) });
    }
}

/// One head of one row: the model's cells in `list`, the rows up to this one, and nothing. raw: [ROWS][NQH][query, gate].
/// Grid ROWS * NQH, block 256, 4 * (cells + ROWS) + 9,248 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_attend(
    q: *const f32, raw: *const f32, k: *const f32, v: *const f32, // of the rows: [ROWS][heads][HD]
    keys: *const u16, values: *const u16, // f16 [context][NKV][HD]
    list: *const u32, cells: u32, sinks: *const f32, y: *mut f32,
) {
    unsafe {
        let (t, sm, cells) = (thread(), shared(), cells as usize);
        let (warp, lane) = (t / 32, t % 32);
        let (row, head) = (block() / NQH, block() % NQH);
        let kv = head / (NQH / NKV);
        let (small, parts) = (sm, sm + 32); // parts [8][HD]
        let scores = parts + 8 * HD * 4;
        let all = cells + row + 1;
        let q = [0, 4].map(|i| load4(q.add((row * NQH + head) * HD + lane * 8 + i) as *const u32).map(f32::from_bits));
        // 8 values of a cell for a lane
        let cell = |c: usize, old: *const u16, new: *const f32| {
            let mine = c >= cells;
            let from = load_u32(list.add(if mine { 0 } else { c })) as usize;
            let a = load4(old.add((from * NKV + kv) * HD + lane * 8) as *const u32);
            let new = new.add((if mine { c - cells } else { 0 } * NKV + kv) * HD + lane * 8);
            let b = [load4(new as *const u32).map(f32::from_bits), load4(new.add(4) as *const u32).map(f32::from_bits)];
            let mut v = [0f32; 8];
            let mut i = 0;
            while i < 8 {
                v[i] = if mine { b[i / 4][i % 4] } else { half(a[i / 2] >> (i % 2 * 16)) };
                i += 1;
            }
            v
        };
        let sink = load_f32(sinks.add(head));
        let (mut most, mut c) = (sink, warp);
        while c < all {
            let k = cell(c, keys, k);
            let (mut s, mut i) = (0.0, 0);
            while i < 8 {
                s = fma(q[i / 4][i % 4], k[i], s);
                i += 1;
            }
            let s = lane_sum(s, 32) * (1.0 / 16.0);
            put_f32_if(lane == 0, scores + c * 4, s);
            most = larger(most, s);
            c += 8;
        }
        let most = whole_block(small, most, larger);
        let mut o = [0f32; 8];
        let (mut sum, mut c) = (0.0, warp);
        while c < all {
            let p = exp(get_f32(scores + c * 4) - most);
            sum += p;
            let v = cell(c, values, v);
            let mut i = 0;
            while i < 8 {
                o[i] = fma(p, v[i], o[i]);
                i += 1;
            }
            c += 8;
        }
        let at = parts + (warp * HD + lane * 8) * 4;
        put4(at, [o[0], o[1], o[2], o[3]].map(f32::to_bits));
        put4(at + 16, [o[4], o[5], o[6], o[7]].map(f32::to_bits));
        let sum = whole_block(small, sum, |a, b| a + b) + exp(sink - most);
        let (mut o, mut i) = (0.0, 0);
        while i < 8 {
            o += get_f32(parts + (i * HD + t) * 4);
            i += 1;
        }
        let at = (row * NQH + head) * HD + t;
        let gate = sigmoid(load_f32(raw.add((row * NQH + head) * 2 * HD + HD + t)));
        store_if(true, y.add(at), o * inverse(sum) * gate);
    }
}

/// One value head of the recurrent layer over all rows. q and kv have the three tokens before the rows in front. Without
/// `kv` the state stays as it is. `log`: what the state has yet to learn of the last `kept` tokens, as recurrent.rs left it.
/// Grid NVH, block 256, 76,928 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_recurrent(
    q: *const f32, conv_q: *const f32, kv: *const f32, conv_kv: *const f32, // [3 + ROWS][heads][HS] and [heads][HS][4]
    z: *const f32, beta: *const f32, alpha: *const f32, a_log: *const f32, dt: *const f32, norm: *const f32,
    state: *const f32, log: *const f32, kept: u32, y: *mut f32,
) {
    unsafe {
        let (t, h, sm) = (thread(), block(), shared());
        let goes_on = !kv.is_null();
        let (small, s) = (sm, sm + 32); // the state: [HS columns][HS]
        let rows = s + HS * HS * 4; // q, k, v: [ROWS][3][HS]
        let out = rows + ROWS * 3 * HS * 4; // [HS]
        // 64 of a column's values for each of two threads
        let (column, part) = (t / 2, t % 2);
        let mine = s + (column * HS + part * 64) * 4;
        // the model has the heads in another order
        let model = spine_head(h);
        let mut i = 0;
        while i < 64 {
            let mut v = load4(state.add((model * HS + column) * HS + part * 64 + i) as *const u32).map(f32::from_bits);
            let mut n = 0;
            while n < kept as usize {
                let log = log.add((n * NVH + model) * LOG);
                let (delta, keep) = (load_f32(log.add(HS + column)), load_f32(log.add(2 * HS)));
                let key = load4(log.add(part * 64 + i) as *const u32).map(f32::from_bits);
                let mut j = 0;
                while j < 4 {
                    v[j] = fma(key[j], delta, v[j] * keep);
                    j += 1;
                }
                n += 1;
            }
            put4(mine + i * 4, v.map(f32::to_bits));
            i += 4;
        }
        let mut e = t;
        while e < ROWS * 3 * HS {
            let (row, which, c) = (e / (3 * HS), e / HS % 3, e % HS);
            let (x, conv, width, channel) = match which {
                0 => (q, conv_q, NKH * HS, h / 2 * HS + c),
                1 => (kv, conv_kv, (NKH + NVH) * HS, h / 2 * HS + c),
                _ => (kv, conv_kv, (NKH + NVH) * HS, (NKH + h) * HS + c),
            };
            let live = which == 0 || goes_on;
            let (x, conv) = if live { (x, conv) } else { (q, conv_q) };
            let channel = if live { channel } else { 0 };
            let (mut sum, mut j) = (0.0, 0);
            while j < 4 {
                sum = fma(load_f32(conv.add(channel * 4 + j)), load_f32(x.add((row + j) * width + channel)), sum);
                j += 1;
            }
            put_f32(rows + e * 4, silu(sum));
            e += 256;
        }
        barrier();
        let mut row = 0;
        let count = times(ROWS);
        while row < count {
            let at = |which: usize, c: usize| rows + ((row * 3 + which) * HS + c) * 4;
            // both vectors have length 1
            let v = get_f32(at(t / HS, t % HS));
            let square = lane_sum(v * v, 32);
            barrier();
            put_f32_if(t.is_multiple_of(32), small + t / 32 * 4, square);
            barrier();
            let four = |i: usize| get_f32(small + i * 16) + get_f32(small + i * 16 + 4) + get_f32(small + i * 16 + 8) + get_f32(small + i * 16 + 12);
            let (rq, rk) = (inverse_sqrt(four(0) + 1e-6), inverse_sqrt(four(1) + 1e-6));
            if goes_on {
                let beta = sigmoid(load_f32(beta.add(row * NVH + h)));
                let keep = keep_factor(load_f32(alpha.add(row * NVH + h)) + load_f32(dt.add(h)), -exp(load_f32(a_log.add(h))));
                let (mut old, mut i) = (0.0, 0);
                while i < 64 {
                    let (s, k) = (get4_f32(mine + i * 4), get4_f32(at(1, part * 64 + i)));
                    old = fma(s[0], k[0], fma(s[1], k[1], fma(s[2], k[2], fma(s[3], k[3], old))));
                    i += 4;
                }
                let delta = beta * (get_f32(at(2, column)) - keep * rk * lane_sum(old, 2)) * rk;
                let mut i = 0;
                while i < 64 {
                    let (s, k) = (get4_f32(mine + i * 4), get4_f32(at(1, part * 64 + i)));
                    let new = [0, 1, 2, 3].map(|j| fma(k[j], delta, s[j] * keep).to_bits());
                    put4(mine + i * 4, new);
                    i += 4;
                }
            }
            let (mut o, mut i) = (0.0, 0);
            while i < 64 {
                let (s, q) = (get4_f32(mine + i * 4), get4_f32(at(0, part * 64 + i)));
                o = fma(s[0], q[0], fma(s[1], q[1], fma(s[2], q[2], fma(s[3], q[3], o))));
                i += 4;
            }
            const ROOT: f32 = 0.088_388_35; // 1 / sqrt(HS)
            let o = lane_sum(o, 2) * rq * ROOT;
            put_f32_if(part == 0, out + column * 4, o);
            // each column is there twice
            let r = inverse_sqrt(fma(whole_block(small, lane_sum(o * o, 32), |a, b| a + b), 0.5 / HS as f32, 1e-6));
            let c = t % HS;
            let at = (row * NVH + h) * HS + c;
            store_if(t < HS, y.add(at), get_f32(out + c * 4) * r * load_f32(norm.add(c)) * sigmoid(load_f32(z.add(at))));
            barrier();
            row += 1;
        }
    }
}

/// A row's guess: the PICKS likeliest of CORE tokens, their embeddings in proportion. Grid ROWS - 1, block 256, 160 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_guess(logits: *const f32, embed: *const u32, told: *mut f32, sharp: f32) {
    unsafe {
        let (t, row, sm) = (thread(), block(), shared());
        let (picks, small) = (sm, sm + PICKS * 8); // [PICKS][value, token]
        const EACH: usize = CORE / 256;
        let mut v = [0f32; EACH];
        let mut i = 0;
        while i < EACH {
            v[i] = load_f32(logits.add(row * CORE + i * 256 + t));
            i += 1;
        }
        let (mut n, count) = (0, times(PICKS));
        while n < count {
            let (mut most, mut i) = (f32::NEG_INFINITY, 0);
            while i < EACH {
                most = larger(most, v[i]);
                i += 1;
            }
            let most = whole_block(small, lane_max(most), larger);
            // the thread that has it says which it was; of equal ones any
            let (mut id, mut i) = (CORE, 0);
            while i < EACH {
                id = if v[i] == most { i * 256 + t } else { id };
                i += 1;
            }
            put_if(id < CORE, picks + n * 8 + 4, id as u32);
            put_f32_if(t == 0, picks + n * 8, most);
            barrier();
            let id = get(picks + n * 8 + 4) as usize;
            let mut i = 0;
            while i < EACH {
                v[i] = if id == i * 256 + t { f32::NEG_INFINITY } else { v[i] };
                i += 1;
            }
            n += 1;
        }
        barrier();
        let first = get_f32(picks);
        let mut e = [0f32; 8];
        let (mut sum, mut n) = (0.0, 0);
        while n < count {
            let p = exp((get_f32(picks + n * 8) - first) * sharp);
            sum += p;
            let row = load4(embed.byte_add((get(picks + n * 8 + 4) as usize * N + t * 8) * 2));
            let mut i = 0;
            while i < 8 {
                e[i] = fma(p, wide(row[i / 2])[i % 2], e[i]);
                i += 1;
            }
            n += 1;
        }
        let r = inverse(sum);
        let mut i = 0;
        while i < 8 {
            store_if(true, told.add(row * N + t * 8 + i), e[i] * r);
            i += 1;
        }
    }
}
/// Each row asks the ones before and itself what they were told, a warp a head of 64. Grid ROWS, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_tell(q: *const f32, k: *const f32, v: *const f32, y: *mut f32) {
    unsafe {
        let (row, head, lane) = (block(), thread() / 32, thread() % 32);
        let two = |x: *const f32, r: usize| load2(x.add(r * 512 + head * 64 + lane * 2) as *const u32).map(f32::from_bits);
        let mine = two(q, row);
        let slope = -0.25 * exp2(head as u32 as f32 * (1.0 / 7.0));
        let mut score = [f32::NEG_INFINITY; ROWS];
        let (mut most, mut r) = (f32::NEG_INFINITY, 0);
        while r < ROWS {
            let k = two(k, r);
            let s = lane_sum(fma(mine[0], k[0], mine[1] * k[1]), 32) * 0.125 + slope * (row as i32 - r as i32) as f32;
            score[r] = if r <= row { s } else { score[r] };
            most = larger(most, score[r]);
            r += 1;
        }
        let (mut u, mut sum, mut r) = ([0f32; 2], 0.0, 0);
        while r < ROWS {
            let p = if r <= row { exp(score[r] - most) } else { 0.0 };
            let v = two(v, r);
            u = [fma(p, v[0], u[0]), fma(p, v[1], u[1])];
            sum += p;
            r += 1;
        }
        let (at, r) = (y.add(row * 512 + head * 64 + lane * 2), inverse(sum));
        store_if(true, at, u[0] * r);
        store_if(true, at.add(1), u[1] * r);
    }
}
/// h += (rms of h) scale delta. Grid ROWS, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_write(h: *mut f32, delta: *const f32, scale: f32) {
    unsafe {
        let (t, row) = (thread(), block());
        let mut v = [0f32; N / 256];
        let (mut sum, mut i) = (0.0, 0);
        while i < N / 256 {
            v[i] = read(h.add(row * N + i * 256 + t));
            sum = fma(v[i], v[i], sum);
            i += 1;
        }
        let mean = whole_block(shared(), lane_sum(sum, 32), |a, b| a + b) * (1.0 / N as f32) + 1e-30;
        let by = mean * inverse_sqrt(mean) * scale;
        let mut i = 0;
        while i < N / 256 {
            let at = row * N + i * 256 + t;
            store_if(true, h.add(at), fma(by, load_f32(delta.add(at)), v[i]));
            i += 1;
        }
    }
}

/// The scores of some tokens, from the head's int8 rows. Grid tokens / 8, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_score(head: *const u32, scales: *const u16, tokens: *const u32, x: *const f32, y: *mut f32) {
    unsafe {
        let (i, lane) = (block() * 8 + thread() / 32, thread() % 32);
        let row = load_u32(tokens.add(i)) as usize * N;
        let (mut sum, mut c) = (0.0, 0);
        while c < N / 512 {
            let at = c * 512 + lane * 16;
            let w = load4(head.byte_add(row + at));
            let (mut part, mut j) = (0.0, 0);
            while j < 4 {
                let x = load4(x.add(at + j * 4) as *const u32).map(f32::from_bits);
                let mut b = 0;
                while b < 4 {
                    part = fma((w[j] >> (b * 8)) as i8 as f32, x[b], part);
                    b += 1;
                }
                j += 1;
            }
            sum = fma(part, load_half(scales.add((row + at) / 32)), sum);
            c += 1;
        }
        let sum = lane_sum(sum, 32);
        store_if(lane == 0, y.add(i), sum);
    }
}
