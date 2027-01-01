//! DSpine 2, the steps of src/model/dspine.rs. What is said of them there is not said again here. ROWS rows, one for each token it
//! drafts. The matrices are int8 and go through dense.rs, so each step leaves its result as int8 (32 values share a scale) where
//! a matrix comes next. The recurrent part is recurrent.rs with other weights.

use crate::shape::{HD, LANES, N, NKV, NQH, NROT, POOL, SPINE_BEST as BEST, SPINE_CANDIDATES as CANDIDATES, SPINE_CORE as CORE, SPINE_GROUP as GROUP, SPINE_GROUPS as GROUPS, SPINE_OUT as OUT, SPINE_PICKS as PICKS, SPINE_ROWS as ROWS, SPINE_SURE as SURE};
use crate::tensor::*;
use crate::slots::home;
use crate::volta::*;

#[inline(always)]
fn wide(v: u32) -> [f32; 2] {
    // two bf16
    [f32::from_bits(v << 16), f32::from_bits(v & 0xffff_0000)]
}
/// A value of each warp to shared memory at `at` (WARPS * 4 bytes), and what `join` makes of all of them.
/// When `FIRST` is true, `at` has not been read yet since the last barrier, so no entry barrier is needed.
#[inline(always)]
unsafe fn whole_block<const WARPS: usize, const FIRST: bool>(at: usize, v: f32, join: impl Fn(f32, f32) -> f32) -> f32 {
    unsafe {
        if !FIRST {
            barrier();
        }
        put_f32_if(thread().is_multiple_of(32), at + thread() / 32 * 4, v);
        barrier();
        let first = get4_f32(at);
        let mut all = join(join(join(first[0], first[1]), first[2]), first[3]);
        let mut g = 1;
        while g < WARPS / 4 {
            let chunk = get4_f32(at + g * 16);
            all = join(join(join(join(all, chunk[0]), chunk[1]), chunk[2]), chunk[3]);
            g += 1;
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
}

/// The RMS norm of rows of N. `step`: from a row's weights to the next's. If `x1` is non-null, row 1 reads from `x1`.
/// Grid rows, block 256, 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_norm(x: *const f32, x1: *const f32, gamma: *const f32, y: *mut f32, step: u32) {
    unsafe {
        let (t, row) = (thread(), block());
        let src = if row == 1 && !x1.is_null() { x1 } else { x.add(row * N) };
        let mut v = [0f32; N / 256];
        let (mut sum, mut i) = (0.0, 0);
        while i < N / 256 {
            v[i] = load_f32(src.add(i * 256 + t));
            sum = fma(v[i], v[i], sum);
            i += 1;
        }
        let r = inverse_sqrt(fma(whole_block::<8, true>(shared(), lane_sum(sum, 32), |a, b| a + b), 1.0 / N as f32, 1e-6));
        let mut i = 0;
        while i < N / 256 {
            let c = i * 256 + t;
            store_if(true, y.add(row * N + c), v[i] * r * load_f32(gamma.add(row * step as usize + c)));
            i += 1;
        }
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
/// y = base + by x (or y += by x when `base` is null), x again from its start after `every` values. Grid n / 256, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_add(x: *const f32, base: *const f32, y: *mut f32, every: u32, by: f32) {
    unsafe {
        let at = block() * 256 + thread();
        core::hint::assert_unchecked(every > 0);
        let src = if base.is_null() { y as *const f32 } else { base };
        store_if(true, y.add(at), fma(by, load_f32(x.add(at % every as usize)), read(src.add(at))));
    }
}

/// The rows after the first: size (slot + low up). Grid (rows - 1) * 8, block 128, 2048 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_slots(low: *const f32, up: *const u16, slot: *const f32, y: *mut f32, size: f32) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let pair = block() * 128 + t;
        let (row, cp) = (pair / (N / 2), pair % (N / 2));
        // stage low[row][0..512] once for all 128 threads in the block (4 floats each)
        put4(sm + t * 16, load4(low.add(row * 512 + t * 4) as *const u32));
        barrier();
        let mut up_col = (up as *const u32).add(row * 512 * (N / 2) + cp);
        let (mut sum0, mut sum1, mut r, end) = (0.0, 0.0, 0usize, times(32));
        while r < end {
            let mut u = [0u32; 16];
            let mut i = 0;
            while i < 16 {
                u[i] = load_u32(up_col.add(i * (N / 2)));
                i += 1;
            }
            let mut g = 0;
            while g < 4 {
                let l = get4_f32(sm + (r * 16 + g * 4) * 4);
                let mut k = 0;
                while k < 4 {
                    let [a, b] = wide(u[g * 4 + k]);
                    sum0 = fma(l[k], a, sum0);
                    sum1 = fma(l[k], b, sum1);
                    k += 1;
                }
                g += 1;
            }
            up_col = up_col.add(16 * (N / 2));
            r += 1;
        }
        let at = pair * 2;
        let s = load2(slot.add(at) as *const u32).map(f32::from_bits);
        store_if(true, y.add(at), size * (s[0] + sum0));
        store_if(true, y.add(at + 1), size * (s[1] + sum1));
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

/// The queries, then the keys, of rows `stride` apart: normed by 1 + gamma, turned by the row's position, and the queries scaled by
/// 1 + scale. In a row, the queries are 2 HD apart, and the keys come after them. rope: [ROWS][cosines, sines].
/// Grid rows * (NQH + NKV), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_turn(
    x: *const f32, q_gamma: *const f32, k_gamma: *const f32, scale: *const f32, rope: *const f32, q: *mut f32, k: *mut f32, stride: u32, rows: u32,
) {
    unsafe {
        let (t, at, sm, rows) = (thread(), block(), shared(), rows as usize);
        let asks = at < rows * NQH;
        let (row, head) = if asks { (at / NQH, at % NQH) } else { ((at - rows * NQH) / NKV, (at - rows * NQH) % NKV) };
        let from = if asks { head * 2 * HD } else { (2 * NQH + head) * HD };
        let gamma = if asks { q_gamma } else { k_gamma };
        let y = if asks { q.add(at * HD) } else { k.add((at - rows * NQH) * HD) };
        let v = load_f32(x.add(row * stride as usize + from + t));
        let r = inverse_sqrt(fma(whole_block::<8, true>(sm, lane_sum(v * v, 32), |a, b| a + b), 1.0 / HD as f32, 1e-6));
        let v = v * r * (1.0 + load_f32(gamma.add(t)));
        put_f32(sm + 32 + t * 4, v);
        barrier();
        const PAIRS: usize = NROT / 2;
        let pair = t % PAIRS;
        let (a, b) = (get_f32(sm + 32 + pair * 4), get_f32(sm + 32 + (pair + PAIRS) * 4));
        let (cos, sin) = (load_f32(rope.add(row * NROT + pair)), load_f32(rope.add(row * NROT + PAIRS + pair)));
        let turned = if t < PAIRS { a * cos - b * sin } else { b * cos + a * sin };
        let v = if t < NROT { turned } else { v };
        store_if(true, y.add(t), if asks { v * (1.0 + load_f32(scale.add(head * HD + t))) } else { v });
    }
}

/// A row's guess: the PICKS likeliest of CORE tokens, their embeddings in proportion. Grid ROWS - 1, block 256, 256 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_guess(logits: *const f32, embed: *const u32, told: *mut f32, sharp: f32) {
    unsafe {
        let (t, warp, lane, row, sm) = (thread(), thread() / 32, thread() % 32, block(), shared());
        let (picks, small) = (sm, sm + PICKS * 8); // [PICKS][value, token], then double-buffered [2][8][value, token]
        const EACH: usize = CORE / 256;
        let mut v = [0f32; EACH];
        let mut i = 0;
        while i < EACH {
            v[i] = load_f32(logits.add(row * CORE + i * 256 + t));
            i += 1;
        }
        let (mut n, count) = (0, times(PICKS));
        while n < count {
            // single pass finds largest score and lowest index on ties
            let (mut most, mut best_i) = (v[0], t as u32);
            let mut i = 1;
            while i < EACH {
                let x = v[i];
                let better = x > most;
                most = if better { x } else { most };
                best_i = if better { (i * 256 + t) as u32 } else { best_i };
                i += 1;
            }
            let mut o = 16u32;
            while o > 0 {
                let om = value_from_lane(most, o);
                let oi = shfl_bfly_u32(best_i, o);
                let take = om > most || om == most && oi < best_i;
                most = if take { om } else { most };
                best_i = if take { oi } else { best_i };
                o /= 2;
            }
            let buf = small + (n & 1) * 64;
            put_f32_if(lane == 0, buf + warp * 8, most);
            put_if(lane == 0, buf + warp * 8 + 4, best_i);
            barrier();
            let (mut most, mut id) = (get_f32(buf), get(buf + 4));
            let mut w = 1;
            while w < 8 {
                let (wm, wi) = (get_f32(buf + w * 8), get(buf + w * 8 + 4));
                let take = wm > most || wm == most && wi < id;
                most = if take { wm } else { most };
                id = if take { wi } else { id };
                w += 1;
            }
            put_f32_if(t == 0, picks + n * 8, most);
            put_if(t == 0, picks + n * 8 + 4, id);
            if (id as usize & 255) == t {
                let mut i = 0;
                while i < EACH {
                    v[i] = if id as usize == i * 256 + t { f32::NEG_INFINITY } else { v[i] };
                    i += 1;
                }
            }
            n += 1;
        }
        barrier();
        let first = get_f32(picks);
        let mut e = [0f32; 8];
        let (mut sum, mut n) = (0.0, 0);
        let mut next = load4(embed.byte_add((get(picks + 4) as usize * N + t * 8) * 2));
        while n < count {
            let row = next;
            if n + 1 < count {
                next = load4(embed.byte_add((get(picks + (n + 1) * 8 + 4) as usize * N + t * 8) * 2));
            }
            let p = exp((get_f32(picks + n * 8) - first) * sharp);
            sum += p;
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
/// Each row asks the ones before and itself what they were told, a warp a head of 64, from row `second` on only back to that one.
/// Grid rows, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_tell(q: *const f32, kv: *const f32, y: *mut f32, second: u32) {
    unsafe {
        let (all, head, lane) = (block(), thread() / 32, thread() % 32);
        let start = if all >= second as usize { second as usize } else { 0 };
        let (row, q, kv) = (all - start, q.add(start * 512), kv.add(start * 1024));
        let two_q = |r: usize| load2(q.add(r * 512 + head * 64 + lane * 2) as *const u32).map(f32::from_bits);
        let two_kv = |r: usize, off: usize| load2(kv.add(r * 1024 + off + head * 64 + lane * 2) as *const u32).map(f32::from_bits);
        let mine = two_q(row);
        let slope = -0.25 * exp2(head as u32 as f32 * (1.0 / 7.0));
        let mut score = [f32::NEG_INFINITY; ROWS];
        let (mut most, mut r) = (f32::NEG_INFINITY, 0);
        while r < ROWS {
            let k = two_kv(r, 0);
            let s = lane_sum(fma(mine[0], k[0], mine[1] * k[1]), 32) * 0.125 + slope * (row as i32 - r as i32) as f32;
            score[r] = if r <= row { s } else { score[r] };
            most = larger(most, score[r]);
            r += 1;
        }
        let (mut u, mut sum, mut r) = ([0f32; 2], 0.0, 0);
        while r < ROWS {
            let p = if r <= row { exp(score[r] - most) } else { 0.0 };
            let v = two_kv(r, 512);
            u = [fma(p, v[0], u[0]), fma(p, v[1], u[1])];
            sum += p;
            r += 1;
        }
        let (at, r) = (y.add(all * 512 + head * 64 + lane * 2), inverse(sum));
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
        let mean = whole_block::<8, true>(shared(), lane_sum(sum, 32), |a, b| a + b) * (1.0 / N as f32) + 1e-30;
        let by = mean * inverse_sqrt(mean) * scale;
        let mut i = 0;
        while i < N / 256 {
            let at = row * N + i * 256 + t;
            store_if(true, h.add(at), fma(by, load_f32(delta.add(at)), v[i]));
            i += 1;
        }
    }
}

/// 32 values of a lane each to int8 at place `at`, which is thread 0's.
#[inline(always)]
unsafe fn store_quantized(v: f32, xq: *mut i8, xs: *mut f32, at: usize) {
    unsafe {
        let (q, s) = quantize(v, 127.0);
        store_byte_if(true, xq.add(at), q);
        store_if(thread().is_multiple_of(32), xs.add(at / 32), s);
    }
}
/// A value of the two-tap convolution. `d`: its row's 4 GROUPS, from the tap of this row on; base: [2][N].
#[inline(always)]
unsafe fn convolve(now: f32, before: f32, d: *const f32, base: *const f32, row: usize, c: usize, after: bool) -> f32 {
    unsafe {
        let d = d.add(row * 4 * GROUPS + c / GROUP);
        let v = now * (load_f32(base.add(c)) + load_f32(d));
        if after { fma(before, load_f32(base.add(N + c)) + load_f32(d.add(GROUPS)), v) } else { v }
    }
}

/// The RMS norm of rows, in floats and as int8. Grid rows, block 1024, 128 bytes.
#[unsafe(no_mangle)]
/// The RMS norm of rows of N, in floats and as int8. If `row0` is non-null, block 0 reads from `row0` instead of `h`.
/// Grid rows, block 1024, 128 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_norm_q(h: *const f32, row0: *const f32, gamma: *const f32, x: *mut f32, xq: *mut i8, xs: *mut f32) {
    unsafe {
        let at = |i: usize| block() * N + i * 1024 + thread();
        let src = if block() == 0 && !row0.is_null() { row0 } else { h };
        let v = [load_f32(src.add(at(0))), load_f32(src.add(at(1)))];
        let r = inverse_sqrt(fma(whole_block::<32, true>(shared(), lane_sum(fma(v[0], v[0], v[1] * v[1]), 32), |a, b| a + b), 1.0 / N as f32, 1e-6));
        let mut i = 0;
        while i < 2 {
            let v = v[i] * r * load_f32(gamma.add(i * 1024 + thread()));
            store_if(true, x.add(at(i)), v);
            store_quantized(v, xq, xs, at(i));
            i += 1;
        }
    }
}

/// Two independent `spine_norm_q` calls in one launch: blocks `0..rows` norm `(h0, row0, g0) -> (x0, xq0, xs0)`,
/// with `row_second` for row `second`, blocks `rows..2*rows` norm `(h1, null, g1) -> (x1, xq1, xs1)`. Grid 2 * rows, block 1024, 128 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_norm_q_2(
    h0: *const f32, row0: *const f32, g0: *const f32, x0: *mut f32, xq0: *mut i8, xs0: *mut f32,
    h1: *const f32, g1: *const f32, x1: *mut f32, xq1: *mut i8, xs1: *mut f32, rows: u32, second: u32, row_second: *const f32,
) {
    unsafe {
        let rows = rows as usize;
        let other = block() >= rows;
        let row = if other { block() - rows } else { block() };
        let (h, gamma, x, xq, xs) = if other { (h1, g1, x1, xq1, xs1) } else { (h0, g0, x0, xq0, xs0) };
        let at = |i: usize| row * N + i * 1024 + thread();
        let special = if other { core::ptr::null() } else if row == 0 { row0 } else if row == second as usize { row_second } else { core::ptr::null() };
        let (h, from) = if special.is_null() { (h, row * N) } else { (special, 0) };
        let v = [load_f32(h.add(from + thread())), load_f32(h.add(from + 1024 + thread()))];
        let r = inverse_sqrt(fma(whole_block::<32, true>(shared(), lane_sum(fma(v[0], v[0], v[1] * v[1]), 32), |a, b| a + b), 1.0 / N as f32, 1e-6));
        let mut i = 0;
        while i < 2 {
            let v = v[i] * r * load_f32(gamma.add(i * 1024 + thread()));
            store_if(true, x.add(at(i)), v);
            store_quantized(v, xq, xs, at(i));
            i += 1;
        }
    }
}
#[unsafe(no_mangle)]
/// The first convolution of each row with the one before it. Row `second` is the first of another conversation, if there is one.
pub unsafe extern "ptx-kernel" fn spine_conv(x: *const f32, dynamic: *const f32, base: *const f32, y: *mut f32, yq: *mut i8, ys: *mut f32, second: u32) {
    unsafe {
        let at = block() * 256 + thread();
        let (row, c) = (at / N, at % N);
        let after = row > 0 && row != second as usize;
        let v = convolve(load_f32(x.add(at)), load_f32(x.add(if after { at - N } else { at })), dynamic, base, row, c, after);
        store_if(true, y.add(at), v);
        store_quantized(v, yq, ys, at);
    }
}
/// The end of a half layer: h += the second convolution of a + b + c (b and c may be missing), + `more` for all rows; then the
/// norm of h, in floats and as int8. From row `second` on they are another conversation's, with its `more`. Grid rows, block 1024, 128 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_next(
    a: *const f32, b: *const f32, c: *const f32, dynamic: *const f32, base: *const f32, more: *const f32, h: *mut f32, gamma: *const f32,
    x: *mut f32, xq: *mut i8, xs: *mut f32, second: u32, more_second: *const f32,
) {
    unsafe {
        let row = block();
        let (after, more) = (row > 0 && row != second as usize, if row >= second as usize { more_second } else { more });
        let part = |p: *const f32, at: usize| if p.is_null() { 0.0 } else { load_f32(p.add(at)) };
        let sum = |at: usize| part(a, at) + part(b, at) + part(c, at);
        let mut v = [0f32; 2];
        let mut i = 0;
        while i < 2 {
            let col = i * 1024 + thread();
            let at = row * N + col;
            let y = convolve(sum(at), sum(if after { at - N } else { at }), dynamic, base, row, col, after);
            v[i] = read(h.add(at)) + y + part(more, col);
            store_if(true, h.add(at), v[i]);
            i += 1;
        }
        let r = inverse_sqrt(fma(whole_block::<32, true>(shared(), lane_sum(fma(v[0], v[0], v[1] * v[1]), 32), |a, b| a + b), 1.0 / N as f32, 1e-6));
        let mut i = 0;
        while i < 2 {
            let col = i * 1024 + thread();
            let v = v[i] * r * load_f32(gamma.add(col));
            store_if(true, x.add(row * N + col), v);
            store_quantized(v, xq, xs, row * N + col);
            i += 1;
        }
    }
}

/// silu(gate) up as int8, for rows [gate .. | up ..] of `step` values with `half` of each; without `up`: silu(gate).
/// Grid rows * half / 256, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_gate_q(x: *const f32, step: u32, half: u32, up: u32, xq: *mut i8, xs: *mut f32) {
    unsafe {
        let (at, half) = (block() * 256 + thread(), half as usize);
        core::hint::assert_unchecked(half > 0);
        let gate = x.add(at / half * step as usize + at % half);
        let v = silu(load_f32(gate));
        store_quantized(if up == 0 { v } else { v * load_f32(gate.add(half)) }, xq, xs, at);
    }
}
/// The model's last hidden states, a row from each of six places, to `six`, and its last three inputs of two layers as int8. A block does
/// 256 values. Grid 12 N / 256, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_seen(
    h0: *const f32, h1: *const f32, h2: *const f32, h3: *const f32, h4: *const f32, h5: *const f32,
    a0: *const f32, a1: *const f32, a2: *const f32, b0: *const f32, b1: *const f32, b2: *const f32,
    six: *mut f32, aq: *mut i8, a_s: *mut f32, bq: *mut i8, bs: *mut f32, out: *mut f32, anchor: u32,
) {
    unsafe {
        let (row, c) = (block() / (N / 256), block() % (N / 256) * 256 + thread());
        if block() == 0 && thread() == 0 {
            store_if(true, out, f32::from_bits(anchor));
            store_if(true, out.add(1), 0.0);
            store_if(true, out.add(2), 1.0);
        }
        let from = match row { 0 => h0, 1 => h1, 2 => h2, 3 => h3, 4 => h4, 5 => h5, 6 => a0, 7 => a1, 8 => a2, 9 => b0, 10 => b1, _ => b2 };
        let v = load_f32(from.add(c));
        if row < 6 {
            store_if(true, six.add(row * N + c), v);
        } else {
            let (xq, xs) = if row < 9 { (aq, a_s) } else { (bq, bs) };
            store_quantized(v, xq, xs, (row - 6) % 3 * N + c);
        }
    }
}
/// x + by y as int8, or x alone without y. Grid n / 256, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_round(x: *const f32, y: *const f32, by: f32, xq: *mut i8, xs: *mut f32) {
    unsafe {
        let at = block() * 256 + thread();
        let v = load_f32(x.add(at));
        store_quantized(if y.is_null() { v } else { fma(by, load_f32(y.add(at)), v) }, xq, xs, at);
    }
}

/// Cells a GPU block of `spine_look` takes, and the rows of queries: one of keys and values has 8 heads for each of ROWS.
const CELLS: usize = 64;
const QUERIES: usize = 8 * ROWS;
/// 8 more than there are, so that the lanes read other banks.
const PITCH: usize = HD + 8;
/// Where a cell is. Those of index blocks 0 .. far are at the places in `list`, those after follow each other from `near` on, where slots.rs's
/// `home` says.
#[inline(always)]
unsafe fn cell(i: usize, list: *const u32, far: usize, near: usize, blocks: usize, len: usize, own: u32, ring: u32, base: u32) -> (usize, bool) {
    unsafe {
        let b = i / POOL;
        let from = load_u32(list.add(if b < far { b } else { 0 })) as usize;
        let block = if b < far { 0 } else { near + b - far };
        let live = b < blocks && block * POOL + i % POOL < len;
        let place = if b < far { from } else { home(block, own, ring, base) };
        (if live { place * POOL + i % POOL } else { 0 }, live)
    }
}

/// All queries of one of the model's two heads of keys and values, and CELLS of its tokens: an unfinished softmax, relative to
/// its largest score. Grid NKV * blocks / 16, block 256, 84,224 bytes.
#[inline(always)]
unsafe fn look<const INT8: bool>(
    q: *const f32,       // [ROWS][NQH][HD]
    keys: *const u16, values: *const u16, // rows of cells.rs
    list: *const u32, far: u32, near: u32, blocks: u32, len: u32, own: u32, ring: u32, base: u32,
    part: *mut f32,      // [shares][NKV][QUERIES][HD]
    sums: *mut f32,      // [shares][NKV][QUERIES][2]: the largest score, the sum
) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let warp = t / 32;
        let (share, kv) = (block() / NKV, block() % NKV);
        let queries = sm; // f16 [64][PITCH] (33,792 B)
        let cells = queries + 64 * PITCH * 2; // f16 [CELLS][PITCH], keys, then values (33,792 B)
        let scores = cells + CELLS * PITCH * 2; // f32 [64][CELLS] (16,384 B)
        let cell_tok = scores + 64 * CELLS * 4; // u32 [CELLS]: token index or u32::MAX if dead (256 B)
        let weights = sm; // f16 [64][CELLS + 8], aliases dead `queries` after QK (9,216 B)

        stamp(1);
        if t < CELLS {
            let (tok, live) = cell(share * CELLS + t, list, far as usize, near as usize, blocks as usize, len as usize, own, ring, base);
            put(cell_tok + t * 4, if live { tok as u32 } else { u32::MAX });
        }
        let (mut i, q_iters) = (0, times(64 * HD / 1024));
        while i < q_iters {
            let e = i * 1024 + t * 4;
            let (r, d) = (e / HD, e % HD);
            let live = r < QUERIES;
            let at = if live { r / 8 * NQH + kv * 8 + r % 8 } else { 0 } * HD + d;
            let v = load4(q.add(at) as *const u32).map(f32::from_bits).map(|v| if live { v } else { 0.0 });
            put2(queries + (r * PITCH + d) * 2, [pack(v[0], v[1]), pack(v[2], v[3])]);
            i += 1;
        }
        barrier();
        stamp(2);
        let (mut i, kv_iters) = (0, times(CELLS * HD / 2048));
        while i < kv_iters {
            let e = i * 2048 + t * 8;
            let (c, d) = (e / HD, e % HD);
            let tok = get(cell_tok + c * 4);
            let token = if tok == u32::MAX { 0 } else { tok as usize };
            put4(cells + (c * PITCH + d) * 2, crate::cells::open::<INT8>(crate::cells::load::<INT8>(keys, token, kv, d)));
            i += 1;
        }
        barrier();
        stamp(3);
        let (rows, side) = (warp / 2 * 16, warp % 2);
        let mut s = [[0f32; 8]; 2];
        let (mut d, ds) = (0, times(HD / 16));
        while d < ds {
            let a = load_inputs(queries + (rows * PITCH + d * 16) * 2, PITCH);
            let mut j = 0;
            while j < 2 {
                multiply(a, load_weights(cells + ((side * 32 + j * 16) * PITCH + d * 16) * 2, PITCH), &mut s[j]);
                j += 1;
            }
            d += 1;
        }
        store_sums_strided(scores + (rows * CELLS + side * 32) * 4, s[0], CELLS);
        store_sums_strided(scores + (rows * CELLS + side * 32 + 16) * 4, s[1], CELLS);
        barrier();
        stamp(4);
        // issue values loads before softmax so HBM latency hides behind exp/reduction
        let mut vals = [[0u32; 4]; CELLS * HD / 2048];
        let mut i = 0;
        while i < CELLS * HD / 2048 {
            let e = i * 2048 + t * 8;
            let (c, d) = (e / HD, e % HD);
            let tok = get(cell_tok + c * 4);
            let token = if tok == u32::MAX { 0 } else { tok as usize };
            vals[i] = crate::cells::load_early::<INT8>(values, token, kv, d);
            i += 1;
        }
        // four lanes a row
        let (row, first) = (t / 4, t % 4 * 16);
        let mut v = [f32::NEG_INFINITY; 16];
        let (mut most, mut i) = (f32::NEG_INFINITY, 0);
        while i < 16 {
            let live = get(cell_tok + (first + i) * 4) != u32::MAX;
            v[i] = if live { get_f32(scores + (row * CELLS + first + i) * 4) * (1.0 / 16.0) } else { v[i] };
            most = larger(most, v[i]);
            i += 1;
        }
        most = larger(most, value_from_lane(most, 1));
        most = larger(most, value_from_lane(most, 2));
        let (mut sum, mut i) = (0.0, 0);
        while i < 16 {
            let p = if v[i] > f32::NEG_INFINITY { exp(v[i] - most) } else { 0.0 };
            sum += p;
            put_half(weights + (row * (CELLS + 8) + first + i) * 2, p);
            i += 1;
        }
        let sum = lane_sum(sum, 4);
        let place = (share * NKV + kv) * QUERIES;
        let one = t % 4 == 0 && row < QUERIES;
        store_if(one, sums.add((place + if one { row } else { 0 }) * 2), most);
        store_if(one, sums.add((place + if one { row } else { 0 }) * 2 + 1), sum);
        stamp(5);
        let mut i = 0;
        while i < CELLS * HD / 2048 {
            let e = i * 2048 + t * 8;
            let (c, d) = (e / HD, e % HD);
            put4(cells + (c * PITCH + d) * 2, crate::cells::open::<INT8>(vals[i]));
            i += 1;
        }
        barrier();
        stamp(6);
        let mut o = [[0f32; 8]; 8];
        let (mut c, cs) = (0, times(CELLS / 16));
        while c < cs {
            let a = load_inputs(weights + (rows * (CELLS + 8) + c * 16) * 2, CELLS + 8);
            let mut j = 0;
            while j < 8 {
                multiply_values(a, load_values(cells + (c * 16 * PITCH + side * 128 + j * 16) * 2, PITCH), &mut o[j]);
                j += 1;
            }
            c += 1;
        }
        // all warps are done with weights and cells; write the 64 x HD output tiles into shared memory
        barrier();
        let mut j = 0;
        while j < 8 {
            store_sums_strided(sm + (rows * HD + side * 128 + j * 16) * 4, o[j], HD);
            j += 1;
        }
        barrier();
        let (mut e, end) = (t, hidden(QUERIES * HD / 4));
        while e < end {
            store4(part.add(place * HD + e * 4), get4_f32(sm + e * 16));
            e += threads();
        }
        stamp(7);
    }
}
macro_rules! look {
    ($($name:ident: $int8:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            q: *const f32, keys: *const u16, values: *const u16, list: *const u32, far: u32, near: u32, blocks: u32, len: u32, own: u32, ring: u32,
            base: u32, part: *mut f32, sums: *mut f32,
        ) {
            unsafe { look::<$int8>(q, keys, values, list, far, near, blocks, len, own, ring, base, part, sums) }
        }
    )*};
}
look! {
    spine_look: false;
    spine_look_8: true;
}
/// Finishes a head of a row: the shares, the rows up to this one, and nothing; gated, as int8. raw: [ROWS][QKV values], the
/// queries with their gates first, the rows' values `values_at` further. Grid rows * NQH, block 256, 800 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_gather(
    q: *const f32, k: *const f32, raw: *const f32, step: u32, values_at: u32, part: *const f32, sums: *const f32, shares: u32, sinks: *const f32,
    yq: *mut i8, ys: *mut f32,
) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let (row, head) = (block() / NQH, block() % NQH);
        let kv = head / (NQH / NKV);
        let raw = |row: usize, at: usize| load_f32(raw.add(row * step as usize + at));
        let mine = load_f32(q.add((row * NQH + head) * HD + t));
        let mut j = 0;
        while j < ROWS {
            let s = lane_sum(mine * load_f32(k.add((j * NKV + kv) * HD + t)), 32);
            put_f32_if(t % 32 == 0, sm + (j * 8 + t / 32) * 4, s);
            j += 1;
        }
        barrier();
        let base_place = kv * QUERIES + row * 8 + head % 8;
        let share_step = NKV * QUERIES;
        let sink = load_f32(sinks.add(head));
        let mut own = [f32::NEG_INFINITY; ROWS];
        let (mut most, mut j) = (sink, 0);
        while j < ROWS {
            let (mut s, mut i) = (0.0, 0);
            while i < 8 {
                s += get_f32(sm + (j * 8 + i) * 4);
                i += 1;
            }
            own[j] = if j <= row { s * (1.0 / 16.0) } else { own[j] };
            most = larger(most, own[j]);
            j += 1;
        }
        // warp 0 loads all shares' (top, all) once (shares <= 64, SHARES = 33), finds global max, and computes `exp(top - most)` in parallel
        let by_all = sm + 256; // [64][by, all]
        let most_sm = sm + 768;
        if uniform(t / 32 == 0) {
            let live0 = (t as u32) < shares;
            let p0 = base_place + (if live0 { t } else { 0 }) * share_step;
            let [top0, all0] = load2(sums.add(p0 * 2) as *const u32).map(f32::from_bits);
            let (top0, all0) = if live0 { (top0, all0) } else { (f32::NEG_INFINITY, 0.0) };
            let live1 = (t as u32 + 32) < shares;
            let [top1, all1] = if live1 {
                let p1 = base_place + (t + 32) * share_step;
                load2(sums.add(p1 * 2) as *const u32).map(f32::from_bits)
            } else {
                [f32::NEG_INFINITY, 0.0]
            };
            let m = larger(most, lane_max(larger(top0, top1)));
            put_f32(by_all + t * 8, if live0 && all0 > 0.0 { exp(top0 - m) } else { 0.0 });
            put_f32(by_all + t * 8 + 4, all0);
            if live1 {
                put_f32(by_all + (t + 32) * 8, if all1 > 0.0 { exp(top1 - m) } else { 0.0 });
                put_f32(by_all + (t + 32) * 8 + 4, all1);
            }
            put_f32_if(t == 0, most_sm, m);
        }
        barrier();
        most = get_f32(most_sm);
        let (mut o, mut sum) = (0.0, exp(sink - most));
        let mut s = 0u32;
        while s < shares {
            let by = get_f32(by_all + s as usize * 8);
            let all = get_f32(by_all + s as usize * 8 + 4);
            o = fma(by, load_f32(part.add((base_place + s as usize * share_step) * HD + t)), o);
            sum = fma(by, all, sum);
            s += 1;
        }
        let mut j = 0;
        while j < ROWS {
            let p = if j <= row { exp(own[j] - most) } else { 0.0 };
            o = fma(p, raw(j, values_at as usize + kv * HD + t), o);
            sum += p;
            j += 1;
        }
        let v = o * inverse(sum) * sigmoid(raw(row, (head * 2 + 1) * HD + t));
        store_quantized(v, yq, ys, (row * NQH + head) * HD + t);
    }
}

/// What top.rs found, down to the MOST likeliest or a few less, MOST a multiple of 256. top: [ROWS][5][LANES]. No token: u32::MAX.
/// cut: the most that any other token has.
/// Grid ROWS, block 256, 128 bytes.
#[inline(always)]
unsafe fn sift<const MOST: usize>(top: *const f32, tokens: *mut u32, cut: *mut f32) {
    unsafe {
        const EACH: usize = LANES / 256;
        let (t, sm, row) = (thread(), shared(), block());
        let (top, tokens) = (top.add(row * 5 * LANES), tokens.add(row * MOST));
        let mut v = [[0f32; EACH]; 2];
        let (mut most, mut i) = (f32::NEG_INFINITY, 0);
        while i < 2 * EACH {
            v[i / EACH][i % EACH] = load_f32(top.add(i / EACH * 2 * LANES + i % EACH * 256 + t));
            most = larger(most, v[i / EACH][i % EACH]);
            i += 1;
        }
        let most = whole_block::<8, true>(sm, lane_max(most), larger);
        // the lowest that few enough reach
        let (mut low, mut high) = (most - 64.0, most);
        let (mut n, rounds) = (0, times(18));
        while n < rounds {
            let middle = (low + high) * 0.5;
            let (mut count, mut i) = (0.0, 0);
            while i < EACH {
                count += if v[0][i] >= middle { 1.0 } else { 0.0 } + if v[1][i] >= middle { 1.0 } else { 0.0 };
                i += 1;
            }
            let count = whole_block::<8, false>(sm, lane_sum(count, 32), |a, b| a + b);
            let fits = count <= MOST as f32;
            (low, high) = if fits { (low, middle) } else { (middle, high) };
            n += 1;
        }
        // no other token has more than this: a lane tells of two, and how large its third is
        let (mut third, mut i) = (f32::NEG_INFINITY, 0);
        while i < EACH {
            third = larger(third, load_f32(top.add(4 * LANES + i * 256 + t)));
            i += 1;
        }
        let third = whole_block::<8, false>(sm, lane_max(third), larger);
        store_if(t == 0, cut.add(row), larger(third, high));
        let (mut own, mut i) = (0.0, 0);
        while i < EACH {
            own += if v[0][i] >= high { 1.0 } else { 0.0 } + if v[1][i] >= high { 1.0 } else { 0.0 };
            i += 1;
        }
        let (below, all) = lanes_below(own);
        barrier();
        put_f32_if(t % 32 == 0, sm + t / 32 * 4, all);
        barrier();
        let (mut at, mut sum, mut i) = (below, 0.0, 0);
        while i < 8 {
            let w = get_f32(sm + i * 4);
            at += if i < t / 32 { w } else { 0.0 };
            sum += w;
            i += 1;
        }
        let mut at = at as u32 as usize;
        let mut i = 0;
        while i < 2 * EACH {
            let yes = v[i / EACH][i % EACH] >= high && at < MOST;
            let id = load_u32(top.add((i / EACH * 2 + 1) * LANES + i % EACH * 256 + t) as *const u32);
            store_int_if(yes, tokens.add(if yes { at } else { 0 }) as *mut i32, id as i32);
            at += yes as usize;
            i += 1;
        }
        i = t;
        while i < MOST {
            store_int_if(i >= sum as u32 as usize, tokens.add(i) as *mut i32, -1);
            i += threads();
        }
    }
}
/// For the drafter's candidates.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_sift(top: *const f32, tokens: *mut u32, cut: *mut f32) {
    unsafe { sift::<CANDIDATES>(top, tokens, cut) }
}
/// For the model's.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn head_sift(top: *const f32, tokens: *mut u32, cut: *mut f32) {
    unsafe { sift::<{ crate::shape::CANDIDATES }>(top, tokens, cut) }
}
/// The norm of the embedding of the token in out[0], as int8. Here and below: nothing to do if that is u32::MAX, for then the
/// drafts have ended. Grid 1, block 256, 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_embed(out: *const u32, embed: *const u32, scales: *const u16, gamma: *const f32, xq: *mut i8, xs: *mut f32) {
    unsafe {
        let (t, token) = (thread(), load_u32(out));
        if token == u32::MAX {
            return;
        }
        let row = token as usize * N + t * 8;
        let (q, s) = (load2(embed.byte_add(row)), load_half(scales.add(row / 32)));
        let value = |i: usize| (q[i / 4] >> (i % 4 * 8)) as i8 as f32 * s;
        let (mut sum, mut i) = (0.0, 0);
        while i < 8 {
            sum = fma(value(i), value(i), sum);
            i += 1;
        }
        let r = inverse_sqrt(fma(whole_block::<8, true>(shared(), lane_sum(sum, 32), |a, b| a + b), 1.0 / N as f32, 1e-6));
        // a scale is for 32 values, 4 lanes
        let mut v = [0f32; 8];
        let (mut most, mut i) = (0.0, 0);
        while i < 8 {
            v[i] = value(i) * r * load_f32(gamma.add(t * 8 + i));
            most = larger(most, larger(v[i], -v[i]));
            i += 1;
        }
        most = larger(most, value_from_lane(most, 1));
        most = larger(most, value_from_lane(most, 2));
        let by = 127.0 * inverse(larger(most, 1e-30));
        let mut i = 0;
        while i < 8 {
            store_byte_if(true, xq.add(t * 8 + i), round(v[i] * by));
            i += 1;
        }
        store_if(t % 4 == 0, xs.add(t / 4), most * (1.0 / 127.0));
    }
}
/// silu(gate) up as int8, each the sum of what the row's state and the last token make. Grid 2 N / 256, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_mingle(before: *const u32, a: *const f32, b: *const f32, xq: *mut i8, xs: *mut f32) {
    unsafe {
        if load_u32(before) == u32::MAX {
            return;
        }
        let at = block() * 256 + thread();
        let of = |i: usize| load_f32(a.add(i)) + load_f32(b.add(i));
        store_quantized(silu(of(at)) * of(2 * N + at), xq, xs, at);
    }
}
/// The scores of the candidates: the head's int8 rows times x + more. Grid CANDIDATES / 4, block 128.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_score(
    before: *const u32, head: *const u32, scales: *const u16, tokens: *const u32, x: *const f32, more: *const f32, y: *mut f32,
) {
    unsafe {
        if load_u32(before) == u32::MAX {
            return;
        }
        let (i, lane) = (block() * 4 + thread() / 32, thread() % 32);
        let token = load_u32(tokens.add(i));
        let live = token != u32::MAX;
        let row = if live { token as usize } else { 0 } * N;
        let (mut sum, mut c) = (0.0, 0);
        while c < N / 512 {
            let at = c * 512 + lane * 16;
            let w = load4(head.byte_add(row + at));
            let (mut part, mut j) = (0.0, 0);
            while j < 4 {
                let of = |p: *const f32| load4(p.add(at + j * 4) as *const u32).map(f32::from_bits);
                let (x, more) = (of(x), of(more));
                let mut b = 0;
                while b < 4 {
                    part = fma((w[j] >> (b * 8)) as i8 as f32, x[b] + more[b], part);
                    b += 1;
                }
                j += 1;
            }
            sum = fma(part, load_half(scales.add((row + at) / 32)), sum);
            c += 1;
        }
        let sum = lane_sum(sum, 32);
        store_if(lane == 0, y.add(i), if live { sum } else { f32::NEG_INFINITY });
    }
}

/// A number whose order as an integer is that of the float.
#[inline(always)]
fn ordered(v: f32) -> u32 {
    let bits = (v + 0.0).to_bits();
    if bits >> 31 == 0 { bits | 1 << 31 } else { !bits }
}
/// How many of the `n` keys at `at` in shared memory come before number `mine`: the larger ones, and of the same the ones at
/// lower places.
#[inline(always)]
unsafe fn rank(at: usize, n: usize, mine: u32) -> u32 {
    unsafe {
        let key = get(at + mine as usize * 4);
        let (mut before, mut j, n, mut at) = (0u32, 0u32, times(n) as u32, at as u32);
        while j < n {
            let other = get4(at as usize);
            let mut i = 0;
            while i < 4 {
                before += (other[i as usize] + (j + i < mine) as u32 > key) as u32;
                i += 1;
            }
            j += 4;
            at += 16;
        }
        before
    }
}

/// Draws the next token from the best `top_k` candidates that make up `top_p`, or takes the best if `chance` is negative.
/// `told`: the token that is taken instead, for tests, or u32::MAX. out: [OUT], the token, how sure the best is, how likely it is that all drafts up to this one are kept, then BEST
/// tokens and the odds of each; before it the same of the draft before. `table`: [SURE], how often a draft at this depth is kept
/// for how sure the drafter is. The drafts end where that is less than `least`, whatever is drawn there. Grid 1, block 256,
/// 192 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_draw(
    scores: *const f32, tokens: *const u32, out: *mut f32, sharp: f32, top_k: u32, top_p: f32, chance: f32, told: u32, table: *const f32,
    least: f32,
) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let last = out.sub(OUT);
        if load_u32(last as *const u32) == u32::MAX {
            store_if(t == 0, out, f32::from_bits(u32::MAX));
            return;
        }
        // each candidate counts how many come before it, and so knows its place. Before it [BEST][score, candidate]
        let keys = sm + BEST * 8;
        let v = load_f32(scores.add(t));
        put(keys + t * 4, ordered(v));
        barrier();
        let place = rank(keys, threads(), t as u32) as usize;
        put_if(place < BEST, sm + place * 8, v.to_bits());
        put_if(place < BEST, sm + place * 8 + 4, t as u32);
        barrier();
        if uniform(t / 32 > 0) {
            return;
        }
        let first = get_f32(sm);
        // compute all BEST exponentials in parallel across lanes 0..BEST, then reduce in exact serial order
        let own = if t < BEST && t < top_k as usize { exp((get_f32(sm + t * 8) - first) * sharp) } else { 0.0 };
        put_f32_if(t < BEST, keys + t * 4, own);
        warp_sync();
        if t == 0 {
            let mut p = [0f32; BEST];
            let (mut all, mut n) = (0.0, 0);
            while n < BEST {
                p[n] = get_f32(keys + n * 4);
                all += p[n];
                n += 1;
            }
            // as sample.rs has it: those before which top_p is not reached
            let (mut before, mut kept, mut n) = (0.0, 0.0, 0);
            while n < BEST {
                let v = p[n];
                p[n] = if before < top_p * all { v } else { 0.0 };
                before += v;
                kept += p[n];
                n += 1;
            }
            let r = inverse(kept);
            let (mut left, mut drawn, mut n) = (chance * kept, 0, 0);
            let mut done = chance < 0.0;
            while n < BEST {
                // rounding can leave a little at the end: then it is the last that can be
                drawn = if !done && p[n] > 0.0 { n } else { drawn };
                done = done || left < p[n];
                left -= p[n];
                put_f32(keys + n * 4, p[n] * r);
                n += 1;
            }
            let sure = p[0] * r;
            let step = if sure < 0.9 { (sure * 10.0) as u32 as usize } else if sure < 0.97 { SURE - 2 } else { SURE - 1 };
            let all_kept = load_f32(last.add(2)) * load_f32(table.add(step));
            let next = if told == u32::MAX { f32::from_bits(load_u32(tokens.add(get(sm + drawn * 8 + 4) as usize))) } else { f32::from_bits(told) };
            store_if(true, out, if all_kept < least { f32::from_bits(u32::MAX) } else { next });
            store_if(true, out.add(1), sure);
            store_if(true, out.add(2), all_kept);
        }
        warp_sync();
        if t < BEST {
            store_if(true, out.add(3 + t), f32::from_bits(load_u32(tokens.add(get(sm + t * 8 + 4) as usize))));
            store_if(true, out.add(3 + BEST + t), get_f32(keys + t * 4));
        }
    }
}
/// The first `n` values of each row, one after the other. Grid rows * n / 1024, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn spine_past(x: *const f32, step: u32, y: *mut f32, n: u32) {
    unsafe {
        let (at, n) = (block() * 1024 + thread() * 4, n as usize);
        core::hint::assert_unchecked(n > 0);
        store4(y.add(at), load4(x.add(at / n * step as usize + at % n) as *const u32).map(f32::from_bits));
    }
}
