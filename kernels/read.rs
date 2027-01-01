//! What a long pass does between its matrices, which kernels/tile.rs multiplies. The hyper-connection read is taken
//! apart here: `streams`, down, `low`, up, `mixed`.

use crate::shape::{D, FF, HC, LOW_ROWS, LR, N, PICKS, SPLIT};
use crate::volta::*;

/// Blocks of 256 threads for a value each of N.
const BLOCKS: usize = N / 256;

/// Every stream starts as the token's embedding. Grid tokens * BLOCKS, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn read_start(e: *const f32, r: *mut f32) {
    unsafe {
        let (token, c) = (block() / BLOCKS, block() % BLOCKS * 256 + thread());
        let v = load_f32(e.add(token * N + c));
        let mut s = 0;
        while s < HC {
            store_if(true, r.add(token * D + s * N + c), v);
            s += 1;
        }
    }
}

/// Does the write the last layer left to do, if `write`, and norms every stream. Grid tokens * HC, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn read_streams(
    r: *mut f32, last: *const f32, inject: *const f32, norm: *const f32, x: *mut u16, write: u32,
    four: *const u32,  // f16 [D][HC]: the inject rows of the down matrix, turned
    parts: *mut f32,   // [tokens][HC][HC]: what each stream adds to the 4 inject gates
) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let (token, stream) = (block() / HC, block() % HC);
        let gain = if write != 0 { 2.0 * sigmoid(load_f32(inject.add(token * HC + stream)) * (1.0 / HC as f32)) } else { 0.0 };
        let mut v = [0f32; BLOCKS];
        let mut gates = [0f32; HC];
        let (mut sum, mut i) = (0.0, 0);
        while i < BLOCKS {
            let c = i * 256 + t;
            let at = r.add(token * D + stream * N + c);
            v[i] = read(at);
            if write != 0 {
                v[i] = fma(load_f32(last.add(token * N + c)), gain, v[i]);
                store_if(true, at, v[i]);
            }
            sum = fma(v[i], v[i], sum);
            v[i] *= load_f32(norm.add(stream * N + c));
            let w = load2(four.add((stream * N + c) * 2));
            let w = [half(w[0]), half(w[0] >> 16), half(w[1]), half(w[1] >> 16)];
            let mut j = 0;
            while j < HC {
                gates[j] = fma(v[i], w[j], gates[j]);
                j += 1;
            }
            i += 1;
        }
        let (warp, lane) = (t / 32, t % 32);
        put_f32(sm + warp * 4, lane_sum(sum, 32));
        let mut j = 0;
        while j < HC {
            put_f32(sm + (j + 1) * 32 + warp * 4, lane_sum(gates[j], 32));
            j += 1;
        }
        barrier();
        // this stream's part of a gate for a lane
        let j = lane % HC;
        let (mut sum, mut gate, mut i) = (0.0, 0.0, 0);
        while i < 8 {
            sum += get_f32(sm + i * 4);
            gate += get_f32(sm + (j + 1) * 32 + i * 4);
            i += 1;
        }
        let k = inverse_sqrt(fma(sum, 1.0 / N as f32, 1e-6));
        store_if(t < HC, parts.add((token * HC + stream) * HC + j), gate * k);
        let mut i = 0;
        while i < BLOCKS {
            let c = stream * N + i * 256 + t;
            store_half_if(true, x.add(token * D + c), v[i] * k);
            i += 1;
        }
    }
}

/// low: [tokens][LOW_ROWS], and with `split` the other half of each sum after SPLIT tokens; parts from `read_streams`. Grid tokens, block LR.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn read_low(low: *const f32, x: *mut u16, inject: *mut f32, parts: *const f32, split: u32) {
    unsafe {
        let (t, token) = (thread(), block());
        let low = low.add(token * LOW_ROWS);
        let mut sum = load_f32(low.add(t));
        if split != 0 {
            sum += load_f32(low.add(SPLIT * LOW_ROWS + t));
        }
        store_half_if(true, x.add(token * LR + t), silu(sum * (1.0 / HC as f32)));
        let c = t % HC;
        let (mut gate, mut s) = (0.0, 0);
        while s < HC {
            gate += load_f32(parts.add((token * HC + s) * HC + c));
            s += 1;
        }
        store_if(t < HC, inject.add(token * HC + c), gate);
    }
}

/// The gated mean of the streams, as f32 and f16. Grid tokens * BLOCKS, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn read_mixed(streams: *const u16, gate: *const u16, x: *mut f32, half_x: *mut u16) {
    unsafe {
        let (token, c) = (block() / BLOCKS, block() % BLOCKS * 256 + thread());
        let (mut sum, mut s) = (0.0, 0);
        while s < HC {
            let at = token * D + s * N + c;
            sum = fma(load_half(streams.add(at)), sigmoid(load_half(gate.add(at))), sum);
            s += 1;
        }
        let v = sum * (1.0 / HC as f32);
        store_if(true, x.add(token * N + c), v);
        store_half_if(true, half_x.add(token * N + c), v);
    }
}

/// h = silu(gate) * up for rows of [gate FF | up FF]. Grid rows * 2, block FF / 2.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn read_gate(rows: *const f32, h: *mut u16) {
    unsafe {
        let (row, c) = (block() / 2, block() % 2 * (FF / 2) + thread());
        let at = rows.add(row * 2 * FF + c);
        store_half_if(true, h.add(row * FF + c), silu(load_f32(at)) * load_f32(at.add(FF)));
    }
}

/// y = the weighted sum of a token's picks. place: [tokens][PICKS][2], a row of `rows` and the rank whose weight it has.
/// Grid tokens * BLOCKS, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn read_sum(rows: *const f32, place: *const u32, weight: *const f32, y: *mut f32) {
    unsafe {
        let (token, c) = (block() / BLOCKS, block() % BLOCKS * 256 + thread());
        let (mut sum, mut i) = (0.0, 0);
        while i < PICKS {
            let p = load2(place.add((token * PICKS + i) * 2));
            sum = fma(load_f32(weight.add(token * PICKS + p[1] as usize)), load_f32(rows.add(p[0] as usize * N + c)), sum);
            i += 1;
        }
        store_if(true, y.add(token * N + c), sum);
    }
}
