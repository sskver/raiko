//! The hyper-connection read: raiko's one launch against Strata's three.

use std::cell::RefCell;
use std::ffi::c_void;

use anyhow::{Result, ensure};

use crate::gguf::Tensor;
use crate::gpu::{Buffer, Gpu, Module};
use crate::model::*;
use crate::reference::{Reference, sigmoid};

const MAXT: usize = 8;
/// Layers whose weights the timed runs go through, so that none are in the cache.
const LAYERS: usize = 16;

/// Strata's FusedGrArgs (fused_gr.hpp).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StrataToken {
    r: u64,
    r_out: u64,
    apply: bool,
    bo_prev: u64,
    inj_prev: u64,
    w_norm: u64,
    bf16: [u64; 3],
    eps: f32,
    lo: u64,
    rs: u64,
    inject_out: u64,
    mixed: u64,
    q8_down: u64,
    q8_up: u64,
    q8_inject: u64,
    unused: [u64; 4],
}
#[repr(C)]
struct StrataArgs {
    a: [StrataToken; MAXT],
    xn: u64,
    t: i32,
}

struct Weights {
    norm: Buffer,
    // raiko: int8 and scale planes; Strata: ggml's blocks
    planes: [Buffer; 4],
    blocks: [Buffer; 2],
}

fn weights(gpu: &Gpu, m: &Model, l: usize) -> Result<Weights> {
    let planes = |t: &Tensor| -> Result<[Buffer; 2]> {
        let b = m.gguf.data(t).chunks_exact(34);
        let q: Vec<u8> = b.clone().flat_map(|b| &b[2..]).copied().collect();
        let d: Vec<u8> = b.flat_map(|b| &b[..2]).copied().collect();
        Ok([gpu.upload(&q)?, gpu.upload(&d)?])
    };
    let (down, up) = (m.layer(l, "hc_ffn_down_inject.weight")?, m.layer(l, "hc_ffn_up.weight")?);
    let ([a, b], [c, d]) = (planes(down)?, planes(up)?);
    Ok(Weights {
        norm: gpu.upload(m.gguf.data(m.layer(l, "hc_ffn_norm.weight")?))?,
        planes: [a, b, c, d],
        blocks: [gpu.upload(m.gguf.data(down))?, gpu.upload(m.gguf.data(up))?],
    })
}

/// Largest and rms difference, both over the rms of `want`.
fn error(got: &[f32], want: &[f32]) -> (f32, f32) {
    let rms = |v: &mut dyn Iterator<Item = f32>| (v.map(|v| (v * v) as f64).sum::<f64>() / want.len() as f64).sqrt() as f32;
    let scale = rms(&mut want.iter().copied());
    let diff = || got.iter().zip(want).map(|(a, b)| (a - b).abs());
    (diff().fold(0.0, f32::max) / scale, rms(&mut diff()) / scale)
}

pub fn run(gpu: &Gpu, m: &Model, ours: &Module, other: Option<&Module>) -> Result<()> {
    // real streams and outputs from the middle of the model: "The capital of France is Paris. The"
    const L: usize = 20;
    let (streams, last) = (RefCell::new(vec![]), RefCell::new(vec![]));
    let mut r = Reference::new(m);
    r.tap = Some(Box::new(|name, l, v| match (name, l) {
        ("streams", L) => streams.borrow_mut().extend_from_slice(v),
        ("ffn_out", L) => last.borrow_mut().extend_from_slice(v),
        _ => {}
    }));
    for t in [760, 6511, 314, 9338, 369, 11751, 13, 561] {
        r.step(t)?;
    }
    r.tap = None;
    let (streams, last) = (streams.take(), last.take());
    let inject: Vec<f32> = (0..MAXT * HC).map(|i| (i % 7) as f32 - 3.0).collect();

    let hc = |l: usize, n: &str| m.layer(l, &format!("hc_ffn_{n}.weight"));
    let (mut want_r, mut want_x, mut want_i) = (streams.clone(), vec![], vec![]);
    for (t, s) in want_r.chunks_exact_mut(D).enumerate() {
        for (i, s) in s.iter_mut().enumerate() {
            *s += last[t * N + i % N] * 2.0 * sigmoid(inject[t * HC + i / N] / HC as f32);
        }
        let (x, i) = r.mix(s, hc(0, "norm")?, hc(0, "down_inject")?, hc(0, "up")?);
        want_x.extend(x);
        want_i.extend(i);
    }

    let w = (0..LAYERS).map(|l| weights(gpu, m, l)).collect::<Result<Vec<_>>>()?;
    let zero = |n: usize| gpu.upload(&vec![0f32; n]);
    let (rb, lb, ib) = (gpu.upload(&streams)?, gpu.upload(&last)?, gpu.upload(&inject)?);
    let (mixed, mixed_q, mixed_s) = (zero(MAXT * N)?, zero(MAXT * N / 4)?, zero(MAXT * N / 32)?);
    let (out_i, parts, counter) = (zero(MAXT * HC)?, zero(MAXT * (16 * (LR + HC + 1) + LR / 32 + LR / 2))?, zero(2)?);
    let (lo, rs) = (zero(MAXT * LR)?, zero(MAXT * HC)?);

    let check = |name: &str, t: usize| -> Result<(f32, f32)> {
        gpu.sync()?;
        ensure!(counter.read_f32(2)?[1] == 0.0, "{name}: blocks gave up waiting for each other");
        let r = error(&rb.read_f32(t * D)?, &want_r[..t * D]);
        let i = error(&out_i.read_f32(t * HC)?, &want_i[..t * HC]);
        let x = error(&mixed.read_f32(t * N)?, &want_x[..t * N]);
        ensure!(r.0 < 1e-5, "{name}: the streams are off by {:.1e}", r.0);
        ensure!(i.0 < 1e-3 && x.0 < 1e-2, "{name}: mixed off by {:.1e}, inject by {:.1e}", x.0, i.0);
        Ok((x.1, i.1))
    };
    let time = |run: &dyn Fn(usize) -> Result<()>| -> Result<f32> {
        let mut times = (0..25).map(|_| Ok(gpu.time(|| (0..LAYERS).try_for_each(run))? * 1000.0 / LAYERS as f32)).collect::<Result<Vec<_>>>()?;
        times.sort_by(f32::total_cmp);
        Ok(times[times.len() / 2])
    };

    println!("hyper-connection read, 1 to {MAXT} tokens (rms error against exact float math)");
    print!("  rust  ");
    let mut errors = (0f32, 0f32);
    for t in 1..=MAXT {
        let k = ours.kernel(&format!("mix_{t}"))?;
        k.prefer_shared()?;
        let run = |l: usize| {
            let [dq, dd, uq, ud] = &w[l].planes;
            let args = [&rb, &lb, &ib, &w[l].norm, dq, dd, uq, ud, &mixed, &mixed_q, &mixed_s, &out_i, &parts, &counter].map(|b| b.ptr);
            // SAFETY: mix.rs's parameters, all buffers for MAXT tokens
            unsafe { k.launch(64, (1024, 1), t.next_multiple_of(2) * 2304, &args) }
        };
        rb.write(0, &streams)?;
        run(0)?;
        let e = check("rust", t)?;
        // the int8 copy must be the floats, rounded
        let (x, q, s) = (mixed.read_f32(t * N)?, mixed_q.read_f32(t * N / 4)?, mixed_s.read_f32(t * N / 32)?);
        let q = q.iter().flat_map(|v| v.to_le_bytes()).map(|b| b as i8 as f32);
        for (i, (x, q)) in x.iter().zip(q).enumerate() {
            ensure!((x - q * s[i / 32]).abs() <= s[i / 32] * 0.501, "the int8 output is wrong at {i}");
        }
        errors = (errors.0.max(e.0), errors.1.max(e.1));
        print!("{:7.1} us", time(&run)?);
        ensure!(counter.read_f32(2)?[1] == 0.0, "blocks gave up waiting for each other");
    }
    println!("   mixed {:.1e}, inject {:.1e}", errors.0, errors.1);

    let Some(other) = other else { return Ok(()) };
    print!("  strata");
    errors = (0.0, 0.0);
    for t in 1..=MAXT {
        let k = ["down", "mid", "up"].map(|k| other.kernel(&format!("strata_hc_{k}_{t}")));
        let [down, mid, up] = k;
        let (down, mid, up) = (down?, mid?, up?);
        [&down, &mid, &up].iter().try_for_each(|k| k.prefer_shared())?;
        let run = |l: usize| {
            let at = |b: &Buffer, i: usize, n: usize| b.ptr + (i * n * 4) as u64;
            let mut a = StrataArgs { a: [StrataToken::default(); MAXT], xn: 0, t: t as i32 };
            for (i, a) in a.a.iter_mut().enumerate().take(t) {
                *a = StrataToken {
                    r: at(&rb, i, D),
                    r_out: at(&rb, i, D),
                    apply: true,
                    bo_prev: at(&lb, i, N),
                    inj_prev: at(&ib, i, HC),
                    w_norm: w[l].norm.ptr,
                    eps: m.eps,
                    lo: at(&lo, i, LR),
                    rs: at(&rs, i, HC),
                    inject_out: at(&out_i, i, HC),
                    mixed: at(&mixed, i, N),
                    q8_down: w[l].blocks[0].ptr,
                    q8_up: w[l].blocks[1].ptr,
                    q8_inject: w[l].blocks[0].ptr + (LR * D / 32 * 34) as u64,
                    ..StrataToken::default()
                };
            }
            let (part, ssg) = (parts.ptr, parts.ptr + (16 * MAXT * (LR + HC) * 4) as u64);
            let p = |v: *const u64| v.cast_mut().cast::<c_void>();
            let mut args = [(&raw const a).cast_mut().cast::<c_void>(), p(&part), p(&ssg)];
            // SAFETY: the parameters and grids of fused_gr.cu's launch code
            unsafe {
                down.launch_with((LR / 32 + 1, D / 512), (256, 1), 0, &mut args)?;
                mid.launch_with((t, 1), (256, 1), 0, &mut args)?;
                up.launch_with((N / 16, 1), (256, 1), 0, &mut args[..1])
            }
        };
        rb.write(0, &streams)?;
        run(0)?;
        let e = check("strata", t)?;
        errors = (errors.0.max(e.0), errors.1.max(e.1));
        print!("{:7.1} us", time(&run)?);
    }
    println!("   mixed {:.1e}, inject {:.1e}", errors.0, errors.1);
    Ok(())
}
