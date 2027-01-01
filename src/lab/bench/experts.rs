//! The experts: checked against the same int8 arithmetic on the CPU, and timed by weight format.

use std::cell::RefCell;

use anyhow::{Result, ensure};

use super::mix::error;
use crate::engine::gpu::{Buffer, Gpu, Module};
use crate::model::*;
use crate::model::pack::{planes, split_q8, to_bf16};
use crate::model::reference::{Reference, sigmoid, silu};

const MAXT: usize = 8;

struct Layer {
    l: usize,
    bits: (usize, usize),
    // router, shared gate and up (2), gate_up planes (4), down planes (4), shared down (2)
    route: [Buffer; 3],
    gate_up: Vec<Buffer>,
    down: Vec<Buffer>,
    x: [Buffer; 3],
    picks: Vec<Vec<f32>>,
    want: Vec<f32>,
    exact: Vec<f32>,
}

/// As the kernels do it: 32 values to int8 and a scale.
fn quantize(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let scale = |b: &[f32]| b.iter().fold(1e-30f32, |m, v| m.max(v.abs())) / 127.0;
    let q = x.chunks(32).flat_map(|b| b.iter().map(|v| (v / scale(b)).round_ties_even() as i8).collect::<Vec<_>>());
    (q.collect(), x.chunks(32).map(scale).collect())
}
fn rounded(x: &[f32]) -> Vec<f32> {
    let (q, s) = quantize(x);
    q.iter().enumerate().map(|(i, q)| *q as f32 * s[i / 32]).collect()
}

/// The output for one token, with x and h rounded to int8.
fn emulate(r: &Reference, m: &Model, l: usize, x: &[f32], picks: &[f32]) -> Result<Vec<f32>> {
    let logits = r.matvec_rows(m.layer(l, "ffn_gate_inp.weight")?, 0, NEXP, x);
    let shared = r.matvec_rows(m.layer(l, "ffn_gate_inp_shexp.weight")?, 0, 1, x)[0];
    let weight: Vec<f32> = picks.iter().map(|&e| (logits[e as usize] - logits[picks[0] as usize]).exp()).collect();
    let sum: f32 = weight.iter().sum();
    let x = rounded(x);
    let mut y = vec![0.0; N];
    let routed = picks.iter().zip(weight).map(|(&e, w)| ("exps", e as usize, w / sum));
    for (kind, e, w) in routed.chain([("shexp", 0, sigmoid(shared))]) {
        let t = |part: &str| m.layer(l, &format!("ffn_{part}_{kind}.weight"));
        let gate = r.matvec_rows(t("gate")?, e * FF, FF, &x);
        let up = r.matvec_rows(t("up")?, e * FF, FF, &x);
        let h: Vec<f32> = gate.iter().zip(up).map(|(g, u)| silu(*g) * u).collect();
        let out = r.matvec_rows(t("down")?, e * N, N, &rounded(&h));
        y.iter_mut().zip(out).for_each(|(y, o)| *y += w * o);
    }
    Ok(y)
}

fn load(gpu: &Gpu, m: &Model, r: &Reference, l: usize, seen: &[(Vec<f32>, Vec<f32>, Vec<f32>)]) -> Result<Layer> {
    let data = |n: &str| Ok::<_, anyhow::Error>(m.gguf.data(m.layer(l, &format!("ffn_{n}.weight"))?));
    let upload = |p: &crate::model::pack::Planes| -> Result<Vec<Buffer>> {
        [&p.low, &p.high, &p.scale, &p.top].into_iter().map(|v| gpu.upload(v)).collect()
    };
    let mut router = to_bf16(data("gate_inp")?)?;
    router.extend(to_bf16(data("gate_inp_shexp")?)?);
    let [mut q, mut s] = split_q8(data("gate_shexp")?);
    let [uq, us] = split_q8(data("up_shexp")?);
    q.extend(uq);
    s.extend(us);

    // each expert's gate rows, then its up rows
    let (gate, up) = (m.layer(l, "ffn_gate_exps.weight")?, m.layer(l, "ffn_up_exps.weight")?);
    ensure!(gate.ty == up.ty, "gate and up of layer {l} have different types");
    let size = gate.bytes / NEXP;
    let both: Vec<u8> = (0..NEXP).flat_map(|e| [gate, up].map(|t| &m.gguf.data(t)[e * size..(e + 1) * size])).flatten().copied().collect();
    let gu = planes(gate.ty, &both)?;
    let down = m.layer(l, "ffn_down_exps.weight")?;
    let dn = planes(down.ty, m.gguf.data(down))?;
    let mut down = upload(&dn)?;
    for p in split_q8(data("down_shexp")?) {
        down.push(gpu.upload(&p)?);
    }

    let x: Vec<f32> = seen.iter().flat_map(|s| s.0.clone()).collect();
    let (xq, xs) = quantize(&x);
    let want = seen.iter().map(|s| emulate(r, m, l, &s.0, &s.1)).collect::<Result<Vec<_>>>()?.concat();
    Ok(Layer {
        l,
        bits: (gu.bits, dn.bits),
        route: [gpu.upload(&router)?, gpu.upload(&q)?, gpu.upload(&s)?],
        gate_up: upload(&gu)?,
        down,
        x: [gpu.upload(&x)?, gpu.upload(&xq)?, gpu.upload(&xs)?],
        picks: seen.iter().map(|s| s.1.clone()).collect(),
        want,
        exact: seen.iter().flat_map(|s| s.2.clone()).collect(),
    })
}

pub struct Loaded(Vec<Layer>);

pub fn prepare(gpu: &Gpu, m: &Model) -> Result<Loaded> {
    const LAYERS: [usize; 6] = [2, 11, 17, 22, 26, 36];
    let seen = RefCell::new(vec![vec![]; m.layers.len()]);
    let part = RefCell::new((vec![], vec![]));
    let mut r = Reference::new(m);
    r.tap = Some(Box::new(|name, l, v| match name {
        "ffn_in" => part.borrow_mut().0 = v.to_vec(),
        "experts" => part.borrow_mut().1 = v.to_vec(),
        "ffn_out" => {
            let (x, picks) = part.take();
            seen.borrow_mut()[l].push((x, picks, v.to_vec()));
        }
        _ => {}
    }));
    for t in [760, 6511, 314, 9338, 369, 11751, 13, 561] {
        r.step(t)?;
    }
    r.tap = None;
    let seen = seen.take();
    Ok(Loaded(LAYERS.iter().map(|&l| load(gpu, m, &r, l, &seen[l])).collect::<Result<_>>()?))
}

pub fn run(gpu: &Gpu, layers: &Loaded, module: &Module) -> Result<()> {
    let layers = &layers.0;
    let zero = |n: usize| gpu.upload(&vec![0u32; n]);
    let rows = MAXT * (TOPK + 1);
    let (logits, weight, plan, counter, y) =
        (zero(MAXT * (NEXP + 1))?, zero(rows)?, zero(PLAN + WIDE * TOPK * (1 + WIDE))?, zero(1)?, zero(MAXT * N)?);
    let (h, hs, shared_h) = (zero(rows * FF / 4)?, zero(rows * FF / 32)?, zero(MAXT * FF)?);

    println!("experts, 1 to {MAXT} tokens: route + gate and up + down = all");
    let mut errors = (0f32, 0f32);
    let mut lines = vec![];
    for bits in [(4, 5), (4, 6), (5, 6), (14, 4)] {
        let set: Vec<&Layer> = layers.iter().filter(|l| l.bits == bits).collect();
        if set.is_empty() {
            continue;
        }
        let mut line = format!("  Q{} Q{}", bits.0, bits.1);
        for t in 1..=MAXT {
            let route = module.kernel(&format!("route_{t}"))?;
            let gate_up = module.kernel(&format!("gate_up_{}_{t}", bits.0))?;
            let down = module.kernel(&format!("down_{}_{t}", bits.1))?;
            let ptr = |b: &[Buffer]| b.iter().map(|b| b.ptr).collect::<Vec<_>>();
            let run = |part: usize, l: &Layer| -> Result<()> {
                let x = ptr(&l.x);
                // SAFETY: experts.rs's parameters, all buffers for MAXT tokens
                unsafe {
                    match part {
                        0 => {
                            let args = [ptr(&l.route), x, vec![logits.ptr, weight.ptr, shared_h.ptr, plan.ptr, counter.ptr]].concat();
                            route.launch(ROUTE_BLOCKS, (256, 1), 1024 + t * 256, &args)
                        }
                        1 => {
                            let args = [ptr(&l.gate_up), vec![x[1], x[2], shared_h.ptr, h.ptr, hs.ptr, plan.ptr]].concat();
                            gate_up.launch((t * TOPK * 16).min(320), (256, 1), t * (N * 5 / 4 + 256), &args)
                        }
                        _ => {
                            let args = [ptr(&l.down), vec![h.ptr, hs.ptr, weight.ptr, plan.ptr, y.ptr]].concat();
                            down.launch(N.div_ceil(DOWN_ROWS), (DOWN_ROWS as u32 * 16, 1), t * (TOPK + 1) * (FF * 5 / 4 + 4), &args)
                        }
                    }
                }
            };
            for l in &set {
                (0..3).try_for_each(|p| run(p, l))?;
                gpu.sync()?;
                let plan = plan.read_f32(PLAN + WIDE * TOPK * (1 + WIDE))?;
                let plan: Vec<i32> = plan.iter().map(|v| v.to_bits() as i32).collect();
                for k in 0..t {
                    for p in 0..TOPK {
                        let job = (0..plan[0] as usize).find(|j| plan[PLAN + WIDE * TOPK + j * WIDE + k] == (k * TOPK + p) as i32);
                        let got = job.map(|j| plan[PLAN + j]);
                        let want = l.picks[k][p] as i32;
                        ensure!(got == Some(want), "layer {}, {t} tokens: pick {p} of token {k} is {got:?}, not {want}", l.l);
                    }
                }
                let y = y.read_f32(t * N)?;
                let e = error(&y, &l.want[..t * N]);
                ensure!(e.0 < 2e-3, "layer {}, {t} tokens: off by {:.1e} (rms {:.1e})", l.l, e.0, e.1);
                errors = (errors.0.max(e.1), errors.1.max(error(&y, &l.exact[..t * N]).1));
            }
            let time = |parts: &[usize]| -> Result<f32> {
                let n = 4 * set.len();
                let all = || (0..n).try_for_each(|i| parts.iter().try_for_each(|&p| run(p, set[i % set.len()])));
                let mut times = (0..9).map(|_| Ok(gpu.time(all)? * 1000.0 / n as f32)).collect::<Result<Vec<_>>>()?;
                times.sort_by(f32::total_cmp);
                Ok(times[times.len() / 2])
            };
            // gate_up and down read the plan and h that the last route and gate_up left
            let all = time(&[0, 1, 2])?;
            let (route, two) = (time(&[0])?, time(&[0, 1])?);
            line += &format!("  {route:.0}+{:.0}+{:.0}={all:.0}", two - route, all - two);
        }
        lines.push(line);
    }
    println!("{}", lines.join("\n"));
    println!("  rms error {:.1e} against the same int8 math; rounding to int8 itself costs {:.1e}", errors.0, errors.1);
    Ok(())
}
