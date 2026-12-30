//! Runs the GPU beside the CPU reference, every layer from the reference's own streams, so that an error stays in the
//! layer that makes it.

use std::cell::RefCell;

use anyhow::{Result, ensure};

use crate::engine::{Engine, MAXT};
use crate::model::*;
use crate::reference::Reference;

const NAMES: [&str; 6] = ["mixer_in", "mixer_out", "ffn_in", "ffn_out", "final", "experts"];
const FFN_OUT: usize = 3;
const EXPERTS: usize = 5;

fn rms(v: impl Iterator<Item = f32>) -> f64 {
    v.map(|v| (v as f64).powi(2)).sum::<f64>().sqrt()
}

/// `sizes`: how many tokens each pass takes; the last goes on to the end.
pub fn run(engine: &mut Engine, m: &Model, prompt: &[usize], sizes: &[usize]) -> Result<()> {
    // per token: the streams each layer starts from, and the results by name and layer
    type Seen = (Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>);
    let seen: RefCell<Vec<Seen>> = RefCell::new(vec![]);
    let mut r = Reference::new(m);
    r.tap = Some(Box::new(|name, l, v| {
        let mut seen = seen.borrow_mut();
        let Some((streams, results)) = seen.last_mut() else { return };
        if name == "streams" {
            streams.push(v.to_vec());
        } else if let Some(i) = NAMES.iter().position(|n| *n == name) {
            results[i].resize(l + 1, vec![]);
            results[i][l] = v.to_vec();
        }
    }));
    let mut logits = vec![];
    for &t in prompt {
        let mut row = vec![0.0; N];
        m.gguf.row(m.gguf.tensor("token_embd.weight")?, t, &mut row);
        seen.borrow_mut().push((vec![row.repeat(HC)], vec![vec![]; NAMES.len()]));
        logits.push(r.step(t)?);
    }
    r.tap = None;
    let seen = seen.take();

    // worst relative rms error of a token, by name and layer
    let mut worst = vec![vec![(0f64, 0usize); NL + 1]; NAMES.len()];
    // where rounding made another expert the last pick, the outputs cannot be compared
    let (mut picks, mut other) = (0, vec![]);
    let (mut at, mut pass) = (0, 0);
    while at < prompt.len() {
        let t = sizes[pass.min(sizes.len() - 1)].min(prompt.len() - at).min(MAXT);
        pass += 1;
        let inputs: Vec<Vec<f32>> = (0..=NL).map(|l| (at..at + t).flat_map(|p| seen[p].0[l].clone()).collect()).collect();
        let mut output = [0f64; MAXT];
        let mut tap = |name: &str, l: usize, got: Vec<f32>| {
            let i = NAMES.iter().position(|n| *n == name).unwrap_or(0);
            if i == EXPERTS {
                for (k, got) in got.chunks_exact(TOPK).enumerate() {
                    let want = &seen[at + k].1[i][l];
                    let (lost, new): (Vec<_>, Vec<_>) = (want.iter().filter(|e| !got.contains(e)).collect(), got.iter().filter(|e| !want.contains(e)).collect());
                    picks += TOPK;
                    let error = output[k];
                    if lost.is_empty() {
                        if error.is_nan() || error > worst[FFN_OUT][l].0 {
                            worst[FFN_OUT][l] = (error, at + k);
                        }
                    } else {
                        // how far apart the router puts them, in the reference
                        let x = &seen[at + k].1[2][l];
                        let score = |e: f32| r.matvec_rows(m.layer(l, "ffn_gate_inp.weight").expect("checked"), e as usize, 1, x)[0];
                        let gap = score(*lost[0]) - score(*new[0]);
                        other.push((l, at + k, lost.len(), gap, error));
                    }
                }
                return Ok(());
            }
            for (k, got) in got.chunks_exact(N).enumerate() {
                let want = &seen[at + k].1[i][l];
                let e = rms(got.iter().zip(want).map(|(a, b)| a - b)) / rms(want.iter().copied());
                if i == FFN_OUT {
                    output[k] = e;
                    continue;
                }
                // a NaN counts as the worst there is
                if e.is_nan() || e > worst[i][l].0 {
                    worst[i][l] = (e, at + k);
                }
            }
            Ok(())
        };
        let got = engine.forward(&prompt[at..at + t], Some(&inputs), Some(&mut tap))?;
        at += t;
        let want = &logits[at - 1];
        let e = rms(got.iter().zip(want).map(|(a, b)| a - b)) / rms(want.iter().copied());
        println!("{t} tokens to {at}: logits off by {e:.1e}");
    }
    println!("worst error of a layer given exact streams (at token)");
    for (i, name) in NAMES.iter().enumerate().take(EXPERTS) {
        let mut o: Vec<usize> = (0..=NL).collect();
        o.sort_by(|&a, &b| worst[i][b].0.total_cmp(&worst[i][a].0));
        let line: Vec<String> = o[..4].iter().map(|&l| format!("{:.1e} layer {l} ({})", worst[i][l].0, worst[i][l].1)).collect();
        println!("  {name:<10}{}", line.join("   "));
    }
    println!("{} of {picks} expert picks differ (layer, token, how many, score gap, output error):", other.iter().map(|o| o.2).sum::<usize>());
    for (l, t, n, gap, e) in &other {
        println!("  {l}, {t}, {n}, {gap:.4}, {e:.1e}");
    }
    let wrong = |e: f64| e.is_nan() || e > 0.1;
    let bad = other.iter().any(|o| wrong(o.3.abs() as f64)) || worst.iter().flatten().any(|w| wrong(w.0));
    ensure!(!bad, "something is wrong: rounding to int8 costs one or two percent, not this");
    Ok(())
}
