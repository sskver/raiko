//! Runs the GPU beside the CPU reference, every layer from the reference's own streams, so that an error stays in the
//! layer that makes it.

use std::cell::RefCell;

use anyhow::{Result, ensure};

use crate::dflash::DraftReference;
use crate::draft::Drafter;
use crate::engine::{Engine, MAXT};
use crate::model::*;
use crate::reference::Reference;
use crate::sample::{Draft, Sampler};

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
    r.keep = engine.keep;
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
        engine.forward(&prompt[at..at + t], 1, Some(&inputs), Some(&mut tap))?;
        let got = engine.logits(1)?;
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
    undo(engine, prompt)
}

/// Drafts on the GPU and the CPU after every pass.
pub fn drafts(engine: &mut Engine, gpu: &mut Drafter, cpu: &mut DraftReference, prompt: &[usize], sizes: &[usize]) -> Result<()> {
    engine.reset()?;
    let (mut at, mut pass, mut same, mut all, mut worst) = (0, 0, 0, 0, 0f32);
    while at < prompt.len() {
        let t = sizes[pass.min(sizes.len() - 1)].min(prompt.len() - at).min(MAXT);
        pass += 1;
        engine.forward(&prompt[at..at + t], 1, None, None)?;
        at += t;
        let next = engine.top(1, 1)?[0][0].0;
        gpu.context(engine, t)?;
        cpu.context(&engine.taps(t)?);
        let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 1, seed: 0 };
        let pairs = |d: Vec<Draft>| d.iter().map(|d| (d.token, d.sure)).collect::<Vec<_>>();
        let (a, b) = (pairs(gpu.draft(engine, next, &mut sampler, true)?), pairs(cpu.draft(next)?));
        all += b.len();
        for (a, b) in a.iter().zip(&b).take_while(|(a, b)| a.0 == b.0) {
            same += 1;
            worst = worst.max((a.1 - b.1).abs());
        }
        println!("{at} tokens: GPU {a:.2?}\n{:>w$} CPU {b:.2?}", "", w = at.to_string().len() + 8);
    }
    println!("{same} of {all} drafts are the CPU's, their probabilities off by {worst:.3} at most");
    ensure!(same * 10 > all * 8, "the GPU drafts something else");
    Ok(())
}

/// Reads the prompt once in whole passes and once in uneven ones with wrong tokens to take back after each. Both must
/// expect the same.
pub fn undo(engine: &mut Engine, prompt: &[usize]) -> Result<()> {
    let mut all: Vec<Vec<Vec<(usize, f32)>>> = vec![];
    for wrong in [false, true] {
        engine.reset()?;
        let (mut at, mut pass, mut best) = (0, 0, vec![]);
        while at < prompt.len() {
            pass += 1;
            let t = if wrong { pass * 5 % MAXT + 1 } else { MAXT }.min(prompt.len() - at);
            let mut tokens = prompt[at..at + t].to_vec();
            if wrong {
                tokens.resize(MAXT, 1000 + pass);
            }
            let rows = tokens.len();
            engine.forward(&tokens, rows, None, None)?;
            engine.keep(t);
            at += t;
            let top = engine.top(rows, 20)?;
            if pass <= 4 {
                for (row, top) in engine.logits(rows)?.chunks_exact(VOCAB).zip(&top) {
                    let want = crate::reference::top(row, 20);
                    ensure!(top.iter().map(|b| b.0).eq(want.iter().copied()), "the GPU's top 20 is not the host's");
                }
            }
            best.extend(top.into_iter().take(t));
        }
        all.push(best);
    }
    let same = all[0].iter().zip(&all[1]).take_while(|(a, b)| a == b).count();
    println!("wrong tokens taken back: the top 20 logits of {same} of {} tokens are the same to the last bit", prompt.len());
    ensure!(same == prompt.len(), "wrong tokens leave something behind");
    Ok(())
}

/// Reads the prompt in short passes and in long ones, and compares what comes after it, and after one more token.
pub fn read(engine: &mut Engine, prompt: &[usize]) -> Result<()> {
    let mut all: Vec<Vec<f32>> = vec![];
    for long in [false, true, true] {
        engine.reset()?;
        let (start, mut left) = (std::time::Instant::now(), prompt);
        let mut logits = vec![];
        while !left.is_empty() {
            let n = if long { crate::read::pass(left.len(), engine.long.1.most) } else { 0 };
            let taken = if n > 0 { n } else { left.len().min(MAXT) };
            if n > 0 { engine.read(&left[..n], None)? } else { engine.forward(&left[..taken], 1, None, None)? }
            left = &left[taken..];
        }
        let time = start.elapsed().as_secs_f64();
        logits.extend(engine.logits(1)?);
        engine.forward(&[prompt[0]], 1, None, None)?;
        logits.extend(engine.logits(1)?);
        println!("{} passes: {} tokens at {:.0} tok/s", if long { "long" } else { "short" }, prompt.len(), prompt.len() as f64 / time);
        all.push(logits);
    }
    ensure!(all[1] == all[2], "two long passes over the same prompt differ");
    for (name, r) in [("after the prompt", 0..VOCAB), ("one token later", VOCAB..2 * VOCAB)] {
        let (a, b) = (&all[0][r.clone()], &all[1][r]);
        let e = rms(a.iter().zip(b).map(|(a, b)| a - b)) / rms(a.iter().copied());
        let best = |v: &[f32]| crate::reference::top(v, 3).into_iter().map(|i| (i, v[i])).collect::<Vec<_>>();
        println!("{name}: logits off by {e:.1e}; best {:.2?} and {:.2?}", best(a), best(b));
        // short passes round more; `judge` tells which are closer to the truth
        if e.is_nan() || e > 0.5 {
            return by_layer(engine, prompt);
        }
    }
    Ok(())
}

/// Where long passes leave the short ones' way: every layer's results, in the order they are made.
fn by_layer(engine: &mut Engine, prompt: &[usize]) -> Result<()> {
    type Seen = Vec<(String, usize, Vec<f32>)>;
    let n = crate::read::pass(prompt.len(), engine.long.1.most);
    engine.reset()?;
    let mut short: Seen = vec![];
    for part in prompt[..n].chunks(MAXT) {
        let mut i = 0;
        let mut tap = |name: &str, l: usize, v: Vec<f32>| {
            if name != "experts" {
                if short.len() == i {
                    short.push((name.into(), l, vec![]));
                }
                short[i].2.extend(v);
                i += 1;
            }
            Ok(())
        };
        engine.forward(part, 1, None, Some(&mut tap))?;
    }
    engine.reset()?;
    let mut i = 0;
    let mut tap = |name: &str, l: usize, v: Vec<f32>| {
        let want = &short[i];
        ensure!(want.0 == name && want.1 == l, "{name} {l} where {} {} should be", want.0, want.1);
        i += 1;
        let error = |(a, b): (&[f32], &[f32])| rms(a.iter().zip(b).map(|(a, b)| a - b)) / rms(b.iter().copied());
        let errors: Vec<f64> = v.chunks_exact(N).zip(want.2.chunks_exact(N)).map(error).collect();
        let mut sorted = errors.clone();
        sorted.sort_by(f64::total_cmp);
        if l < 4 || l == NL {
            println!("  layer {l} {name:<9} middle {:.1e}, worst {:.1e}, first tokens {:.3?}", sorted[n / 2], sorted[n - 1], &errors[..4]);
        }
        Ok(())
    };
    engine.read(&prompt[..n], Some(&mut tap))?;
    anyhow::bail!("the long passes compute something else")
}

/// Both ways of reading against the CPU's floats, by the last hidden state of every token. Slow: the CPU takes most of
/// a second for a token.
pub fn judge(engine: &mut Engine, m: &Model, prompt: &[usize]) -> Result<()> {
    let prompt = &prompt[..crate::read::pass(prompt.len(), engine.long.1.most)];
    let want = RefCell::new(vec![]);
    let mut r = Reference::new(m);
    r.keep = engine.keep;
    r.tap = Some(Box::new(|name, _, v| {
        if name == "final" {
            want.borrow_mut().push(v.to_vec());
        }
    }));
    for &t in prompt {
        r.step(t)?;
    }
    r.tap = None;
    let want = want.take();
    for (name, long) in [("short", false), ("long", true)] {
        engine.reset()?;
        let mut got = vec![];
        let mut tap = |name: &str, _: usize, v: Vec<f32>| {
            if name == "final" {
                got.extend(v);
            }
            Ok(())
        };
        if long {
            engine.read(prompt, Some(&mut tap))?;
        } else {
            for part in prompt.chunks(MAXT) {
                engine.forward(part, 1, None, Some(&mut tap))?;
            }
        }
        let errors: Vec<f64> = got.chunks_exact(N).zip(&want).map(|(a, b)| rms(a.iter().zip(b).map(|(a, b)| a - b)) / rms(b.iter().copied())).collect();
        let quarters = errors.chunks(errors.len().div_ceil(4)).map(|e| {
            let mut e = e.to_vec();
            e.sort_by(f64::total_cmp);
            (e[e.len() / 2], e[e.len() * 9 / 10])
        });
        println!("{name} passes against the CPU, (middle, 90%) error in each quarter of {} tokens: {:.3?}", prompt.len(), quarters.collect::<Vec<_>>());
    }
    Ok(())
}

/// The first attention layer with tokens in pairs and alone: the same numbers go in, so the same must come out.
pub fn pairs(engine: &mut Engine, prompt: &[usize]) -> Result<()> {
    let mut all: Vec<Vec<f32>> = vec![];
    for pairs in [false, true] {
        engine.reset()?;
        engine.pairs = pairs;
        let mut seen = vec![];
        let mut left = prompt;
        loop {
            let n = crate::read::pass(left.len(), engine.long.1.most);
            if n == 0 {
                break;
            }
            let mut tap = |name: &str, l: usize, v: Vec<f32>| {
                if l == 3 && name == "mixer_out" {
                    seen.extend(v);
                }
                Ok(())
            };
            engine.read(&left[..n], Some(&mut tap))?;
            left = &left[n..];
        }
        all.push(seen);
    }
    let errors: Vec<f64> = all[0].chunks_exact(N).zip(all[1].chunks_exact(N)).map(|(a, b)| rms(a.iter().zip(b).map(|(a, b)| a - b)) / rms(a.iter().copied())).collect();
    let worst = errors.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    let mut sorted = errors.clone();
    sorted.sort_by(f64::total_cmp);
    let bad = errors.iter().filter(|e| **e > 1e-2).count();
    println!("{} tokens in pairs against alone: middle {:.1e}, worst (token, error) {worst:?}", errors.len(), sorted[sorted.len() / 2]);
    ensure!(bad == 0, "{bad} tokens are wrong");
    Ok(())
}
