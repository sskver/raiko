//! Runs the GPU beside the CPU reference, every layer from the reference's own streams, so that an error stays in the
//! layer that makes it.

use std::cell::RefCell;
use std::io::Write;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

use crate::engine::{Engine, fit};
use crate::engine::cache::{Cache, read_prompt};
use crate::engine::far::{Far, LEAST_RING};
use crate::engine::gpu::{Launch, Place};
use crate::engine::sample::{Draft, Sampler};
use crate::engine::spine::{How, Spine, Spoil};
use crate::model::*;
use crate::model::dspine::{READS, STATES};
use crate::model::reference::Reference;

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
    (r.keep, r.small) = (engine.keep, engine.small);
    r.six = engine.six.then(Default::default);
    r.mixers_file = engine.mixers_file.clone();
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
    let mut worst = vec![vec![(0f64, 0usize); m.layers.len() + 1]; NAMES.len()];
    // where rounding made another expert the last pick, the outputs cannot be compared
    let (mut picks, mut other) = (0, vec![]);
    let (mut at, mut pass) = (0, 0);
    while at < prompt.len() {
        let t = sizes[pass.min(sizes.len() - 1)].min(prompt.len() - at);
        let t = fit(t);
        pass += 1;
        let inputs: Vec<Vec<f32>> = (0..=m.layers.len()).map(|l| (at..at + t).flat_map(|p| seen[p].0[l].clone()).collect()).collect();
        let mut output = [0f64; WIDE];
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
        let mut o: Vec<usize> = (0..=m.layers.len()).collect();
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

/// Reads the prompt in passes of MAXT, in passes of WIDE, of all sizes between them, and in those by turns with wrong tokens to take back
/// after each. All must expect the same.
pub fn undo(engine: &mut Engine, prompt: &[usize]) -> Result<()> {
    let mut all: Vec<Vec<Vec<(usize, f32)>>> = vec![];
    let between = |pass: usize| MAXT + 1 + pass % (WIDE - MAXT - 1);
    let ways: [(&dyn Fn(usize) -> usize, bool); 5] = [
        (&|_| MAXT, false), (&|_| WIDE, false), (&between, false), (&|pass| if pass.is_multiple_of(3) { MAXT } else { WIDE }, true), (&between, true),
    ];
    for (size, wrong) in ways {
        engine.reset()?;
        let (mut at, mut pass, mut best) = (0, 0, vec![]);
        while at < prompt.len() {
            pass += 1;
            let size = size(pass);
            let left = prompt.len() - at;
            let t = if wrong { (pass * 7 % size + 1).min(left) } else { fit(left.min(size)) };
            let mut tokens = prompt[at..at + t].to_vec();
            if wrong {
                tokens.resize(size, 1000 + pass);
            }
            let rows = tokens.len();
            engine.forward(&tokens, rows, None, None)?;
            engine.keep(t);
            at += t;
            let top = engine.top(rows, 20)?;
            if pass <= 4 {
                for (row, top) in engine.logits(rows)?.chunks_exact(VOCAB).zip(&top) {
                    let want = crate::model::reference::top(row, 20);
                    ensure!(top.iter().map(|b| b.0).eq(want.iter().copied()), "the GPU's top 20 is not the host's");
                }
            }
            best.extend(top.into_iter().take(t));
        }
        all.push(best);
    }
    for (other, what) in all[1..].iter().zip(["passes of 16", "passes of 9 to 15", "wrong tokens taken back", "the same in passes of 9 to 15"]) {
        let same = all[0].iter().zip(other).take_while(|(a, b)| a == b).count();
        println!("{what}: the top 20 logits of {same} of {} tokens are the same to the last bit as in passes of {MAXT}", prompt.len());
        ensure!(same == prompt.len(), "not the same: {what}");
    }
    Ok(())
}

/// Reads the prompt in short passes and in long ones, and compares what comes after it, and after one more token.
pub fn read(engine: &mut Engine, prompt: &[usize]) -> Result<()> {
    /// the prompt's last tokens come one by one: a few of a hundred are far off, for a rounding can choose another expert, so
    /// the middle one counts. It is 0.12 to 0.15; with all positions of long passes one too high 0.25.
    const TOKENS: usize = 40;
    const FAR: f64 = 0.2;
    let mut all: Vec<Vec<Vec<f32>>> = vec![];
    for (i, long) in [false, true, true].into_iter().enumerate() {
        engine.reset()?;
        let (before, after) = prompt.split_at(prompt.len() - TOKENS);
        let (start, mut left) = (std::time::Instant::now(), before);
        let mut logits = vec![];
        while !left.is_empty() {
            let n = if long { crate::engine::read::pass(left.len(), engine.long.1.most) } else { 0 };
            let taken = if n > 0 { n } else { fit(left.len()) };
            // with somebody to look at it, the last layer does all tokens, and not only the last
            let mut look = |_: &str, _: usize, _: Vec<f32>| Ok(());
            if n > 0 { engine.read(&left[..n], if i == 2 { Some(&mut look) } else { None })? } else { engine.forward(&left[..taken], 1, None, None)? }
            left = &left[taken..];
        }
        let time = start.elapsed().as_secs_f64();
        logits.push(engine.logits(1)?);
        for token in after {
            engine.forward(&[*token], 1, None, None)?;
            logits.push(engine.logits(1)?);
        }
        println!("{} passes: {} tokens at {:.0} tok/s", if long { "long" } else { "short" }, before.len(), before.len() as f64 / time);
        all.push(logits);
    }
    ensure!(all[1] == all[2], "two long passes over the same prompt differ");
    let error = |(a, b): (&Vec<f32>, &Vec<f32>)| rms(a.iter().zip(b).map(|(a, b)| a - b)) / rms(a.iter().copied());
    let mut errors: Vec<f64> = all[0].iter().zip(&all[1]).map(error).collect();
    errors.sort_by(f64::total_cmp);
    let (middle, most) = (errors[errors.len() / 2], errors[errors.len() - 1]);
    println!("logits after the prompt and {TOKENS} more tokens: off by {middle:.3} in the middle, {:.3} at 90%, {most:.3} at most", errors[errors.len() * 9 / 10]);
    if errors.iter().any(|e| e.is_nan()) || middle > FAR {
        by_layer(engine, prompt)?;
        bail!("long passes expect something else than short ones");
    }
    Ok(())
}

/// Where long passes leave the short ones' way: every layer's results, in the order they are made.
fn by_layer(engine: &mut Engine, prompt: &[usize]) -> Result<()> {
    let layers = engine.layers.len();
    type Seen = Vec<(String, usize, Vec<f32>)>;
    let n = crate::engine::read::pass(prompt.len(), engine.long.1.most);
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
        if l < 4 || l == layers {
            println!("  layer {l} {name:<9} middle {:.1e}, worst {:.1e}, first tokens {:.3?}", sorted[n / 2], sorted[n - 1], &errors[..4]);
        }
        Ok(())
    };
    engine.read(&prompt[..n], Some(&mut tap))?;
    anyhow::bail!("the long passes compute something else")
}

/// The CPU's last hidden state for every token.
pub fn truth(m: &Model, prompt: &[usize], keep: usize, noise: f32, mut see: impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
    let last = RefCell::new(vec![]);
    let mut r = Reference::new(m);
    r.keep = keep;
    r.noise = noise;
    r.tap = Some(Box::new(|name, _, v| {
        if name == "final" {
            *last.borrow_mut() = v.to_vec();
        }
    }));
    for &t in prompt {
        r.step(t)?;
        see(&last.borrow())?;
    }
    Ok(())
}
/// The same into a file: how many blocks attention kept, then for each token its number and f32 [N].
pub fn write_truth(m: &Model, prompt: &[usize], keep: usize, noise: f32, path: &str) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(&(keep as u32).to_le_bytes())?;
    let mut tokens = prompt.iter();
    truth(m, prompt, keep, noise, |v| {
        let token = tokens.next().map_or(0, |t| *t as u32);
        let bytes: Vec<u8> = token.to_le_bytes().into_iter().chain(v.iter().flat_map(|v| v.to_le_bytes())).collect();
        Ok(f.write_all(&bytes)?)
    })
}
fn read_truth(path: &str, prompt: &[usize], keep: usize) -> Result<Vec<Vec<f32>>> {
    let words: Vec<u32> = std::fs::read(path)?.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    ensure!(words.first() == Some(&(keep as u32)), "{path} was made with another number of blocks");
    let rows = words[1..].chunks_exact(N + 1);
    ensure!(rows.clone().zip(prompt).all(|(row, t)| row[0] as usize == *t), "{path} is about other tokens");
    Ok(rows.take(prompt.len()).map(|row| row[1..].iter().map(|v| f32::from_bits(*v)).collect()).collect())
}

/// Both ways of reading against the CPU's floats, by the last hidden state of every token. Slow: the CPU takes most of
/// a second for a token.
/// `known`: what `truth` wrote for these tokens, or for more.
pub fn judge(engine: &mut Engine, m: &Model, prompt: &[usize], known: Option<&str>) -> Result<()> {
    let want = match known {
        Some(path) => read_truth(path, prompt, engine.keep)?,
        None => {
            let mut want = vec![];
            truth(m, prompt, engine.keep, 0.0, |v| {
                want.push(v.to_vec());
                Ok(())
            })?;
            want
        }
    };
    let prompt = &prompt[..crate::engine::read::pass(want.len(), engine.long.1.most)];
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
        // a middle hides what happens to a few, so they are counted
        let (far, wrong) = (errors.iter().filter(|e| **e > 0.5).count(), errors.iter().filter(|e| e.is_nan() || **e > 1.0).count());
        println!("  {far} tokens off by more than 0.5, {wrong} by more than 1");
        // do both still expect the same token? For the worst, and for some of all
        let mut order: Vec<usize> = (0..errors.len()).collect();
        order.sort_by(|&a, &b| errors[b].total_cmp(&errors[a]));
        let head = Reference::new(m);
        let best = |x: &[f32]| -> Result<[(usize, f32); 2]> {
            let logits = head.matvec(m.gguf.tensor("output.weight")?, x);
            let top = crate::model::reference::top(&logits, 2);
            Ok([(top[0], logits[top[0]]), (top[1], logits[top[1]])])
        };
        let row = |t: usize| Ok::<_, anyhow::Error>((best(&got[t * N..][..N])?, best(&want[t])?));
        for &t in &order[..wrong.min(8)] {
            let (a, b) = row(t)?;
            println!("  token {t} ({}): off by {:.2}, sizes {:.0} and {:.0}; best {a:.2?}, the CPU's {b:.2?}", prompt[t], errors[t], rms(got[t * N..][..N].iter().copied()), rms(want[t].iter().copied()));
        }
        let some: Vec<usize> = (0..errors.len()).step_by(30).collect();
        let mut same = 0;
        for &t in &some {
            let (a, b) = row(t)?;
            same += (a[0].0 == b[0].0) as usize;
        }
        println!("  the likeliest next token is the same for {same} of {} tokens", some.len());
        // some 6% of all are far off by chance (LAB.md)
        ensure!(far * 10 < errors.len(), "{name} passes compute something else than the CPU");
    }
    Ok(())
}

/// The recurrent layers' states after a prompt in long passes, 64 tokens at a time and each alone, against the same in f64.
pub fn chunks(engine: &mut Engine, prompt: &[usize]) -> Result<()> {
    let which: Vec<usize> = engine.m.layers.iter().enumerate().filter(|(_, k)| **k == Kind::Recurrent).map(|(l, _)| l).collect();
    let mut bad = 0;
    for l in [which[0], which[which.len() / 2], which[which.len() - 1]] {
        // the exact states, and how far off each way is: the state, and what comes out of it, tokens' worst
        let mut line = vec![];
        for chunks in [false, true] {
            engine.reset()?;
            engine.chunks = chunks;
            let mut exact = vec![0f64; NVH * HS * HS];
            let (mut left, mut worst, mut all) = (prompt, (0f64, 0), vec![]);
            loop {
                let n = crate::engine::read::pass(left.len(), engine.long.1.most);
                if n == 0 {
                    break;
                }
                let at = prompt.len() - left.len();
                engine.spy = Some((l, RefCell::new(vec![])));
                engine.read(&left[..n], None)?;
                let (_, seen) = engine.spy.take().context("no spy")?;
                let seen = seen.into_inner();
                let [ready, y] = &seen[..] else { bail!("layer {l} shows nothing") };
                let wide = NCH + 128;
                let want: Vec<Vec<f64>> = exact
                    .par_chunks_exact_mut(HS * HS)
                    .enumerate()
                    .map(|(h, s)| {
                        let mut out = vec![0f64; n * HS];
                        for (row, out) in ready.chunks_exact(wide).zip(out.chunks_exact_mut(HS)) {
                            let (q, k) = (&row[h % NKH * HS..][..HS], &row[(NKH + h % NKH) * HS..][..HS]);
                            let v = &row[(2 * NKH + h) * HS..][..HS];
                            let (beta, keep) = (row[NCH + NKH + h] as f64, row[NCH + NKH + NVH + h] as f64);
                            for ((s, v), out) in s.chunks_exact_mut(HS).zip(v).zip(out) {
                                let ks: f64 = s.iter().zip(k).map(|(s, k)| s * *k as f64).sum();
                                let d = beta * (*v as f64 - keep * ks);
                                s.iter_mut().zip(k).for_each(|(s, k)| *s = *s * keep + *k as f64 * d);
                                *out = s.iter().zip(q).map(|(s, q)| s * *q as f64).sum();
                            }
                        }
                        out
                    })
                    .collect();
                for t in 0..n {
                    let (mut off, mut size) = (0.0, 0.0);
                    for (h, want) in want.iter().enumerate() {
                        for (a, b) in y[(t * NVH + h) * HS..][..HS].iter().zip(&want[t * HS..][..HS]) {
                            off += (*a as f64 - b).powi(2);
                            size += b * b;
                        }
                    }
                    let e = (off / size).sqrt();
                    all.push(e);
                    if e.is_nan() || e > worst.0 {
                        worst = (e, at + t);
                    }
                }
                left = &left[n..];
            }
            all.sort_by(f64::total_cmp);
            line.push(format!("{} middle {:.1e} worst {:.1e} at {}", if chunks { "in chunks" } else { "each alone" }, all[all.len() / 2], worst.0, worst.1));
            // a hundredth is what other roundings cost
            bad += all.iter().filter(|e| e.is_nan() || **e > 1e-2).count();
        }
        println!("layer {l} against f64: {}", line.join("; "));
    }
    engine.chunks = true;
    ensure!(bad == 0, "{bad} tokens are wrong");
    Ok(())
}

/// The first attention layer with tokens in pairs and alone: the same numbers go in, so the same must come out.
pub fn pairs(engine: &mut Engine, prompt: &[usize]) -> Result<()> {
    let Some(first) = engine.m.layers.iter().position(|k| *k == Kind::Attention) else {
        return Ok(());
    };
    let mut all: Vec<Vec<f32>> = vec![];
    for pairs in [false, true] {
        engine.reset()?;
        engine.pairs = pairs;
        let mut seen = vec![];
        let mut left = prompt;
        loop {
            let n = crate::engine::read::pass(left.len(), engine.long.1.most);
            if n == 0 {
                break;
            }
            let mut tap = |name: &str, l: usize, v: Vec<f32>| {
                if l == first && name == "mixer_out" {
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

/// Reads two prompts and goes on with each, then comes back to both from snapshots, in several ways. What the model
/// expects then, and what the drafter drafts, must be the same to the last bit.
pub fn cache(e: &mut Engine, spine: Option<&Spine>, prompts: &[Vec<usize>], place: Place) -> Result<()> {
    const MORE: usize = 24;
    ensure!(prompts.len() == 2 && prompts.iter().all(|p| p.len() > 200), "two prompts of more than 200 tokens");
    let gpu = e.gpu.clone();
    let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
    // the second goes on like the first for a while, and parts from it in the middle of a chunk and of an index block
    let same = (prompts[0].len() * 2 / 3) | 1;
    let forked: Vec<usize> = prompts[0][..same].iter().chain(&prompts[1][..prompts[1].len().min(3000)]).copied().collect();
    let all = [&prompts[0], &prompts[1], &forked];
    let mut run = |e: &mut Engine, cache: &mut Cache, p: &[usize]| -> Result<(usize, f64, Vec<u32>)> {
        let start = std::time::Instant::now();
        let known = read_prompt(e, Some(cache), p, &[same.min(p.len()), p.len() - 5], false)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let mut seen: Vec<u32> = e.logits(1)?.iter().map(|v| v.to_bits()).collect();
        let mut token = e.top(1, 1)?[0][0].0;
        for _ in 0..MORE {
            // a draft, wrong tokens to take back, and the next pass
            if let Some(d) = spine {
                let how = How { sampler: &mut sampler, likeliest: true, least: 0.0, told: &[] };
                seen.extend(d.drafts(e, token, how)?.iter().flat_map(|d| [d.token as u32, d.sure.to_bits()]));
            }
            e.forward(&[token, 1000, 2000], 3, None, None)?;
            let next = e.top(3, 1)?[0][0].0;
            seen.extend(e.logits(3)?[..VOCAB].iter().map(|v| v.to_bits()));
            e.keep(1);
            token = next;
        }
        // the end of an answer
        cache.save(e, false)?;
        Ok((known, ms, seen))
    };
    // the first once more, with its answer and something new: goes on after an answer
    e.reset()?;
    let mut cache = Cache::new(&gpu, place, 4 << 30);
    run(e, &mut cache, all[0])?;
    let answered = e.c.tokens.len();
    let longer: Vec<usize> = e.c.tokens.iter().chain(&prompts[1][..100]).copied().collect();
    // the GPU still has all of it, so this does without a snapshot
    let (known, _, after) = run(e, &mut cache, &longer)?;
    ensure!(known == answered, "knew {known} of {answered} tokens it had just seen");
    drop(cache);

    let mut want = vec![];
    for (i, p) in all.iter().enumerate() {
        // a new cache knows nothing
        e.reset()?;
        let (known, ms, seen) = run(e, &mut Cache::new(&gpu, place, 8 << 30), p)?;
        ensure!(known == 0, "knew {known} tokens of prompt {i} from nowhere");
        println!("prompt {i}: {} tokens, {ms:.0} ms", p.len());
        want.push(seen);
    }
    want.push(after);
    let all = [all[0], all[1], all[2], &longer];
    // a pass that fails halfway must not leave anything behind
    e.reset()?;
    let mut cache = Cache::new(&gpu, place, 4 << 30);
    run(e, &mut cache, all[0])?;
    let mut fail = |_: &str, l: usize, _: Vec<f32>| if l == 5 { bail!("on purpose") } else { Ok(()) };
    ensure!(e.forward(&[1000, 2000], 1, None, Some(&mut fail)).is_err() && e.forward(&[1000], 1, None, None).is_err(), "went on after a failed pass");
    let (known, _, seen) = run(e, &mut cache, all[0])?;
    ensure!(known > 0 && seen == want[0], "a failed pass leaves something behind");
    println!("after a failed pass: knew {known}, and the same comes out");
    drop(cache);

    // all in one cache with much room, then with little, so that it has to drop things
    for (limit, order) in [(4 << 30, &[0, 1, 3, 0, 2, 0, 1, 2, 2, 3, 1][..]), (700 << 20, &[0, 1, 0, 2, 0, 1, 2, 2, 1])] {
        e.reset()?;
        let mut cache = Cache::new(&gpu, place, limit);
        for &i in order {
            let (known, ms, seen) = run(e, &mut cache, all[i])?;
            let wrong = seen.iter().zip(&want[i]).filter(|(a, b)| a != b).count();
            println!("room for {} MB: prompt {i}, knew {known} of {}, {ms:.0} ms, {} snapshots, {} MB; {wrong} values differ", limit >> 20, all[i].len(), cache.snapshots(), cache.taken() >> 20);
            ensure!(i != 3 || known >= answered, "it forgot the answer");
            ensure!(wrong == 0 && cache.taken() <= limit, "the cache changes what the model expects, or takes too much");
        }
    }
    Ok(())
}

/// Everything DSpine 2 is given, by name, as bits.
fn inputs(e: &Engine, spine: &Spine, anchor: usize) -> Result<Vec<(String, Vec<u32>)>> {
    let bits = |v: Vec<f32>| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mut all = spine.given(&spine.look(e, anchor)?)?;
    for l in READS {
        let cells = all.iter().find(|a| a.0 == format!("cells {l}")).map(|a| a.1.clone()).unwrap_or_default();
        for (what, b) in ["keys", "values"].iter().zip(e.memory(l)) {
            // 4 bytes in each
            let row = e.kv_row() / 4;
            let rows = b.read_f32(e.c.tokens.len() * row)?;
            all.push((format!("{what} {l}"), cells.iter().flat_map(|p| bits(rows[*p as usize * row..][..row].to_vec())).collect()));
        }
    }
    for l in STATES {
        let [state, log] = e.memory(l);
        let (mut state, log) = (state.read_f32(NVH * HS * HS)?, log.read_f32(WIDE * NVH * LOG)?);
        for (h, state) in state.chunks_exact_mut(HS * HS).enumerate() {
            for log in log.chunks_exact(LOG).skip(h).step_by(NVH).take(e.c.logged) {
                for (state, delta) in state.chunks_exact_mut(HS).zip(&log[HS..]) {
                    state.iter_mut().zip(log).for_each(|(s, key)| *s = key.mul_add(*delta, *s * log[2 * HS]));
                }
            }
        }
        all.push((format!("state {l}"), bits(state)));
    }
    Ok(all)
}

/// Goes through a text with wrong drafts of all kinds, and leaves and comes back once. After each pass DSpine 2 must be given
/// what a clean run of only the right tokens gives it, to the last bit, and draft the same.
pub fn live(e: &mut Engine, spine: &Spine, text: &[usize]) -> Result<()> {
    // tokens in a pass, and how many of them are right
    const PASSES: [(usize, usize); 12] = [(1, 1), (2, 1), (8, 1), (8, 8), (16, 1), (16, 16), (8, 3), (16, 9), (4, 1), (4, 2), (16, 2), (16, 14)];
    ensure!(text.len() > 2300, "a text of more than 2300 tokens");
    let mut worst = 0;
    // from nothing, past the 2048 tokens after which attention chooses, and the same from a snapshot
    for (name, start, most, leave) in [("from the first token", 0, 90, false), ("past 2048 tokens", 2030, 90, false), ("after a snapshot", 2101, 50, true)] {
        let mut all: Vec<Vec<(usize, Vec<_>, Vec<_>)>> = vec![];
        for wrong in [true, false] {
            let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
            e.reset()?;
            while e.c.tokens.len() < start {
                let left = start - e.c.tokens.len();
                let n = crate::engine::read::pass(left, e.long.1.most);
                if n > 0 { e.read(&text[e.c.tokens.len()..][..n], None)? } else { e.forward(&text[e.c.tokens.len()..][..fit(left)], 1, None, None)? }
            }
            let mut seen = vec![];
            let mut look = |e: &Engine| -> Result<()> {
                let n = e.c.tokens.len();
                let inputs = inputs(e, spine, text[n])?;
                seen.push((n, inputs, spine.drafts(e, text[n], How { sampler: &mut sampler, likeliest: true, least: 0.0, told: &[] })?.iter().map(|d| (d.token, d.sure.to_bits())).collect()));
                Ok(())
            };
            if wrong {
                for (i, (size, right)) in PASSES.iter().cycle().enumerate() {
                    let n = e.c.tokens.len();
                    if n >= start + most {
                        break;
                    }
                    let mut tokens = text[n..n + right].to_vec();
                    tokens.resize(*size, 1000 + i);
                    e.forward(&tokens, *size, None, None)?;
                    e.keep(*right);
                    if leave && i == 4 {
                        let mut cache = Cache::new(&e.gpu, Place::Ram, 2 << 30);
                        cache.save(e, false)?;
                        // somebody else's text in between
                        e.reset()?;
                        e.forward(&text[500..516], 1, None, None)?;
                        let known = cache.resume(e, &text[..n + right + 1])?;
                        ensure!(known == n + right, "came back to {known} tokens, not {}", n + right);
                    }
                    look(e)?;
                }
            } else {
                for (n, ..) in &all[0] {
                    while e.c.tokens.len() < *n {
                        let at = e.c.tokens.len();
                        e.forward(&text[at..at + fit(n - at)], 1, None, None)?;
                    }
                    look(e)?;
                }
            }
            all.push(seen);
        }
        let mut other = vec![];
        for ((n, a, drafts), (_, b, clean)) in all[0].iter().zip(&all[1]) {
            other.extend(a.iter().zip(b).filter(|(a, b)| a != b).map(|(a, _)| format!("{} at {n}", a.0)));
            if drafts != clean {
                other.push(format!("drafts at {n}"));
            }
        }
        println!("{name}: {} places, {} things that differ from a clean run {:?}", all[0].len(), other.len(), &other[..other.len().min(8)]);
        worst += other.len();
    }
    ensure!(worst == 0, "wrong drafts leave something behind");
    Ok(())
}

/// Kernels that compute something else are often fast. So before anything is timed: the logits of the prompt's last WIDE tokens in
/// passes of each size, all to the last bit, and of a token after them, which has the states in it. They must be those of
/// testdata/passes.txt: a line for a prompt, its number and theirs.
fn known(e: &mut Engine, prompt: &[usize], n: usize, sizes: &[usize]) -> Result<()> {
    // FNV-1a
    let add = |h: u64, v: u32| (h ^ v as u64).wrapping_mul(0x100_0000_01b3);
    const START: u64 = 0xcbf2_9ce4_8422_2325;
    let name = prompt.iter().fold(START, |h, t| add(h, *t as u32));
    let mut seen = vec![];
    for &size in sizes {
        e.reset()?;
        e.read(&prompt[..n], None)?;
        let mut sum = START;
        for part in prompt[n..n + WIDE].chunks(size).chain([&prompt[..1]]) {
            // 16 tokens in threes end with one
            for part in part.chunks(crate::engine::fit(part.len())) {
                e.forward(part, part.len(), None, None)?;
                sum = e.logits(part.len())?.iter().fold(sum, |h, v| add(h, v.to_bits()));
            }
        }
        seen.push(sum);
    }
    ensure!(seen.iter().all(|s| *s == seen[0]), "passes of other sizes ({sizes:?}) make other logits: {seen:x?}. No times for that");
    let line = format!("{name:016x} {:016x}", seen[0]);
    ensure!(
        include_str!("../../testdata/passes.txt").lines().any(|l| l == line),
        "the logits are not the known ones, so there are no times. If they were meant to change and `raiko test` passes, this belongs in testdata/passes.txt:\n{line}"
    );
    println!("the same logits as in testdata/passes.txt, for all sizes");
    e.reset()?;
    e.read(&prompt[..n], None)
}

/// What a kernel does, without the tokens of its pass and the bits of its weights. `many`: it runs in as many blocks as the head.
pub fn kind(name: &str, many: bool, t: usize) -> &str {
    // a wide pass does some things in halves
    let name = [t, MAXT].iter().find_map(|t| name.strip_suffix(&format!("_{t}"))).unwrap_or(name);
    match name {
        "dense_2048" if many => "head",
        _ if name.starts_with("gate_up") => "gate_up",
        _ if name.starts_with("down") => "down",
        _ => name,
    }
}

/// What short passes of 1 to WIDE tokens spend their time on, after a prompt. No check, but it belongs to them.
pub fn passes(e: &mut Engine, prompt: &[usize]) -> Result<()> {
    const TIMES: usize = 20;
    e.reset()?;
    let n = crate::engine::read::pass(prompt.len() - WIDE, e.long.1.most);
    e.read(&prompt[..n], None)?;
    let gpu = e.gpu.clone();
    let mut rows: Vec<(String, usize, Vec<f32>)> = vec![];
    let sizes = [1, 2, 3, 4, 5, 6, 7, MAXT, WIDE];
    known(e, prompt, n, &sizes)?;
    // how much of the passes of real work each size is (`raiko work`, LAB.md)
    const SHARES: [f32; 9] = [0.001, 0.069, 0.221, 0.165, 0.111, 0.072, 0.059, 0.246, 0.056];
    let mut totals = vec![];
    for (i, &t) in sizes.iter().enumerate() {
        let next = &prompt[n..n + t];
        let pass = |e: &mut Engine| -> Result<()> {
            e.forward(next, t, None, None)?;
            e.keep(0);
            Ok(())
        };
        pass(e)?;
        let start = std::time::Instant::now();
        (0..TIMES).try_for_each(|_| pass(e))?;
        totals.push(start.elapsed().as_secs_f32() * 1e3 / TIMES as f32);
        for _ in 0..TIMES {
            for (name, ms) in gpu.watch(|| pass(e))? {
                // the size is part of many names, and the bits of some
                let (name, blocks) = name.split_once(" in ").unwrap_or((&name, ""));
                let name = kind(name, blocks == "640", t).to_string();
                let at = rows.iter().position(|r| r.0 == name).unwrap_or_else(|| {
                    rows.push((name, 0, vec![0.0; sizes.len()]));
                    rows.len() - 1
                });
                rows[at].1 += (i == 0) as usize;
                rows[at].2[i] += ms / TIMES as f32;
            }
        }
    }
    // what its reads alone would take, at the speed that the V100 reaches
    const SPEED: f32 = 880e6;
    let mut gaps = vec![];
    for t in [1, 3, MAXT] {
        let mut used = vec![];
        e.forward(&prompt[n..n + t], t, None, Some(&mut |name: &str, _: usize, mut v: Vec<f32>| {
            if name == "experts" {
                v.sort_by(f32::total_cmp);
                v.dedup();
                used.push(v.len());
            }
            Ok(())
        }))?;
        let i = sizes.iter().position(|s| *s == t).context("a size that was not timed")?;
        gaps.push(rows.iter().map(|r| (r.2[i], e.reads(&r.0, t, &used) as f32 / SPEED)).collect::<Vec<_>>());
        println!("{t} tokens use {:.1} experts in a layer", used.iter().sum::<usize>() as f32 / used.len() as f32);
        e.keep(0);
    }
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|a, b| (gaps[2][*b].0 - gaps[2][*b].1).total_cmp(&(gaps[2][*a].0 - gaps[2][*a].1)));
    println!("ms, of which reading at 880 GB/s, and the rest: for 1, 3 and {MAXT} tokens; launches");
    for i in order.into_iter().filter(|i| rows[*i].1 > 0 && !rows[*i].0.starts_with('(')) {
        let each = gaps.iter().map(|g| format!("{:>8.3} {:>6.3} {:>6.3} |", g[i].0, g[i].1, g[i].0 - g[i].1)).collect::<String>();
        println!("  {:<28}{each} {:>4}", rows[i].0, rows[i].1 / TIMES);
    }
    let sums = gaps.iter().map(|g| g.iter().fold((0.0, 0.0), |s, g| (s.0 + g.0, s.1 + g.1)));
    println!("  {:<28}{}", "all", sums.map(|s| format!("{:>8.3} {:>6.3} {:>6.3} |", s.0, s.1, s.0 - s.1)).collect::<String>());

    let last = sizes.len() - 1;
    rows.sort_by(|a, b| b.2[last].total_cmp(&a.2[last]));
    println!("ms a pass, for {sizes:?} tokens after {n}; launches; us a launch for 1 and {WIDE}");
    for (name, count, ms) in &rows {
        let count = (count / TIMES).max(1);
        let each = |ms: f32| ms * 1e3 / count as f32;
        println!("  {name:<20} {}  {count:>4}  {:>6.1} {:>6.1}", ms.iter().map(|m| format!("{m:>7.3}")).collect::<String>(), each(ms[0]), each(ms[last]));
    }
    let sum = |i: usize| rows.iter().map(|r| r.2[i]).sum::<f32>();
    println!("  {:<20} {}  {:>4}", "all, watched", (0..sizes.len()).map(|i| format!("{:>7.3}", sum(i))).collect::<String>(), rows.iter().map(|r| r.1 / TIMES).sum::<usize>());
    println!("  a pass of real work: {:.3} ms", totals.iter().zip(SHARES).map(|(ms, share)| ms * share).sum::<f32>());
    println!("  {:<20} {}", "a pass, not watched", totals.iter().map(|m| format!("{m:>7.3}")).collect::<String>());
    Ok(())
}

/// Does the launches of a pass again: as in the pass, those of each kernel in a row through all layers, and one of them many
/// times. The first differ by what is cold when another kernel was there before, the last two by the weights.
pub fn replay(e: &mut Engine, prompt: &[usize], t: usize) -> Result<()> {
    const TIMES: usize = 15;
    e.reset()?;
    let n = crate::engine::read::pass(prompt.len() - WIDE, e.long.1.most);
    e.read(&prompt[..n], None)?;
    let gpu = e.gpu.clone();
    e.forward(&prompt[n..n + t], t, None, None)?;
    e.keep(0);
    let mut all = gpu.record(|| e.forward(&prompt[n..n + t], t, None, None))?;
    // every layer's own plan, for the experts do not come after their `route` any more
    let plan = e.plan();
    let mut plans = vec![];
    for l in &mut all {
        // SAFETY: all of it is still there
        unsafe { gpu.again(l)? };
        if l.name.starts_with("route") {
            let copy = gpu.alloc(plan.bytes)?;
            copy.copy(0, plan, plan.bytes)?;
            plans.push(copy);
        } else if let (Some(copy), true) = (plans.last(), l.name.starts_with("gate_up") || l.name.starts_with("down")) {
            l.args.iter_mut().filter(|a| **a == plan.ptr).for_each(|a| *a = copy.ptr);
        }
    }
    // the bits of the experts' matrices are in the names, but it is the same work
    let kind = |l: &Launch| {
        let name = l.name.strip_suffix(&format!("_{t}")).unwrap_or(&l.name);
        if name == "dense_2048" && l.args[5] == VOCAB as u64 { "head".into() } else { name.to_string() }
    };
    let mut kinds: Vec<String> = vec![];
    all.iter().map(kind).for_each(|k| if !kinds.contains(&k) { kinds.push(k) });
    // the middle time of a launch of each kind, with an event after each; and without, for a row
    let run = |list: &[&Launch]| -> Result<Vec<f32>> {
        // SAFETY: as above
        let mut runs = (0..TIMES).map(|_| gpu.watch(|| list.iter().try_for_each(|l| unsafe { gpu.again(l) }))).collect::<Result<Vec<_>>>()?;
        Ok((0..list.len()).map(|i| {
            runs.sort_by(|a, b| a[i].1.total_cmp(&b[i].1));
            runs[TIMES / 2][i].1 * 1e3
        }).collect())
    };
    let bare = |list: &[&Launch]| -> Result<f32> {
        let mut each = vec![];
        for _ in 0..TIMES {
            // SAFETY: as above
            each.push(gpu.time(|| list.iter().try_for_each(|l| unsafe { gpu.again(l) }))? * 1e3 / list.len() as f32);
        }
        each.sort_by(f32::total_cmp);
        Ok(each[TIMES / 2])
    };
    let whole: Vec<&Launch> = all.iter().collect();
    let (pass, bare_pass) = (run(&whole)?, bare(&whole)? * all.len() as f32);
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    println!("{t} tokens after {n}: us a launch");
    println!("  {:<20} {:>4} {:>8} {:>8} {:>8} | {:>7} {:>7} | {:>8} {:>8}", "", "", "in pass", "in a row", "the same", "code", "weights", "row bare", "same bare");
    let mut sums = [0f32; 5];
    for k in &kinds {
        let mine: Vec<usize> = (0..all.len()).filter(|i| kind(&all[*i]) == *k).collect();
        let row: Vec<&Launch> = mine.iter().map(|i| &all[*i]).collect();
        // one launch of each layer's, many times, for not all choose the same number of experts
        let mut same = vec![];
        let mut same_bare = vec![];
        for l in row.iter().step_by(row.len().div_ceil(5)) {
            let many = vec![*l; 40];
            same.push(mean(&run(&many)?[1..]));
            same_bare.push(bare(&many)?);
        }
        let v = [mean(&mine.iter().map(|i| pass[*i]).collect::<Vec<_>>()), mean(&run(&row)?), mean(&same), bare(&row)?, mean(&same_bare)];
        println!("  {k:<20} {:>4} {:>8.1} {:>8.1} {:>8.1} | {:>7.1} {:>7.1} | {:>8.1} {:>8.1}", row.len(), v[0], v[1], v[2], v[0] - v[1], v[1] - v[2], v[3], v[4]);
        sums.iter_mut().zip(v).for_each(|(s, v)| *s += v * row.len() as f32 / 1e3);
    }
    println!("  ms, all: in the pass {:.2}, in rows {:.2}, the same {:.2}; bare: pass {:.2}, rows {:.2}, the same {:.2}", sums[0], sums[1], sums[2], bare_pass / 1e3, sums[3], sums[4]);
    e.c.broken = true;
    Ok(())
}

/// The time at the places of a kernel that call `stamp`, for all blocks of all its launches in a pass. The pass before kept all
/// its tokens, so recurrent states have a log to learn from.
pub fn stamps(e: &mut Engine, prompt: &[usize], t: usize, spine: Option<&Spine>) -> Result<()> {
    const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/stamps.ptx"));
    const ROW: usize = 16;
    const MHZ: f64 = 1380.0;
    e.reset()?;
    let n = crate::engine::read::pass(prompt.len() - 2 * WIDE, e.long.1.most);
    e.read(&prompt[..n], None)?;
    let gpu = e.gpu.clone();
    e.forward(&prompt[n..n + t], t, None, None)?;
    let mut all = gpu.record(|| e.forward(&prompt[n + t..n + 2 * t], t, None, None))?;
    if let Some(spine) = spine {
        let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
        all.extend(gpu.record(|| spine.drafts(e, prompt[n + 2 * t], How { sampler: &mut sampler, likeliest: true, least: 0.0, told: &[] }).map(|_| ()))?);
    }
    let modules = [gpu.module(PTX, Some(64))?, gpu.module(PTX, Some(128))?];
    for (kind, places) in [
        ("mix", &["", "start", "first weight", "last weight", "inputs", "met", "rounded", "down done", "GRID", "low done", "GRID", "low here", "up done", "end"][..]),
        ("route", &["", "start", "first weight", "last weight", "rows done", "last: all in", "last: picked", "last: end"]),
        ("recurrent", &["", "start", "state here", "conv done", "gates done", "factors", "tokens done", "GRID", "end"]),
        ("spine_look", &["", "start", "queries", "keys here", "scores", "weights", "values here", "end"]),
    ] {
        // as in engine.rs
        let module = &modules[(kind != "mix") as usize];
        let name = if kind.starts_with("spine") { kind.to_string() } else { format!("{kind}_{t}") };
        if !all.iter().any(|l| l.name == name) {
            continue;
        }
        let (kernel, stamps) = (module.kernel(&name)?, module.global("STAMPS")?);
        let mut launches = vec![];
        for l in all.iter().filter(|l| l.name == name) {
            stamps.clear()?;
            // SAFETY: the same kernel with the same arguments
            unsafe { kernel.launch(l.blocks, l.block, l.shared, &l.args)? };
            gpu.sync()?;
            let words = stamps.read_f32(l.blocks * ROW * 2)?;
            let words: Vec<u64> = words.chunks_exact(2).map(|v| v[0].to_bits() as u64 | (v[1].to_bits() as u64) << 32).collect();
            launches.push(words.chunks_exact(ROW).map(|r| r.to_vec()).collect::<Vec<_>>());
        }
        // a core's clock against the card's timer, which goes in steps: the largest difference is the nearest
        let mut zero = std::collections::HashMap::<u64, f64>::new();
        let us = |r: &[u64], i: usize| r[i] as f64 / MHZ;
        for r in launches.iter().flatten() {
            let ahead = r[ROW - 1] as f64 / 1e3 - us(r, 1);
            zero.entry(r[0]).and_modify(|z| *z = z.max(ahead)).or_insert(ahead);
        }
        let mut seen: Vec<Vec<[f64; 4]>> = vec![vec![]; places.len()];
        let mut late = 0;
        for blocks in &launches {
            // all go on from a grid barrier at the same time, and that is closer than the timer
            let met = places.iter().position(|p| *p == "GRID");
            let middle = met.map_or(0.0, |g| {
                let mut at: Vec<f64> = blocks.iter().map(|r| us(r, g) + zero[&r[0]]).collect();
                at.sort_by(f64::total_cmp);
                at[at.len() / 2]
            });
            let time = |r: &Vec<u64>, i: usize| us(r, i) + met.map_or(zero[&r[0]], |g| middle - us(r, g));
            let first = blocks.iter().map(|r| time(r, 1)).fold(f64::INFINITY, f64::min);
            for (i, seen) in seen.iter_mut().enumerate().skip(1) {
                let mut at: Vec<f64> = blocks.iter().filter(|r| r[i] > 0).map(|r| time(r, i) - first).collect();
                at.sort_by(f64::total_cmp);
                if i == 1 {
                    late += at.iter().filter(|a| **a > 5.0).count();
                }
                if let Some(last) = at.last() {
                    seen.push([at[0], at[at.len() / 2], at[at.len() * 9 / 10], *last]);
                }
            }
        }
        println!("{kind}, {t} tokens: {} launches of {} blocks on {} cores, {} blocks a launch start after 5 us. us from the first start on: first block, middle, 90%, last", launches.len(), launches[0].len(), zero.len(), late / launches.len());
        for (name, seen) in places.iter().zip(seen).skip(1) {
            let mean = |i: usize| seen.iter().map(|s| s[i]).sum::<f64>() / seen.len().max(1) as f64;
            println!("  {name:<14} {:>6.1} {:>6.1} {:>6.1} {:>6.1}", mean(0), mean(1), mean(2), mean(3));
        }
    }
    e.c.broken = true;
    Ok(())
}

/// How likely a drafter keeps `told` one after the other: for each min(1, its odds / the model's).
fn chances(drafts: &[Draft], told: &[usize], model: &[f32]) -> Vec<(f32, f32)> {
    let of = |d: &Draft, token: usize| d.odds.iter().find(|o| o.0 == token).map_or(0.0, |o| o.1);
    drafts.iter().zip(told).zip(model).map(|((d, t), p)| (d.sure, (of(d, *t) / p.max(1e-6)).min(1.0))).collect()
}
/// Goes through a text of the model one token at a time, the first number its prompt's length. `see` gets the place of each
/// token of the answer, when that is the next, and what follows it. Returns the model's odds of each token.
fn walk_text(e: &mut Engine, text: &[usize], s: &Sampler, mut see: impl FnMut(&mut Engine, usize, &[usize]) -> Result<()>) -> Result<Vec<f32>> {
    let (start, text) = (text[0], &text[1..]);
    read_prompt(e, None, &text[..start], &[], false)?;
    let mut model = vec![0.0; text.len()];
    for n in start..text.len() {
        model[n] = s.target(&e.top(1, 20)?[0]).iter().find(|o| o.0 == text[n]).map_or(0.0, |o| o.1);
        see(e, n, &text[n..text.len().min(n + 1 + SPINE_ROWS)])?;
        e.forward(&text[n..n + 1], 1, None, None)?;
    }
    Ok(model)
}

/// At every token of texts that the model wrote at temperature 1: the 7 drafts after it, made as if they were the tokens that
/// came, so nothing is left to luck. And what rounds of each size take. walk.py works out from this how fast the text is
/// written: `text start tokens`, `dspine place (sure kept)*7`, `round dspine ms*8`.
pub fn walk(e: &mut Engine, spine: &Spine, texts: &[Vec<usize>]) -> Result<()> {
    let mut s = Sampler { temperature: 1.0, top_p: 0.95, top_k: 20, seed: 1 };
    let odds = Sampler { ..s };
    for text in texts {
        println!("text {} {}", text[0], text.len() - 1);
        let mut rows = vec![];
        let mut targets = vec![];
        let model = walk_text(e, text, &odds, |e, n, told| {
            targets.push(odds.target(&e.top(1, 20)?[0]));
            rows.push((n, spine.drafts(e, told[0], How { sampler: &mut s, likeliest: false, least: 0.0, told: &told[1..] })?));
            Ok(())
        })?;
        let (start, text) = (text[0], &text[1..]);
        // for each draft: how much of its odds and the model's is the same (so often it can be kept), the model's best token and its odds,
        // where the drafter has that one, and how sure the drafter is of its own best
        for (n, drafts) in rows.iter().filter(|_| std::env::var("WHY").is_ok()) {
            for (i, d) in drafts.iter().enumerate() {
                let Some(model) = targets.get(n + 1 + i - start) else { break };
                let same: f32 = model.iter().map(|(t, p)| d.odds.iter().find(|o| o.0 == *t).map_or(0.0, |o| o.1.min(*p))).sum();
                let best = model.iter().max_by(|a, b| a.1.total_cmp(&b.1)).copied().unwrap_or((0, 0.0));
                let place = d.odds.iter().filter(|o| o.1 > d.odds.iter().find(|o| o.0 == best.0).map_or(0.0, |o| o.1)).count();
                let there = d.odds.iter().any(|o| o.0 == best.0);
                println!("why {} {i} {same:.4} {} {:.4} {} {:.4} {}", n - start, best.0, best.1, if there { place as i32 } else { -1 }, d.odds.iter().map(|o| o.1).fold(0.0, f32::max), text[n + 1 + i]);
            }
        }
        for (n, drafts) in rows {
            print!("dspine {}", n - start);
            chances(&drafts, &text[n + 1..], &model[n + 1..]).iter().for_each(|(sure, kept)| print!(" {sure:.5} {kept:.5}"));
            println!();
        }
        // whole rounds as `generate` has them, but for what the drafts are
        const TIMES: usize = 3;
        print!("round dspine");
        for size in 1..=SPINE_ROWS + 1 {
            let mut each = vec![];
            for _ in 0..TIMES {
                let from = std::time::Instant::now();
                let drafts = spine.drafts(e, text[start], How { sampler: &mut s, likeliest: false, least: 0.0, told: &[] })?;
                e.forward(&text[start..start + size], size, None, None)?;
                let rows: Vec<_> = e.top(size, 20)?.iter().map(|best| s.target(best)).collect();
                s.verify(&drafts[..size - 1], &rows);
                each.push(from.elapsed().as_secs_f32() * 1e3);
            }
            each.sort_by(f32::total_cmp);
            print!(" {:.3}", each[TIMES / 2]);
        }
        println!();
    }
    Ok(())
}

/// Old keys and values in RAM must change nothing: the same passes with wrong drafts taken back, with everything on the card, and
/// with hardly more slots than a pass needs. Compares the 20 best logits of every token and what the drafter says.
pub fn far(e: &mut Engine, spine: Option<&Spine>, text: &[usize]) -> Result<()> {
    // tokens in a pass, and how many of them are right. After wrong ones that began a new block, some passes end before that block: it has
    // overwritten the oldest of the ring all the same
    const PASSES: [(usize, usize); 13] = [(4, 1), (1, 1), (1, 1), (4, 4), (3, 1), (1, 1), (4, 2), (2, 2), (4, 1), (1, 1), (4, 3), (3, 3), (2, 1)];
    const START: usize = 8800;
    ensure!(text.len() > START + 100, "a text of more than {START} tokens");
    let mut first: Vec<(Vec<_>, Vec<_>)> = vec![];
    for (i, room) in [None, Some((2048, LEAST_RING)), Some((2300, 301))].into_iter().enumerate() {
        e.reset()?;
        if let Some((slots, ring)) = room {
            let shelf = Cache::new(&e.gpu, Place::Ram, usize::MAX).shelf(e);
            e.use_ram(slots, ring, shelf)?;
        }
        crate::engine::cache::read_prompt(e, None, &text[..START], &[], false)?;
        let (mut passes, mut asked, mut by_drafter) = (0, 0, 0);
        for (size, right) in PASSES.into_iter().cycle() {
            let n = e.c.tokens.len();
            if n + size >= text.len() {
                break;
            }
            let tokens: Vec<_> = (0..size).map(|i| if i < right { text[n + i] } else { 1000 + passes }).collect();
            e.forward(&tokens, size, None, None)?;
            let mut best = e.top(size, 20)?;
            best.truncate(right);
            e.keep(right);
            let mut drafts = vec![];
            if let Some(spine) = spine.filter(|_| passes % 7 == 0) {
                let before = e.c.far.as_ref().map_or(Ok(0), Far::fetched)?;
                let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
                let how = How { sampler: &mut sampler, likeliest: true, least: 0.0, told: &[] };
                drafts = spine.drafts(e, text[n + right], how)?.iter().map(|d| (d.token, d.sure.to_bits())).collect();
                by_drafter += e.c.far.as_ref().map_or(Ok(0), Far::fetched)? - before;
                asked += 1;
            }
            let now = (best, drafts);
            if i == 0 {
                first.push(now);
            } else {
                ensure!(first[passes].0 == now.0, "{room:?}: pass {passes}, after {n} tokens, makes other logits");
                ensure!(first[passes].1 == now.1, "{room:?}: after {} tokens the drafter says something else", n + right);
            }
            passes += 1;
        }
        if let (Some((slots, ring)), Some(far)) = (room, &e.c.far) {
            ensure!(far.full(), "everything fitted, so this checked nothing");
            println!("{slots} slots, a ring of {ring}: {passes} passes, all the same; {:.1} blocks fetched a pass and layer, {by_drafter} for {asked} rounds of drafts", far.fetched()? as f64 / passes as f64 / 10.0);
            ensure!(by_drafter == 0, "the drafter wants blocks that the model has not just used");
        }
        e.use_card()?;
    }
    e.reset()
}

/// Ten times the same: reading, drafts with how sure they are, and logits. One run does not show what depends on which thread is first.
pub fn steady(e: &mut Engine, spine: Option<&Spine>, text: &[usize]) -> Result<()> {
    const START: usize = 2700;
    let mut first: Option<Vec<Vec<u32>>> = None;
    for run in 0..10 {
        e.reset()?;
        crate::engine::cache::read_prompt(e, None, &text[..START], &[], false)?;
        let mut seen = vec![];
        for (i, size) in [1, 8, 3, 16, 5, 2, 7, 4, 6, 8].into_iter().cycle().take(20).enumerate() {
            let n = e.c.tokens.len();
            if let Some(spine) = spine {
                // the likeliest, and drawn ones
                let mut sampler = Sampler { temperature: (i % 2) as f32, top_p: 0.95, top_k: 20, seed: 1 };
                let how = How { sampler: &mut sampler, likeliest: i % 2 == 0, least: 0.0, told: &[] };
                let bits = |d: &crate::engine::sample::Draft| [vec![d.token as u32, d.sure.to_bits()], d.odds.iter().flat_map(|o| [o.0 as u32, o.1.to_bits()]).collect()].concat();
                seen.push(spine.drafts(e, text[n], how)?.iter().flat_map(bits).collect());
            }
            e.forward(&text[n..n + size], size, None, None)?;
            seen.push(e.top(size, 20)?.iter().flatten().flat_map(|b| [b.0 as u32, b.1.to_bits()]).collect());
        }
        let same = first.get_or_insert_with(|| seen.clone()).iter().zip(&seen).take_while(|(a, b)| a == b).count();
        ensure!(same == seen.len(), "run {run}: result {same} of {} is another", seen.len());
    }
    Ok(())
}

/// Takes all of the card that is left for slots.
pub fn slots(e: &mut Engine, ring: usize) -> Result<()> {
    const SPARE: usize = 300 << 20;
    // what the card held for all blocks has to go first
    let shelf = Cache::new(&e.gpu, Place::Ram, usize::MAX).shelf(e);
    e.use_ram(2 * e.keep, ring, shelf.clone())?;
    let Some(slots) = e.slots_left(ring, SPARE)? else {
        println!("room for {} tokens: all of it on the card", e.context);
        return Ok(());
    };
    e.use_ram(slots, ring, shelf)?;
    println!("room for {} tokens: {slots} slots a layer and a ring of {ring}, {} MB of the card are free", e.context, e.gpu.free()? >> 20);
    Ok(())
}

/// The same for reading, in passes of about `step` tokens, and for what is written and drafted after it.
pub fn far_read(e: &mut Engine, spine: Option<&Spine>, text: &[usize], step: usize, slots: usize, ring: usize, whole_from: usize) -> Result<()> {
    const WRITTEN: usize = 60;
    let mut first: Vec<Vec<u32>> = vec![];
    for with in [false, true] {
        e.reset()?;
        if with {
            let shelf = Cache::new(&e.gpu, Place::Ram, usize::MAX).shelf(e);
            e.use_ram(slots, ring, shelf)?;
            e.c.far.iter_mut().for_each(|f| f.whole_from = whole_from);
        }
        let mut seen: Vec<Vec<u32>> = vec![];
        let prompt = &text[..text.len() - WRITTEN - 1];
        let start = Instant::now();
        while e.c.tokens.len() < prompt.len() {
            let rest = &prompt[e.c.tokens.len()..];
            let n = crate::engine::read::pass(rest.len(), step.min(e.long.1.most));
            if n > 0 { e.read(&rest[..n], None)? } else { e.forward(&rest[..fit(rest.len())], 1, None, None)? }
            seen.push(e.logits(1)?.iter().map(|v| v.to_bits()).collect());
        }
        let time = start.elapsed().as_secs_f64();
        let read = e.c.far.as_ref().map_or(Ok(0), Far::fetched)?;
        for i in prompt.len()..prompt.len() + WRITTEN {
            if let Some(spine) = spine {
                let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
                let how = How { sampler: &mut sampler, likeliest: true, least: 0.0, told: &[] };
                seen.push(spine.drafts(e, text[i], how)?.iter().flat_map(|d| [d.token as u32, d.sure.to_bits()]).collect());
            }
            e.forward(&text[i..][..1], 1, None, None)?;
            seen.push(e.logits(1)?.iter().map(|v| v.to_bits()).collect());
        }
        if let Some(far) = &e.c.far {
            ensure!(far.full(), "everything fitted, so this checked nothing");
            println!("{slots} slots, a ring of {ring}: {} tokens read in {time:.2} s, {:.0} blocks fetched a layer, {} passes with whole layers", prompt.len(), read as f64 / 10.0, far.wholes);
        } else {
            println!("all on the card: {} tokens read in {time:.2} s", prompt.len());
        }
        e.use_card()?;
        if with {
            let same = first.iter().zip(&seen).take_while(|(a, b)| a == b).count();
            ensure!(same == first.len(), "result {same} of {} is another", first.len());
        } else {
            first = seen;
        }
    }
    e.reset()
}

/// Does the quick head find the same best tokens as the whole one, for the `last` tokens of each of these texts?
pub fn heads(e: &mut Engine, texts: &[Vec<usize>], last: usize) -> Result<()> {
    ensure!(e.quick.is_some(), "this needs -d DRAFTER");
    const BEST: usize = 20;
    let (mut tokens, mut wrong) = (0, 0);
    e.unsure.set(0);
    let mut passes = 0;
    for text in texts {
        e.reset()?;
        let start = text.len().saturating_sub(last);
        if start > 0 {
            crate::engine::cache::read_prompt(e, None, &text[..start], &[], false)?;
        }
        for part in text[start..].chunks(MAXT) {
            e.forward(part, crate::engine::fit(part.len()), None, None)?;
            let quick = e.top(part.len(), BEST)?;
            // makes the whole head, from which `top` then takes them
            e.logits(1)?;
            let whole = e.top(part.len(), BEST)?;
            wrong += quick.iter().zip(&whole).filter(|(a, b)| a != b).count();
            (tokens, passes) = (tokens + part.len(), passes + 1);
        }
    }
    println!("{tokens} tokens: {wrong} with other best {BEST}; {} of {passes} passes asked the whole head", e.unsure.get());
    ensure!(wrong == 0, "the quick head misses tokens");
    Ok(())
}

/// All logits for each token of texts after their prompts, as f16 in FILE.0, FILE.1 and so on: to compare with the original model. The
/// prompt is read and the rest goes through short passes, as if it were written. Only for about the `last` tokens.
pub fn write_logits(e: &mut Engine, texts: &[Vec<usize>], last: usize, file: &str) -> Result<()> {
    use std::io::Write;
    for (i, text) in texts.iter().enumerate() {
        let (start, text) = (text[0], &text[1..]);
        let mut out = std::io::BufWriter::new(std::fs::File::create(format!("{file}.{i}"))?);
        let mut write = |e: &Engine, rows: usize| -> Result<()> {
            let bytes: Vec<u8> = e.logits(rows)?.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect();
            Ok(out.write_all(&bytes)?)
        };
        crate::engine::cache::read_prompt(e, None, &text[..start], &[], false)?;
        if text.len() - start <= last {
            write(e, 1)?;
        }
        let first = (text.len() - 1 - start).saturating_sub(last) / MAXT;
        for (i, part) in text[start..text.len() - 1].chunks(MAXT).enumerate() {
            e.forward(part, part.len(), None, None)?;
            if i >= first {
                write(e, part.len())?;
            }
        }
        println!("text {i}: {} tokens after {start}", text.len() - start);
    }
    Ok(())
}

/// Breaks each thing that DSpine 2 is told and counts what that costs. What costs nothing is not used, or was wrong before.
pub fn spoil(e: &mut Engine, spine: &Spine, texts: &[Vec<usize>]) -> Result<()> {
    /// every so many tokens
    const STEP: usize = 3;
    /// the least that is no accident
    const COST: f32 = 0.01;
    let mut s = Sampler { temperature: 1.0, top_p: 0.95, top_k: 20, seed: 1 };
    let odds = Sampler { ..s };
    let (mut kept, mut places) = ([0f32; Spoil::ALL.len()], 0);
    for text in texts {
        let mut rows = vec![];
        let model = walk_text(e, text, &odds, |e, n, told| {
            if (n - text[0]).is_multiple_of(STEP) && told.len() > SPINE_ROWS {
                let each = Spoil::ALL.iter().map(|what| {
                    let mut seen = spine.look(e, told[0])?;
                    spine.spoil(e, &mut seen, *what)?;
                    spine.draft(e, &seen, How { sampler: &mut s, likeliest: false, least: 0.0, told: &told[1..] }, None)
                });
                rows.push((n, each.collect::<Result<Vec<_>>>()?));
            }
            Ok(())
        })?;
        for (n, each) in rows {
            for (kept, drafts) in kept.iter_mut().zip(each) {
                let mut all = 1.0;
                *kept += 1.0 + chances(&drafts, &text[n + 2..], &model[n + 1..]).iter().map(|c| { all *= c.1; all }).sum::<f32>();
            }
            places += 1;
        }
    }
    println!("tokens a pass at {places} places, always 7 drafts");
    let mut free = vec![];
    for (what, spoiled) in Spoil::ALL.iter().zip(kept) {
        let cost = 1.0 - spoiled / kept[0];
        println!("  {:<28} {:.3} {:+6.1}%", format!("{what:?}"), spoiled / places as f32, -100.0 * cost);
        if *what != Spoil::Nothing && cost < COST {
            free.push(format!("{what:?}"));
        }
    }
    ensure!(free.is_empty(), "costs nothing: {}", free.join(", "));
    Ok(())
}

/// What a draft of DSpine 2 spends its time on, after a prompt.
pub fn drafting(e: &mut Engine, spine: &Spine, prompt: &[usize]) -> Result<()> {
    const TIMES: usize = 20;
    e.reset()?;
    let n = crate::engine::read::pass(prompt.len() - 5, e.long.1.most);
    e.read(&prompt[..n], None)?;
    e.forward(&prompt[n..n + 4], 4, None, None)?;
    let (gpu, anchor) = (e.gpu.clone(), prompt[n + 4]);
    let mut s = Sampler { temperature: 1.0, top_p: 0.95, top_k: 20, seed: 1 };
    // all of them, and hardly any
    for least in [0.0, 0.99] {
    let mut draft = || spine.drafts(e, anchor, How { sampler: &mut s, likeliest: false, least, told: &[] }).map(|_| ());
    draft()?;
    let start = std::time::Instant::now();
    (0..TIMES).try_for_each(|_| draft())?;
    let whole = start.elapsed().as_secs_f32() * 1e3 / TIMES as f32;
    // the matrices they read
    let mut bytes = std::collections::HashMap::<String, usize>::new();
    for l in gpu.record(&mut draft)? {
        let mut parts = l.name.split('_');
        let (kind, after) = (parts.next().unwrap_or(""), l.name.contains("after"));
        if let ("dense" | "coarse", Some(width)) = (kind, parts.find_map(|p| p.parse::<usize>().ok())) {
            let values = l.args[5 + after as usize] as usize * width;
            *bytes.entry(format!("{} in {}", l.name, l.blocks)).or_default() += values / if kind == "coarse" { 2 } else { 1 } + values / 16;
        } else if l.name == "spine_dense_1" {
            // bf16
            *bytes.entry(format!("{} in {}", l.name, l.blocks)).or_default() += (l.args[4] * l.args[5]) as usize * 2;
        }
    }
    let mut rows: Vec<(String, usize, f32)> = vec![];
    for _ in 0..TIMES {
        for (name, ms) in gpu.watch(&mut draft)? {
            match rows.iter_mut().find(|r| r.0 == name) {
                Some(r) => (r.1, r.2) = (r.1 + 1, r.2 + ms),
                None => rows.push((name, 1, ms)),
            }
        }
    }
    rows.sort_by(|a, b| b.2.total_cmp(&a.2));
    println!("a draft that ends below {least}: ms, of which reading matrices at 880 GB/s, and the rest; times, us each; kernels with their blocks");
    for (name, count, ms) in &rows {
        let (all, read) = (ms / TIMES as f32, bytes.get(name).map_or(0.0, |b| *b as f32 / 880e6));
        println!("  {all:>7.3} {read:>6.3} {:>6.3} {:>4} {:>7.1}  {name}", all - read, count / TIMES, ms * 1e3 / *count as f32);
    }
    println!("  {:>7.3} {:>4}  watched; not watched {whole:.3}", rows.iter().map(|r| r.2).sum::<f32>() / TIMES as f32, rows.iter().map(|r| r.1).sum::<usize>() / TIMES);
    }
    Ok(())
}

/// Everything above that needs no hour, with one load of the model. `truth`: the CPU's results for the first tokens of
/// testdata/prompt.txt, from `raiko truth`.
pub fn all(e: &mut Engine, m: &Model, known: Option<&str>, spine: Option<&Spine>) -> Result<()> {
    let prompt: Vec<usize> = include_str!("../../testdata/prompt.txt").split(',').map(|t| t.trim().parse()).collect::<Result<_, _>>()?;
    let short = &prompt[..19];
    let mut failed = vec![];
    let mut report = |name: &'static str, r: Result<()>| {
        match &r {
            Ok(()) => println!("---- {name}: ok\n"),
            Err(e) => {
                println!("---- {name}: FAILED, {e:#}\n");
                failed.push(name);
            }
        }
    };
    let keep = e.keep;
    // few enough that attention has to choose among the blocks of a short prompt
    e.keep = 3;
    report("layers against the CPU, and taking tokens back", run(e, m, short, &[16, 3, 8]));
    e.keep = keep;
    report("long passes against short ones", read(e, &prompt[..3003]));
    if let Some(spine) = spine {
        report("what DSpine 2 is told after wrong drafts", live(e, spine, &prompt));
        let numbers = |line: &str| line.split(',').map(|t| t.trim().parse()).collect::<Result<Vec<usize>, _>>();
        let texts = include_str!("../../testdata/chat.txt").lines().map(numbers).collect::<Result<Vec<_>, _>>()?;
        report("all that DSpine 2 is told counts", spoil(e, spine, &texts));
    }
    if spine.is_some() {
        report("the quick head against the whole one", heads(e, &[prompt[..3003].to_vec()], 3003));
    }
    report("ten times the same", steady(e, spine, &prompt));
    report("old keys and values in RAM", far(e, spine, &prompt[..11_500]));
    report("the same for reading", far_read(e, spine, &prompt, 1528, 2900, 650, usize::MAX));
    report("the same with whole layers", far_read(e, spine, &prompt, 1528, 2900, 650, 1));
    report("tokens in pairs against alone", pairs(e, &prompt));
    report("recurrent states in chunks against f64", chunks(e, &prompt[..8200]));
    let two = [prompt[..5000].to_vec(), prompt[6000..9500].to_vec()];
    report("coming back to conversations", cache(e, spine, &two, Place::Ram));
    match known {
        Some(path) => report("all of it against the CPU", judge(e, m, &prompt[..3003], Some(path))),
        None => println!("---- against the CPU: skipped, it needs --truth FILE (see `raiko truth`)\n"),
    }
    ensure!(failed.is_empty(), "failed: {}", failed.join("; "));
    println!("all checks passed");
    Ok(())
}
