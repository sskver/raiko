//! Prompts with images, against what the authors' code and the original weights make of them.

use std::hash::{DefaultHasher, Hash, Hasher};

use anyhow::{Context, Result, ensure};

use crate::engine::cache::{Cache, read_prompt};
use crate::engine::gpu::Place;
use crate::engine::{Engine, read};
use crate::model::image::{PAD, View, plain};
use crate::model::reference::top;
use crate::model::tensors::Tensors;
use crate::shape::{MAXT, N, VOCAB};

/// A case's tokens, with its images known to the engine.
fn tokens(e: &mut Engine, case: &Tensors, name: &str) -> Result<Vec<usize>> {
    let embeds = case.floats("embeds")?;
    let (mut images, mut at) = (vec![], 0);
    for (i, g) in case.numbers("grid")?.chunks_exact(3).enumerate() {
        let (high, wide) = (g[1] / 2, g[2] / 2);
        let mut hash = DefaultHasher::new();
        (name, i).hash(&mut hash);
        let n = high * wide * N;
        images.extend(e.views.add(hash.finish(), View { high, wide, embeds: embeds[at..at + n].to_vec() })?);
        at += n;
    }
    ensure!(at == embeds.len(), "embeddings without an image");
    let mut images = images.into_iter();
    case.numbers("tokens")?.into_iter().map(|t| if t == PAD { images.next().context("too few images") } else { Ok(t) }).collect()
}

fn log_odds(logits: &[f32]) -> Vec<f64> {
    let most = logits.iter().copied().fold(f32::MIN, f32::max) as f64;
    let sum = logits.iter().map(|l| (*l as f64 - most).exp()).sum::<f64>().ln() + most;
    logits.iter().map(|l| *l as f64 - sum).collect()
}

/// Reads all but the last tokens in long passes, or none, and gives the logits of the last `rows`.
fn last(e: &mut Engine, text: &[usize], rows: usize, long: bool) -> Result<Vec<f32>> {
    e.reset()?;
    let (mut before, end) = text.split_at(text.len() - rows);
    while !before.is_empty() {
        let n = if long { read::pass(before.len(), e.long.1.most) } else { 0 };
        let part;
        (part, before) = before.split_at(if n > 0 { n } else { crate::engine::fit(before.len()) });
        if n > 0 { e.read(part, None)? } else { e.forward(part, 1, None, None)? }
    }
    let mut out = vec![];
    for part in end.chunks(MAXT) {
        // passes have sizes of their own
        let mut part = part;
        while !part.is_empty() {
            let (now, rest) = part.split_at(crate::engine::fit(part.len()));
            e.forward(now, now.len(), None, None)?;
            out.extend(e.logits(now.len())?);
            part = rest;
        }
    }
    Ok(out)
}

pub fn compare(e: &mut Engine, files: &[&str]) -> Result<()> {
    let mut texts = vec![];
    for file in files {
        let case = Tensors::open(file)?;
        let text = tokens(e, &case, file)?;
        let want = case.floats("logits")?;
        let rows = want.len() / VOCAB;
        for (name, long) in [("long", true), ("short", false)] {
            let got = last(e, &text, rows, long)?;
            // where the authors have the tokens
            let right = case.numbers("positions")?;
            let ours = e.places();
            ensure!((0..text.len()).all(|i| (0..3).all(|a| ours[i][a] as usize == right[a * text.len() + i])), "{file}: positions are wrong");
            // from the first token after the images on, or after `user`
            let from = (text.iter().rposition(|t| plain(*t) == PAD).unwrap_or(2) + 1).saturating_sub(text.len() - rows);
            let (mut kl, mut same, mut sure) = (vec![], 0, 0);
            for (got, want) in got.chunks_exact(VOCAB).zip(want.chunks_exact(VOCAB)).skip(from) {
                let (a, b) = (log_odds(want), log_odds(got));
                kl.push(a.iter().zip(&b).map(|(a, b)| a.exp() * (a - b)).sum::<f64>());
                let best = top(want, 2);
                let equal = top(got, 1)[0] == best[0];
                same += equal as usize;
                sure += (!equal && want[best[0]] - want[best[1]] > 1.0) as usize;
            }
            let n = kl.len();
            let mean = kl.iter().sum::<f64>() / n as f64;
            println!("{file}, {name} passes: {} tokens, KL {mean:.4} (most {:.3}), same best token {same} of {n}, {sure} of the others were sure", text.len(), kl.iter().copied().fold(0.0, f64::max));
        }
        texts.push(text);
    }
    // conversations take turns, with and without images: nothing of one may be left in the next
    let mut cache = Cache::new(&e.gpu.clone(), Place::Ram, 8 << 30);
    let plain_text: Vec<usize> = texts.iter().flatten().map(|t| *t % 200_000).take(3000).collect();
    texts.push(plain_text);
    let mut first = vec![];
    for round in 0..3 {
        for (i, text) in texts.iter().enumerate() {
            let known = read_prompt(e, Some(&mut cache), text, &[], false)?;
            let got: Vec<u32> = e.logits(1)?[..VOCAB].iter().map(|v| v.to_bits()).collect();
            cache.save(e, false)?;
            if round == 0 {
                ensure!(known == 0 || known < 48, "text {i} was known to be {known} tokens long, before it was read");
                first.push(got);
            } else {
                ensure!(got == first[i], "text {i} is another one after others, from token {known} on");
            }
        }
    }
    println!("{} conversations take turns: the same to the last bit", texts.len());
    Ok(())
}
