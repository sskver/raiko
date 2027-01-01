//! `raiko first`: how long after a tool call until the first token? A conversation that the cache knows gets so many tokens more,
//! as when a tool's result comes back, and each step until the first tokens are there is timed.

use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::{Result, ensure};

use crate::engine::Engine;
use crate::engine::cache::{Cache, read_prompt, read_while};
use crate::engine::gpu::Place;
use crate::engine::sample::Sampler;
use crate::engine::spine::{How, Spine};

/// The middle of so many.
const TIMES: usize = 5;
/// As in write.rs: a snapshot is taken so many tokens before the end.
const ANSWER: usize = 5;

/// The steps of one answer's start, ms each.
fn go(e: &mut Engine, spine: Option<&Spine>, cache: &mut Cache, prompt: &[usize], known: usize) -> Result<Vec<(String, f64)>> {
    let (start, mut steps, mut asked) = (Instant::now(), vec![], vec![]);
    let marks = [prompt.len() - ANSWER];
    let knew = read_while(e, Some(cache), prompt, &marks, false, &mut |_| {
        asked.push(start.elapsed());
        true
    })?;
    ensure!(knew == Some(known), "knew {knew:?} tokens and not {known}");
    asked.push(start.elapsed());
    steps.push(("finding it in the cache".to_string(), asked[0]));
    for (i, at) in asked.iter().enumerate().skip(1) {
        steps.push((format!("pass {i}, until the CPU is free"), *at));
    }
    let mut token = e.top(1, 20)?[0][0].0;
    steps.push(("waiting for the first token".into(), start.elapsed()));
    if let Some(spine) = spine {
        let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
        let drafts = spine.drafts(e, token, How { sampler: &mut sampler, likeliest: true, least: 0.25, told: &[] })?;
        steps.push(("the first drafts".into(), start.elapsed()));
        let tokens: Vec<usize> = std::iter::once(token).chain(drafts.iter().map(|d| d.token)).collect();
        e.forward(&tokens, tokens.len(), None, None)?;
        token = e.top(tokens.len(), 20)?[0][0].0;
        steps.push(("the first pass that writes".into(), start.elapsed()));
        std::hint::black_box(token);
    }
    let mut last = 0.0;
    Ok(steps.into_iter().map(|(name, at)| {
        let at = at.as_secs_f64() * 1e3;
        (name, at - std::mem::replace(&mut last, at))
    }).collect())
}

pub fn run(e: &mut Engine, spine: Option<&Spine>, text: &[usize], sizes: &[usize]) -> Result<()> {
    let most = sizes.iter().max().copied().unwrap_or(0);
    ensure!(sizes.iter().all(|t| *t > ANSWER) && text.len() > most + 1000, "sizes of more than {ANSWER} tokens, and a text of 1000 more than the largest");
    let known = text.len() - most;
    let gpu = e.gpu.clone();
    for &t in sizes {
        let prompt = &text[..known + t];
        let ready = |e: &mut Engine| -> Result<Cache> {
            e.reset()?;
            let mut cache = Cache::new(&gpu, Place::Ram, 8 << 30);
            // a server has its memory before anybody asks
            cache.prepare(e, prompt.len() + 1000)?;
            read_prompt(e, Some(&mut cache), &text[..known], &[], false)?;
            cache.save(e, false)?;
            gpu.sync()?;
            Ok(cache)
        };
        let mut all = vec![];
        for _ in 0..TIMES + 1 {
            let mut cache = ready(e)?;
            all.push(go(e, spine, &mut cache, prompt, known)?);
        }
        // the first one is cold
        all.remove(0);
        println!("\n{t} tokens more after {known}. ms, the middle of {TIMES}");
        let mut sum = 0.0;
        for (i, (name, _)) in all[0].iter().enumerate() {
            let mut each: Vec<f64> = all.iter().map(|a| a[i].1).collect();
            each.sort_by(f64::total_cmp);
            sum += each[TIMES / 2];
            println!("  {name:<34}{:>8.2}{sum:>9.2}", each[TIMES / 2]);
        }
        let mut cache = ready(e)?;
        let seen = gpu.watch(|| go(e, None, &mut cache, prompt, known).map(|_| ()))?;
        let mut sums = BTreeMap::<&str, (usize, f32)>::new();
        for (name, ms) in &seen {
            let s = sums.entry(name.split_once(" in ").map_or(name.as_str(), |n| n.0)).or_default();
            *s = (s.0 + 1, s.1 + ms);
        }
        let whole: f32 = sums.values().map(|s| s.1).sum();
        let mut rows: Vec<_> = sums.into_iter().collect();
        rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        println!("  the GPU until the first token, once, with an event after each launch: {whole:.2}");
        for (name, (n, ms)) in rows.iter().filter(|r| r.1.1 >= 0.01 * whole) {
            println!("    {name:<32}{n:>6}{ms:>9.2}");
        }
    }
    Ok(())
}
