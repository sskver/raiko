//! `raiko hot MODEL A:B -d DRAFTER -t SLOTS,RING`: conversations that take turns on the card. Each has to go on as if it were alone,
//! and how long does a turn take to begin?

use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};

use crate::engine::Engine;
use crate::engine::cache::{Cache, read_prompt, read_while};
use crate::engine::gpu::Place;
use crate::engine::sample::Sampler;
use crate::engine::spine::{How, Spine};
use crate::engine::read;
use crate::shape::{POOL, VOCAB};

/// Passes of a turn. Each has two wrong drafts that are taken back.
const TURN: usize = 12;

/// What can go wrong between two turns, and nobody may notice: a new request is cancelled before its first pass, a pass of a new
/// conversation fails halfway, a long pass of the last one cannot even begin.
const CANCELLED: usize = 100;
const FAILED: usize = 101;
const REFUSED: usize = 102;

struct Talk {
    name: &'static str,
    prompt: Vec<usize>,
}

/// Goes on with a text for a turn: how long its first logits took, and all that came out.
fn turn(e: &mut Engine, spine: Option<&Spine>, cache: &mut Cache, text: &mut Vec<usize>) -> Result<(f64, Vec<u32>)> {
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let start = Instant::now();
    read_prompt(e, Some(cache), text, &[], false)?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let mut seen = bits(&e.logits(1)?);
    text.push(e.top(1, 1)?[0][0].0);
    let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
    for _ in 0..TURN {
        cache.room(e)?;
        let token = text[text.len() - 1];
        if let Some(s) = spine {
            let how = How { sampler: &mut sampler, likeliest: true, least: 0.0, told: &[] };
            seen.extend(s.drafts(e, token, how)?.iter().flat_map(|d| [d.token as u32, d.sure.to_bits()]));
        }
        e.forward(&[token, 1000, 2000], 3, None, None)?;
        text.push(e.top(3, 1)?[0][0].0);
        seen.extend(bits(&e.logits(3)?[..VOCAB]));
        e.keep(1);
    }
    // as `generate` does it when an answer makes way for another
    if e.other.is_none() {
        cache.save(e, false)?;
    }
    Ok((ms, seen))
}

pub fn run(e: &mut Engine, spine: Option<&Spine>, prompts: &[Vec<usize>], [slots, ring]: [usize; 2], room: usize) -> Result<()> {
    let [a, b] = prompts else { bail!("two prompts") };
    let gpu = e.gpu.clone();
    let mut cache = Cache::new(&gpu, Place::Ram, room);
    if ring > 0 {
        let shelf = cache.shelf(e);
        e.use_ram(slots, ring, shelf)?;
    }
    let half = e.beside().context("no room for two")?;
    println!("two conversations have room for {half} tokens each");
    ensure!(a.len().max(b.len()) + 1000 < half, "shorter prompts, or more slots");
    // outgrows its part within the first turn
    let long = |from: &[usize]| from.iter().copied().cycle().take(half - 24).collect::<Vec<_>>();
    let mut all = vec![
        Talk { name: "a", prompt: a.clone() },
        Talk { name: "b", prompt: b.clone() },
        Talk { name: "starts like a", prompt: [&a[..a.len() / 3 | 1], &b[..b.len() / 2]].concat() },
        Talk { name: "outgrows the front", prompt: long(a) },
        Talk { name: "outgrows the back", prompt: long(b) },
        // ends where the other one's states were, and with a token that has no partner: long passes read the partner's cell all the same
        Talk { name: "ends between the halves", prompt: b.iter().chain(a).copied().cycle().take(half + 1501).collect() },
        Talk { name: "wants the whole card", prompt: b.iter().chain(a).copied().cycle().take(2 * half).collect() },
    ];
    let mut order = vec![0, 1, 0, 1, 0, 1, 2, 0, 2, 1, 1, 0, 3, 1, 3, 0, 4, 1, 0, 4, 0, 1, 2, 0, 5, 1, 0, 6, 5, 0, 1, 5, 0, CANCELLED, 0, 2, 1, FAILED, 0, 1, 0];
    if ring > 0 {
        // old blocks are only in RAM, also right after it has got the whole card
        all.push(Talk { name: "longer than the slots", prompt: a.iter().chain(b).copied().cycle().take(slots * POOL + 2001).collect() });
        order.extend([7, REFUSED, 7, 0, 1, 7, 1]);
    }
    let strange: Vec<_> = a.iter().rev().copied().take(3000).collect();
    let mut want = vec![];
    for (i, t) in all.iter().enumerate() {
        e.reset()?;
        let mut alone = Cache::new(&gpu, Place::Ram, room);
        // the engine writes finished blocks to the cache it began with
        let alone = if ring > 0 { &mut cache } else { &mut alone };
        alone.spoil()?;
        let mut text = t.prompt.clone();
        let turns = order.iter().filter(|n| **n == i).map(|_| Ok(turn(e, spine, alone, &mut text)?.1)).collect::<Result<Vec<_>>>()?;
        ensure!(e.other.is_none(), "{} was not alone", t.name);
        want.push((turns, text));
    }
    e.rough = true;
    let mut bad = 0;
    for two in [false, true] {
        e.reset()?;
        cache.spoil()?;
        cache.two = two;
        let mut now: Vec<_> = all.iter().map(|t| (t.prompt.clone(), 0)).collect();
        println!("{}", if two { "both on the card" } else { "one on the card, the other in RAM" });
        for &i in &order {
            match i {
                CANCELLED => ensure!(read_while(e, Some(&mut cache), &strange, &[], false, &mut |_| false)?.is_none(), "it was not cancelled"),
                FAILED => {
                    read_prompt(e, Some(&mut cache), &strange, &[], false)?;
                    let mut fail = |_: &str, l: usize, _: Vec<f32>| if l == 5 { bail!("on purpose") } else { Ok(()) };
                    ensure!(e.forward(&[1000, 2000], 1, None, Some(&mut fail)).is_err(), "it did not fail");
                }
                REFUSED => ensure!(e.read(&vec![VOCAB; read::MOST], None).is_err(), "it took tokens that there are none of"),
                _ => {}
            }
            if i >= CANCELLED {
                println!("  {}", ["a request was cancelled", "a pass failed", "a pass was refused"][i - CANCELLED]);
                continue;
            }
            let (text, n) = &mut now[i];
            let (ms, seen) = turn(e, spine, &mut cache, text)?;
            let want = &want[i].0[*n];
            let wrong = seen.iter().zip(want).filter(|(a, b)| a != b).count() + seen.len().abs_diff(want.len());
            *n += 1;
            println!("  {:>7.1} ms until {} goes on after {} tokens, {} on the card; {wrong} values differ", ms, all[i].name, text.len(), 1 + e.other.is_some() as usize);
            bad += (wrong > 0) as usize;
        }
        bad += now.iter().zip(&want).filter(|(a, b)| a.0 != b.1).count();
    }
    ensure!(cache.shortest() != Some(0), "a snapshot of nothing");
    println!("a conversation got the whole card {} times, {} of them from the back", e.joined[0] + e.joined[1], e.joined[1]);
    ensure!(e.joined.iter().all(|n| *n > 0), "not every way to the whole card was tried");
    ensure!(bad == 0, "{bad} turns were not as if alone");
    println!("all turns were as if alone");
    Ok(())
}
