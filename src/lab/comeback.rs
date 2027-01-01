//! `raiko cache MODEL A:B -t SLOTS,RING`: do long conversations with old keys and values in RAM come back as they were?

use std::time::Instant;

use anyhow::{Result, bail, ensure};

use crate::engine::Engine;
use crate::engine::cache::{Cache, read_prompt};
use crate::engine::gpu::Place;
use crate::engine::sample::Sampler;
use crate::engine::spine::{How, Spine};
use crate::shape::{POOL, VOCAB};

/// Written after each prompt with drafts to take back, and then fed in passes of FEED, so that blocks go to RAM while writing.
const WRITTEN: usize = 16;
const FED: usize = 400;
const FEED: usize = 4;

/// Blocks of a chunk.
const CHUNK: usize = 256;

struct Conversation {
    name: &'static str,
    tokens: Vec<usize>,
}

/// Reads a prompt, goes on after it, and says how much was known, how long reading took, and all that came out.
fn go(e: &mut Engine, spine: Option<&Spine>, cache: &mut Cache, p: &[usize], marks: &[usize], more: &[usize]) -> Result<(usize, f64, Vec<u32>)> {
    let start = Instant::now();
    let known = read_prompt(e, Some(cache), p, marks, false)?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mut seen = bits(&e.logits(1)?);
    let mut token = e.top(1, 1)?[0][0].0;
    let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
    for _ in 0..WRITTEN {
        if let Some(d) = spine {
            let how = How { sampler: &mut sampler, likeliest: true, least: 0.0, told: &[] };
            seen.extend(d.drafts(e, token, how)?.iter().flat_map(|d| [d.token as u32, d.sure.to_bits()]));
        }
        e.forward(&[token, 1000, 2000], 3, None, None)?;
        token = e.top(3, 1)?[0][0].0;
        seen.extend(bits(&e.logits(3)?[..VOCAB]));
        e.keep(1);
    }
    for part in more.chunks(FEED) {
        e.forward(part, 1, None, None)?;
        seen.extend(e.top(1, 20)?[0].iter().flat_map(|t| [t.0 as u32, t.1.to_bits()]));
    }
    cache.save(e, false)?;
    Ok((known, ms, seen))
}

pub fn run(e: &mut Engine, spine: Option<&Spine>, prompts: &[Vec<usize>], [slots, ring]: [usize; 2], room: usize) -> Result<()> {
    let [long, other] = prompts else { bail!("two prompts") };
    if !slots.is_multiple_of(CHUNK) {
        return moved(e, long, other, [slots, ring], room);
    }
    let fit = slots * POOL;
    ensure!(long.len() > fit + ring * POOL + 2000 && other.len() >= 3000 + FED, "a first prompt of more than {} tokens and a second of {}", fit + ring * POOL + 2000, 3000 + FED);
    let more = &other[other.len() - FED..];
    let other = &other[..other.len() - FED];
    // parts from the long one in the middle of a chunk and of a block
    let same = (long.len() * 2 / 3) | 1;
    let all = [
        Conversation { name: "long", tokens: long.clone() },
        Conversation { name: "short", tokens: other[..3000].to_vec() },
        Conversation { name: "parts from long", tokens: [&long[..same], &other[..3000]].concat() },
        // starts like the long one. All of it fits before it is written on, and not after
        Conversation { name: "grows out", tokens: long[..fit - FED / 2].to_vec() },
    ];
    // The last bits depend on where the passes ended. If the cache has to drop much, a conversation may go on from another's
    // snapshot, so then all of them end passes at the same places. Otherwise each at its own, so that rows of others show
    let dropping = room < 4 << 30;
    let marks = |i: usize| {
        let len = all[i].tokens.len();
        let mut marks = if dropping { vec![all[3].tokens.len() - 5, same, len - 5] } else { vec![same, len - 5] };
        marks.retain(|m| *m <= len - 5);
        marks.sort_unstable();
        marks
    };
    let gpu = e.gpu.clone();
    let mut want = vec![];
    for (i, c) in all.iter().enumerate() {
        e.reset()?;
        let (known, ms, seen) = go(e, spine, &mut Cache::new(&gpu, Place::Ram, 8 << 30), &c.tokens, &marks(i), more)?;
        ensure!(known == 0, "knew {known} tokens from nowhere");
        println!("all on the card, {}: {} tokens in {ms:.0} ms", c.name, c.tokens.len());
        want.push(seen);
    }
    e.reset()?;
    let mut cache = Cache::new(&gpu, Place::Ram, room);
    let shelf = cache.shelf(e);
    e.use_ram(slots, ring, shelf)?;
    let mut bad = 0;
    for (step, i) in [0, 1, 0, 2, 0, 3, 2, 3, 1, 4, 0, 2, 2, 3].into_iter().enumerate() {
        if i == 4 {
            // a pass that fails halfway in a long conversation
            let mut fail = |_: &str, l: usize, _: Vec<f32>| if l == 5 { bail!("on purpose") } else { Ok(()) };
            ensure!(e.forward(&[1000, 2000], 1, None, Some(&mut fail)).is_err(), "it did not fail");
            println!("a pass failed");
            continue;
        }
        let c = &all[i];
        let (known, ms, seen) = go(e, spine, &mut cache, &c.tokens, &marks(i), more)?;
        let wrong = seen.iter().zip(&want[i]).filter(|(a, b)| a != b).count();
        let far = e.c.far.as_ref().map_or((false, 0), |f| (f.full(), f.wholes));
        println!("step {step}, {}: knew {known} of {}, {ms:.0} ms, {} snapshots, {} MB, out of the slots: {}, {} passes of whole layers; {wrong} values differ",
            c.name, c.tokens.len(), cache.snapshots(), cache.taken() >> 20, far.0, far.1);
        ensure!(seen.len() == want[i].len() && cache.taken() <= room, "{} values and not {}", seen.len(), want[i].len());
        bad += (wrong > 0) as usize;
    }
    e.reset()?;
    e.use_card()?;
    ensure!(bad == 0, "{bad} conversations did not come back as they were");
    println!("all of them came back as they were");
    Ok(())
}

/// A chunk that has blocks with slots of their own and later ones: the conversation goes back into it and on in another way, so
/// that it gets another chunk, and the memory of the old one goes to somebody else. The engine must not look there any more.
fn moved(e: &mut Engine, long: &[usize], other: &[usize], [slots, ring]: [usize; 2], room: usize) -> Result<()> {
    // both kinds are in the chunk, and there is room for the passes that follow
    let end = (slots + (slots.next_multiple_of(CHUNK) - slots) / 2) * POOL;
    ensure!(long.len() >= end + 1200 && other.len() >= 240, "prompts of {} and 240 tokens", end + 1200);
    let mut want: Option<Vec<Vec<u32>>> = None;
    for with in [false, true] {
        e.reset()?;
        let mut cache = Cache::new(&e.gpu.clone(), Place::Ram, room);
        if with {
            let shelf = cache.shelf(e);
            e.use_ram(slots, ring, shelf)?;
        }
        read_prompt(e, Some(&mut cache), &long[..end], &[], false)?;
        cache.save(e, false)?;
        long[end..end + 1200].chunks(FEED).try_for_each(|p| e.forward(p, 1, None, None))?;
        cache.save(e, false)?;
        let back = [&long[..end], &other[..1]].concat();
        let known = cache.resume(e, &back)?;
        ensure!(known == end, "knew {known} of {end} tokens");
        let mut seen = vec![];
        for (i, part) in other[..240].chunks(FEED).enumerate() {
            e.forward(part, 1, None, None)?;
            seen.push(e.top(1, 20)?[0].iter().flat_map(|t| [t.0 as u32, t.1.to_bits()]).collect::<Vec<_>>());
            if i == 0 {
                // here the ways part, and then the other way is forgotten
                cache.save(e, false)?;
                cache.spoil()?;
            }
        }
        if let Some(want) = &want {
            let same = want.iter().zip(&seen).filter(|(a, b)| a == b).count();
            println!("{slots} slots, back to {end} tokens and on in another way: {same} of {} passes are the same", want.len());
            e.reset()?;
            e.use_card()?;
            ensure!(same == want.len(), "the engine reads what is not the conversation's any more");
        }
        want = Some(seen);
    }
    Ok(())
}
