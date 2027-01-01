//! `raiko pair MODEL A:B -d DRAFTER`: passes with tokens of two conversations. Each has to get what it gets alone, to the last bit, and how
//! long does such a pass take against two?

use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};

use crate::engine::Engine;
use crate::engine::cache::{Cache, read_prompt};
use crate::engine::duet::{Line, both};
use crate::engine::gpu::Place;
use crate::engine::sample::Sampler;
use crate::engine::spine::{How, Spine};
use crate::engine::write::{Ask, News, Options, Raiko, Writer, generate};
use crate::model::Model;
use crate::shape::{VOCAB, WIDE};

/// Tokens of the first and the second conversation in a pass, and how many of them stay.
const PASSES: [[(usize, usize); 2]; 14] = [
    [(1, 1), (1, 1)], [(2, 1), (3, 3)], [(3, 2), (2, 1)], [(4, 4), (4, 1)], [(5, 1), (3, 2)], [(3, 3), (5, 4)], [(8, 1), (8, 8)], [(8, 8), (8, 2)],
    [(1, 1), (7, 3)], [(7, 7), (1, 1)], [(10, 9), (4, 2)], [(2, 2), (13, 11)], [(6, 5), (6, 6)], [(1, 1), (15, 12)],
];
/// Rounds through all of them.
const ROUNDS: usize = 4;
/// At the end of each text, for the passes.
const FED: usize = 400;

/// What came of a pass for one conversation: all its logits, and the drafts after it.
type Seen = (u64, Vec<[u32; 2]>);

fn hash(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}
/// The next tokens of a text, the first `right` of them, and wrong ones up to `size`.
fn next(text: &[usize], at: usize, (size, right): (usize, usize)) -> Vec<usize> {
    (0..size).map(|i| if i < right { text[at + i] } else { 1000 + i }).collect()
}
fn drafts(e: &Engine, spine: Option<&Spine>, token: usize) -> Result<Vec<[u32; 2]>> {
    let Some(s) = spine else { return Ok(vec![]) };
    let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
    Ok(s.drafts(e, token, How { sampler: &mut sampler, likeliest: true, least: 0.0, told: &[] })?.iter().map(|d| [d.token as u32, d.sure.to_bits()]).collect())
}

/// Two answers, alone and then at once: the same text, and how much faster?
pub fn write(e: &mut Engine, m: &Model, spine: Option<&Spine>, texts: &[Vec<usize>], n: usize) -> Result<()> {
    let end = m.gguf.num("tokenizer.ggml.eos_token_id")? as usize;
    let greedy = || Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
    println!("the answers of each pair, tokens until the first one ends, tok/s by turns and at once");
    let (mut all, mut bad) = ([0.0f64; 3], 0);
    for (a, b) in texts.iter().zip(texts.iter().skip(1)) {
        let texts = [a, b];
        let mut alone = vec![];
        for text in texts {
            e.reset()?;
            let mut o = Options { n, sampler: greedy(), sure: None, likeliest: false, endless: false, watch: false, slow: false, copy: true, marks: vec![] };
            let w = generate(e, m, text, &mut o, spine, &mut None, &mut |_| true)?.context("stopped")?;
            alone.push((w.text, (w.tokens as f64) / w.time));
        }
        e.reset()?;
        let mut cache = Cache::new(&e.gpu.clone(), Place::Ram, 8 << 30);
        let mut lines = vec![];
        let mut out = [vec![], vec![]];
        for (text, out) in texts.iter().zip(&mut out) {
            read_prompt(e, Some(&mut cache), text, &[], false)?;
            let first = e.top(1, 1)?[0][0].0;
            out.push(first);
            lines.push(Line::new(text, first, greedy(), None));
        }
        // the second is the one that the engine is at
        ensure!(e.other.is_some() && e.plain(), "the two are not both on the card");
        e.swap_text()?;
        let mut lines: [Line; 2] = lines.try_into().ok().context("two answers")?;
        let (start, mut rounds) = (Instant::now(), 0);
        both(e, spine, &mut lines, 1, end, &mut |new| {
            rounds += 1;
            out.iter_mut().zip(new).for_each(|(out, new)| out.extend(new));
            out.iter().all(|o| o.len() < n)
        })?;
        let time = start.elapsed().as_secs_f64();
        let same = [0, 1].map(|i| out[i].iter().zip(&alone[i].0).take_while(|(a, b)| a == b).count());
        let wrong = (0..2).filter(|&i| same[i] < out[i].len().min(alone[i].0.len())).count();
        bad += wrong;
        let wrote = [0, 1].map(|i| (out[i].len() - 1) as f64);
        let turns = wrote[0] / alone[0].1 + wrote[1] / alone[1].1;
        let sum = wrote[0] + wrote[1];
        println!("  after {:>6} and {:>6}: {:>4} + {:>4} in {rounds} rounds of {:.2} ms, {:>6.1} -> {:>6.1}, {:.2}x{}", a.len(), b.len(), wrote[0], wrote[1],
            time * 1e3 / rounds as f64, sum / turns, sum / time, turns / time, if wrong > 0 { format!("; ANOTHER TEXT after {same:?}") } else { String::new() });
        all = [all[0] + sum, all[1] + turns, all[2] + time];
    }
    println!("all: {:.1} -> {:.1} tok/s, {:.2}x", all[0] / all[1], all[0] / all[2], all[1] / all[2]);
    e.reset()?;
    ensure!(bad == 0, "{bad} answers are not as if alone");
    Ok(())
}

/// Two requests as the server gives them to the writer, where it is easy to take one for the other: one begins with all of the other, both
/// are the same, an image was there before, and one reaches the end of its half.
pub fn writer(e: Engine, m: &Model, spine: Option<Spine>, text: &[usize], n: usize) -> Result<()> {
    let gpu = e.gpu.clone();
    let mut w = Raiko { e, m, spine, cache: None, sure: None };
    let ask = |prompt: &[usize], most: usize| Ask { prompt: prompt.to_vec(), images: vec![], most, sampler: Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 } };
    let fresh = |w: &mut Raiko| -> Result<()> {
        w.e.reset()?;
        w.cache = Some(Cache::new(&gpu, Place::Ram, 8 << 30));
        Ok(())
    };
    fn wrote(w: &mut Raiko, ask: Ask, n: usize) -> Result<Vec<usize>> {
        let mut out = vec![];
        w.write(ask, &mut |news| {
            if let News::Wrote(new) = news {
                out.extend(new);
            }
            out.len() < n
        })?;
        Ok(out)
    }
    // a place where the model goes on as the text does, in its first half
    let mut short = None;
    for at in text.len() / 3..text.len() / 3 + 60 {
        fresh(&mut w)?;
        if wrote(&mut w, ask(&text[..at], 1), 1)? == text[at..at + 1] {
            short = Some(at);
            break;
        }
    }
    let short = short.context("the model never writes what comes next in this text")?;
    let mut bad = 0;
    let alike = [&text[..short * 3 / 4], &text[text.len() - short / 4..]].concat();
    for (name, a, b, bent) in [
        ("one begins with all of the other", text, &text[..short], false),
        // neither is taken for the other at first, and after one more token it is
        ("the same, just over twice as long", &text[..2 * short + 1], &text[..short], false),
        ("the other way round", &text[..short], text, false),
        // as two agents with the same tools, whose own part is still short
        ("they begin alike", &text[..short], &alike, false),
        ("both are the same", text, text, false),
        ("after an image", &text[..short], &text[text.len() / 2..], true),
    ] {
        let prompts = [a, b];
        let mut alone = vec![];
        for p in prompts {
            fresh(&mut w)?;
            alone.push(wrote(&mut w, ask(p, n), n)?);
        }
        fresh(&mut w)?;
        if bent {
            w.e.bend()?;
        }
        let mut out = vec![];
        for p in prompts {
            out.push(wrote(&mut w, ask(p, n), 1)?);
        }
        let asks = [0, 1].map(|i| ask(&[prompts[i], &out[i]].concat(), n - out[i].len()));
        let did = w.write_both(asks, &mut |i, news| {
            if let News::Wrote(new) = news {
                out[i].extend(new);
            }
            true
        });
        let same = [0, 1].map(|i| out[i].iter().zip(&alone[i]).take_while(|(a, b)| a == b).count() == out[i].len().min(alone[i].len()));
        let good = did.is_ok() && same == [true; 2];
        bad += !good as usize;
        println!("{name}, {} and {} tokens: {} + {} written at once: {did:?}, as if alone: {same:?}{}", a.len(), b.len(), out[0].len(), out[1].len(), if good { "" } else { "  WRONG" });
    }
    w.e.reset()?;
    ensure!(bad == 0, "{bad} pairs are wrong");
    Ok(())
}

pub fn run(e: &mut Engine, spine: Option<&Spine>, texts: &[Vec<usize>]) -> Result<()> {
    let [a, b] = texts else { bail!("two texts") };
    ensure!(a.len().min(b.len()) > FED + 1000, "longer texts");
    let (texts, starts) = ([a, b], [a.len() - FED, b.len() - FED]);
    let gpu = e.gpu.clone();
    let mut alone: [Vec<Seen>; 2] = [vec![], vec![]];
    let mut apart = [0.0f64; WIDE + 1];
    for i in 0..2 {
        e.reset()?;
        read_prompt(e, None, &texts[i][..starts[i]], &[], false)?;
        for sizes in std::iter::repeat_n(PASSES, ROUNDS).flatten() {
            let (size, right) = sizes[i];
            let tokens = next(texts[i], e.c.tokens.len(), (size, right));
            let ms = gpu.time(&mut || e.forward(&tokens, size, None, None))?;
            apart[sizes[0].0 + sizes[1].0] += f64::from(ms);
            let logits = hash(&e.logits(size)?);
            e.keep(right);
            let token = texts[i][e.c.tokens.len()];
            alone[i].push((logits, drafts(e, spine, token)?));
        }
    }
    e.reset()?;
    let mut cache = Cache::new(&gpu, Place::Ram, 8 << 30);
    for (text, start) in texts.iter().zip(starts) {
        read_prompt(e, Some(&mut cache), &text[..start], &[], false)?;
    }
    ensure!(e.other.is_some() && e.plain(), "the two are not both on the card");
    let mut steps = [0.0f32; 3];
    // `c` is the second one now, and it goes first every other time
    let (mut first, mut bad, mut together, mut count) = (1, vec![], [0.0f64; WIDE + 1], [0usize; WIDE + 1]);
    for (n, sizes) in std::iter::repeat_n(PASSES, ROUNDS).flatten().enumerate() {
        if n % 3 == 2 {
            e.swap()?;
            first = 1 - first;
        }
        let order = [first, 1 - first];
        let known = [e.c.tokens.len(), e.other.as_ref().context("the other")?.tokens.len()];
        let tokens = [0, 1].map(|k| next(texts[order[k]], known[k], sizes[order[k]]));
        let t = tokens[0].len() + tokens[1].len();
        let ms = gpu.time(&mut || e.forward_pair([&tokens[0], &tokens[1]]))?;
        (together[t], count[t]) = (together[t] + f64::from(ms), count[t] + 1);
        let logits = e.logits(t)?;
        let (x, y) = logits.split_at(tokens[0].len() * VOCAB);
        let got = [hash(x), hash(y)];
        e.keep_pair(order.map(|i| sizes[i].1))?;
        if let Some(s) = spine {
            // one step for both, of any sizes
            let anchors = [texts[order[0]][e.c.tokens.len()], texts[order[1]][e.other.as_ref().context("the other")?.tokens.len()]];
            let rows = [[7, 7], [4, 7], [5, 4], [7, 5], [4, 4]][n % 5];
            let a = s.look_as(0, e, anchors[0])?;
            e.swap()?;
            let b = s.look_as(1, e, anchors[1])?;
            e.swap()?;
            let mut samplers = [1, 2].map(|seed| Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed });
            let hows = samplers.each_mut().map(|sampler| How { sampler, likeliest: true, least: 0.0, told: &[] });
            let start = Instant::now();
            let both = s.draft_both(e, [&a, &b], rows, hows)?;
            let made = start.elapsed().as_secs_f32();
            for k in 0..2 {
                let got: Vec<_> = both[k].iter().map(|d| [d.token as u32, d.sure.to_bits()]).collect();
                if got != alone[order[k]][n].1[..rows[k]] {
                    bad.push(format!("drafts of {} in a step for both after pass {n}, {rows:?} rows", ["a", "b"][order[k]]));
                }
            }
            if rows == [7, 7] {
                let start = Instant::now();
                s.draft(e, &a, How { sampler: &mut samplers[0], likeliest: true, least: 0.0, told: &[] }, None)?;
                steps = [steps[0] + 1e3 * made, steps[1] + 1e3 * start.elapsed().as_secs_f32(), steps[2] + 1.0];
            }
        }
        for k in 0..2 {
            let i = order[k];
            let token = texts[i][e.c.tokens.len()];
            let drafts = drafts(e, spine, token)?;
            if got[k] != alone[i][n].0 {
                bad.push(format!("logits of {} in pass {n} {sizes:?}", ["a", "b"][i]));
            }
            if drafts != alone[i][n].1 {
                bad.push(format!("drafts of {} after pass {n}", ["a", "b"][i]));
            }
            // and back again after the second
            e.swap()?;
        }
    }
    println!("{} passes for two: {} things differ from each alone {:?}", PASSES.len() * ROUNDS, bad.len(), &bad[..bad.len().min(6)]);
    println!("a drafting step of 7 rows for one {:.3} ms, for both {:.3} ms", steps[1] / steps[2], steps[0] / steps[2]);
    println!("tokens in the pass, ms for two passes, for one, gain");
    for t in (1..=WIDE).filter(|t| count[*t] > 0) {
        let n = count[t] as f64;
        println!("{t:>4} {:>8.2} {:>8.2} {:>6.2}", apart[t] / n, together[t] / n, apart[t] / together[t]);
    }
    println!(" all {:>24.2}", apart.iter().sum::<f64>() / together.iter().sum::<f64>());
    e.reset()?;
    ensure!(bad.is_empty(), "a pass for two is not what each gets alone");
    Ok(())
}
