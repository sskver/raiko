//! `raiko pair MODEL A:B -d DRAFTER`: passes with tokens of two conversations. Each has to get what it gets alone, to the last bit, and how
//! long does such a pass take against two?

use anyhow::{Context, Result, bail, ensure};

use crate::engine::Engine;
use crate::engine::cache::{Cache, read_prompt};
use crate::engine::gpu::Place;
use crate::engine::sample::Sampler;
use crate::engine::spine::{How, Spine};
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
