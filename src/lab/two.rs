//! `raiko two`: what would a pass be worth that has tokens of two conversations? One of this conversation's tokens and another text's
//! after them picks experts as such a pass would. Only the states are wrong for the others, and what works on states is counted twice.

use std::collections::BTreeMap;

use anyhow::{Result, ensure};

use crate::engine::Engine;
use crate::shape::WIDE;

/// Places in the texts, and tokens between them.
const PLACES: usize = 40;
const STEP: usize = 9;

/// Kernels that read or write what belongs to one conversation.
fn states(name: &str) -> bool {
    ["recurrent", "attention", "choose_score", "choose_best", "choose_some", "choose_final", "ngram"].iter().any(|s| name.starts_with(s))
}

pub fn run(e: &mut Engine, texts: &[Vec<usize>], sizes: &[usize]) -> Result<()> {
    ensure!(texts.len() == 2, "two texts");
    let room = PLACES * STEP + 2 * WIDE;
    ensure!(texts.iter().all(|t| t.len() > room + 1000), "texts of more than {} tokens", room + 1000);
    let [a, b] = [0, 1].map(|i| &texts[i][texts[i].len() - room..]);
    let before = &texts[0][..texts[0].len() - room];
    e.reset()?;
    crate::engine::cache::read_prompt(e, None, before, &[], false)?;
    let gpu = e.gpu.clone();
    println!("after {} tokens, the mean of {PLACES} places. ms of the GPU", before.len());
    println!("{:>10}{:>9}{:>9}{:>9}{:>9}{:>10}{:>10}{:>16}{:>16}", "tokens", "alone", "states", "2 x same", "mixed", "states", "two apart", "two in one", "gain");
    for &t in sizes {
        ensure!(t > 0 && crate::engine::fit(2 * t) == 2 * t, "no pass has 2 x {t} tokens");
        // alone, twice as many of the same text, and half of them from the other
        let (mut all, mut state) = ([0.0f64; 3], [0.0f64; 3]);
        let mut kernels = BTreeMap::<String, [f64; 3]>::new();
        for place in 0..PLACES {
            let at = place * STEP;
            let passes = [a[at..at + t].to_vec(), a[at..at + 2 * t].to_vec(), [&a[at..at + t], &b[at..at + t]].concat()];
            for (i, tokens) in passes.iter().enumerate() {
                let mut pass = || -> Result<()> {
                    e.forward(tokens, tokens.len(), None, None)?;
                    e.top(tokens.len(), 20)?;
                    e.keep(0);
                    Ok(())
                };
                if place == 0 {
                    pass()?;
                }
                // the middle of three
                let mut runs = (0..3).map(|_| gpu.watch(&mut pass)).collect::<Result<Vec<_>>>()?;
                let whole = |r: &[(String, f32)]| r.iter().map(|k| k.1 as f64).sum::<f64>();
                runs.sort_by(|a, b| whole(a).total_cmp(&whole(b)));
                for (name, ms) in &runs[1] {
                    let ms = *ms as f64 / PLACES as f64;
                    all[i] += ms;
                    if states(name) {
                        state[i] += ms;
                    }
                    let name = name.split(" in ").next().unwrap_or(name).trim_end_matches(|c: char| c.is_ascii_digit() || c == '_');
                    kernels.entry(name.to_string()).or_default()[i] += ms;
                }
            }
        }
        // at worst the states' kernels run one after the other, at best they share the cores as those of one text do
        let (worst, best) = (all[2] - state[2] + 2.0 * state[0], all[2]);
        println!("{:>10}{:>9.2}{:>9.2}{:>9.2}{:>9.2}{:>10.2}{:>10.2}{:>16}{:>16}", format!("{t} + {t}"), all[0], state[0], all[1], all[2], state[2], 2.0 * all[0],
            format!("{best:.2} to {worst:.2}"), format!("{:.2} to {:.2}", 2.0 * all[0] / worst, 2.0 * all[0] / best));
        let mut rows: Vec<_> = kernels.into_iter().filter(|k| k.1[2] > 0.25).collect();
        rows.sort_by(|a, b| b.1[2].total_cmp(&a.1[2]));
        for (name, [one, same, mixed]) in rows {
            println!("    {name:<26}{one:>8.2}{same:>8.2}{mixed:>8.2}{}", if states(&name) { "  state" } else { "" });
        }
    }
    Ok(())
}
