//! `raiko rows`: are the first drafts the same if fewer are prepared, and what does that save?

use std::time::Instant;

use anyhow::{Context, Result, ensure};

use crate::engine::Engine;
use crate::engine::sample::Sampler;
use crate::engine::spine::{How, Spine};
use crate::shape::{SPINE_ROWS, WIDE};

const PLACES: usize = 60;
const TIMES: usize = 9;

pub fn run(e: &mut Engine, spine: Option<&Spine>, texts: &[Vec<usize>]) -> Result<()> {
    let spine = spine.context("this needs -d DRAFTER")?;
    let sizes = [SPINE_ROWS, 5, 4];
    println!("ms of a round of drafts with {sizes:?} rows, and with a pass of 4 after it. The drafts end at 0.25");
    for text in texts {
        ensure!(text.len() > PLACES * 3 + WIDE + 200, "longer texts");
        let start = text.len() - PLACES * 3 - WIDE;
        e.reset()?;
        crate::engine::cache::read_prompt(e, None, &text[..start], &[], false)?;
        let (mut wrong, mut compared, mut times) = (0, 0, [[0.0; 2]; 3]);
        for place in 0..PLACES {
            let at = start + place * 3;
            // what a pass leaves behind is looked at too: so first all that is compared, and then the time
            for (likeliest, least, timed) in [(true, 0.0, false), (true, 0.25, false), (false, 0.0, false), (false, 0.25, false), (true, 0.25, true)] {
                let mut first = vec![];
                for (i, rows) in sizes.into_iter().enumerate() {
                    spine.rows.set(rows);
                    let draft = |e: &Engine| {
                        let mut sampler = Sampler { temperature: 1.0, top_p: 0.95, top_k: 20, seed: place as u64 + 1 };
                        spine.drafts(e, text[at], How { sampler: &mut sampler, likeliest, least, told: &[] })
                    };
                    let seen: Vec<_> = draft(e)?.iter().take(4).map(|d| (d.token, d.sure.to_bits(), d.odds.iter().map(|o| (o.0, o.1.to_bits())).collect::<Vec<_>>())).collect();
                    if timed {
                        // not compared
                    } else if i == 0 {
                        first = seen;
                    } else {
                        compared += 1;
                        wrong += (seen != first) as usize;
                    }
                    if timed {
                        let mut each = [vec![], vec![]];
                        for _ in 0..TIMES {
                            let from = Instant::now();
                            draft(e)?;
                            each[0].push(from.elapsed().as_secs_f64() * 1e3);
                            e.forward(&text[at..at + 4], 4, None, None)?;
                            e.top(4, 20)?;
                            each[1].push(from.elapsed().as_secs_f64() * 1e3);
                            e.keep(0);
                        }
                        for (sum, mut each) in times[i].iter_mut().zip(each) {
                            each.sort_by(f64::total_cmp);
                            *sum += each[TIMES / 2] / PLACES as f64;
                        }
                    }
                }
            }
            e.forward(&text[at..at + 3], 1, None, None)?;
        }
        println!("after {start:>6}: {:.3?}, {:.3?}; {wrong} of {compared} rounds differ", times.map(|t| t[0]), times.map(|t| t[1]));
    }
    spine.rows.set(SPINE_ROWS);
    Ok(())
}
