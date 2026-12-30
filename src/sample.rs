//! Picking tokens by chance, and drafts that do not change the chances.

use std::cmp::Ordering;

/// Tokens and how likely each is. They sum to 1.
pub type Odds = Vec<(usize, f32)>;

#[derive(Clone)]
pub struct Sampler {
    /// 0: always the best token
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

/// A draft with the odds it was drawn from, and how likely it is to be right, known before it was drawn.
pub struct Draft {
    pub token: usize,
    pub odds: Odds,
    pub sure: f32,
}

impl Sampler {
    /// From 0 up to 1 (splitmix64).
    pub fn chance(&mut self) -> f32 {
        self.seed = self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.seed ^ self.seed >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ z >> 31) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Logits as odds at this temperature.
    pub fn odds(&self, logits: &[(usize, f32)]) -> Odds {
        let by = |a: &&(usize, f32), b: &&(usize, f32)| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal).then(b.0.cmp(&a.0));
        let Some(best) = logits.iter().max_by(by) else { return vec![] };
        if self.temperature <= 0.0 {
            return vec![(best.0, 1.0)];
        }
        scale(logits.iter().map(|l| (l.0, ((l.1 - best.1) / self.temperature).exp())).collect())
    }

    /// The model's odds from its best logits, best first: top_k of them, and of those as many as make up top_p.
    pub fn target(&self, best: &[(usize, f32)]) -> Odds {
        let mut odds = self.odds(&best[..self.top_k.min(best.len())]);
        let mut sum = 0.0;
        let keep = odds.iter().take_while(|o| {
            sum += o.1;
            sum - o.1 < self.top_p
        });
        odds.truncate(keep.count());
        scale(odds)
    }

    pub fn draw(&mut self, odds: &Odds) -> usize {
        let mut left = self.chance();
        for o in odds {
            left -= o.1;
            if left < 0.0 {
                return o.0;
            }
        }
        // rounding can leave a last bit
        odds.iter().rev().find(|o| o.1 > 0.0).map_or(0, |o| o.0)
    }

    /// Keeps drafts from the first on, and adds one token of the model's own. `rows` has the model's odds at each draft
    /// and after the last. What comes out has the odds the model alone would give it.
    ///
    /// Drafts are judged as a block (Sun et al., "Block Verification Accelerates Speculative Decoding"), which keeps more of
    /// them than one after the other: a draft that the drafter offers too rarely makes up for one that it offers too often.
    /// Where to stop drafting may depend on drafts before that place, but not on what was drawn there.
    pub fn verify(&mut self, drafts: &[Draft], rows: &[Odds]) -> Vec<usize> {
        let of = |odds: &Odds, token: usize| odds.iter().find(|o| o.0 == token).map_or(0.0, |o| o.1);
        // what the model offers more of than the drafter, if the drafts before are kept with odds `kept`
        let left = |kept: f32, i: usize| -> Odds { rows[i].iter().map(|&(t, p)| (t, (kept * p - of(&drafts[i].odds, t)).max(0.0))).collect() };
        // so many drafts stay, and the odds with which they could
        let (mut stay, mut kept, mut stay_kept) = (0, 1.0f32, 1.0);
        for (i, draft) in drafts.iter().enumerate() {
            kept = (kept * of(&rows[i], draft.token) / of(&draft.odds, draft.token)).min(1.0);
            let here = if i + 1 < drafts.len() {
                let more: f32 = left(kept, i + 1).iter().map(|o| o.1).sum();
                if more > 0.0 { more / (more + 1.0 - kept) } else { 0.0 }
            } else {
                kept
            };
            // later drafts can still stay if these do not end here
            if self.chance() < here {
                (stay, stay_kept) = (i + 1, kept);
            }
        }
        let mut out: Vec<usize> = drafts[..stay].iter().map(|d| d.token).collect();
        let next = if stay < drafts.len() { left(stay_kept, stay) } else { vec![] };
        out.push(self.draw(&if next.iter().any(|o| o.1 > 0.0) { scale(next) } else { rows[stay].clone() }));
        out
    }
}

fn scale(mut odds: Odds) -> Odds {
    let sum: f32 = odds.iter().map(|o| o.1).sum();
    odds.iter_mut().for_each(|o| o.1 /= sum);
    odds
}

#[cfg(test)]
mod tests {
    use super::*;

    // odds of tokens 0, 1, 2 after each of them
    const MODEL: [[f32; 3]; 3] = [[0.5, 0.3, 0.2], [0.1, 0.0, 0.9], [0.25, 0.7, 0.05]];
    // wrong in every way: too high, too low, missing, impossible
    const DRAFTER: [[f32; 3]; 3] = [[0.1, 0.9, 0.0], [0.3, 0.2, 0.5], [0.3, 0.65, 0.05]];

    /// Writes three tokens after token 0 many times, in passes of up to `most` drafts. Returns how far the odds of any of the
    /// 27 texts are from the model's, and how many drafts were kept in a pass. `stop`: may the drafts end here, after these?
    fn write(most: usize, sure: bool, stop: impl Fn(usize, &[Draft]) -> bool) -> (f32, f32) {
        let row = |odds: &[f32; 3]| odds.iter().copied().enumerate().filter(|o| o.1 > 0.0).collect::<Odds>();
        let mut s = Sampler { temperature: 1.0, top_p: 1.0, top_k: 20, seed: 7 };
        const RUNS: usize = 1_000_000;
        let (mut seen, mut passes, mut kept) = ([0; 27], 0, 0);
        for _ in 0..RUNS {
            let mut text = vec![0];
            while text.len() < 4 {
                let mut drafts: Vec<Draft> = vec![];
                while drafts.len() < most && !stop(text[text.len() - 1], &drafts) {
                    let before = drafts.last().map_or(text[text.len() - 1], |d| d.token);
                    let mut odds = row(&DRAFTER[before]);
                    if sure {
                        odds = vec![(odds[odds.len() - 1].0, 1.0)];
                    }
                    drafts.push(Draft { token: s.draw(&odds), odds, sure: 0.0 });
                }
                let rows: Vec<Odds> = [text[text.len() - 1]].into_iter().chain(drafts.iter().map(|d| d.token)).map(|t| row(&MODEL[t])).collect();
                let new = s.verify(&drafts, &rows);
                (passes, kept) = (passes + 1, kept + new.len() - 1);
                text.extend(new);
            }
            seen[text[1] * 9 + text[2] * 3 + text[3]] += 1;
        }
        let far = |(i, n): (usize, &usize)| (*n as f32 / RUNS as f32 - MODEL[0][i / 9] * MODEL[i / 9][i / 3 % 3] * MODEL[i / 3 % 3][i % 3]).abs();
        (seen.iter().enumerate().map(far).fold(0.0, f32::max), kept as f32 / passes as f32)
    }

    #[test]
    fn drafts_do_not_change_the_odds() {
        // a deviation of chance alone is 0.0004
        const FAR: f32 = 0.002;
        for most in 0..=4 {
            for sure in [false, true] {
                let (far, _) = write(most, sure, |_, _| false);
                assert!(far < FAR, "{most} drafts, sure {sure}: off by {far}");
            }
        }
        // stopping where the drafter does not know what comes next: that depends on the token before
        let (far, _) = write(4, false, |last, d| d.last().map_or(last, |d| d.token) == 1);
        assert!(far < FAR, "with a cutoff: off by {far}");
    }

    #[test]
    fn a_cutoff_that_looks_at_the_draw_would_be_noticed() {
        // leaves out a draft because it is an unlikely one itself, as raiko must not
        let mut s = Sampler { temperature: 1.0, top_p: 1.0, top_k: 20, seed: 7 };
        let (offer, target) = (vec![(0, 0.9), (1, 0.1)], vec![(0, 0.5), (1, 0.5)]);
        let mut first = 0;
        for _ in 0..100_000 {
            let mut drafts = vec![Draft { token: s.draw(&offer), odds: offer.clone(), sure: 0.0 }];
            drafts.retain(|d| d.token == 0);
            first += (s.verify(&drafts, &vec![target.clone(); drafts.len() + 1])[0] == 0) as usize;
        }
        assert!((first as f32 / 1e5 - 0.55).abs() < 0.01, "{first}");
    }

    #[test]
    fn top_p_keeps_the_token_that_reaches_it() {
        let s = Sampler { temperature: 1.0, top_p: 0.7, top_k: 3, seed: 0 };
        let best: Vec<(usize, f32)> = [(4, 0.5f32), (2, 0.25), (7, 0.25), (1, 0.2)].map(|(t, p)| (t, p.ln())).to_vec();
        let got = s.target(&best);
        assert_eq!(got.iter().map(|o| o.0).collect::<Vec<_>>(), [4, 2]);
        assert!((got[0].1 - 2.0 / 3.0).abs() < 1e-5);
    }
}
