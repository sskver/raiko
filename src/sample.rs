//! Picking tokens by chance, and drafts that do not change the chances.

use std::cmp::Ordering;

/// Tokens and how likely each is. They sum to 1.
pub type Odds = Vec<(usize, f32)>;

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
    fn chance(&mut self) -> f32 {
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
    /// and after the last. What comes out has the odds the model alone would give it: a draft stays with the odds
    /// model / drafter, and in place of a refused one comes a token from what the drafter offers too rarely.
    pub fn verify(&mut self, drafts: &[Draft], rows: &[Odds]) -> Vec<usize> {
        let mut out = vec![];
        for (draft, target) in drafts.iter().zip(rows) {
            let of = |odds: &Odds, token: usize| odds.iter().find(|o| o.0 == token).map_or(0.0, |o| o.1);
            if self.chance() * of(&draft.odds, draft.token) < of(target, draft.token) {
                out.push(draft.token);
                continue;
            }
            let left: Odds = target.iter().map(|&(t, p)| (t, (p - of(&draft.odds, t)).max(0.0))).collect();
            let any = left.iter().any(|o| o.1 > 0.0);
            let token = self.draw(&if any { scale(left) } else { target.clone() });
            out.push(token);
            return out;
        }
        out.push(self.draw(&rows[drafts.len()]));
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

    /// Two drafts from odds that are wrong in every way: too high, too low, missing, impossible.
    #[test]
    fn drafts_do_not_change_the_odds() {
        let target = [vec![(1, 0.5), (2, 0.3), (3, 0.2)], vec![(1, 0.1), (4, 0.9)], vec![(5, 1.0)]];
        let offers = [vec![(1, 0.2), (2, 0.6), (9, 0.2)], vec![(4, 0.3), (1, 0.7)]];
        for sure in [false, true] {
            let mut s = Sampler { temperature: 1.0, top_p: 1.0, top_k: 20, seed: 7 };
            const RUNS: usize = 400_000;
            let (mut first, mut second, mut seconds) = ([0; 10], [0; 10], 0);
            for _ in 0..RUNS {
                let drafts = offers.iter().map(|o| {
                    let odds = if sure { vec![(o[1].0, 1.0)] } else { o.clone() };
                    Draft { token: s.draw(&odds), odds, sure: 0.0 }
                });
                let drafts: Vec<Draft> = drafts.collect();
                let out = s.verify(&drafts, &target);
                first[out[0]] += 1;
                if let Some(t) = out.get(1) {
                    second[*t] += 1;
                    seconds += 1;
                }
            }
            for (seen, runs, want) in [(first, RUNS, &target[0]), (second, seconds, &target[1])] {
                assert_eq!(want.iter().map(|w| seen[w.0]).sum::<usize>(), runs, "a token that cannot be");
                for w in want {
                    let got = seen[w.0] as f32 / runs as f32;
                    assert!((got - w.1).abs() < 0.005, "token {} came with {got}, not {}", w.0, w.1);
                }
            }
        }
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
