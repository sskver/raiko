//! Drafts that cost nothing: what followed the last time the text went like this. Code that is edited, files that are
//! quoted and names come again and again.

use std::collections::HashMap;

use crate::sample::Draft;
use crate::shape::{MAXT, WIDE};

/// Tokens that have to be the same before a place counts.
const LEAST: usize = 3;
/// Places looked at, latest first, and how far back they are compared.
const PLACES: usize = 16;
const FAR: usize = 64;
/// What is believed of a copy after LEAST to 5, 6 to 11, 12 to 23 and more equal tokens, until this text shows better.
/// Counts for as much as BELIEF real ones.
const RATES: [f32; 4] = [0.5, 0.75, 0.9, 0.97];
const BELIEF: f32 = 8.0;

pub struct Copies {
    tokens: Vec<usize>,
    /// where the last LEAST tokens were seen last (the place after them), and for every place the one before it
    last: HashMap<[usize; LEAST], usize>,
    before: Vec<usize>,
    /// for each kind of match, how many copied tokens were tried and how many were right
    seen: [(f32, f32); RATES.len()],
    kind: usize,
}

impl Copies {
    pub fn new() -> Self {
        Self { tokens: vec![], last: HashMap::new(), before: vec![], seen: [(0.0, 0.0); RATES.len()], kind: 0 }
    }

    pub fn extend(&mut self, tokens: &[usize]) {
        for &t in tokens {
            self.tokens.push(t);
            let at = self.tokens.len();
            let earlier = self.tokens.last_chunk().and_then(|end| self.last.insert(*end, at));
            self.before.push(earlier.unwrap_or(0));
        }
    }

    /// Up to `most` tokens that may come next, each with how likely it is to be right if those before it are.
    pub fn draft(&mut self, most: usize) -> Vec<Draft> {
        let n = self.tokens.len();
        let (mut best, mut same) = (0, 0);
        let mut at = self.before.last().copied().unwrap_or(0);
        for _ in 0..PLACES {
            if at == 0 {
                break;
            }
            let equal = self.tokens[..at].iter().rev().zip(self.tokens.iter().rev()).take(FAR).take_while(|(a, b)| a == b).count();
            if equal > same {
                (best, same) = (at, equal);
            }
            at = self.before[at - 1];
        }
        if same < LEAST {
            return vec![];
        }
        self.kind = [6, 12, 24].iter().filter(|&&least| same >= least).count();
        let (tried, right) = self.seen[self.kind];
        let sure = (right + RATES[self.kind] * BELIEF) / (tried + BELIEF);
        self.tokens[best..n.min(best + most)].iter().map(|&token| Draft { token, odds: vec![(token, 1.0)], sure }).collect()
    }

    /// Of the last draft `tried` tokens were tried, and the first `right` of them kept.
    pub fn learn(&mut self, tried: usize, right: usize) {
        let seen = &mut self.seen[self.kind];
        // those after the first wrong one say nothing
        *seen = (seen.0 + tried.min(right + 1) as f32, seen.1 + right as f32);
        if seen.0 > 200.0 {
            *seen = (seen.0 / 2.0, seen.1 / 2.0);
        }
    }
}

/// How many drafts will be kept, on average.
pub fn expected(drafts: &[Draft]) -> f32 {
    let mut chance = 1.0;
    drafts.iter().map(|d| { chance *= d.sure; chance }).sum()
}

/// As many of them as a pass can take: a wide one takes WIDE_COST as long, so the tokens beyond MAXT must be worth it.
pub fn fitting(mut drafts: Vec<Draft>) -> Vec<Draft> {
    const WIDE_COST: f32 = 1.65;
    let few = 1.0 + expected(&drafts[..drafts.len().min(MAXT - 1)]);
    if drafts.len() + 1 < WIDE || 1.0 + expected(&drafts) < few * WIDE_COST {
        drafts.truncate(MAXT - 1);
    }
    drafts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_what_came_after_the_longest_match() {
        let mut c = Copies::new();
        let next = |c: &mut Copies| c.draft(3).iter().map(|d| d.token).collect::<Vec<_>>();
        c.extend(&[1, 2, 3, 4, 50, 51, 52, 9, 2, 3, 4, 60, 61, 62, 1, 2, 3]);
        assert_eq!(next(&mut c), [4, 50, 51]);
        c.extend(&[4]);
        // the later place has only three equal tokens, the earlier one four
        assert_eq!(next(&mut c), [50, 51, 52]);
        c.extend(&[7]);
        assert!(next(&mut c).is_empty());
        // a repetition may go on into itself
        c.extend(&[5, 5, 5, 5, 5]);
        assert_eq!(next(&mut c), [5]);
    }

    #[test]
    fn learns_how_sure_it_can_be() {
        let mut c = Copies::new();
        c.extend(&[1, 2, 3, 4, 1, 2, 3]);
        let before = c.draft(1)[0].sure;
        (0..50).for_each(|_| c.learn(1, 0));
        assert!(before == RATES[0] && c.draft(1)[0].sure < 0.1);
    }
}
