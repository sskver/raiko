//! Drafts that cost nothing: what followed the last time the text went like this. Code that is edited, files that are
//! quoted and names come again and again.

use std::collections::HashMap;

use crate::engine::fit;
use crate::engine::sample::Draft;
use crate::shape::{MAXT, VOCAB, WIDE};

/// Tokens that have to be the same before a place counts.
const LEAST: usize = 3;
/// Places looked at, latest first, and how far back they are compared.
const PLACES: usize = 16;
const FAR: usize = 64;
/// Equal tokens after which a copy is worth a wide pass.
const SURE: usize = 12;
/// Wide passes in a row of which all was right, after which the drafter is not asked any more. In real work (LAB.md) it keeps
/// more than a copy does, however long the match; but not where a whole file is written again.
const ROW: usize = 2;

pub struct Copies {
    tokens: Vec<usize>,
    /// where the last LEAST tokens were seen last (the place after them), and for every place the one before it
    last: HashMap<[usize; LEAST], usize>,
    before: Vec<usize>,
    /// the last wide passes in a row of which all was right
    row: usize,
}

impl Copies {
    pub fn new() -> Self {
        Self { tokens: vec![], last: HashMap::new(), before: vec![], row: 0 }
    }

    pub fn extend(&mut self, tokens: &[usize]) {
        for &t in tokens {
            self.tokens.push(t);
            let at = self.tokens.len();
            let earlier = self.tokens.last_chunk().and_then(|end| self.last.insert(*end, at));
            self.before.push(earlier.unwrap_or(0));
        }
    }

    /// The place after the longest match of the text and `more`, and how many tokens are the same. `at`: the last place that
    /// follows the same LEAST tokens.
    fn longest(&self, more: &[usize], mut at: usize) -> (usize, usize) {
        let (mut best, mut same) = (0, 0);
        for _ in 0..PLACES {
            if at == 0 {
                break;
            }
            let end = more.iter().rev().chain(self.tokens.iter().rev());
            let equal = self.tokens[..at].iter().rev().zip(end).take(FAR).take_while(|(a, b)| a == b).count();
            if equal > same {
                (best, same) = (at, equal);
            }
            at = self.before[at - 1];
        }
        (best, same)
    }
    /// What fills a wide pass after the drafter's drafts, if the text went the same way before: through all of them and some
    /// tokens more.
    pub fn further(&self, drafts: &[Draft]) -> Vec<Draft> {
        let most = WIDE - 1 - drafts.len();
        let tokens: Vec<usize> = drafts.iter().map(|d| d.token).collect();
        let Some(at) = tokens.last_chunk().and_then(|end| self.last.get(end)) else { return vec![] };
        let (best, same) = self.longest(&tokens, *at);
        if same < SURE || best + most > self.tokens.len() {
            return vec![];
        }
        copied(&self.tokens[best..best + most], 1 + drafts.len())
    }

    /// Tokens that may come next, for a pass without the drafter: a wide one if the match is long. With a drafter there are none,
    /// unless copies were right for long enough.
    pub fn draft(&self, drafter: bool) -> Vec<Draft> {
        let (best, same) = self.longest(&[], self.before.last().copied().unwrap_or(0));
        let there = &self.tokens[best..];
        let wide = same >= SURE && there.len() >= WIDE - 1;
        if same < LEAST || drafter && !(wide && self.row >= ROW) {
            return vec![];
        }
        copied(&there[..there.len().min(if wide { WIDE } else { MAXT } - 1)], 1)
    }

    /// `right` of the pass's `drafts` were kept.
    pub fn learn(&mut self, drafts: usize, right: usize) {
        self.row = if drafts == WIDE - 1 && right == drafts { self.row + 1 } else { 0 };
    }
}

/// Drafts of these tokens, for a pass that has `taken` others.
fn copied(tokens: &[usize], taken: usize) -> Vec<Draft> {
    // an image cannot be written. What is left before one may not fill a wide pass, and there is none between the two sizes
    let n = tokens.iter().take_while(|t| **t < VOCAB).count();
    tokens[..fit(taken + n).saturating_sub(taken)].iter().map(|&token| Draft { token, odds: vec![(token, 1.0)], sure: 1.0 }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_what_came_after_the_longest_match() {
        let mut c = Copies::new();
        let next = |c: &Copies| c.draft(false).iter().take(3).map(|d| d.token).collect::<Vec<_>>();
        c.extend(&[1, 2, 3, 4, 50, 51, 52, 9, 2, 3, 4, 60, 61, 62, 1, 2, 3]);
        assert_eq!(next(&c), [4, 50, 51]);
        c.extend(&[4]);
        // the later place has only three equal tokens, the earlier one four
        assert_eq!(next(&c), [50, 51, 52]);
        c.extend(&[7]);
        assert!(next(&c).is_empty());
        // a repetition may go on into itself
        c.extend(&[5, 5, 5, 5, 5]);
        assert_eq!(next(&c), [5]);
    }

    #[test]
    fn goes_on_after_drafts_that_agree() {
        let mut c = Copies::new();
        c.extend(&(0..40).collect::<Vec<_>>());
        c.extend(&[90, 91, 6, 7, 8, 9, 10]);
        let drafts = |from: usize| (from..from + 7).map(|token| Draft { token, odds: vec![], sure: 1.0 }).collect::<Vec<_>>();
        let next = |c: &Copies, d: Vec<Draft>| c.further(&d).iter().map(|d| d.token).collect::<Vec<_>>();
        assert_eq!(next(&c, drafts(11)), (18..26).collect::<Vec<_>>());
        // the token before them is another one there
        assert!(next(&c, drafts(12)).is_empty());
        // too little comes after
        c.extend(&[32]);
        assert!(next(&c, drafts(33)).is_empty());
    }

    #[test]
    fn stops_before_an_image_with_a_pass_that_exists() {
        for before_it in 0..=WIDE {
            let text: Vec<usize> = (0..40 + before_it).chain(std::iter::repeat_n(VOCAB, 50)).collect();
            let mut c = Copies::new();
            c.extend(&text);
            c.extend(&(0..40).collect::<Vec<_>>());
            let n = c.draft(false).len();
            assert_eq!((n, fit(1 + n)), (if before_it < WIDE - 1 { before_it.min(MAXT - 1) } else { WIDE - 1 }, 1 + n));
            // the drafter's, and then a copy
            let drafts: Vec<Draft> = (40..47).map(|token| Draft { token, odds: vec![], sure: 1.0 }).collect();
            let n = drafts.len() + c.further(&drafts).len();
            assert_eq!(fit(1 + n), 1 + n, "{before_it} tokens before an image");
        }
    }

    #[test]
    fn leaves_the_drafter_out_after_wide_passes() {
        let mut c = Copies::new();
        c.extend(&(0..60).chain(0..20).collect::<Vec<_>>());
        assert!(c.draft(false).len() == 15 && c.draft(true).is_empty());
        c.learn(15, 15);
        assert!(c.draft(true).is_empty());
        c.learn(15, 15);
        assert_eq!(c.draft(true)[0].token, 20);
        c.learn(15, 14);
        assert!(c.draft(true).is_empty());
    }
}
