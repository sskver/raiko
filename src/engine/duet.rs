//! Two answers written at once: each round has drafts for both, one pass for all of them, and each keeps what it got right.

use anyhow::{Context, Result};

use crate::engine::Engine;
use crate::engine::copy::Copies;
use crate::engine::sample::{Draft, Sampler};
use crate::engine::spine::{How, Spine};
use crate::engine::write::{LEAST, learn, rows};
use crate::shape::{SPINE_ROWS, WIDE};

/// So many drafts may be dropped for both to fit in one pass. If it were more, each has a pass of its own.
const GIVEN_UP: usize = 2;

/// What belongs to one answer while it is written.
pub struct Line {
    pub sampler: Sampler,
    sure: f32,
    copies: Copies,
    /// drafts that were worth trying of late
    lately: f32,
    /// the last token, which no pass has seen yet
    anchor: usize,
    /// of the drafts that are tried now: are they copied, and how many did the drafter make?
    copied: bool,
    prepared: usize,
    /// how many it was asked for
    asked: usize,
    /// all of them, also those that had no room in the pass
    proposed: usize,
}

impl Line {
    /// After a prompt and the first token of its answer.
    pub fn new(prompt: &[usize], first: usize, sampler: Sampler, sure: Option<f32>) -> Self {
        let mut copies = Copies::new();
        copies.extend(prompt);
        copies.extend(&[first]);
        Self { sampler, sure: sure.unwrap_or(LEAST), copies, lately: SPINE_ROWS as f32, anchor: first, copied: false, prepared: 0, asked: 0, proposed: 0 }
    }

    /// Copied drafts for what comes next. If there are none, `asked` says how many the drafter should make.
    fn copy(&mut self, drafter: bool) -> Vec<Draft> {
        let drafts = self.copies.draft(drafter);
        (self.copied, self.prepared, self.proposed) = (!drafts.is_empty(), 0, drafts.len());
        let repeats = self.copies.draft(false).len() == WIDE - 1;
        self.asked = if repeats { SPINE_ROWS } else { rows(self.lately) };
        drafts
    }
    fn how(&mut self) -> How<'_> {
        How { sampler: &mut self.sampler, likeliest: false, least: self.sure, told: &[] }
    }
    /// The drafter's, and copied ones after them where the text goes as it went before.
    fn drafted(&mut self, mut drafts: Vec<Draft>) -> Vec<Draft> {
        self.prepared = drafts.len();
        if drafts.len() == SPINE_ROWS {
            drafts.extend(self.copies.further(&drafts));
        }
        self.proposed = drafts.len();
        drafts
    }

    /// What of its drafts stays, and the token after them. `best`: the model's best tokens at each row of this answer.
    fn judge(&mut self, drafts: &[Draft], best: &[Vec<(usize, f32)>], end: usize, drafter: bool) -> Vec<usize> {
        let odds: Vec<_> = best.iter().map(|b| self.sampler.target(b)).collect();
        let mut new = self.sampler.verify(drafts, &odds);
        if let Some(i) = new.iter().position(|t| *t == end) {
            new.truncate(i + 1);
        }
        let right = new.iter().zip(drafts).take_while(|(a, b)| **a == b.token).count();
        if !self.copied && drafter {
            // drafts that had no room in the pass were not tried
            let used = self.prepared.min(drafts.len());
            self.lately = learn(self.lately, self.asked, used, right.min(used));
        }
        // if all that had room were right, the others count as right too
        self.copies.learn(self.proposed, if right == drafts.len() { self.proposed } else { right });
        self.copies.extend(&new);
        self.anchor = new[new.len() - 1];
        new
    }
}

/// Of two lists of drafts, drops the ends that are least likely to be right until both fit in a pass.
fn fit_both(drafts: &mut [Vec<Draft>; 2]) {
    let chance = |d: &[Draft]| d.iter().map(|d| d.sure).product::<f32>();
    while drafts[0].len() + drafts[1].len() + 2 > WIDE {
        let least = if drafts[1].is_empty() || !drafts[0].is_empty() && chance(&drafts[0]) < chance(&drafts[1]) { 0 } else { 1 };
        drafts[least].pop();
    }
}

/// Drafts for both. The engine is at the first before and after it.
fn propose(e: &mut Engine, spine: Option<&Spine>, lines: &mut [Line; 2]) -> Result<[Vec<Draft>; 2]> {
    let mut drafts = lines.each_mut().map(|l| l.copy(spine.is_some()));
    let Some(s) = spine else { return Ok(drafts) };
    let wanted = lines.each_ref().map(|l| !l.copied);
    if wanted == [true; 2] {
        let a = s.look_as(0, e, lines[0].anchor)?;
        e.swap_text()?;
        let b = s.look_as(1, e, lines[1].anchor);
        e.swap_text()?;
        let (b, asked) = (b?, lines.each_ref().map(|l| l.asked));
        let [a, b] = s.draft_both(e, [&a, &b], asked, lines.each_mut().map(Line::how))?;
        return Ok([lines[0].drafted(a), lines[1].drafted(b)]);
    }
    for i in 0..2 {
        if wanted[i] {
            s.rows.set(lines[i].asked);
            let made = s.drafts(e, lines[i].anchor, lines[i].how())?;
            drafts[i] = lines[i].drafted(made);
        }
        // twice, so it ends where it began
        e.swap_text()?;
    }
    Ok(drafts)
}

/// Writes both answers in the same passes, the first for the conversation that the engine is at. After each round `tell` gets what was
/// written for both. Goes on until it says false, or one of them has come to its `end`, or has no room left.
pub fn both(
    e: &mut Engine, spine: Option<&Spine>, lines: &mut [Line; 2], picks: usize, end: usize, tell: &mut dyn FnMut([&[usize]; 2]) -> bool,
) -> Result<()> {
    loop {
        let room = |n: usize| n + WIDE <= e.most();
        if !room(e.c.tokens.len()) || !room(e.other.as_ref().context("there is no other conversation")?.tokens.len()) {
            return Ok(());
        }
        let mut drafts = propose(e, spine, lines)?;
        let drafter = spine.is_some();
        let with = |line: &Line, drafts: &[Draft]| std::iter::once(line.anchor).chain(drafts.iter().map(|d| d.token)).collect::<Vec<_>>();
        let new = if drafts[0].len() + drafts[1].len() + 2 > WIDE + GIVEN_UP {
            // long copies: what they bring is worth a pass for each
            let mut new = [vec![], vec![]];
            for i in 0..2 {
                let tokens = with(&lines[i], &drafts[i]);
                e.forward(&tokens, tokens.len(), None, None)?;
                new[i] = lines[i].judge(&drafts[i], &e.top(tokens.len(), picks)?, end, drafter);
                e.keep(new[i].len());
                e.swap_text()?;
            }
            new
        } else {
            fit_both(&mut drafts);
            let tokens = [0, 1].map(|i| with(&lines[i], &drafts[i]));
            e.forward_pair([&tokens[0], &tokens[1]])?;
            let best = e.top(tokens[0].len() + tokens[1].len(), picks)?;
            let (a, b) = best.split_at(tokens[0].len());
            let new = [lines[0].judge(&drafts[0], a, end, drafter), lines[1].judge(&drafts[1], b, end, drafter)];
            e.keep_pair([new[0].len(), new[1].len()])?;
            new
        };
        if !tell([&new[0], &new[1]]) || new.iter().any(|n| n.contains(&end)) {
            return Ok(());
        }
    }
}
