//! Writing after a prompt, and what the server needs of who does that, so that a pretended model can take its place.

use std::time::Instant;

use anyhow::Result;

use crate::engine::Engine;
use crate::engine::cache::{self, Cache};
use crate::engine::copy::Copies;
use crate::engine::duet::{self, Line};
use crate::engine::sample::Sampler;
use crate::engine::spine::{How, Spine};
use crate::model::Model;
use crate::model::image::Shot;
use crate::serve::look;
use crate::shape;

#[derive(Clone)]
pub struct Ask {
    pub prompt: Vec<usize>,
    /// the images in it
    pub images: Vec<Shot>,
    /// tokens to write at most
    pub most: usize,
    pub sampler: Sampler,
}

pub enum News {
    /// reading the prompt, of which so many tokens were known. Comes at least once, and first
    Reads { known: usize },
    /// what a pass wrote
    Wrote(Vec<usize>),
}

pub trait Writer {
    /// Tokens there is room for, of prompt and answer together.
    fn context(&self) -> usize;
    /// Writes until the end of the text, `most` tokens, or `tell` says false: nobody wants the rest, or not now. What was
    /// read and written until then is remembered.
    fn write(&mut self, ask: Ask, tell: &mut dyn FnMut(News) -> bool) -> Result<()>;
    /// Writes two answers at once, until `tell` says false for one of them. It hears whose news it is. No if these two cannot be written
    /// at once, or not any more: what was told until then counts, and `write` goes on with each.
    fn write_both(&mut self, _asks: [Ask; 2], _tell: &mut dyn FnMut(usize, News) -> bool) -> Result<bool> {
        Ok(false)
    }
}

/// The real one.
pub struct Raiko<'a> {
    pub e: Engine<'a>,
    pub m: &'a Model,
    pub spine: Option<Spine<'a>>,
    pub cache: Option<Cache>,
    pub sure: Option<f32>,
}

impl Writer for Raiko<'_> {
    fn context(&self) -> usize {
        // the last pass has drafts that may go past the end of the answer
        self.e.context - 2 * shape::WIDE
    }

    fn write(&mut self, ask: Ask, tell: &mut dyn FnMut(News) -> bool) -> Result<()> {
        self.e.views.expect(&ask.images);
        let end = self.m.gguf.num("tokenizer.ggml.eos_token_id")? as usize;
        // the tools and the system prompt end with the first two messages: new conversations start with the same
        let marks = ask.prompt.iter().enumerate().filter(|(_, t)| **t == end).map(|(i, _)| i + 1).take(2).filter(|m| m + ANSWER < ask.prompt.len()).collect();
        let mut o = Options { n: ask.most, sampler: ask.sampler, sure: self.sure, likeliest: false, endless: false, watch: false, slow: false, copy: true, marks };
        let (mut left, mut stopped) = (ask.most, false);
        let mut tell = |news: News| {
            let go_on = match news {
                News::Wrote(mut new) => {
                    new.truncate(left);
                    left -= new.len();
                    let over = left == 0 || new.contains(&end);
                    tell(News::Wrote(new)) || over
                }
                reads => tell(reads),
            };
            stopped |= !go_on;
            go_on
        };
        generate(&mut self.e, self.m, &ask.prompt, &mut o, self.spine.as_ref(), &mut self.cache, &mut tell)?;
        self.e.c.open = stopped;
        Ok(())
    }

    fn write_both(&mut self, asks: [Ask; 2], tell: &mut dyn FnMut(usize, News) -> bool) -> Result<bool> {
        let Some(cache) = &mut self.cache else { return Ok(false) };
        // both have to be where they were left, or coming back costs more than it brings, and there has to be room for a pass
        let Some(swapped) = self.e.holds(&asks[0].prompt, &asks[1].prompt) else { return Ok(false) };
        if !asks.iter().all(|a| a.images.is_empty() && a.prompt.len() + shape::WIDE <= self.e.most()) || !self.e.plain() {
            return Ok(false);
        }
        if swapped {
            self.e.swap_text()?;
            cache.swapped();
        }
        let end = self.m.gguf.num("tokenizer.ggml.eos_token_id")? as usize;
        let picks = asks.iter().map(|a| if a.sampler.temperature > 0.0 { a.sampler.top_k.max(1) } else { 1 }).max().unwrap_or(1);
        let mut left = [asks[0].most, asks[1].most];
        let known = asks.each_ref().map(|a| a.prompt.len() - 1);
        // the last token of each in one pass. Which is whose is settled: one may begin with all of the other, so nobody has to look for them
        let read = self.e.forward_pair([&asks[0].prompt[known[0]..], &asks[1].prompt[known[1]..]]).and_then(|()| self.e.top(2, picks));
        let best = match read {
            Ok(best) => best,
            Err(e) => {
                if let Err(e) = cache.start_over(&mut self.e) {
                    look::say("engine", &format!("could not start over: {e:#}"));
                }
                return Err(e);
            }
        };
        let (mut lines, mut wanted) = (vec![], true);
        for (i, ask) in asks.into_iter().enumerate() {
            wanted &= tell(i, News::Reads { known: known[i] });
            let mut sampler = ask.sampler;
            let first = sampler.target(&best[i]);
            let first = sampler.draw(&first);
            left[i] -= 1;
            wanted &= tell(i, News::Wrote(vec![first])) && first != end && left[i] > 0;
            lines.push(Line::new(&ask.prompt, first, sampler, self.sure));
        }
        let Ok(mut lines) = <[Line; 2]>::try_from(lines) else { return Ok(false) };
        if wanted {
            let (start, mut rounds, mut wrote) = (Instant::now(), 0usize, [0usize; 2]);
            let done = duet::both(&mut self.e, self.spine.as_ref(), &mut lines, picks, end, &mut |new| {
                let mut more = true;
                rounds += 1;
                for i in 0..2 {
                    let mut new = new[i].to_vec();
                    new.truncate(left[i]);
                    left[i] -= new.len();
                    wrote[i] += new.len();
                    more &= tell(i, News::Wrote(new)) && left[i] > 0;
                }
                more
            });
            if let Err(e) = done {
                // nobody knows which of them the engine was at: both come back from the cache
                if let Err(e) = cache.start_over(&mut self.e) {
                    look::say("engine", &format!("could not start over: {e:#}"));
                }
                return Err(e);
            }
            if rounds > 0 {
                let (time, all) = (start.elapsed().as_secs_f64(), wrote[0] + wrote[1]);
                look::detail(&format!(
                    "both at once: wrote {} + {} at {:.1} tok/s together; {rounds} rounds of {:.1} ms, {:.2} tokens each",
                    wrote[0], wrote[1], all as f64 / time, time * 1e3 / rounds as f64, all as f64 / rounds as f64
                ));
            }
        }
        Ok(true)
    }
}

/// Tokens at the end of a prompt that start the answer. Clients may leave out what the answer began with (its thoughts), so
/// the next prompt may only be the same up to here.
const ANSWER: usize = 5;

/// Drafts end where all of them together are kept less often. Between 0.2 and 0.4 it hardly matters.
pub const LEAST: f32 = 0.25;

/// How many drafts to prepare. Those that nobody asks for cost time too: 4 rows are 0.4 ms cheaper than 7, and 5 are 0.25. `lately` is how
/// many were worth trying, on average over the last rounds or so, as `raiko walk` and the recorded agent steps like it best (LAB.md).
pub fn rows(lately: f32) -> usize {
    if lately < 2.8 { 4 } else if lately < 3.5 { 5 } else { shape::SPINE_ROWS }
}
/// The average after a round that had `rows`, tried `used` of them and kept `right`. If all were right, there might have been more.
pub fn learn(lately: f32, rows: usize, used: usize, right: usize) -> f32 {
    if rows == shape::SPINE_ROWS || used < rows {
        0.8 * lately + 0.2 * used as f32
    } else if right == rows {
        4.5
    } else {
        0.8 * lately + 0.2 * (used as f32 + 1.5)
    }
}

pub struct Written {
    pub text: Vec<usize>,
    /// the first one is from reading
    pub tokens: usize,
    pub time: f64,
    pub rounds: Vec<Round>,
}
pub struct Round {
    /// tokens in the pass
    pub size: usize,
    /// drafting, launching the pass, waiting for its logits, and choosing
    pub ms: [f64; 4],
    /// the GPU, from the first to the last thing of the drafts and of the pass
    pub busy: [f64; 2],
}

pub struct Options {
    pub n: usize,
    pub sampler: Sampler,
    /// how likely all drafts up to one must be right for it to be tried
    pub sure: Option<f32>,
    /// draft the likeliest tokens instead of drawing them
    pub likeliest: bool,
    /// go on after the end of the text
    pub endless: bool,
    /// ask the GPU how long it was busy
    pub watch: bool,
    /// read the prompt in short passes, as text is written
    pub slow: bool,
    /// draft what came after the same words before
    pub copy: bool,
    /// more places where other prompts may part from this one, in order
    pub marks: Vec<usize>,
}

/// Writes after a prompt, and tells of it as it goes, until `tell` says false. None if that was before the first token.
pub fn generate(
    e: &mut Engine, m: &Model, prompt: &[usize], o: &mut Options, spine: Option<&Spine>, cache: &mut Option<Cache>, tell: &mut dyn FnMut(News) -> bool,
) -> Result<Option<Written>> {
    let end = m.gguf.num("tokenizer.ggml.eos_token_id")? as usize;
    // without chance only the best one counts, and the 4-bit head is surer of one than of twenty
    let picks = if o.sampler.temperature > 0.0 { o.sampler.top_k.max(1) } else { 1 };
    let start = Instant::now();
    let mut marks = o.marks.clone();
    marks.push(prompt.len().saturating_sub(ANSWER));
    let Some(known) = cache::read_while(e, cache.as_mut(), prompt, &marks, o.slow, &mut |known| tell(News::Reads { known }))? else {
        return Ok(None);
    };
    if let Some(laps) = &e.laps {
        let (_, mut sums) = laps.take();
        sums.sort_by(|a, b| b.1.total_cmp(&a.1));
        sums.iter().filter(|s| !s.0.is_empty()).for_each(|(name, time)| look::detail(&format!("  {:>7.1} us a token  {name}", time * 1e6 / (prompt.len() - known) as f64)));
    }
    let first = o.sampler.target(&e.top(1, picks)?[0]);
    let mut out = vec![o.sampler.draw(&first)];
    let read = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let (mut kept, mut drafting, mut drafted) = (vec![0; shape::WIDE], 0.0, 0);
    // copied drafts, and how many of the drafter's are kept in a pass of late
    let mut copies = o.copy.then(|| {
        let mut c = Copies::new();
        c.extend(prompt);
        c.extend(&out);
        c
    });
    // passes with the drafter's and copied drafts after them, and how many of the latter were kept
    let (mut extended, mut further) = (0, 0);
    let mut lately = shape::SPINE_ROWS as f32;
    let mut copied = (0, 0, 0);
    let gpu = e.gpu.clone();
    let watched = |f: &mut dyn FnMut() -> Result<()>| if o.watch { gpu.time(f) } else { f().map(|_| 0.0) };
    let mut rounds = vec![];
    let mut wanted = tell(News::Wrote(out.clone()));
    while wanted && out.len() < o.n && (o.endless || out.last() != Some(&end)) {
        let pass = Instant::now();
        if let Some(cache) = cache.as_mut() {
            cache.room(e)?;
        }
        let anchor = out[out.len() - 1];
        let mut drafts = copies.as_ref().map_or(vec![], |c| c.draft(spine.is_some()));
        let copy = !drafts.is_empty();
        let (mut busy, mut prepared) = ([0.0; 2], 0);
        let mut laps = vec![pass.elapsed()];
        if let Some(s) = spine.filter(|_| !copy) {
            let least = o.sure.unwrap_or(LEAST);
            let (sampler, likeliest) = (&mut o.sampler, o.likeliest);
            // where the text goes as it went before, a copy may follow after all of them
            let repeats = copies.as_ref().is_some_and(|c| c.draft(false).len() == shape::WIDE - 1);
            s.rows.set(if repeats { shape::SPINE_ROWS } else { rows(lately) });
            busy[0] = watched(&mut || {
                drafts = s.drafts(e, anchor, How { sampler: &mut *sampler, likeliest, least, told: &[] })?;
                Ok(())
            })?;
            drafting += pass.elapsed().as_secs_f64();
            prepared = drafts.len();
            let more = copies.as_ref().filter(|_| drafts.len() == shape::SPINE_ROWS).map_or(vec![], |c| c.further(&drafts));
            extended += !more.is_empty() as usize;
            drafts.extend(more);
        }
        let tokens: Vec<usize> = std::iter::once(anchor).chain(drafts.iter().map(|d| d.token)).collect();
        let mut best = vec![];
        busy[1] = watched(&mut || {
            laps.push(pass.elapsed());
            e.forward(&tokens, tokens.len(), None, None)?;
            laps.push(pass.elapsed());
            best = e.top(tokens.len(), picks)?;
            laps.push(pass.elapsed());
            Ok(())
        })?;
        let rows: Vec<_> = best.iter().map(|best| o.sampler.target(best)).collect();
        let mut new = o.sampler.verify(&drafts, &rows);
        if let Some(i) = new.iter().position(|t| *t == end).filter(|_| !o.endless) {
            // what was drafted after the end is not part of the conversation
            new.truncate(i + 1);
        }
        e.keep(new.len());
        let right = new.iter().zip(&drafts).take_while(|(a, b)| **a == b.token).count();
        if copy {
            copied = (copied.0 + 1, copied.1 + drafts.len(), copied.2 + right);
        } else if let Some(s) = spine {
            lately = learn(lately, s.rows.get(), prepared, right.min(prepared));
            further += right.saturating_sub(shape::SPINE_ROWS);
        }
        if let Some(c) = &mut copies {
            c.learn(drafts.len(), right);
            c.extend(&new);
        }
        drafted += drafts.len();
        kept[new.len() - 1] += 1;
        wanted = tell(News::Wrote(new.clone()));
        out.extend(new);
        laps.push(pass.elapsed());
        let ms = |i: usize| laps[i].as_secs_f64() * 1e3;
        rounds.push(Round { size: tokens.len(), ms: [ms(1), ms(2) - ms(1), ms(3) - ms(2), ms(4) - ms(3)], busy: busy.map(f64::from) });
    }
    let wrote = start.elapsed().as_secs_f64();
    let mut kept_note = String::new();
    // one of two that only makes way for the other stays where it is
    if let Some(cache) = cache.as_mut().filter(|_| wanted || e.other.is_none()) {
        let start = Instant::now();
        if wanted { cache.save(e, false)? } else { cache.pause(e)? }
        let (n, size, ms) = (cache.snapshots(), cache.taken() as f64 / 1e9, start.elapsed().as_secs_f64() * 1e3);
        kept_note = format!("; knew {known}; cache: {n} snapshots, {size:.2} GB, {ms:.1} ms for the last");
    }
    let (n, passes) = (out.len() - 1, kept.iter().sum::<usize>());
    if !o.endless {
        out.truncate(out.iter().position(|t| *t == end).map_or(out.len(), |i| i + 1));
    }
    let new = prompt.len() - known;
    let speed = if passes > 0 { format!("wrote {n} at {:.1} tok/s", n as f64 / wrote) } else { "stopped after the first token".into() };
    look::detail(&format!("read {new} at {:.0} tok/s, {:.0} ms; {speed}{kept_note}", new as f64 / read, read * 1e3));
    if passes > 0 {
        look::detail(&format!(
            "  {passes} passes of {:.1} ms, {:.2} tokens each; {drafted} drafts, {:.1} ms a pass; passes by drafts kept: {kept:?}",
            wrote * 1e3 / passes as f64, n as f64 / passes as f64, drafting * 1e3 / passes as f64
        ));
    }
    if extended > 0 {
        look::detail(&format!("  copied after the drafter's in {extended} passes: {further} kept"));
    }
    if copied.0 > 0 {
        look::detail(&format!("  copied in {} passes: {} drafts, {} kept", copied.0, copied.1, copied.2));
    }
    Ok(Some(Written { text: out, tokens: n, time: wrote, rounds }))
}
