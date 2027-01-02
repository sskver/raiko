//! Who writes next. With several requests at once each gets the GPU for a while, so that a short one does not wait for a
//! long answer.
//!
//! An answer that has to wait is a new request: its prompt, and after it what was written so far. The cache knows all of
//! that, so the model needs no other way to stop and go on.

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::engine::write::{Ask, News, Writer};
use crate::serve::look;

/// Ring of recent thought tokens checked for repeating runs.
const RING: usize = 8192;
const MASK: usize = RING - 1;
/// Longest repeating unit caught. Two copies fit inside `RING`.
const MAX_PERIOD: usize = 4096;
/// Up to this period we require `MIN_COPIES` copies and `MIN_SPAN` tokens; above it, two whole copies.
const SHORT_PERIOD: usize = 512;
const MIN_COPIES: usize = 3;
const MIN_SPAN: usize = 128;

/// Fixed-size detector for repeating runs of thought tokens. Holds no growing memory and does O(1) work per token.
pub struct Loop {
    buf: Box<[usize; RING]>,
    seen: Box<[[u32; 2]; RING]>,
    len: usize,
    short: [u16; 3],
    /// Current candidate period (>= 4), and how many tokens in a row have agreed with it.
    cand: usize,
    agree: usize,
}

impl Loop {
    fn new() -> Self {
        Self {
            buf: vec![0; RING].into_boxed_slice().try_into().unwrap(),
            seen: vec![[0; 2]; RING].into_boxed_slice().try_into().unwrap(),
            len: 0,
            short: [0; 3],
            cand: 0,
            agree: 0,
        }
    }

    /// Records one thought token and returns the loop period if the tail is repeating.
    fn push(&mut self, token: usize) -> Option<usize> {
        let pos = self.len;
        self.buf[pos & MASK] = token;
        self.len += 1;

        for p in 1..=3 {
            if pos >= p && self.buf[(pos - p) & MASK] == token {
                self.short[p - 1] = self.short[p - 1].saturating_add(1);
                if self.short[p - 1] as usize + p >= MIN_SPAN {
                    return Some(p);
                }
            } else {
                self.short[p - 1] = 0;
            }
        }

        if self.cand != 0 {
            if self.buf[(pos - self.cand) & MASK] == token {
                self.agree += 1;
                if self.agree >= need_agree(self.cand) {
                    return Some(self.cand);
                }
            } else {
                self.cand = 0;
                self.agree = 0;
            }
        }

        if pos >= 3 {
            let h = hash4(
                self.buf[(pos - 3) & MASK],
                self.buf[(pos - 2) & MASK],
                self.buf[(pos - 1) & MASK],
                token,
            ) & MASK;
            let prevs = self.seen[h];
            if pos < u32::MAX as usize {
                self.seen[h] = [(pos + 1) as u32, prevs[0]];
            }
            if self.cand == 0 {
                for prev1 in prevs {
                    if prev1 == 0 {
                        continue;
                    }
                    let Some(p) = pos.checked_sub((prev1 - 1) as usize) else { continue };
                    if (4..=MAX_PERIOD).contains(&p)
                        && (0..4).all(|i| self.buf[(pos - i) & MASK] == self.buf[(pos - i - p) & MASK])
                    {
                        self.cand = p;
                        self.agree = 4;
                        break;
                    }
                }
            }
        }
        None
    }
}

fn need_agree(p: usize) -> usize {
    let need = if p <= SHORT_PERIOD { MIN_SPAN.max(p * MIN_COPIES) } else { p * 2 };
    need - p
}

fn hash4(a: usize, b: usize, c: usize, d: usize) -> usize {
    let mut h = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (b as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (c as u64)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h = (h ^ (d as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (h >> (64 - RING.trailing_zeros())) as usize
}

pub struct Job {
    pub ask: Ask,
    /// when the other end is gone, the answer is not wanted any more
    pub news: Sender<Result<News>>,
    /// tokens it may have in all its turns together
    pub whole: usize,
    /// what was known of the prompt when it was first read
    pub known: Option<usize>,
    /// how many thoughts were written, for as long as they go on
    pub thoughts: Option<usize>,
    /// how many the request allows, if it says so
    pub budget: Option<usize>,
    /// latest thoughts kept across turns to catch repeating loops
    pub loops: Option<Loop>,
}

pub struct Rules {
    /// how long a turn is. 0: each answer is written to its end
    pub turn: Duration,
    /// answers that are being written at the most. Others wait
    pub parallel: usize,
    /// the token that ends an answer
    pub end: usize,
    /// tokens that thoughts may take. 0: as many as they want
    pub thoughts: usize,
    /// whether to end thoughts that repeat themselves
    pub loops: bool,
    /// what ends them: the model's own ways, and what is written when they get too long
    pub ends: [usize; 2],
    pub closing: Vec<usize>,
}

impl Rules {
    /// The most thoughts of an answer of up to `most` tokens. A quarter is left for the answer itself, or there may be none
    /// at all. If that is only a few words, it is not worth stopping for.
    fn thoughts(&self, most: usize) -> usize {
        if self.thoughts == 0 || most / 4 <= 4 * self.closing.len() { usize::MAX } else { self.thoughts.min(most - most / 4) }
    }
}

/// What happens to an answer while it is its turn.
struct Turn {
    start: Instant,
    /// when reading began and what was known then, and when the first tokens were there and how many, and the last
    reads: Option<(Instant, usize)>,
    writes: Option<(Instant, usize)>,
    last: Instant,
    wrote: Vec<usize>,
    /// a turn has to get somewhere, however long it took to come back to the conversation
    moved: bool,
    /// its thoughts have to end here, and if they went round in circles, how long the circle is
    closed: bool,
    looped: Option<usize>,
    /// the text or its room is at the end
    over: bool,
    /// nobody listens any more
    gone: bool,
}

impl Turn {
    fn new() -> Self {
        let now = Instant::now();
        Self { start: now, reads: None, writes: None, last: now, wrote: vec![], moved: false, closed: false, looped: None, over: false, gone: false }
    }

    /// Passes the news on. Says if the turn may end now.
    fn hear(&mut self, job: &mut Job, rules: &Rules, limit: usize, news: News) -> bool {
        let (news, may_wait) = match news {
            News::Reads { known } => {
                self.reads.get_or_insert((Instant::now(), known));
                (News::Reads { known: *job.known.get_or_insert(known) }, std::mem::replace(&mut self.moved, true))
            }
            News::Wrote(new) => {
                self.wrote.extend(&new);
                self.last = Instant::now();
                self.writes.get_or_insert((self.last, new.len()));
                self.over = new.contains(&rules.end) || self.wrote.len() >= job.ask.most;
                job.thoughts = job.thoughts.filter(|_| !new.iter().any(|t| rules.ends.contains(t))).map(|n| n + new.len());
                self.looped = None;
                if job.thoughts.is_none() {
                    job.loops = None;
                } else if rules.loops && !self.over {
                    let watch = job.loops.get_or_insert_with(Loop::new);
                    self.looped = new.iter().find_map(|&t| watch.push(t));
                }
                let room = self.wrote.len() + rules.closing.len() < job.ask.most;
                self.closed = !self.over && room && (job.thoughts.is_some_and(|n| n >= limit) || self.looped.is_some());
                (News::Wrote(new), !self.over)
            }
        };
        self.gone = job.news.send(Ok(news)).is_err();
        may_wait
    }

    /// Tokens after the first ones, and the seconds they took.
    fn speed(&self) -> (usize, f64) {
        self.writes.map_or((0, 0.0), |(first, before)| (self.wrote.len() - before, (self.last - first).as_secs_f64()))
    }

    /// The job as it goes on after this turn, if it does.
    fn end(mut self, mut job: Job, rules: &Rules) -> Option<Job> {
        if self.gone || self.over {
            return None;
        }
        if self.closed {
            let n = job.thoughts.take().unwrap_or(0);
            job.loops = None;
            match self.looped {
                Some(p) => look::say("server", &format!("ended thoughts after {n} tokens (loop of {p})")),
                None => look::say("server", &format!("ended thoughts after {n} tokens")),
            }
            self.wrote.extend(&rules.closing);
            job.news.send(Ok(News::Wrote(rules.closing.clone()))).ok()?;
        }
        job.ask.most -= self.wrote.len();
        // other chances than those it had
        job.ask.sampler.seed = job.ask.sampler.seed.wrapping_add(1 + self.wrote.len() as u64);
        job.ask.prompt.extend(self.wrote);
        Some(job)
    }
}

/// Writes answers until nobody can ask for more.
pub fn run(writer: &mut dyn Writer, queue: &Receiver<Job>, rules: &Rules) {
    // those that had no turn yet, and those that had
    let (mut fresh, mut open) = (VecDeque::<Job>::new(), VecDeque::<Job>::new());
    let mut was_fresh = false;
    // the writer has just said no to two at once. Then the next one has a whole turn before it is asked again
    let mut apart = false;
    loop {
        if fresh.is_empty() && open.is_empty() {
            let Ok(job) = queue.recv() else { return };
            fresh.push_back(job);
        }
        fresh.extend(queue.try_iter());
        // a third one can only interrupt if it would get a turn
        if (fresh.is_empty() || rules.parallel <= 2) && open.len() == 2 && !apart && !rules.turn.is_zero() {
            apart = !both(writer, queue, rules, &mut fresh, &mut open);
            was_fresh = false;
            continue;
        }
        let hope = !std::mem::take(&mut apart);
        // new ones first, for most are short. But not two in a row, or many of them could keep an old one waiting forever
        let new = open.is_empty() || !was_fresh && open.len() < rules.parallel;
        let Some(mut job) = (if new { fresh.pop_front() } else { None }).or_else(|| open.pop_front()) else { continue };
        was_fresh = new;

        let mut turn = Turn::new();
        let mut paused = false;
        let limit = rules.thoughts(job.whole).min(job.budget.unwrap_or(usize::MAX));
        let result = writer.write(job.ask.clone(), &mut |news| {
            fresh.extend(queue.try_iter());
            let may_wait = turn.hear(&mut job, rules, limit, news);
            let (tokens, time) = turn.speed();
            if tokens > 0 {
                look::bar(false, |b| b.speed = tokens as f64 / time);
            }
            let others = open.len() + if rules.parallel > 1 { fresh.len() } else { 0 };
            // with only one other they are written at once, and the sooner the better: nobody has to finish a turn for that
            let pair = hope && rules.parallel > 1 && (others == 1 || others > 1 && rules.parallel == 2) && !turn.wrote.is_empty();
            paused = may_wait && others > 0 && !rules.turn.is_zero() && (pair || turn.start.elapsed() >= rules.turn);
            !turn.gone && !paused && !turn.closed
        });
        // the first token still belongs to reading. A turn that ended before it does not say how much it read
        if let (Some((began, known)), Some((first, _))) = (turn.reads, turn.writes) {
            let (tokens, time) = turn.speed();
            look::bar(true, |b| {
                b.read = (b.read.0 + job.ask.prompt.len() - known, b.read.1 + (first - began).as_secs_f64());
                b.wrote = (b.wrote.0 + tokens, b.wrote.1 + time);
            });
        }
        if let Err(e) = result {
            fail(&job, e);
        } else if paused || turn.closed {
            if let Some(job) = turn.end(job, rules) {
                // one whose thoughts were ended goes on, unless its turn is over too
                if paused { open.push_back(job) } else { open.push_front(job) }
                was_fresh |= !paused;
            }
        }
    }
}

fn fail(job: &Job, e: anyhow::Error) {
    look::say("engine", &format!("failed: {e:#}"));
    // if the client is gone, nobody needs to know
    let _ = job.news.send(Err(e));
}

/// Writes the two open answers in the same passes, until one is done, or a new request comes. Says no if the writer cannot do that
/// with these two. Then nothing is lost, and they take turns.
fn both(writer: &mut dyn Writer, queue: &Receiver<Job>, rules: &Rules, fresh: &mut VecDeque<Job>, open: &mut VecDeque<Job>) -> bool {
    let mut jobs: Vec<Job> = open.drain(..).collect();
    let limits: Vec<usize> = jobs.iter().map(|j| rules.thoughts(j.whole).min(j.budget.unwrap_or(usize::MAX))).collect();
    let mut turns = vec![Turn::new(), Turn::new()];
    let asks = [jobs[0].ask.clone(), jobs[1].ask.clone()];
    let result = writer.write_both(asks, &mut |i, news| {
        fresh.extend(queue.try_iter());
        turns[i].hear(&mut jobs[i], rules, limits[i], news);
        let (a, b) = (turns[0].speed(), turns[1].speed());
        if a.0 + b.0 > 0 {
            look::bar(false, |bar| bar.speed = (a.0 + b.0) as f64 / a.1.max(b.1));
        }
        let t = &turns[i];
        // both have to get somewhere before somebody else may interrupt
        !t.gone && !t.closed && !t.over && (fresh.is_empty() || rules.parallel <= 2 || turns.iter().any(|t| t.wrote.is_empty()))
    });
    let (a, b) = (turns[0].speed(), turns[1].speed());
    if a.0 + b.0 > 0 {
        look::bar(true, |bar| bar.wrote = (bar.wrote.0 + a.0 + b.0, bar.wrote.1 + a.1.max(b.1)));
    }
    let did = match result {
        Ok(did) => did,
        Err(e) => {
            let what = format!("{e:#}");
            jobs.iter().for_each(|job| fail(job, anyhow::anyhow!("{what}")));
            return true;
        }
    };
    open.extend(jobs.into_iter().zip(turns).filter_map(|(job, turn)| turn.end(job, rules)));
    did
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;

    use super::*;
    use crate::engine::sample::Sampler;

    const END: usize = 0;
    const ANSWER: usize = 5;
    const CLOSING: [usize; 2] = [900, ANSWER];

    /// Reads 10 tokens a pass, and writes the numbers after the last token of the prompt, two a pass, down to END. Every
    /// pass takes a millisecond. Notes whose passes they were: a prompt starts with its name.
    #[derive(Default)]
    struct Counter {
        known: Vec<Vec<usize>>,
        passes: Vec<usize>,
        turns: usize,
        /// can it write two at once, and how often has it: every third time it says no, or stops after a while
        together: bool,
        always: bool,
        both: usize,
        /// rounds for two
        rounds: usize,
        /// passes that wrote, for each turn that was stopped
        stopped: Vec<usize>,
    }
    impl Writer for Counter {
        fn write_both(&mut self, asks: [Ask; 2], tell: &mut dyn FnMut(usize, News) -> bool) -> Result<bool> {
            self.both += 1;
            if !self.together || !self.always && self.both % 3 == 1 {
                return Ok(false);
            }
            let mut texts = asks.map(|a| (a.prompt, a.most));
            for (i, (text, _)) in texts.iter().enumerate() {
                assert!(text[text.len() - 1] != END, "asked to go on with an answer that is over");
                tell(i, News::Reads { known: text.len() - 1 });
            }
            for round in 0.. {
                self.rounds += 1;
                let mut more = round < 40 || self.always || self.both % 3 == 0;
                for (i, (text, left)) in texts.iter_mut().enumerate() {
                    let last = text[text.len() - 1];
                    let new: Vec<usize> = (0..last).rev().take((1 + i).min(*left)).collect();
                    *left -= new.len();
                    text.extend(&new);
                    self.passes.push(text[0]);
                    more &= tell(i, News::Wrote(new)) && *left > 0;
                }
                std::thread::sleep(Duration::from_micros(300));
                if !more {
                    break;
                }
            }
            self.known.extend(texts.map(|t| t.0));
            Ok(self.always || self.both % 3 == 0)
        }
        fn context(&self) -> usize {
            1000
        }
        fn write(&mut self, ask: Ask, tell: &mut dyn FnMut(News) -> bool) -> Result<()> {
            let mut text = ask.prompt;
            // coming back takes longer than the shortest turn. Each has to get somewhere all the same
            std::thread::sleep(Duration::from_millis(2));
            self.turns += 1;
            assert!(self.turns < 1000, "turns that get nowhere");
            // the real model would write on after its end
            assert!(text[text.len() - 1] != END && ask.most > 0, "asked to go on with an answer that is over");
            let known = self.known.iter().filter(|k| text.starts_with(k)).map(Vec::len).max().unwrap_or(0).min(text.len() - 1);
            let mut pass = |text: &[usize]| {
                std::thread::sleep(Duration::from_millis(1));
                self.passes.push(text[0]);
                self.known.push(text.to_vec());
            };
            let mut at = known;
            while at < text.len() {
                if !tell(News::Reads { known }) {
                    return Ok(());
                }
                at = (at + 10).min(text.len());
                pass(&text[..at]);
            }
            let (mut left, mut wrote) = (ask.most, 0);
            while left > 0 && text[text.len() - 1] != END {
                let last = text[text.len() - 1];
                let new: Vec<usize> = (0..last).rev().take(2.min(left)).collect();
                left -= new.len();
                text.extend(&new);
                pass(&text);
                wrote += 1;
                if !tell(News::Wrote(new)) {
                    self.stopped.push(wrote);
                    return Ok(());
                }
            }
            Ok(())
        }
    }

    /// The answers to prompts that all come at once, what was known of each, and whose passes were done.
    fn all(prompts: &[(Vec<usize>, usize)], turn: u64, parallel: usize) -> (Vec<Vec<usize>>, Vec<usize>, Vec<usize>) {
        thinking(prompts, turn, parallel, 0)
    }
    /// The same if thoughts, that go on until ANSWER, may take `thoughts` tokens.
    fn thinking(prompts: &[(Vec<usize>, usize)], turn: u64, parallel: usize, thoughts: usize) -> (Vec<Vec<usize>>, Vec<usize>, Vec<usize>) {
        allowed(prompts, turn, parallel, thoughts, None)
    }
    fn allowed(prompts: &[(Vec<usize>, usize)], turn: u64, parallel: usize, thoughts: usize, budget: Option<usize>) -> (Vec<Vec<usize>>, Vec<usize>, Vec<usize>) {
        written_by(&mut Counter::default(), prompts, turn, parallel, thoughts, budget)
    }
    fn written_by(writer: &mut Counter, prompts: &[(Vec<usize>, usize)], turn: u64, parallel: usize, thoughts: usize, budget: Option<usize>) -> (Vec<Vec<usize>>, Vec<usize>, Vec<usize>) {
        let (jobs, queue) = channel();
        let hear: Vec<_> = prompts.iter().map(|(prompt, most)| {
            let (news, hears) = channel();
            let sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 1, seed: 0 };
            jobs.send(Job { ask: Ask { prompt: prompt.clone(), images: vec![], most: *most, sampler }, news, whole: *most, known: None, thoughts: Some(0), budget, loops: None }).unwrap();
            hears
        }).collect();
        drop(jobs);
        run(writer, &queue, &Rules { turn: Duration::from_millis(turn), parallel, end: END, thoughts, loops: true, ends: [ANSWER, 901], closing: CLOSING.to_vec() });
        let mut known = vec![];
        let texts = hear.iter().map(|h| {
            let mut text = vec![];
            let mut all = vec![];
            for news in h.iter() {
                match news.unwrap() {
                    News::Reads { known } => all.push(known),
                    News::Wrote(new) => text.extend(new),
                }
            }
            assert!(all.iter().all(|k| *k == all[0]), "what was known changed");
            known.push(all[0]);
            text
        }).collect();
        (texts, known, writer.passes.clone())
    }

    fn prompts() -> Vec<(Vec<usize>, usize)> {
        // long to write, long to read, short, and one that is cut off
        let read: Vec<usize> = [200].into_iter().chain(std::iter::repeat_n(7, 300)).collect();
        vec![(vec![100, 60], 999), (read, 999), (vec![300, 3], 999), (vec![400, 50], 21)]
    }

    #[test]
    fn turns_do_not_change_answers() {
        let (want, _, _) = all(&prompts(), 0, 4);
        assert_eq!(want[0], (0..60).rev().collect::<Vec<_>>());
        assert_eq!(want[3], (29..50).rev().collect::<Vec<_>>());
        for turn in [1, 3, 10] {
            for parallel in 1..=4 {
                let (got, known, _) = all(&prompts(), turn, parallel);
                assert!(got == want && known == [0; 4], "turns of {turn} ms, {parallel} at once");
            }
        }
    }

    #[test]
    fn two_at_once_are_as_if_alone() {
        for prompts in [prompts(), prompts()[..2].to_vec(), vec![(vec![100, 300], 999), (vec![200, 250], 999)], vec![(vec![100, 300], 90), (vec![200, 301], 91), (vec![300, 9], 999)]] {
            for thoughts in [0, 40] {
                let (want, ..) = allowed(&prompts, 0, 4, thoughts, None);
                let mut writer = Counter { together: true, ..Default::default() };
                let (mut texts, known, _) = written_by(&mut writer, &prompts, 1, 4, thoughts, None);
                assert!(writer.both > 1, "never two at once");
                // thoughts end after a pass: one of two tokens may go one past the limit, if the passes for both left an odd number
                for text in &mut texts {
                    if thoughts > 0 && has_closing(text) == Some(thoughts + 1) {
                        text.remove(thoughts);
                    }
                }
                assert_eq!(known, vec![0; prompts.len()]);
                assert_eq!(texts, want);
            }
        }
    }

    #[test]
    fn two_that_cannot_be_together_have_whole_turns() {
        let prompts = vec![(vec![100, 400], 999), (vec![200, 400], 999)];
        let (want, ..) = allowed(&prompts, 0, 2, 0, None);
        for parallel in [2, 4] {
            let mut writer = Counter::default();
            let (texts, ..) = written_by(&mut writer, &prompts, 20, parallel, 0, None);
            assert_eq!(texts, want);
            // only until the writer has said no for the first time
            let short = writer.stopped.iter().filter(|n| **n == 1).count();
            assert!(writer.both > 1 && short <= 4, "{short} turns of one pass: {:?}", writer.stopped);
        }
    }

    #[test]
    fn a_third_one_only_interrupts_if_it_gets_a_turn() {
        // with two at a time the third has to wait anyway, so the first two stay together
        let prompts = vec![(vec![100, 300], 120), (vec![200, 300], 120), (vec![300, 300], 20)];
        let (want, ..) = allowed(&prompts, 0, 2, 0, None);
        let mut writer = Counter { together: true, always: true, ..Default::default() };
        let (texts, ..) = written_by(&mut writer, &prompts, 1, 2, 0, None);
        assert_eq!(texts, want);
        assert!(writer.rounds > 50, "only {} rounds for two", writer.rounds);
    }

    #[test]
    fn thoughts_end() {
        // too long, short enough, a call instead of an answer, and cut off right after its thoughts
        let prompts = [(vec![100, 60], 999), (vec![200, 12], 999), (vec![300, 904], 999), (vec![400, 60], 40)];
        let down = |from: usize, to: usize| (to..from).rev().collect::<Vec<_>>();
        for (turn, parallel) in [(0, 1), (1, 4), (3, 2)] {
            let (got, _, _) = thinking(&prompts, turn, parallel, 20);
            assert_eq!(got[0], [down(60, 40), CLOSING.to_vec(), down(5, 0)].concat());
            assert_eq!(got[1], down(12, 0));
            assert_eq!(got[2], down(904, 0));
            assert_eq!(got[3], [down(60, 40), CLOSING.to_vec(), down(5, 0)].concat());
        }
        // over with the token that reaches the limit, and never came to an answer: nothing to add
        assert_eq!(thinking(&[(vec![500, 4], 999)], 0, 1, 4).0[0], down(4, 0));
        // the lower limit counts, the request's or ours, and the request's also if we have none
        for (ours, budget, cut) in [(20, 10, 10), (10, 20, 10), (0, 10, 10)] {
            assert_eq!(allowed(&prompts[..1], 1, 1, ours, Some(budget)).0[0], [down(60, 60 - cut), CLOSING.to_vec(), down(5, 0)].concat());
        }
        let rules = |thoughts: usize| Rules { turn: Duration::ZERO, parallel: 1, end: END, thoughts, loops: true, ends: [ANSWER; 2], closing: vec![1; 15] };
        // the limit, the room for an answer, too little to divide, and no limit
        assert_eq!([(28000, 64000), (28000, 32000), (28000, 200), (0, 32000)].map(|(n, most)| rules(n).thoughts(most)), [28000, 24000, usize::MAX, usize::MAX]);
    }

    #[test]
    fn a_short_one_does_not_wait() {
        let done = |passes: &[usize], name: usize| passes.iter().rposition(|p| *p == name).unwrap();
        let (_, _, one_by_one) = all(&prompts(), 0, 4);
        assert!(done(&one_by_one, 300) > done(&one_by_one, 200));
        let (_, _, turns) = all(&prompts(), 3, 4);
        assert!(done(&turns, 300) < done(&turns, 100) && done(&turns, 300) < done(&turns, 200), "{turns:?}");
        // no more at once than allowed: the third starts when one of the first two is done
        let (_, _, two) = all(&prompts(), 3, 2);
        let first = two.iter().position(|p| *p == 300).unwrap();
        assert!(first > done(&two, 100).min(done(&two, 200)));
    }

    #[test]
    fn many_new_ones_do_not_stop_an_old_one() {
        let mut many = vec![(vec![100, 60], 999)];
        // each is done in one turn
        many.extend((0..40).map(|i| (vec![1000 + i, 5], 999)));
        let (_, _, passes) = all(&many, 12, 4);
        let last = passes.iter().rposition(|p| *p == 100).unwrap();
        assert!(last < passes.len() * 3 / 4, "{last} of {}", passes.len());
    }

    const CALL: usize = 901;

    /// Writes scripted token sequences per job (indexed by prompt[0]). If the prompt ends with `CLOSING`, switches to a
    /// short answer ending in `END`.
    struct Script {
        streams: Vec<Vec<usize>>,
        batch: usize,
        delay: Duration,
        turns: Vec<usize>,
    }
    impl Script {
        fn new(streams: Vec<Vec<usize>>, batch: usize, delay: Duration) -> Self {
            let n = streams.len();
            Self { streams, batch, delay, turns: vec![0; n] }
        }
    }
    impl Writer for Script {
        fn context(&self) -> usize {
            32768
        }
        fn write(&mut self, ask: Ask, tell: &mut dyn FnMut(News) -> bool) -> Result<()> {
            let id = ask.prompt[0];
            self.turns[id] += 1;
            assert!(ask.most > 0, "asked to go on with no room left");
            if !tell(News::Reads { known: 0 }) {
                return Ok(());
            }
            let after_closing = ask.prompt.ends_with(&CLOSING);
            let stream = &self.streams[id];
            let mut at = if after_closing { 0 } else { ask.prompt.len() - 1 };
            let mut left = ask.most;
            let answer = [77, 78, END];
            while left > 0 {
                if !self.delay.is_zero() {
                    std::thread::sleep(self.delay);
                }
                let src = if after_closing { &answer[..] } else { &stream[..] };
                if at >= src.len() {
                    break;
                }
                let end = (at + self.batch.min(left)).min(src.len());
                let new = src[at..end].to_vec();
                at = end;
                left -= new.len();
                let done = new.contains(&END);
                if !tell(News::Wrote(new)) || done {
                    return Ok(());
                }
            }
            Ok(())
        }
    }

    fn scripted(streams: Vec<Vec<usize>>, most: usize, batch: usize, turn: u64, parallel: usize, loops: bool) -> (Vec<Vec<usize>>, Vec<usize>) {
        let (jobs, queue) = channel();
        let hear: Vec<_> = (0..streams.len()).map(|id| {
            let (news, hears) = channel();
            let sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 1, seed: 0 };
            jobs.send(Job { ask: Ask { prompt: vec![id], images: vec![], most, sampler }, news, whole: most, known: None, thoughts: Some(0), budget: None, loops: None }).unwrap();
            hears
        }).collect();
        drop(jobs);
        let delay = if turn > 0 { Duration::from_millis(1) } else { Duration::ZERO };
        let mut writer = Script::new(streams, batch, delay);
        run(&mut writer, &queue, &Rules { turn: Duration::from_millis(turn), parallel, end: END, thoughts: 0, loops, ends: [ANSWER, CALL], closing: CLOSING.to_vec() });
        let texts = hear.iter().map(|h| {
            let mut text = vec![];
            for news in h.iter() {
                if let News::Wrote(new) = news.unwrap() {
                    text.extend(new);
                }
            }
            text
        }).collect();
        (texts, writer.turns)
    }

    fn has_closing(text: &[usize]) -> Option<usize> {
        text.windows(CLOSING.len()).position(|w| w == CLOSING)
    }

    #[test]
    fn looping_thoughts_end() {
        // 1-, 7-, 200-token loops (3 copies / 128 tokens) and 614-, 3295-token loops (2 copies; 3295 after ring wrap)
        let one: Vec<usize> = (10..20).chain(std::iter::repeat_n(42, 400)).collect();
        let seven: Vec<usize> = (10..15).chain((100..107).cycle().take(400)).collect();
        let two_hundred: Vec<usize> = (10..27).chain((1000..1200).cycle().take(1200)).collect();
        let p614: Vec<usize> = (10..20).chain((2000..2614).cycle().take(2000)).collect();
        let p3295: Vec<usize> = (100_000..108_910).chain((10_000..13_295).cycle().take(8000)).collect();

        let (got, _) = scripted(vec![one, seven.clone(), two_hundred, p614, p3295], 20_000, 3, 0, 1, true);
        let cut1 = has_closing(&got[0]).expect("1-token loop did not end");
        let cut7 = has_closing(&got[1]).expect("7-token loop did not end");
        let cut200 = has_closing(&got[2]).expect("200-token loop did not end");
        let cut614 = has_closing(&got[3]).expect("614-token loop did not end");
        let cut3295 = has_closing(&got[4]).expect("3295-token loop did not end");
        assert!((138..=141).contains(&cut1), "1-token loop cut at {cut1}");
        assert!((133..=136).contains(&cut7), "7-token loop cut at {cut7}");
        assert!((617..=623).contains(&cut200), "200-token loop cut at {cut200}");
        assert!((1238..=1244).contains(&cut614), "614-token loop cut at {cut614}");
        assert!((15500..=15510).contains(&cut3295), "3295-token loop cut at {cut3295}");
        for text in &got {
            assert!(text.ends_with(&[77, 78, END]), "answer did not follow closing");
        }

        // with --loops no, the same 7-token loop runs on without closing
        let (off, _) = scripted(vec![seven], 400, 3, 0, 1, false);
        assert_eq!(has_closing(&off[0]), None);
        assert_eq!(off[0].len(), 400);

        // loops after thoughts end (in the answer or in a tool call) must never be touched
        let in_answer: Vec<usize> = [10, 11, ANSWER].into_iter().chain(std::iter::repeat_n(42, 300)).chain([END]).collect();
        let in_call: Vec<usize> = [10, 11, CALL].into_iter().chain((100..107).cycle().take(300)).chain([END]).collect();
        let (safe, _) = scripted(vec![in_answer.clone(), in_call.clone()], 2000, 4, 0, 1, true);
        assert_eq!(safe[0], in_answer);
        assert_eq!(safe[1], in_call);

        // no room left for closing + an answer: finishes cleanly without underflowing most
        let tight: Vec<usize> = std::iter::repeat_n(42, 200).collect();
        let (capped, _) = scripted(vec![tight], 130, 3, 0, 1, true);
        assert_eq!(has_closing(&capped[0]), None);
        assert_eq!(capped[0].len(), 130);
    }

    #[test]
    fn lists_tables_and_code_do_not_end() {
        // counting list: 100 items, identical wording except the counter
        let mut list = vec![];
        for i in 1..=100 {
            list.extend([2000 + i, 500, 501, 502, 503, 504]);
        }
        list.extend([ANSWER, 77, END]);

        // markdown-style table: header, wide 16-column separator row (32 tokens of | ---), and 60 data rows
        let mut table = vec![600, 610, 600, 611, 600, 612, 600, 699];
        for _ in 0..16 {
            table.extend([600, 601]);
        }
        table.push(699);
        for row in 1..=60 {
            table.extend([600, 3000 + row, 600, 620, 600, 621, 600, 699]);
        }
        table.extend([ANSWER, 77, END]);

        // repeated code lines: 8 identical 10-token lines in thoughts
        let mut code = vec![10, 11, 12];
        for _ in 0..8 {
            code.extend(700..710);
        }
        code.extend([13, 14, ANSWER, 77, END]);

        // one long passage repeated once with other words in between (both a wide gap and a short gap)
        let passage: Vec<usize> = (10_000..11_200).collect();
        let mut parted_wide = passage.clone();
        parted_wide.extend(20_000..20_300);
        parted_wide.extend(&passage);
        parted_wide.extend([30_000, 30_001, ANSWER, 77, END]);

        let mut parted_short = passage.clone();
        parted_short.extend(25_000..25_005);
        parted_short.extend(&passage);
        parted_short.extend([30_000, 30_001, ANSWER, 77, END]);

        let (got, _) = scripted(vec![list.clone(), table.clone(), code.clone(), parted_wide.clone(), parted_short.clone()], 4000, 4, 0, 1, true);
        assert_eq!(got[0], list, "counting list ended as a loop");
        assert_eq!(got[1], table, "table ended as a loop");
        assert_eq!(got[2], code, "repeated code lines ended as a loop");
        assert_eq!(got[3], parted_wide, "long passage with words in between ended as a loop");
        assert_eq!(got[4], parted_short, "long passage with a short gap ended as a loop");
    }

    #[test]
    fn loop_across_two_turns_ends() {
        // 200-token loop split across turns by a competing job: 25 tokens per 1 ms pass, 10 ms turns -> ~250 tokens/turn
        let looping: Vec<usize> = (1000..1200).cycle().take(1200).collect();
        let other: Vec<usize> = (2000..2500).chain([ANSWER, 77, END]).collect();
        let (got, turns) = scripted(vec![looping, other.clone()], 2000, 25, 10, 2, true);
        // at least 3 turns for job 0: >= 2 turns to reach 600 looping tokens, plus the turn after closing
        assert!(turns[0] >= 3, "expected loop to span multiple turns, got {} turns", turns[0]);
        let cut = has_closing(&got[0]).expect("cross-turn loop did not end");
        assert!((600..=625).contains(&cut), "cross-turn loop cut at {cut}");
        assert!(got[0].ends_with(&[77, 78, END]));
        assert_eq!(got[1], other);
    }
}
