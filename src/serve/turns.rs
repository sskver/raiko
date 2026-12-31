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

/// Writes answers until nobody can ask for more.
pub fn run(writer: &mut dyn Writer, queue: &Receiver<Job>, rules: &Rules) {
    // those that had no turn yet, and those that had
    let (mut fresh, mut open) = (VecDeque::<Job>::new(), VecDeque::<Job>::new());
    let mut was_fresh = false;
    loop {
        if fresh.is_empty() && open.is_empty() {
            let Ok(job) = queue.recv() else { return };
            fresh.push_back(job);
        }
        fresh.extend(queue.try_iter());
        // new ones first, for most are short. But not two in a row, or many of them could keep an old one waiting forever
        let new = open.is_empty() || !was_fresh && open.len() < rules.parallel;
        let Some(mut job) = (if new { fresh.pop_front() } else { None }).or_else(|| open.pop_front()) else { continue };
        was_fresh = new;

        let start = Instant::now();
        // when reading began and what was known then, and when the first token was there, and the last
        let (mut reads, mut writes, mut last) = (None, None, start);
        let (mut wrote, mut moved, mut paused, mut closed) = (Vec::<usize>::new(), false, false, false);
        let limit = rules.thoughts(job.whole).min(job.budget.unwrap_or(usize::MAX));
        let result = writer.write(job.ask.clone(), &mut |news| {
            fresh.extend(queue.try_iter());
            let (news, may_wait) = match news {
                // a turn has to get somewhere, however long it took to come back to the conversation
                News::Reads { known } => {
                    reads.get_or_insert((Instant::now(), known));
                    (News::Reads { known: *job.known.get_or_insert(known) }, std::mem::replace(&mut moved, true))
                }
                News::Wrote(new) => {
                    wrote.extend(&new);
                    last = Instant::now();
                    let (first, before) = *writes.get_or_insert((last, new.len()));
                    if wrote.len() > before {
                        look::bar(false, |b| b.speed = (wrote.len() - before) as f64 / (last - first).as_secs_f64());
                    }
                    let over = new.contains(&rules.end) || wrote.len() >= job.ask.most;
                    job.thoughts = job.thoughts.filter(|_| !new.iter().any(|t| rules.ends.contains(t))).map(|n| n + new.len());
                    closed = !over && job.thoughts.is_some_and(|n| n >= limit);
                    (News::Wrote(new), !over)
                }
            };
            if job.news.send(Ok(news)).is_err() {
                return false;
            }
            let others = !open.is_empty() || !fresh.is_empty() && rules.parallel > 1;
            paused = may_wait && others && !rules.turn.is_zero() && start.elapsed() >= rules.turn;
            !paused && !closed
        });
        // the first token still belongs to reading. A turn that ended before it does not say how much it read
        if let (Some((began, known)), Some((first, before))) = (reads, writes) {
            look::bar(true, |b| {
                b.read = (b.read.0 + job.ask.prompt.len() - known, b.read.1 + (first - began).as_secs_f64());
                b.wrote = (b.wrote.0 + wrote.len() - before, b.wrote.1 + (last - first).as_secs_f64());
            });
        }
        if let Err(e) = result {
            look::say("engine", &format!("failed: {e:#}"));
            // if the client is gone, nobody needs to know
            let _ = job.news.send(Err(e));
        } else if paused || closed {
            if closed {
                look::say("server", &format!("ended thoughts after {} tokens", job.thoughts.take().unwrap_or(0)));
                wrote.extend(&rules.closing);
                if job.news.send(Ok(News::Wrote(rules.closing.clone()))).is_err() {
                    continue;
                }
            }
            job.ask.most -= wrote.len();
            // other chances than those it had
            job.ask.sampler.seed = job.ask.sampler.seed.wrapping_add(1 + wrote.len() as u64);
            job.ask.prompt.extend(wrote);
            // one whose thoughts were ended goes on, unless its turn is over too
            if paused { open.push_back(job) } else { open.push_front(job) }
            was_fresh |= !paused;
        }
    }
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
    }
    impl Writer for Counter {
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
            let mut left = ask.most;
            while left > 0 && text[text.len() - 1] != END {
                let last = text[text.len() - 1];
                let new: Vec<usize> = (0..last).rev().take(2.min(left)).collect();
                left -= new.len();
                text.extend(&new);
                pass(&text);
                if !tell(News::Wrote(new)) {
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
        let (jobs, queue) = channel();
        let hear: Vec<_> = prompts.iter().map(|(prompt, most)| {
            let (news, hears) = channel();
            let sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 1, seed: 0 };
            jobs.send(Job { ask: Ask { prompt: prompt.clone(), images: vec![], most: *most, sampler }, news, whole: *most, known: None, thoughts: Some(0), budget }).unwrap();
            hears
        }).collect();
        drop(jobs);
        let mut writer = Counter::default();
        run(&mut writer, &queue, &Rules { turn: Duration::from_millis(turn), parallel, end: END, thoughts, ends: [ANSWER, 901], closing: CLOSING.to_vec() });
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
        (texts, known, writer.passes)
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
        let rules = |thoughts: usize| Rules { turn: Duration::ZERO, parallel: 1, end: END, thoughts, ends: [ANSWER; 2], closing: vec![1; 15] };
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
}
