//! Would keys and values in RAM do? `raiko picks` records which index blocks attention looks at in a real text, and
//! plays them through caches of different sizes: what a pass would have to fetch.

use std::collections::VecDeque;
use std::fs;
use std::ops::Range;

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

use crate::engine::{Engine, fit};
use crate::engine::read;
use crate::model::dspine::READS;
use crate::shape::{HD, NKV, POOL};

/// Attention layers of the model. Only those of READS can be seen from outside of the engine.
const LAYERS: usize = 10;
/// Bytes of a block's keys and values in a layer.
const BLOCK: usize = POOL * NKV * HD * 2 * 2;
/// Bytes a millisecond from pinned RAM to the card, copied as a whole (LAB.md).
const PCIE: f64 = 11.4e6;
/// Milliseconds for a kernel that fetches single blocks: for its launch, and for each block. Measured on yelena.
const LAUNCH: f64 = 0.006;
const FETCH: f64 = 0.00073;

/// One text from one place on: for each token the picks of each layer, in order.
pub struct Record {
    start: usize,
    keep: usize,
    /// [layers][tokens * keep]
    picks: Vec<Vec<u32>>,
}

impl Record {
    fn tokens(&self) -> usize {
        self.picks[0].len() / self.keep
    }
    /// What a layer wants in each pass of `size` tokens, every block once.
    fn passes(&self, layer: usize, size: usize) -> Vec<Vec<u32>> {
        self.picks[layer].chunks(size * self.keep).map(|c| {
            let mut all = c.to_vec();
            all.sort_unstable();
            all.dedup();
            all
        }).collect()
    }
}

/// Reads `text` up to each of `starts`, and goes on token by token for `n` tokens.
pub fn record(e: &mut Engine, text: &[usize], starts: &[usize], n: usize) -> Result<Vec<Record>> {
    ensure!(starts.is_sorted() && starts.last().is_some_and(|s| s + n <= text.len()), "{} tokens are too few for {n} after {starts:?}", text.len());
    ensure!(starts[0] / POOL > e.keep, "attention only picks after {} tokens", (e.keep + 1) * POOL);
    if e.c.notes.is_none() {
        e.take_notes()?;
    }
    e.reset()?;
    let [list, places] = [e.gpu.alloc(e.keep * 4)?, e.gpu.alloc(e.keep * 4)?];
    starts.iter().map(|&start| {
        while e.c.tokens.len() < start {
            let (at, left) = (e.c.tokens.len(), start - e.c.tokens.len());
            match read::pass(left, e.long.1.most) {
                0 => e.forward(&text[at..at + fit(left)], 1, None, None)?,
                n => e.read(&text[at..at + n], None)?,
            }
        }
        // the one before may have ended after this one's start
        let start = e.c.tokens.len();
        let mut picks = vec![vec![]; READS.len()];
        for token in &text[start..start + n] {
            e.forward(&[*token], 1, None, None)?;
            for (i, picks) in picks.iter_mut().enumerate() {
                e.best_blocks(i, e.c.tokens.len() / POOL, e.keep, &list, &places)?;
                picks.extend(list.read_f32(e.keep)?.iter().map(|v| v.to_bits()));
            }
        }
        Ok(Record { start, keep: e.keep, picks })
    }).collect()
}

/// All numbers of the records, one after the other: for each its start, picks a token, layers, tokens, and the picks.
pub fn save(records: &[Record], path: &str) -> Result<()> {
    let numbers = records.iter().flat_map(|r| {
        [r.start, r.keep, r.picks.len(), r.tokens()].map(|v| v as u32).into_iter().chain(r.picks.iter().flatten().copied())
    });
    fs::write(path, numbers.flat_map(u32::to_le_bytes).collect::<Vec<_>>()).with_context(|| path.to_string())
}
pub fn load(path: &str) -> Result<Vec<Record>> {
    let bytes = fs::read(path).with_context(|| path.to_string())?;
    let mut numbers = bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b));
    let mut out = vec![];
    while let Some(start) = numbers.next() {
        let mut head = || numbers.next().map(|n| n as usize).context("the file ends early");
        let (keep, layers, tokens) = (head()?, head()?, head()?);
        ensure!(keep > 0 && layers > 0 && tokens > 0, "an empty record");
        let picks: Vec<Vec<u32>> = (0..layers).map(|_| numbers.by_ref().take(tokens * keep).collect()).collect();
        ensure!(picks.iter().all(|p| p.len() == tokens * keep), "the file ends early");
        out.push(Record { start: start as usize, keep, picks });
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Rule {
    /// gives up what was not used for the longest time
    Oldest,
    /// a hand goes round, and gives up what was not used since it last came by. Needs no order, so it suits the GPU
    Clock,
}

/// How many blocks each pass has to fetch, see `follow`.
fn play(passes: &[Vec<u32>], start: usize, size: usize, slots: usize, rule: Rule) -> Option<Vec<usize>> {
    Some(follow(passes, &[], start, size, slots, rule)?.into_iter().map(|p| p.fetched.len()).collect())
}

/// What a pass finds missing.
struct Missing {
    /// blocks that it has to fetch, in order
    fetched: Vec<u32>,
    /// and those somebody guessed that it wants, right or wrong
    guessed: Vec<u32>,
}

/// At the start the slots have the newest blocks, as after reading. Blocks that the passes themselves finish are there
/// without fetching. None if a pass wants more than there are slots. `guesses`: old blocks for each pass, or none at all;
/// they change nothing, and are only looked up.
fn follow(passes: &[Vec<u32>], guesses: &[Vec<u32>], start: usize, size: usize, slots: usize, rule: Rule) -> Option<Vec<Missing>> {
    let old = start / POOL;
    let mut slots = Slots::new((start + passes.len() * size) / POOL + 2, old, slots, rule)?;
    passes.iter().enumerate().map(|(i, wanted)| {
        let guess = guesses.get(i).map_or(&[][..], |g| g);
        let guessed = guess.iter().copied().filter(|b| (*b as usize) < old && !slots.has(*b)).collect();
        // what this pass finishes
        let made = (start + i * size) / POOL..(start + (i + 1) * size) / POOL;
        Some(Missing { fetched: slots.bring(made, wanted)?, guessed })
    }).collect()
}

/// The slots of a layer.
struct Slots {
    rule: Rule,
    now: usize,
    /// for each block when it was used last, and the slot it is in
    used: Vec<usize>,
    place: Vec<usize>,
    /// the block in each slot, and if it was used since the hand came by
    slot: Vec<u32>,
    marked: Vec<bool>,
    free: Vec<usize>,
    order: VecDeque<(u32, usize)>,
    hand: usize,
}

impl Slots {
    const NOBODY: u32 = u32::MAX;

    /// With the newest of `old` blocks, as after reading.
    fn new(blocks: usize, old: usize, slots: usize, rule: Rule) -> Option<Self> {
        let mut all = Self {
            rule, now: 0, used: vec![0; blocks], place: vec![usize::MAX; blocks], slot: vec![Self::NOBODY; slots], marked: vec![false; slots],
            free: (0..slots).collect(), order: VecDeque::new(), hand: 0,
        };
        all.bring(old.saturating_sub(slots)..old, &[])?;
        Some(all)
    }
    fn has(&self, block: u32) -> bool {
        self.place[block as usize] != usize::MAX
    }
    /// A pass makes some blocks and wants others: which it has to fetch. None if that is more than there are slots.
    fn bring(&mut self, made: Range<usize>, wanted: &[u32]) -> Option<Vec<u32>> {
        self.now += 1;
        let now = self.now;
        if wanted.len() + made.len() > self.slot.len() {
            return None;
        }
        wanted.iter().for_each(|b| self.used[*b as usize] = now);
        let mut fetched = vec![];
        for (block, fetch) in made.map(|b| (b as u32, false)).chain(wanted.iter().map(|b| (*b, true))) {
            let b = block as usize;
            self.used[b] = now;
            if !self.has(block) {
                if fetch {
                    fetched.push(block);
                }
                let at = match (self.free.pop(), self.rule) {
                    (Some(at), _) => at,
                    (None, Rule::Oldest) => loop {
                        let (b, when) = self.order.pop_front()?;
                        if self.has(b) && self.used[b as usize] == when {
                            break self.place[b as usize];
                        }
                    },
                    (None, Rule::Clock) => loop {
                        let at = self.hand;
                        self.hand = (self.hand + 1) % self.slot.len();
                        if self.used[self.slot[at] as usize] != now && !std::mem::take(&mut self.marked[at]) {
                            break at;
                        }
                    },
                };
                if self.slot[at] != Self::NOBODY {
                    self.place[self.slot[at] as usize] = usize::MAX;
                }
                (self.slot[at], self.place[b]) = (block, at);
            }
            self.marked[self.place[b]] = true;
            self.order.push_back((block, now));
        }
        Some(fetched)
    }
}

/// Which group of a long pass comes next. All of them are known before the first.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Order {
    First,
    Last,
    /// the one that has the fewest blocks to fetch
    Nearest,
}

/// How many old blocks a layer fetches for a long pass, group by group. The new ones are in the ring. None if a group wants
/// more than there are slots.
fn read_groups(groups: &[Vec<u32>], old: usize, slots: usize, order: Order) -> Option<usize> {
    let mut slots = Slots::new(old, old, slots, Rule::Clock)?;
    let mut left: Vec<&[u32]> = groups.iter().map(|g| &g[..g.partition_point(|b| (*b as usize) < old)]).collect();
    let mut sum = 0;
    while !left.is_empty() {
        let next = match order {
            Order::First => 0,
            Order::Last => left.len() - 1,
            Order::Nearest => (0..left.len()).min_by_key(|&i| left[i].iter().filter(|b| !slots.has(**b)).count())?,
        };
        sum += slots.bring(0..0, left.remove(next))?.len();
    }
    Some(sum)
}

/// The blocks right before and after those of `list`, without themselves. All in order.
fn beside(list: &[u32]) -> Vec<u32> {
    let mut out: Vec<u32> = list.iter().flat_map(|b| [b.checked_sub(1), Some(b + 1)]).flatten().filter(|b| list.binary_search(b).is_err()).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Could the blocks that a layer has to fetch be known before it picks? For each way to guess: how many of them it names,
/// and how many of the missing blocks it names are wanted at all.
fn foretell(r: &Record, size: usize, slots: usize) {
    let passes: Vec<_> = (0..r.picks.len()).map(|l| r.passes(l, size)).collect();
    let late = |mut p: Vec<Vec<u32>>| {
        p.insert(0, vec![]);
        p
    };
    let near = |p: &[Vec<u32>]| p.iter().map(|p| beside(p)).collect::<Vec<_>>();
    type Guess<'a> = (&'a str, &'a (dyn Fn(usize) -> Vec<Vec<u32>> + Sync));
    let ways: [Guess; 3] = [
        ("what the layer before picked in this pass", &|l| passes[l - 1].clone()),
        ("what lies beside that", &|l| near(&passes[l - 1])),
        ("what lies beside its own picks of the pass before", &|l| late(near(&passes[l]))),
    ];
    println!("guessing, {size} tokens a pass, {slots} slots, all but the first layer: the share of the fetched blocks it names, and of the missing ones it names that are wanted");
    for (name, guess) in ways {
        let sums = (1..passes.len()).into_par_iter().filter_map(|l| {
            let all = follow(&passes[l], &guess(l), r.start, size, slots, Rule::Clock)?;
            Some(all.iter().fold([0; 3], |[f, g, both], m| {
                [f + m.fetched.len(), g + m.guessed.len(), both + m.guessed.iter().filter(|b| m.fetched.binary_search(b).is_ok()).count()]
            }))
        }).reduce(|| [0; 3], |a, b| std::array::from_fn(|i| a[i] + b[i]));
        let share = |n: usize, of: usize| if of > 0 { 100.0 * n as f64 / of as f64 } else { 0.0 };
        let count = (passes[0].len() * (passes.len() - 1)) as f64;
        println!("  {name:<50} {:>5.1}% {:>5.1}%, {:.1} fetched and {:.1} guessed a pass and layer", share(sums[2], sums[0]), share(sums[2], sums[1]), sums[0] as f64 / count, sums[1] as f64 / count);
    }
}

pub fn report(records: &[Record]) {
    for r in records {
        let (n, old) = (r.tokens(), r.start / POOL);
        println!("\n{n} tokens after {}: {old} blocks before them, {} picks a token, {} layers", r.start, r.keep, r.picks.len());
        let mean = |f: &(dyn Fn(usize) -> f64 + Sync)| (0..r.picks.len()).into_par_iter().map(f).sum::<f64>() / r.picks.len() as f64;
        let ms = |blocks: f64| LAYERS as f64 * (LAUNCH + blocks * FETCH);
        let whole = |blocks: f64| blocks * (LAYERS * BLOCK) as f64 / PCIE;
        println!("writing: blocks that a pass fetches in a layer, and ms for all {LAYERS} layers. The share of the old blocks that the slots hold");
        println!("  {:>6} {:>6}   {:^22} {:^22} {:^22}", "slots", "share", "1 token, oldest", "1 token, clock", "4 tokens, clock");
        for slots in [2048, 4096, 8192, 16384, 24576, 32768, 49152, 57344] {
            let show = |size: usize, rule: Rule| {
                let all: Option<Vec<f64>> = (0..r.picks.len()).into_par_iter().map(|l| {
                    let got = play(&r.passes(l, size), r.start, size, slots, rule)?;
                    Some(got.iter().sum::<usize>() as f64 / got.len() as f64)
                }).collect();
                all.map_or("does not fit".to_string(), |v| {
                    let mean = v.iter().sum::<f64>() / v.len() as f64;
                    let most = v.iter().copied().fold(0.0, f64::max);
                    format!("{mean:.1} ({most:.1}) {:.2} ms", ms(mean))
                })
            };
            println!("  {slots:>6} {:>5.0}%   {:^22} {:^22} {:^22}", 100.0 * (slots as f64 / old as f64).min(1.0), show(1, Rule::Oldest), show(1, Rule::Clock), show(4, Rule::Clock));
        }
        for slots in [8192, 24576] {
            if slots < old {
                foretell(r, 4, slots);
            }
        }
        println!("reading: old blocks that so many tokens want together, of all old ones, and ms to fetch them for all {LAYERS} layers");
        for size in [2, 64, 256, 1024, read::MOST] {
            if size <= n {
                let blocks = mean(&|l| {
                    let passes = r.passes(l, size);
                    let count = n / size;
                    passes[..count].iter().map(|p| p.partition_point(|b| (*b as usize) < old)).sum::<usize>() as f64 / count as f64
                });
                println!("  {size:>6} tokens {blocks:>8.0} blocks {:>5.1}% {:>8.1} ms", 100.0 * blocks / old as f64, ms(blocks));
            }
        }
        println!("  all of them    {old:>8} blocks 100.0% {:>8.1} ms, copied as a whole", whole(old as f64));
        let n = n.min(read::MOST);
        let first: Vec<Vec<u32>> = r.picks.iter().map(|p| p[..n * r.keep].to_vec()).collect();
        let first = Record { start: r.start, keep: r.keep, picks: first };
        let wanted = |l: usize| first.passes(l, n)[0].partition_point(|b| (*b as usize) < old);
        println!("reading {n} tokens in groups that fetch what the slots do not have: different old blocks wanted {:.0} a layer. Fetched for each of them, in order, backwards, and always the group that lacks the fewest; and ms for all {LAYERS} layers in order", mean(&|l| wanted(l) as f64));
        for share in [19, 27, 44, 60, 80] {
            let slots = old * share / 100;
            for size in [32, 64, 96, 256] {
                let of = |order: Order| {
                    let all: Option<Vec<usize>> = (0..r.picks.len()).into_par_iter().map(|l| read_groups(&first.passes(l, size), old, slots, order)).collect();
                    all.map(|v| v.iter().sum::<usize>() as f64 / v.len() as f64)
                };
                let line = [Order::First, Order::Last, Order::Nearest].map(of);
                let text = if let [Some(a), Some(b), Some(c)] = line {
                    let of = mean(&|l| wanted(l) as f64);
                    format!("{:>5.2} {:>5.2} {:>5.2} {:>7.0} ms", a / of, b / of, c / of, LAYERS as f64 * (LAUNCH * n.div_ceil(size) as f64 + a * FETCH))
                } else {
                    "a group wants more than that".to_string()
                };
                println!("  {slots:>6} slots {share:>3}%, groups of {size:>3}: {text}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gives_up_the_right_ones() {
        // 8 old blocks and 4 slots: 4 to 7 are there. The passes are of one token, and finish block 8 in the fourth
        let passes: Vec<Vec<u32>> = [&[4, 5][..], &[0, 4], &[6], &[4, 5, 0], &[7]].map(<[u32]>::to_vec).to_vec();
        // 0 takes the place of 6 or 7, whichever the hand finds; the oldest is 6
        assert_eq!(play(&passes, 32, 1, 4, Rule::Oldest).unwrap(), [0, 1, 1, 0, 1]);
        assert_eq!(play(&[vec![1, 2, 3, 4, 5]], 32, 1, 4, Rule::Oldest), None);
    }

    #[test]
    fn groups_come_in_any_order() {
        // 4 to 7 of 8 old blocks are there, and 9 is a new one
        let groups: Vec<Vec<u32>> = [&[0, 1, 2][..], &[4, 5, 9], &[0, 1, 3]].map(<[u32]>::to_vec).to_vec();
        // in order the second group's blocks may be gone, or some of the first's for the third
        assert_eq!(read_groups(&groups, 8, 8, Order::First), Some(0));
        assert_eq!(read_groups(&groups, 8, 2, Order::First), None);
        // the second one has all it wants, then 3 blocks, then 1
        assert_eq!(read_groups(&groups, 8, 4, Order::Nearest), Some(4));
        assert!(read_groups(&groups, 8, 4, Order::First) >= Some(4));
        assert!(read_groups(&groups, 8, 4, Order::Last) >= Some(4));
    }

    #[test]
    fn guesses_are_only_looked_up() {
        // 4 to 7 are there. The first pass brings 0, so that the second finds it
        let passes: Vec<Vec<u32>> = [&[0, 4][..], &[1, 4]].map(<[u32]>::to_vec).to_vec();
        let guesses: Vec<Vec<u32>> = [&[0, 1, 5][..], &[0, 1, 2, 8]].map(<[u32]>::to_vec).to_vec();
        let got = follow(&passes, &guesses, 32, 1, 4, Rule::Clock).unwrap();
        assert_eq!(got.iter().map(|m| m.fetched.clone()).collect::<Vec<_>>(), [[0], [1]]);
        // not 5, which is there, nor 8, which is no old one
        assert_eq!(got.iter().map(|m| m.guessed.clone()).collect::<Vec<_>>(), [[0, 1], [1, 2]]);
        assert_eq!(beside(&[0, 1, 5, 7]), [2, 4, 6, 8]);
    }

    #[test]
    fn more_slots_fetch_less() {
        let mut x = 7u32;
        let mut some = |n: u32| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x % n };
        let passes: Vec<Vec<u32>> = (0..300).map(|_| {
            let mut p: Vec<u32> = (0..20).map(|_| some(1000)).collect();
            p.sort_unstable();
            p.dedup();
            p
        }).collect();
        for rule in [Rule::Oldest, Rule::Clock] {
            // the 1000 old blocks are all there from the start if they fit
            let sum = |slots: usize| play(&passes, 4000, 1, slots, rule).unwrap().iter().sum::<usize>();
            assert_eq!(sum(1100), 0);
            // fewer slots, more to fetch, and never more than is asked for
            let got = [30, 100, 300, 600].map(sum);
            assert!(got.is_sorted_by(|a, b| a > b) && got[0] <= passes.concat().len(), "{rule:?}: {got:?}");
        }
    }

    #[test]
    fn a_file_keeps_all() {
        let r = Record { start: 5000, keep: 2, picks: vec![vec![1, 2, 3, 70000], vec![5, 6, 7, 8]] };
        let path = std::env::temp_dir().join(format!("raiko-picks-{}", std::process::id()));
        save(&[r], path.to_str().unwrap()).unwrap();
        let got = load(path.to_str().unwrap()).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!((got[0].start, got[0].keep, got[0].tokens(), got[0].picks[0][3]), (5000, 2, 2, 70000));
    }
}
