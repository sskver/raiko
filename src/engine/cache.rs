//! Conversations that can go on without being read again. Keys and values are rows that stay as they are: going back is
//! forgetting the last ones. Recurrent states only go forward, so they have to be saved: a snapshot has all that cannot
//! be cut to length, about 80 MB, and shares the keys and values, 21 KB a token, with others in chunks.
//!
//! The GPU holds the last conversation, or two if they fit (beside.rs). Their rows are saved when a snapshot needs them.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

use anyhow::{Context, Result, ensure};

use crate::engine::{Conversation, Engine, fit, kv_row};
use crate::engine::gpu::{Gpu, Place, Store};
use crate::engine::read;
use crate::shape::{IXD, POOL, WIDE};

/// Tokens of a chunk.
const CHUNK: usize = 1024;

/// Keys, values and index of up to CHUNK tokens. More may be added later, so a snapshot can end inside of one.
pub struct Chunk<M = Store> {
    tokens: RefCell<Vec<usize>>,
    pub store: M,
}

/// Memory of the shelf.
pub trait Memory {
    fn size(&self) -> usize;
    /// Where it is, if the processor can get at it.
    fn at(&self) -> Option<*mut u8>;
}
impl Memory for Store {
    fn size(&self) -> usize {
        self.bytes
    }
    fn at(&self) -> Option<*mut u8> {
        self.address().map(|a| a as *mut u8)
    }
}

struct Snapshot<M> {
    /// tokens before it
    len: usize,
    chunks: Vec<Rc<Chunk<M>>>,
    state: M,
    logged: usize,
    /// taken on the way through a prompt, where nobody may ever come back to
    minor: bool,
    /// taken where an answer only made way for another one. Of no use once the answer has got further
    pause: bool,
    used: u64,
}

/// All that is kept of conversations. The cache and the engine share it: with old keys and values in RAM the engine
/// writes the finished blocks by itself, so nobody may hold on to it while a pass runs.
pub struct Shelf<M = Store> {
    /// gets memory, and waits for all copies that were started
    get: Box<dyn Fn(usize) -> Result<M>>,
    wait: Box<dyn Fn() -> Result<()>>,
    /// bytes it may take, and those it has
    limit: usize,
    taken: usize,
    /// bytes for a token in each buffer of a chunk
    rows: Vec<usize>,
    snapshots: Vec<Snapshot<M>>,
    /// what was dropped, to be used again: pinning memory takes longer than filling it
    free: Vec<M>,
    /// chunks of the conversation on the GPU, as far as they were saved
    live: Vec<Rc<Chunk<M>>>,
    /// so many tokens of it have the rows in there that the GPU has too. The chunks may know more, and the same tokens, but of
    /// another time: the last bits depend on where the passes ended
    own: usize,
    /// both of these for the conversation that waits on the GPU
    aside: (Vec<Rc<Chunk<M>>>, usize),
    clock: u64,
}

pub struct Cache {
    gpu: Gpu,
    place: Place,
    shelf: Rc<RefCell<Shelf>>,
    /// may the GPU hold two conversations?
    pub two: bool,
}

fn common(a: &[usize], b: &[usize]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// Copies what the first `n` tokens have in each buffer of a chunk. `rows`: bytes for a token in each.
fn copy_rows(from: &[u8], to: &mut [u8], rows: &[usize], n: usize) {
    let mut at = 0;
    for row in rows {
        to[at..at + n * row].copy_from_slice(&from[at..at + n * row]);
        at += CHUNK * row;
    }
}

impl<M> Snapshot<M> {
    /// Are the tokens before it the first ones of `prompt`?
    fn fits(&self, prompt: &[usize]) -> bool {
        self.len <= prompt.len()
            && prompt[..self.len].chunks(CHUNK).zip(&self.chunks).all(|(want, chunk)| chunk.tokens.borrow().starts_with(want))
    }
}

impl<M: Memory> Shelf<M> {
    fn new(limit: usize, get: Box<dyn Fn(usize) -> Result<M>>, wait: Box<dyn Fn() -> Result<()>>) -> Self {
        Self { get, wait, limit, taken: 0, rows: vec![], snapshots: vec![], free: vec![], live: vec![], own: 0, aside: (vec![], 0), clock: 0 }
    }
    /// Bytes of a chunk.
    fn size(&self) -> usize {
        self.rows.iter().sum::<usize>() * CHUNK
    }

    /// Memory for something new, whatever has to be dropped for it. None if that is not enough.
    fn store(&mut self, bytes: usize) -> Result<Option<M>> {
        loop {
            // with states of slightly different sizes, a little may stay unused
            if let Some(i) = self.free.iter().position(|s| (bytes..=bytes + bytes / 8).contains(&s.size())) {
                return Ok(Some(self.free.swap_remove(i)));
            }
            if self.taken + bytes <= self.limit {
                let store = (self.get)(bytes)?;
                self.taken += bytes;
                return Ok(Some(store));
            }
            if let Some(s) = self.free.pop() {
                self.taken -= s.size();
                continue;
            }
            // first snapshots on the way through a prompt, then what was not used for the longest time
            let Some(i) = (0..self.snapshots.len()).min_by_key(|&i| (!self.snapshots[i].minor, self.snapshots[i].used)) else {
                return Ok(None);
            };
            let s = self.snapshots.swap_remove(i);
            self.free.push(s.state);
            self.release(s.chunks);
        }
    }
    /// Chunks that nobody else uses are free.
    fn release(&mut self, chunks: impl IntoIterator<Item = Rc<Chunk<M>>>) {
        self.free.extend(chunks.into_iter().filter_map(Rc::into_inner).map(|c| c.store));
    }

    /// Chunk `i` of the conversation on the GPU, and how many of `tokens`, its first ones, it has already. The rows of the
    /// others may be written to it, from the start of their block on, and then `wrote` has to be told. It is another chunk
    /// than the last time if the conversation has gone back and goes on in another way. Nobody may keep it.
    pub fn chunk(&mut self, i: usize, tokens: &[usize]) -> Result<(Rc<Chunk<M>>, usize)> {
        self.find(i, tokens)?.context("no room for the conversation in RAM (--cache)")
    }
    /// None if there is no room.
    fn find(&mut self, i: usize, tokens: &[usize]) -> Result<Option<(Rc<Chunk<M>>, usize)>> {
        ensure!(i <= self.live.len() && tokens.len() <= CHUNK && !self.rows.is_empty(), "chunk {i} after {}", self.live.len());
        let mut known = 0;
        if let Some(chunk) = self.live.get(i) {
            let has = chunk.tokens.borrow();
            known = common(&has, tokens).min(self.own.saturating_sub(i * CHUNK));
            if known == tokens.len() || known == has.len() {
                return Ok(Some((chunk.clone(), known)));
            }
        }
        // a chunk that goes on in another way belongs to another conversation, and so do those after it
        let mut old = self.live.split_off(i);
        let first = (!old.is_empty()).then(|| old.remove(0));
        self.release(old);
        // blocks that were finished before the ways part. The last one's rows may be the other conversation's
        let Some((chunk, known)) = self.part(first, known / POOL * POOL)? else {
            self.own = self.own.min(i * CHUNK);
            return Ok(None);
        };
        self.own = self.own.min(i * CHUNK + known);
        self.live.push(chunk.clone());
        Ok(Some((chunk, known)))
    }
    /// Says that chunk `i` has, or will have before anything launched later, all rows of these tokens.
    pub fn wrote(&mut self, i: usize, tokens: &[usize]) -> Result<()> {
        let chunk = self.live.get(i).with_context(|| format!("there is no chunk {i}"))?;
        let mut has = chunk.tokens.borrow_mut();
        ensure!(tokens.len() <= CHUNK && common(&has, tokens) == has.len().min(tokens.len()), "chunk {i} is another conversation's");
        let new = has.len().min(tokens.len());
        has.extend_from_slice(&tokens[new..]);
        self.own = self.own.max(i * CHUNK + tokens.len());
        Ok(())
    }

    /// A chunk with the first `same` tokens of `old` that nobody else uses, and how many of them it really has. None if there
    /// is no room for it.
    fn part(&mut self, old: Option<Rc<Chunk<M>>>, same: usize) -> Result<Option<(Rc<Chunk<M>>, usize)>> {
        let (old, useless) = if same > 0 { (old, None) } else { (None, old) };
        self.release(useless);
        let size = self.size();
        // with nobody else there, it is enough to forget the rest
        let alone = |c: &Rc<Chunk<M>>| Rc::strong_count(c) == 1;
        let store = if old.as_ref().is_some_and(alone) { None } else { self.store(size)? };
        match (old, store) {
            // making room may have left us alone with it too
            (Some(old), store) if alone(&old) => {
                self.free.extend(store);
                old.tokens.borrow_mut().truncate(same);
                Ok(Some((old, same)))
            }
            (Some(old), Some(store)) => {
                let mut tokens = vec![];
                if let (Some(from), Some(to)) = (old.store.at(), store.at()) {
                    // copies into the old one, and out of what the new one was before, have to be done
                    (self.wait)()?;
                    // SAFETY: two stores of at least `size` bytes that live on, and nobody else touches them now
                    let (from, to) = unsafe { (std::slice::from_raw_parts(from, size), std::slice::from_raw_parts_mut(to, size)) };
                    copy_rows(from, to, &self.rows, same);
                    tokens.extend_from_slice(&old.tokens.borrow()[..same]);
                }
                self.release([old]);
                let same = tokens.len();
                Ok(Some((Rc::new(Chunk { tokens: tokens.into(), store }), same)))
            }
            (None, Some(store)) => Ok(Some((Rc::new(Chunk { tokens: vec![].into(), store }), 0))),
            (old, None) => {
                self.release(old);
                Ok(None)
            }
        }
    }

    /// Is there a snapshot just here already? Then that is used.
    fn has(&mut self, tokens: &[usize], minor: bool, pause: bool) -> bool {
        self.clock += 1;
        let clock = self.clock;
        self.snapshots.iter_mut().find(|s| s.len == tokens.len() && s.fits(tokens)).map(|s| {
            s.used = clock;
            s.minor &= minor;
            s.pause &= pause;
        }).is_some()
    }
    /// Drops those where the answer that goes on up to `tokens` has made way before. The next one can have their memory.
    fn pass_by(&mut self, tokens: &[usize]) {
        while let Some(i) = self.snapshots.iter().position(|s| s.pause && s.len < tokens.len() && s.fits(tokens)) {
            let s = self.snapshots.swap_remove(i);
            self.free.push(s.state);
            self.release(s.chunks);
        }
    }
    /// A new snapshot after `len` tokens, whose chunks are written.
    fn keep(&mut self, len: usize, state: M, logged: usize, minor: bool, pause: bool) {
        let chunks = self.live[..len.div_ceil(CHUNK)].to_vec();
        self.snapshots.push(Snapshot { len, chunks, state, logged, minor, pause, used: self.clock });
    }
    /// For checks: drops all snapshots, and writes over all memory that nobody uses.
    fn spoil(&mut self) -> Result<()> {
        for s in std::mem::take(&mut self.snapshots) {
            self.free.push(s.state);
            self.release(s.chunks);
        }
        (self.wait)()?;
        for (at, bytes) in self.free.iter().filter_map(|m| Some((m.at()?, m.size()))) {
            // SAFETY: that many bytes that nobody uses, and no copy is in flight
            unsafe { at.write_bytes(0x35, bytes) };
        }
        Ok(())
    }
    /// The one that has the most of `prompt` behind it.
    fn best(&self, prompt: &[usize]) -> Option<usize> {
        (0..self.snapshots.len()).filter(|&i| self.snapshots[i].fits(prompt)).max_by_key(|&i| self.snapshots[i].len)
    }
    /// Of the first `same` tokens, that the GPU has in common with a snapshot, those that have the snapshot's rows there.
    fn still(&self, i: usize, same: usize) -> usize {
        let s = &self.snapshots[i];
        let shared = s.chunks.iter().zip(&self.live).take_while(|(a, b)| Rc::ptr_eq(a, b)).count() * CHUNK;
        same.min(self.own).min(shared).min(s.len)
    }
    /// The GPU goes on with its other conversation.
    fn swap(&mut self) {
        std::mem::swap(&mut self.live, &mut self.aside.0);
        std::mem::swap(&mut self.own, &mut self.aside.1);
    }
    /// Chunks that only the GPU's other conversation is sure to keep.
    fn held(&self) -> usize {
        self.aside.0.iter().filter(|a| !self.live.iter().any(|l| Rc::ptr_eq(a, l))).count()
    }
    /// The GPU has no other conversation any more.
    fn join(&mut self) {
        let old = std::mem::take(&mut self.aside).0;
        self.release(old);
    }
    /// The GPU starts anew.
    fn forget(&mut self) {
        let old = std::mem::take(&mut self.live);
        self.release(old);
        self.own = 0;
    }
    /// The conversation on the GPU goes on from this one now. The chunks it shares may know more tokens than it, of a
    /// conversation that went on: `find` sees that.
    fn go_on(&mut self, i: usize) {
        self.clock += 1;
        let s = &mut self.snapshots[i];
        (s.used, s.minor) = (self.clock, false);
        self.own = s.len;
        let old = std::mem::replace(&mut self.live, s.chunks.clone());
        self.release(old);
    }
}

/// Bytes of a chunk: the keys, values and index of so many attention layers.
fn chunk_bytes(layers: usize, small: bool) -> usize {
    layers * CHUNK * (2 * kv_row(small) + IXD * 2 / POOL)
}
/// The longest conversation that leaves half of so many bytes for others.
pub fn longest(bytes: usize, layers: usize, small: bool) -> usize {
    bytes / 2 / chunk_bytes(layers, small) * CHUNK
}

impl Cache {
    pub fn new(gpu: &Gpu, place: Place, limit: usize) -> Self {
        let (from, waits) = (gpu.clone(), gpu.clone());
        let shelf = Shelf::new(limit, Box::new(move |bytes| from.store(place, bytes)), Box::new(move || waits.sync()));
        Self { gpu: gpu.clone(), place, shelf: Rc::new(shelf.into()), two: true }
    }
    pub fn snapshots(&self) -> usize {
        self.shelf.borrow().snapshots.len()
    }
    /// Bytes it has.
    pub fn taken(&self) -> usize {
        self.shelf.borrow().taken
    }
    /// For checks: tokens of the shortest snapshot.
    pub fn shortest(&self) -> Option<usize> {
        self.shelf.borrow().snapshots.iter().map(|s| s.len).min()
    }
    /// For checks: leaves only the conversation on the GPU, and writes over all other memory.
    pub fn spoil(&mut self) -> Result<()> {
        self.shelf.borrow_mut().spoil()
    }
    /// For an engine that writes finished blocks by itself.
    pub fn shelf(&self, e: &Engine) -> Rc<RefCell<Shelf>> {
        self.shelf.borrow_mut().rows = e.token_rows().iter().map(|r| r.1).collect();
        self.shelf.clone()
    }

    /// Takes a snapshot of the conversation on the GPU. Does nothing if there is no room for it.
    pub fn save(&mut self, e: &Engine, minor: bool) -> Result<()> {
        self.take(e, minor, false)
    }
    /// The same for an answer that is not done and makes way for another one. The next snapshot of it takes the place of this one.
    pub fn pause(&mut self, e: &Engine) -> Result<()> {
        self.take(e, false, true)
    }
    fn take(&mut self, e: &Engine, minor: bool, pause: bool) -> Result<()> {
        ensure!(!e.c.broken, "there is nothing to save after a failed pass");
        let shelf = self.shelf(e);
        let mut shelf = shelf.borrow_mut();
        let len = e.c.tokens.len();
        if len == 0 {
            // that would fit every prompt
            return Ok(());
        }
        if shelf.has(&e.c.tokens, minor, pause) {
            return Ok(());
        }
        let parts = e.state(len, e.c.logged);
        let state_size = parts.iter().map(|p| p.bytes).sum();
        if (len.div_ceil(CHUNK) + shelf.held()) * shelf.size() + state_size > shelf.limit {
            // it would push out all others and still not fit
            return Ok(());
        }
        if !save_rows(&mut shelf, e)? {
            return Ok(());
        }
        shelf.pass_by(&e.c.tokens);
        let Some(state) = shelf.store(state_size)? else {
            return Ok(());
        };
        let mut at = 0;
        for p in &parts {
            state.save(at, p.buffer, p.at, p.bytes)?;
            at += p.bytes;
        }
        shelf.keep(len, state, e.c.logged, minor, pause);
        Ok(())
    }

    /// Bytes for a conversation of so many tokens, with a snapshot before its last answer and one after.
    pub fn needs(&self, e: &Engine, tokens: usize) -> usize {
        let state: usize = e.state(0, 0).iter().map(|p| p.bytes).sum();
        // with a log that is full it is an eighth more at the most
        tokens.div_ceil(CHUNK) * chunk_bytes(e.token_rows().len() / 3, e.small) + 2 * (state + state / 8)
    }
    /// Gets memory before anybody waits for it, for a conversation of so many tokens and the snapshots that reading it takes.
    pub fn prepare(&mut self, e: &Engine, tokens: usize) -> Result<()> {
        let shelf = self.shelf(e);
        let mut shelf = shelf.borrow_mut();
        let state = e.state(0, 0).iter().map(|p| p.bytes).sum();
        // what reading leaves on its way, at the end of the prompt, and of the answer
        let (chunks, states) = (tokens.div_ceil(CHUNK), tokens / FAR + 2);
        for bytes in std::iter::repeat_n(shelf.size(), chunks).chain(std::iter::repeat_n(state, states)) {
            if shelf.taken + bytes > shelf.limit {
                break;
            }
            shelf.free.push(self.gpu.store(self.place, bytes)?);
            shelf.taken += bytes;
        }
        Ok(())
    }

    fn swap(&self, e: &mut Engine) -> Result<()> {
        e.swap()?;
        self.shelf.borrow_mut().swap();
        Ok(())
    }
    /// The engine has gone to its other conversation by itself.
    pub fn swapped(&self) {
        self.shelf.borrow_mut().swap();
    }
    /// Makes the engine and what is known of it forget both conversations. What is in RAM stays.
    pub fn start_over(&mut self, e: &mut Engine) -> Result<()> {
        let mut shelf = self.shelf.borrow_mut();
        shelf.join();
        shelf.forget();
        drop(shelf);
        e.reset()
    }
    /// Gives the whole card to the conversation that is written. The other one can still come back from RAM.
    pub fn join(&mut self, e: &mut Engine) -> Result<()> {
        if e.other.as_ref().is_some_and(|o| !o.broken && !o.tokens.is_empty()) {
            self.swap(e)?;
            self.save(e, false)?;
            self.swap(e)?;
        }
        e.join()?;
        self.shelf.borrow_mut().join();
        Ok(())
    }
    /// Before a pass that writes: if it is one of two and may outgrow its part, it gets the whole card.
    pub fn room(&mut self, e: &mut Engine) -> Result<()> {
        if e.other.is_some() && e.c.tokens.len() + WIDE > e.most() { self.join(e) } else { Ok(()) }
    }
    /// Of the conversations on the GPU, takes the one that `prompt` goes on with. If there is none, makes room beside the last one,
    /// or in place of the one that has waited longer.
    fn choose(&mut self, e: &mut Engine, prompt: &[usize]) -> Result<()> {
        if e.other.is_none() {
            // somebody may have made the engine forget a conversation without telling the cache
            self.shelf.borrow_mut().join();
        }
        // most prompts of a client start alike, so that alone says nothing
        let goes_on = |c: &Conversation| {
            let same = common(&c.tokens, prompt);
            // one that is there as a whole is better than one that has to go back, however much they share
            if c.broken || (c.open || 2 * same < c.tokens.len()) && same < c.tokens.len() { (false, 0) } else { (same == c.tokens.len(), same) }
        };
        let (this, other) = (goes_on(&e.c), e.other.as_ref().map(goes_on));
        if other.is_some_and(|o| o > this) {
            self.swap(e)?;
        } else if this.1 == 0 && !e.c.broken && !e.c.tokens.is_empty() {
            if other.is_some() {
                self.swap(e)?;
                if !e.c.broken {
                    self.save(e, false)?;
                }
            } else if self.two && e.split(prompt.len() + WIDE)? {
                self.shelf.borrow_mut().swap();
            }
        }
        if prompt.len() + WIDE > e.most() { self.join(e) } else { Ok(()) }
    }

    /// Gets the GPU to where the most of `prompt` is behind it, and says how much that is. At least a token is left.
    /// Never between a pass and its draft: the drafter reads what the pass has left.
    pub fn resume(&mut self, e: &mut Engine, prompt: &[usize]) -> Result<usize> {
        self.choose(e, prompt)?;
        let before = &prompt[..prompt.len() - 1];
        // what was there before a failed pass is still good
        let same = common(&e.c.tokens, before);
        let mut shelf = self.shelf.borrow_mut();
        let best = shelf.best(before);
        let found = best.map_or(0, |i| shelf.snapshots[i].len);
        // the GPU may be there already
        if !e.c.broken && same == e.c.tokens.len() && same >= found {
            return Ok(same);
        }
        let Some(best) = best else {
            shelf.forget();
            drop(shelf);
            e.clear()?;
            return Ok(0);
        };
        // rows that the GPU still has
        let same = shelf.still(best, same) / POOL;
        shelf.go_on(best);
        let s = &shelf.snapshots[best];
        let end = s.len.div_ceil(POOL);
        // the index always stays where it was, keys and values only as long as nothing had to leave
        let blocks = match &e.c.far {
            Some(far) if far.full() || !far.fits(s.len) => far.wanted(s.len),
            _ => same..end,
        };
        // if this fails halfway, what the GPU has is neither the old conversation nor the new one
        e.c.broken = true;
        let own = std::mem::take(&mut shelf.own);
        let s = &shelf.snapshots[best];
        let mut at = 0;
        for (n, (buffer, row, shared)) in e.token_rows().into_iter().enumerate() {
            for (chunk, from, to, count) in runs(e, n, shared, if shared == 1 { blocks.clone() } else { same..end }) {
                s.chunks[chunk].store.load(at + from * row, buffer, to * row, count * row)?;
            }
            at += CHUNK * row;
        }
        let mut at = 0;
        for p in e.state(s.len, s.logged) {
            s.state.load(at, p.buffer, p.at, p.bytes)?;
            at += p.bytes;
        }
        let (len, logged) = (s.len, s.logged);
        shelf.own = own;
        drop(shelf);
        let done = e.take_over(&prompt[..len], logged);
        if done.is_err() {
            self.shelf.borrow_mut().own = 0;
        }
        done.map(|_| len)
    }
}

/// The pieces that lie together both in a chunk and on the GPU of these blocks, for buffer `n` of `token_rows`: the chunk,
/// the first token in it, the row on the GPU, and how many tokens.
fn runs(e: &Engine, n: usize, shared: usize, blocks: Range<usize>) -> Vec<(usize, usize, usize, usize)> {
    // the index has no slots, a block is always at its number
    let far = e.c.far.as_ref().filter(|_| shared == 1);
    pieces(blocks, |b| far.map_or(b, |f| f.place(n / 3, b)))
}
fn pieces(blocks: Range<usize>, place: impl Fn(usize) -> usize) -> Vec<(usize, usize, usize, usize)> {
    const EACH: usize = CHUNK / POOL;
    let mut out: Vec<(usize, usize, usize, usize)> = vec![];
    for b in blocks {
        let (chunk, first, to) = (b / EACH, b % EACH * POOL, place(b) * POOL);
        match out.last_mut() {
            Some((c, f, t, count)) if *c == chunk && *f + *count == first && *t + *count == to => *count += POOL,
            _ => out.push((chunk, first, to, POOL)),
        }
    }
    out
}

/// Saves the keys and values of the conversation on the GPU as far as they are not saved yet. Says no if there is no
/// room for them.
///
/// In a chunk the rows of a buffer are all together, CHUNK of them, and the buffers come in the order of `token_rows`.
fn save_rows(shelf: &mut Shelf, e: &Engine) -> Result<bool> {
    for (i, want) in e.c.tokens.chunks(CHUNK).enumerate() {
        let Some((chunk, known)) = shelf.find(i, want)? else {
            return Ok(false);
        };
        if known == want.len() {
            continue;
        }
        // the block that `known` is in may not have been finished the last time
        let blocks = (i * CHUNK + known) / POOL..(i * CHUNK + want.len()).div_ceil(POOL);
        if let Some(far) = e.c.far.as_ref().filter(|f| f.full()) {
            // from there on all are still where they were written
            ensure!(blocks.start >= far.saved, "block {} is neither in RAM nor on the card any more", blocks.start);
        }
        let mut at = 0;
        for (n, (buffer, row, shared)) in e.token_rows().into_iter().enumerate() {
            for (_, to, from, count) in runs(e, n, shared, blocks.clone()) {
                chunk.store.save(at + to * row, buffer, from * row, count * row)?;
            }
            at += CHUNK * row;
        }
        shelf.wrote(i, want)?;
    }
    Ok(true)
}

/// The shortest way between two snapshots that is worth one.
const NEAR: usize = 32;
/// With fewer new tokens than this no snapshot is taken on the way, for that costs a pass more, 11 to 16 ms. There is one where the
/// last answer ended, and from there so many are read again in 0.3 s. Claude Code went on behind the answer in 130 of 132 turns, and
/// never back to just before it.
const SOON: usize = 1024;
/// Tokens between two on the way through a long prompt: one after every full pass, so that a change in an old message
/// costs no more than a pass. The states take about 7 ms, the keys and values are only saved once.
const FAR: usize = read::MOST;

/// Reads what the GPU does not know yet of a prompt, and leaves the logits after it on the GPU. Says how many tokens it
/// knew. `marks`: places where other prompts may part from this one, in order; snapshots are taken there, or a few
/// tokens before, where a long pass can end. `slow`: in short passes, as text is written.
pub fn read_prompt(
    e: &mut Engine, cache: Option<&mut Cache>, prompt: &[usize], marks: &[usize], slow: bool,
) -> Result<usize> {
    read_while(e, cache, prompt, marks, slow, &mut |_| true)?.context("stopped")
}

/// The same for as long as `go_on` says so. It is asked before every pass, and told how many tokens were known. If it says
/// no, there are no logits, but what was read is kept.
pub fn read_while(
    e: &mut Engine, mut cache: Option<&mut Cache>, prompt: &[usize], marks: &[usize], slow: bool, go_on: &mut dyn FnMut(usize) -> bool,
) -> Result<Option<usize>> {
    let known = match &mut cache {
        Some(cache) => cache.resume(e, prompt)?,
        None => {
            e.reset()?;
            0
        }
    };
    let (mut at, mut last) = (known, known);
    let marks = if known > 0 && prompt.len() - known < SOON { &[] } else { marks };
    while at < prompt.len() {
        if !go_on(known) {
            // one of two stays where it is
            if let Some(cache) = cache.filter(|_| at > last && e.other.is_none()) {
                cache.save(e, true)?;
            }
            return Ok(None);
        }
        let mark = marks.iter().copied().find(|m| cache.is_some() && *m > last + NEAR && *m >= at && *m < prompt.len());
        let left = mark.unwrap_or(prompt.len()) - at;
        let n = if slow { 0 } else { read::pass(left, e.long.1.most) };
        let taken = if n > 0 { n } else { fit(left) };
        let there = mark.is_some() && left - taken < if n > 0 { NEAR } else { 1 };
        let save = cache.is_some() && (there || n > 0 && at + n - last >= FAR);
        let tokens = &prompt[at..at + taken];
        if n > 0 { e.read(tokens, None)? } else { e.forward(tokens, 1, None, None)? }
        at += taken;
        if let Some(cache) = cache.as_deref_mut().filter(|_| save) {
            cache.save(e, !there)?;
            last = at;
        }
    }
    Ok(Some(known))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn copies_only_the_first_rows() {
        let rows = [6, 2, 1];
        let from: Vec<u8> = (0..9 * CHUNK).map(|i| (i % 250) as u8 + 1).collect();
        let mut to = vec![0; from.len()];
        copy_rows(&from, &mut to, &rows, 8);
        for (at, row) in [(0, 6), (6 * CHUNK, 2), (8 * CHUNK, 1)] {
            assert_eq!(to[at..at + 8 * row], from[at..at + 8 * row]);
            assert!(to[at + 8 * row..at + CHUNK * row].iter().all(|v| *v == 0));
        }
    }

    #[test]
    fn half_of_the_ram_is_for_one() {
        // 21 KB a token
        assert_eq!([0, 8_000_000_000, 64_000_000_000].map(|b| longest(b, 10, false)), [0, 188_416, 1_514_496]);
    }

    #[test]
    fn pieces_end_where_a_chunk_or_the_ring_does() {
        assert_eq!(pieces(254..260, |b| b), [(0, 1016, 1016, 8), (1, 0, 1024, 16)]);
        // 100 slots, and a ring of 60 at 500
        let place = |b: usize| if b < 100 { b } else { 500 + (b - 100) % 60 };
        assert_eq!(pieces(98..162, place), [(0, 392, 392, 8), (0, 400, 2000, 240), (0, 640, 2000, 8)]);
        assert_eq!(pieces(7..7, place), []);
    }

    /// Memory without a GPU.
    struct Plain(Vec<Cell<u8>>);
    impl Memory for Plain {
        fn size(&self) -> usize {
            self.0.len()
        }
        fn at(&self) -> Option<*mut u8> {
            Some(self.0.as_ptr() as *mut u8)
        }
    }

    /// Bytes for a token in two buffers with a row for each token, and one with a row for each block.
    const ROWS: [usize; 3] = [3, 2, 1];
    const STATE: usize = 5000;

    /// A token, and the time it was read: another time leaves other last bits.
    type Read = (usize, usize);
    fn tokens(read: &[Read]) -> Vec<usize> {
        read.iter().map(|r| r.0).collect()
    }
    /// What tokens leave behind: numbers that depend on all before them and on their times.
    fn sums(read: &[Read]) -> Vec<u64> {
        read.iter().scan(1u64, |h, (t, time)| {
            *h = (*h ^ (time << 20 | t) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
            Some(*h)
        }).collect()
    }
    /// Byte `b` of token `t` in buffer `r`.
    fn byte(sums: &[u64], r: usize, t: usize, b: usize) -> u8 {
        let t = if r == 2 { (t / POOL * POOL + POOL - 1).min(sums.len() - 1) } else { t };
        (sums[t] >> (r * 16 + b * 8)) as u8
    }

    /// Does what the engine and `save_rows` do: brings the chunks up to `tokens`.
    fn write(shelf: &mut Shelf<Plain>, read: &[Read]) -> bool {
        let (sums, tokens) = (sums(read), tokens(read));
        for (i, want) in tokens.chunks(CHUNK).enumerate() {
            let Some((chunk, known)) = shelf.find(i, want).unwrap() else { return false };
            let mut at = 0;
            for (r, row) in ROWS.iter().enumerate() {
                for t in if known < want.len() { known / POOL * POOL..want.len() } else { 0..0 } {
                    (0..*row).for_each(|b| chunk.store.0[at + t * row + b].set(byte(&sums, r, i * CHUNK + t, b)));
                }
                at += CHUNK * row;
            }
            shelf.wrote(i, want).unwrap();
        }
        true
    }
    /// Has a chunk list all that these tokens left behind? Of a block that is not finished only what each token has by itself.
    fn right(chunks: &[Rc<Chunk<Plain>>], tokens: &[Read]) -> bool {
        let sums = sums(tokens);
        (0..tokens.len()).all(|t| {
            let (chunk, mut at) = (&chunks[t / CHUNK], 0);
            ROWS.iter().enumerate().all(|(r, row)| {
                let start = at + t % CHUNK * row;
                at += CHUNK * row;
                r == 2 && t >= tokens.len() / POOL * POOL || (0..*row).all(|b| chunk.store.0[start + b].get() == byte(&sums, r, t, b))
            })
        })
    }

    /// Conversations that go on, go back and part at random, with the engine writing finished blocks in between. Returns how
    /// often it came back to a snapshot, and how many were dropped.
    fn play(seed: u64, room: usize, steps: usize) -> (usize, usize) {
        let chunk = ROWS.iter().sum::<usize>() * CHUNK;
        // 1: only for a conversation of one chunk and its snapshots, and none for another chunk beside them
        let (limit, longest) = if room == 1 { (chunk + 2 * STATE, CHUNK) } else { (room * chunk + 3 * STATE, (room - 1) * CHUNK) };
        let got = Rc::new(Cell::new(0));
        let all = got.clone();
        let mut shelf = Shelf::new(limit, Box::new(move |n| {
            all.set(all.get() + 1);
            // whatever was there before
            Ok(Plain(vec![Cell::new(0xAA); n]))
        }), Box::new(|| Ok(())));
        shelf.rows = ROWS.to_vec();
        let mut x = seed;
        let mut some = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        let (mut now, mut old): (Vec<Read>, Vec<Vec<Read>>) = (vec![], vec![]);
        let (mut back, mut saved) = (0, 0);
        for time in 0..steps {
            // read again from where it came back to
            let mut again = vec![];
            if some(3) == 0 && !old.is_empty() {
                // to another conversation, up to some place, as `resume` does
                let to = tokens(&old[some(old.len())]);
                let to = &to[..to.len() - some(to.len().min(60))];
                let before = std::mem::take(&mut now);
                if let Some(i) = shelf.best(to) {
                    let s = &shelf.snapshots[i];
                    now = old.iter().rev().find(|o| o.len() == s.len && s.fits(&tokens(o))).expect("a snapshot of nothing").clone();
                    let still = shelf.still(i, common(&tokens(&before), to));
                    assert!(before[..still] == now[..still], "seed {seed}: the GPU has rows of another time");
                    shelf.go_on(i);
                    assert!(right(&shelf.live, &now), "seed {seed}: what comes back is not what was there");
                    back += 1;
                } else {
                    shelf.forget();
                }
                if some(2) == 0 {
                    again = to[now.len()..].to_vec();
                }
            }
            for part in again.chunks(700) {
                now.extend(part.iter().map(|t| (*t, time)));
                // without old ones in RAM, nobody writes before a snapshot
                assert!(some(2) == 0 || write(&mut shelf, &now[..now.len() / POOL * POOL]), "seed {seed}: no room for the conversation itself");
            }
            for _ in 0..some(4) {
                if now.is_empty() {
                    now.push((100 + some(4), time));
                }
                // few different tokens, so that ways part and meet again
                let n = [some(9), some(300), some(1500)][some(3)];
                if now.len() + n > longest {
                    break;
                }
                now.extend((0..n).map(|_| (some(40) / 39, time)));
                assert!(some(2) == 0 || write(&mut shelf, &now[..now.len() / POOL * POOL]), "seed {seed}: no room for the conversation itself");
            }
            // some are left before anybody takes a snapshot
            if !now.is_empty() && some(4) > 0 && !shelf.has(&tokens(&now), some(2) == 0, some(2) == 0) && write(&mut shelf, &now) {
                let before = shelf.snapshots.len();
                shelf.pass_by(&tokens(&now));
                saved -= before - shelf.snapshots.len();
                if let Some(state) = shelf.store(STATE).unwrap() {
                    shelf.keep(now.len(), state, 0, some(2) == 0, some(3) == 0);
                    old.push(now.clone());
                    saved += 1;
                }
            }
            // each snapshot is still what it was, and no memory is lost or counted twice
            for s in &shelf.snapshots {
                let read = old.iter().rev().find(|o| o.len() == s.len && s.fits(&tokens(o))).expect("a snapshot of nothing");
                assert!(right(&s.chunks, read), "seed {seed}: a snapshot has changed");
            }
            let mut chunks: Vec<_> = shelf.snapshots.iter().flat_map(|s| &s.chunks).chain(&shelf.live).map(|c| (Rc::as_ptr(c), c.store.size())).collect();
            chunks.sort_unstable();
            chunks.dedup();
            let states: usize = shelf.snapshots.iter().map(|s| s.state.size()).sum();
            let free: usize = shelf.free.iter().map(Memory::size).sum();
            assert_eq!(shelf.taken, chunks.iter().map(|c| c.1).sum::<usize>() + states + free, "seed {seed}");
            assert!(shelf.taken <= limit, "seed {seed}");
        }
        (back, saved - shelf.snapshots.len())
    }

    #[test]
    fn answers_that_take_turns_do_not_fill_the_shelf() {
        let mut shelf = Shelf::new(1 << 30, Box::new(|n| Ok(Plain(vec![Cell::new(0xAA); n]))), Box::new(|| Ok(())));
        shelf.rows = ROWS.to_vec();
        let mut texts = [1, 2].map(|name| vec![(name, 0); 3000]);
        let mut sizes = vec![];
        for turn in 0..40 {
            let text = &mut texts[turn % 2];
            match shelf.best(&tokens(text)) {
                Some(i) => {
                    assert_eq!(shelf.snapshots[i].len, text.len(), "not all of it came back");
                    shelf.go_on(i);
                    assert!(right(&shelf.live, text));
                }
                None => shelf.forget(),
            }
            // the prompt's own snapshot stays, those of the turns make way
            for (n, pause) in if turn < 2 { vec![(0, false), (2, true)] } else { vec![(2, true)] } {
                text.extend((0..n).map(|_| (7, turn)));
                assert!(write(&mut shelf, text));
                shelf.pass_by(&tokens(text));
                let state = shelf.store(STATE).unwrap().unwrap();
                shelf.keep(text.len(), state, 0, false, pause);
            }
            sizes.push((shelf.snapshots.len(), shelf.taken));
        }
        assert_eq!(sizes[39].0, 4);
        assert_eq!(sizes[39], sizes[3], "{sizes:?}");
    }

    #[test]
    fn conversations_part_and_come_back() {
        let sums = [1, 2, 3, 5, 12].map(|room| (1..=80).map(|seed| play(seed * 7919, room, 60)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1)));
        println!("came back and dropped, with little to much room: {sums:?}");
        assert!(sums.iter().all(|s| s.0 > 50 && s.1 > 50), "too little happened: {sums:?}");
    }
}
