//! Conversations that can go on without being read again. Keys and values are rows that stay as they are: going back is
//! forgetting the last ones. Recurrent states only go forward, so they have to be saved: a snapshot has all that cannot
//! be cut to length, about 80 MB, and shares the keys and values, 21 KB a token, with others in chunks.
//!
//! The GPU holds one conversation, the last. Its rows are saved when a snapshot needs them.

use std::cell::RefCell;
use std::rc::Rc;

use anyhow::{Result, ensure};

use crate::draft::Drafter;
use crate::engine::{Engine, Part};
use crate::gpu::{Gpu, Place, Store};
use crate::read;
use crate::shape::MAXT;

/// Tokens of a chunk.
const CHUNK: usize = 1024;

/// Keys, values and index of up to CHUNK tokens. More may be added later, so a snapshot can end inside of one.
struct Chunk {
    tokens: RefCell<Vec<usize>>,
    store: Store,
}

struct Snapshot {
    /// tokens before it
    len: usize,
    chunks: Vec<Rc<Chunk>>,
    state: Store,
    logged: usize,
    /// taken on the way through a prompt, where nobody may ever come back to
    minor: bool,
    used: u64,
}

pub struct Cache {
    gpu: Gpu,
    place: Place,
    /// bytes it may take, and those it has
    limit: usize,
    pub taken: usize,
    snapshots: Vec<Snapshot>,
    /// what was dropped, to be used again: pinning memory takes longer than filling it
    free: Vec<Store>,
    /// chunks of the conversation on the GPU, as far as they were saved
    live: Vec<Rc<Chunk>>,
    clock: u64,
}

fn common(a: &[usize], b: &[usize]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

impl Snapshot {
    /// Are the tokens before it the first ones of `prompt`?
    fn fits(&self, prompt: &[usize]) -> bool {
        self.len <= prompt.len()
            && prompt[..self.len].chunks(CHUNK).zip(&self.chunks).all(|(want, chunk)| chunk.tokens.borrow().starts_with(want))
    }
}

impl Cache {
    pub fn new(gpu: &Gpu, place: Place, limit: usize) -> Self {
        Self { gpu: gpu.clone(), place, limit, taken: 0, snapshots: vec![], free: vec![], live: vec![], clock: 0 }
    }

    pub fn snapshots(&self) -> usize {
        self.snapshots.len()
    }

    /// Memory for something new, whatever has to be dropped for it. None if that is not enough.
    fn store(&mut self, bytes: usize) -> Result<Option<Store>> {
        loop {
            // with states of slightly different sizes, a little may stay unused
            if let Some(i) = self.free.iter().position(|s| (bytes..=bytes + bytes / 8).contains(&s.bytes)) {
                return Ok(Some(self.free.swap_remove(i)));
            }
            if self.taken + bytes <= self.limit {
                self.taken += bytes;
                return self.gpu.store(self.place, bytes).map(Some);
            }
            if let Some(s) = self.free.pop() {
                self.taken -= s.bytes;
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
    fn release(&mut self, chunks: Vec<Rc<Chunk>>) {
        self.free.extend(chunks.into_iter().filter_map(Rc::into_inner).map(|c| c.store));
    }

    /// Takes a snapshot of the conversation on the GPU. Does nothing if there is no room for it.
    pub fn save(&mut self, e: &Engine, d: Option<&Drafter>, minor: bool) -> Result<()> {
        let len = e.tokens.len();
        ensure!(!e.broken, "there is nothing to save after a failed pass");
        self.clock += 1;
        if let Some(s) = self.snapshots.iter_mut().find(|s| s.len == len && s.fits(&e.tokens)) {
            s.used = self.clock;
            s.minor &= minor;
            return Ok(());
        }
        let rows = e.token_rows();
        let size: usize = rows.iter().map(|r| r.1 * CHUNK).sum();
        let parts = parts(e, d, len, e.logged);
        let state_size = parts.iter().map(|p| p.bytes).sum();
        if len.div_ceil(CHUNK) * size + state_size > self.limit {
            // it would push out all others and still not fit
            return Ok(());
        }
        for (i, want) in e.tokens.chunks(CHUNK).enumerate() {
            let mut known = self.live.get(i).map_or(0, |c| common(&c.tokens.borrow(), want));
            if known == want.len() {
                continue;
            }
            // a chunk that goes on in another way belongs to another conversation, and so do those after it
            let goes_on = self.live.get(i).is_some_and(|c| c.tokens.borrow().len() == known);
            if !goes_on {
                let old = self.live.split_off(i);
                self.release(old);
                let Some(store) = self.store(size)? else {
                    return Ok(());
                };
                self.live.push(Rc::new(Chunk { tokens: vec![].into(), store }));
                known = 0;
            }
            let chunk = &self.live[i];
            let mut at = 0;
            for (buffer, row, shared) in &rows {
                // a row for several tokens may not have been finished the last time
                let first = known / shared * shared;
                let n = want.len().next_multiple_of(*shared) - first;
                chunk.store.save(at + first * row, buffer, (i * CHUNK + first) * row, n * row)?;
                at += CHUNK * row;
            }
            *chunk.tokens.borrow_mut() = want.to_vec();
        }
        let Some(state) = self.store(state_size)? else {
            return Ok(());
        };
        let mut at = 0;
        for p in &parts {
            state.save(at, p.buffer, p.at, p.bytes)?;
            at += p.bytes;
        }
        let chunks = self.live[..len.div_ceil(CHUNK)].to_vec();
        self.snapshots.push(Snapshot { len, chunks, state, logged: e.logged, minor, used: self.clock });
        Ok(())
    }

    /// Gets the GPU to where the most of `prompt` is behind it, and says how much that is. At least a token is left.
    pub fn resume(&mut self, e: &mut Engine, mut d: Option<&mut Drafter>, prompt: &[usize]) -> Result<usize> {
        let before = &prompt[..prompt.len() - 1];
        // rows of tokens that were there before a failed pass are still good
        let same = common(&e.tokens, before);
        let best = (0..self.snapshots.len()).filter(|&i| self.snapshots[i].fits(before)).max_by_key(|&i| self.snapshots[i].len);
        let found = best.map_or(0, |i| self.snapshots[i].len);
        // the GPU may be there already
        if !e.broken && same == e.tokens.len() && same >= found && d.as_ref().is_none_or(|d| d.len() == same) {
            return Ok(same);
        }
        let Some(best) = best else {
            e.reset()?;
            if let Some(d) = d {
                d.reset();
            }
            return Ok(0);
        };
        self.clock += 1;
        let s = &mut self.snapshots[best];
        s.used = self.clock;
        s.minor = false;
        // rows that the GPU still has
        let same = same.min(s.len) / 4 * 4;
        for (i, chunk) in s.chunks.iter().enumerate().skip(same / CHUNK) {
            let first = same.saturating_sub(i * CHUNK);
            let last = (s.len - i * CHUNK).min(CHUNK).next_multiple_of(4);
            let mut at = 0;
            for (buffer, row, _) in e.token_rows() {
                chunk.store.load(at + first * row, buffer, (i * CHUNK + first) * row, (last - first) * row)?;
                at += CHUNK * row;
            }
        }
        let mut at = 0;
        for p in parts(e, d.as_deref(), s.len, s.logged) {
            s.state.load(at, p.buffer, p.at, p.bytes)?;
            at += p.bytes;
        }
        let (len, logged, chunks) = (s.len, s.logged, s.chunks.clone());
        e.go_to(&prompt[..len], logged);
        if let Some(d) = &mut d {
            d.go_to(len);
        }
        // the chunks it shares may know more tokens than it, of a conversation that went on: `save` finds that out
        let old = std::mem::replace(&mut self.live, chunks);
        self.release(old);
        Ok(len)
    }
}

/// The shortest way between two snapshots that is worth one.
const NEAR: usize = 32;
/// Tokens between two on the way through a long prompt. Each costs about 100 ms, half of it for the drafter's window.
const FAR: usize = 15000;

/// Reads what the GPU does not know yet of a prompt, and leaves the logits after it on the GPU. Says how many tokens it
/// knew. `marks`: places where other prompts may part from this one, in order; snapshots are taken there, or a few
/// tokens before, where a long pass can end. `slow`: in short passes, as text is written.
pub fn read_prompt(
    e: &mut Engine, mut d: Option<&mut Drafter>, mut cache: Option<&mut Cache>, prompt: &[usize], marks: &[usize], slow: bool,
) -> Result<usize> {
    let known = match &mut cache {
        Some(cache) => cache.resume(e, d.as_deref_mut(), prompt)?,
        None => {
            e.reset()?;
            if let Some(d) = &mut d {
                d.reset();
            }
            0
        }
    };
    let (mut at, mut last) = (known, known);
    while at < prompt.len() {
        let mark = marks.iter().copied().find(|m| cache.is_some() && *m > last + NEAR && *m >= at && *m < prompt.len());
        let left = mark.unwrap_or(prompt.len()) - at;
        let n = if slow { 0 } else { read::pass(left, e.long.1.most) };
        let taken = if n > 0 { n } else { left.min(MAXT) };
        let there = mark.is_some() && left - taken < if n > 0 { NEAR } else { 1 };
        let save = cache.is_some() && (there || n > 0 && at + n - last > FAR);
        let tokens = &prompt[at..at + taken];
        if n > 0 { e.read(tokens, None)? } else { e.forward(tokens, 1, None, None)? }
        at += taken;
        if let Some(d) = &mut d {
            // a snapshot wants the drafter to know all of its window
            if n > 0 { d.context_long(e, n, if save { 0 } else { prompt.len() - at })? } else { d.context(e, taken)? }
        }
        if let Some(cache) = cache.as_deref_mut().filter(|_| save) {
            cache.save(e, d.as_deref(), !there)?;
            last = at;
        }
    }
    Ok(known)
}

/// All of a state, in the order it is saved.
fn parts<'a>(e: &'a Engine, d: Option<&'a Drafter>, len: usize, logged: usize) -> Vec<Part<'a>> {
    let mut parts = e.state(len, logged);
    parts.extend(d.into_iter().flat_map(|d| d.state()));
    parts
}
