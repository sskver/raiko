//! Conversations that can go on without being read again. Keys and values are rows that stay as they are: going back is
//! forgetting the last ones. Recurrent states only go forward, so they have to be saved: a snapshot has all that cannot
//! be cut to length, about 80 MB, and shares the keys and values, 21 KB a token, with others in chunks.
//!
//! The GPU holds one conversation, the last. Its rows are saved when a snapshot needs them.

use std::cell::RefCell;
use std::rc::Rc;

use anyhow::{Context, Result, ensure};

use crate::engine::{Engine, fit};
use crate::gpu::{Buffer, Gpu, Place, Store};
use crate::read;
use crate::shape::POOL;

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

/// Bytes of a chunk.
fn chunk_size(e: &Engine) -> usize {
    e.token_rows().iter().map(|r| r.1 * CHUNK).sum()
}

/// Copies what the first `n` tokens have in each buffer of a chunk. `rows`: bytes for a token in each.
fn copy_rows(from: &[u8], to: &mut [u8], rows: &[usize], n: usize) {
    let mut at = 0;
    for row in rows {
        to[at..at + n * row].copy_from_slice(&from[at..at + n * row]);
        at += CHUNK * row;
    }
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
    pub fn save(&mut self, e: &Engine, minor: bool) -> Result<()> {
        let len = e.tokens.len();
        ensure!(!e.broken, "there is nothing to save after a failed pass");
        self.clock += 1;
        if let Some(s) = self.snapshots.iter_mut().find(|s| s.len == len && s.fits(&e.tokens)) {
            s.used = self.clock;
            s.minor &= minor;
            return Ok(());
        }
        let parts = e.state(len, e.logged);
        let state_size = parts.iter().map(|p| p.bytes).sum();
        if len.div_ceil(CHUNK) * chunk_size(e) + state_size > self.limit {
            // it would push out all others and still not fit
            return Ok(());
        }
        if !self.save_rows(e)? {
            return Ok(());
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

    /// Saves the keys and values of the conversation on the GPU as far as they are not saved yet. Says no if there is no
    /// room for them.
    ///
    /// In a chunk the rows of a buffer are all together, CHUNK of them, and the buffers come in the order of `token_rows`.
    fn save_rows(&mut self, e: &Engine) -> Result<bool> {
        let (rows, size) = (e.token_rows(), chunk_size(e));
        for (i, want) in e.tokens.chunks(CHUNK).enumerate() {
            let mut known = self.live.get(i).map_or(0, |c| common(&c.tokens.borrow(), want));
            if known == want.len() {
                continue;
            }
            // a chunk that goes on in another way belongs to another conversation, and so do those after it
            let goes_on = self.live.get(i).is_some_and(|c| c.tokens.borrow().len() == known);
            if !goes_on {
                let mut old = self.live.split_off(i);
                let first = (!old.is_empty()).then(|| old.remove(0));
                self.release(old);
                // rows of blocks that were finished before the ways part. The last one's may be the other conversation's
                let Some((chunk, same)) = self.part(first, known / POOL * POOL, &rows, size)? else {
                    return Ok(false);
                };
                self.live.push(chunk);
                known = same;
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
        Ok(true)
    }

    /// A chunk with the first `same` tokens of `old` that nobody else uses, and how many of them it really has. None if there
    /// is no room for it.
    fn part(&mut self, old: Option<Rc<Chunk>>, same: usize, rows: &[(&Buffer, usize, usize)], size: usize) -> Result<Option<(Rc<Chunk>, usize)>> {
        let (old, useless) = if same > 0 { (old, None) } else { (None, old) };
        self.release(useless.into_iter().collect());
        // with nobody else there, it is enough to forget the rest
        let alone = |c: &Rc<Chunk>| Rc::strong_count(c) == 1;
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
                if let (Some(from), Some(to)) = (old.store.address(), store.address()) {
                    // copies into the old one, and out of what the new one was before, have to be done
                    self.gpu.sync()?;
                    let rows: Vec<usize> = rows.iter().map(|r| r.1).collect();
                    // SAFETY: two stores of at least `size` bytes that live on, and nobody else touches them now
                    let (from, to) = unsafe { (std::slice::from_raw_parts(from as *const u8, size), std::slice::from_raw_parts_mut(to as *mut u8, size)) };
                    copy_rows(from, to, &rows, same);
                    tokens.extend_from_slice(&old.tokens.borrow()[..same]);
                }
                self.release(vec![old]);
                let same = tokens.len();
                Ok(Some((Rc::new(Chunk { tokens: tokens.into(), store }), same)))
            }
            (None, Some(store)) => Ok(Some((Rc::new(Chunk { tokens: vec![].into(), store }), 0))),
            (old, None) => {
                self.release(old.into_iter().collect());
                Ok(None)
            }
        }
    }

    /// Gets memory before anybody waits for it, for a conversation of so many tokens and the snapshots that reading it takes.
    pub fn prepare(&mut self, e: &Engine, tokens: usize) -> Result<()> {
        let state = e.state(0, 0).iter().map(|p| p.bytes).sum();
        // what reading leaves on its way, at the end of the prompt, and of the answer
        let (chunks, states) = (tokens.div_ceil(CHUNK), tokens / FAR + 2);
        for bytes in std::iter::repeat_n(chunk_size(e), chunks).chain(std::iter::repeat_n(state, states)) {
            if self.taken + bytes > self.limit {
                break;
            }
            self.free.push(self.gpu.store(self.place, bytes)?);
            self.taken += bytes;
        }
        Ok(())
    }

    /// Gets the GPU to where the most of `prompt` is behind it, and says how much that is. At least a token is left.
    pub fn resume(&mut self, e: &mut Engine, prompt: &[usize]) -> Result<usize> {
        let before = &prompt[..prompt.len() - 1];
        // rows of tokens that were there before a failed pass are still good
        let same = common(&e.tokens, before);
        let best = (0..self.snapshots.len()).filter(|&i| self.snapshots[i].fits(before)).max_by_key(|&i| self.snapshots[i].len);
        let found = best.map_or(0, |i| self.snapshots[i].len);
        // the GPU may be there already
        if !e.broken && same == e.tokens.len() && same >= found {
            return Ok(same);
        }
        let Some(best) = best else {
            e.reset()?;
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
        for p in e.state(s.len, s.logged) {
            s.state.load(at, p.buffer, p.at, p.bytes)?;
            at += p.bytes;
        }
        let (len, logged, chunks) = (s.len, s.logged, s.chunks.clone());
        e.go_to(&prompt[..len], logged);
        // the chunks it shares may know more tokens than it, of a conversation that went on: `save` finds that out
        let old = std::mem::replace(&mut self.live, chunks);
        self.release(old);
        Ok(len)
    }
}

/// The shortest way between two snapshots that is worth one.
const NEAR: usize = 32;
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
    while at < prompt.len() {
        if !go_on(known) {
            if let Some(cache) = cache.filter(|_| at > last) {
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
}
