//! Two conversations on the card, so that going from one to the other copies next to nothing.
//!
//! One alone has all the memory for keys and values. When a second one joins, each layer's slots are cut: the first
//! conversation keeps the front where it is, the second gets the back, and between them is room for its states and its index.
//! While there are two, neither may outgrow its part, so nobody needs old keys and values from RAM. Whoever wants more
//! gets the card for itself again, see `Cache::resume`.

use anyhow::{Context, Result, bail, ensure};

use crate::engine::far::EACH;
use crate::engine::gpu::Buffer;
use crate::engine::{Conversation, Engine, Memory, Notes};
use crate::shape::{D, IXD, POOL, RING};

/// Where a piece of memory may start.
const ALIGN: usize = 256;

/// Tokens for which a conversation of `h` blocks has room: the last token of an odd pass also has the cells of the next block read.
fn room(h: usize) -> usize {
    (h - 1) * POOL
}

/// Finds a place in the `free` ranges (start, bytes) for each piece, the largest first. None if they do not fit.
fn cut(pieces: &[usize], free: &[(usize, usize)]) -> Option<Vec<usize>> {
    let mut free: Vec<_> = free.iter().map(|(at, bytes)| (at.next_multiple_of(ALIGN), at + bytes)).collect();
    let mut order: Vec<usize> = (0..pieces.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(pieces[i]));
    let mut out = vec![0; pieces.len()];
    for i in order {
        let (at, _) = free.iter_mut().find(|(at, end)| at + pieces[i] <= *end)?;
        out[i] = *at;
        *at = (*at + pieces[i]).next_multiple_of(ALIGN);
    }
    Some(out)
}

impl Engine<'_> {
    /// Tokens that the conversation has room for now.
    pub fn most(&self) -> usize {
        if self.other.is_some() { self.half } else { self.context }
    }

    /// Bytes of what a second conversation of up to `blocks` blocks needs beside keys and values, in the order of `split`.
    fn pieces(&self, blocks: usize) -> Vec<usize> {
        let mut out = vec![];
        for m in &self.c.memory {
            match m {
                Memory::Recurrent { history, state, log } => out.extend([history.bytes, state.bytes, log.bytes]),
                Memory::Attention { raw, .. } => out.extend([raw.bytes, blocks * IXD * 2]),
            }
        }
        out.extend(self.c.notes.iter().flat_map(|n| &n.rings).map(|r| r.bytes));
        out
    }
    /// The most blocks that two conversations can have each, and where the second one's pieces are then.
    fn halves(&self) -> Option<(usize, Vec<usize>)> {
        let (layers, block) = (self.attentions().len(), POOL * self.kv_row());
        let [slots, ring] = self.laid;
        (1..=slots / 2 / EACH).rev().find_map(|n| {
            let h = n * EACH;
            let side = |from: usize| {
                let gaps = (0..layers).map(move |l| (from + (l * slots + h) * block, (slots - 2 * h) * block));
                gaps.chain([(from + layers * slots * block, layers * ring * block)])
            };
            let free: Vec<_> = side(0).chain(side(layers * (slots + ring) * block)).collect();
            cut(&self.pieces(h), &free).map(|at| (h, at))
        })
    }

    /// Tokens that each of two conversations would have room for.
    pub fn beside(&self) -> Option<usize> {
        self.halves().map(|h| room(h.0))
    }

    /// Puts the conversation aside and begins an empty one of up to `most` tokens beside it. Says no if there is no room for both.
    pub fn split(&mut self, most: usize) -> Result<bool> {
        ensure!(self.other.is_none() && !self.c.broken, "no conversation to put aside");
        let Some((h, at)) = self.halves() else { return Ok(false) };
        if self.c.tokens.len().max(most) > room(h) || self.c.far.as_ref().is_some_and(|f| f.full()) {
            return Ok(false);
        }
        let mut at = at.into_iter().zip(self.pieces(h));
        let mut piece = || at.next().map(|(at, bytes)| Buffer::part(&self.kv, at, bytes)).context("a piece of memory");
        let (block, slots, half) = (POOL * self.kv_row(), self.laid[0], self.kv.bytes / 2);
        let (mut memory, mut a) = (vec![], 0);
        for m in &self.c.memory {
            memory.push(match m {
                Memory::Recurrent { .. } => Memory::Recurrent { history: piece()?, state: piece()?, log: piece()? },
                Memory::Attention { .. } => {
                    let from = ((a + 1) * slots - h) * block;
                    a += 1;
                    let [k, v] = [from, half + from].map(|at| Buffer::part(&self.kv, at, h * block));
                    Memory::Attention { k, v, raw: piece()?, pooled: piece()? }
                }
            });
        }
        let notes = match &self.c.notes {
            Some(n) => {
                let rings = n.rings.iter().map(|_| piece()).collect::<Result<Vec<_>>>()?;
                let layer_bytes = n.lists[0].bytes;
                // small, and in a pass for both each needs its own
                let lists_all = std::rc::Rc::new(self.gpu.alloc(n.lists_all.bytes)?);
                let lists = (0..n.lists.len()).map(|i| Buffer::part(&lists_all, i * layer_bytes, layer_bytes)).collect();
                Some(Notes { rings: rings.try_into().ok().context("the notes' rings")?, lists_all, lists, cap: n.cap, scored: 0.into(), scored_keep: 0.into() })
            }
            None => None,
        };
        let prev_lists = self.c.prev_lists.iter().map(|b| self.gpu.zeros(b.bytes)).collect::<Result<Vec<_>>>()?;
        let new = Conversation { memory, tokens: vec![], broken: false, notes, far: None, prev_lists, prev_scored: 0.into(), prev_keep: 0.into(), kept: 0, logged: 0, back: true, open: false };
        self.wipe(&new)?;
        self.exchange_words()?;
        self.aside = self.c.far.take();
        self.half = room(h);
        self.other = Some(std::mem::replace(&mut self.c, new));
        self.clear()?;
        Ok(true)
    }

    /// Zeros where the second conversation has its pieces. The last token of an odd long pass has no partner, and the cell of that one is
    /// read all the same and counts 0 times: old keys and values do no harm there, but the bits of a state may be no number.
    fn wipe(&self, second: &Conversation) -> Result<()> {
        let mut pieces: Vec<&Buffer> = second.notes.iter().flat_map(|n| &n.rings).collect();
        for m in &second.memory {
            match m {
                Memory::Recurrent { history, state, log } => pieces.extend([history, state, log]),
                Memory::Attention { raw, pooled, .. } => pieces.extend([raw, pooled]),
            }
        }
        if self.rough {
            pieces.iter().try_for_each(|b| b.fill(0xff))?;
        }
        pieces.iter().try_for_each(|b| b.clear())
    }

    /// Goes on with the other conversation.
    pub fn swap(&mut self) -> Result<()> {
        ensure!(self.other.is_some(), "there is no other conversation");
        self.exchange_words()?;
        if let Some(other) = &mut self.other {
            std::mem::swap(&mut self.c, other);
        }
        self.placed = 0;
        Ok(())
    }
    /// Each conversation has its own ring of the n-gram layer's last inputs.
    fn exchange_words(&mut self) -> Result<()> {
        if self.second.is_none() {
            self.second = Some(self.gpu.zeros(RING * D * 4)?);
        }
        self.second.iter_mut().for_each(|s| std::mem::swap(s, &mut self.words));
        Ok(())
    }

    /// Forgets the other conversation: this one has the whole card again.
    pub fn join(&mut self) -> Result<()> {
        let Some(mut front) = self.other.take() else { return Ok(()) };
        self.joined[self.c.back as usize] += 1;
        if self.c.back {
            let rows = self.c.tokens.len().next_multiple_of(POOL);
            for (to, from) in front.memory.iter().zip(&self.c.memory) {
                match (to, from) {
                    (Memory::Recurrent { history, state, log }, Memory::Recurrent { history: h, state: s, log: l }) => {
                        [(history, h), (state, s), (log, l)].iter().try_for_each(|(to, from)| to.copy(0, from, from.bytes))?;
                    }
                    (Memory::Attention { k, v, raw, pooled }, Memory::Attention { k: k2, v: v2, raw: r, pooled: p }) => {
                        raw.copy(0, r, r.bytes)?;
                        if rows > 0 {
                            pooled.copy(0, p, rows / POOL * IXD * 2)?;
                            k.copy(0, k2, rows * self.kv_row())?;
                            v.copy(0, v2, rows * self.kv_row())?;
                        }
                    }
                    _ => bail!("layers of another kind"),
                }
            }
            if let (Some(to), Some(from)) = (&front.notes, &self.c.notes) {
                to.rings.iter().zip(&from.rings).try_for_each(|(to, from)| to.copy(0, from, from.bytes))?;
            }
            std::mem::swap(&mut front.memory, &mut self.c.memory);
            std::mem::swap(&mut front.notes, &mut self.c.notes);
            self.c.back = false;
        }
        // whichever way, this is the one from the back now
        self.wipe(&front)?;
        self.c.notes.iter().for_each(Notes::forget_scores);
        self.c.prev_scored.set(0);
        // all blocks are at their own numbers, and the next pass sees to it that the finished ones are in RAM
        self.c.far = self.aside.take();
        self.c.far.as_mut().map_or(Ok(()), |f| f.reset())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_do_not_touch() {
        let (pieces, free) = ([100, 5000, 300, 256, 0], [(10, 700), (1000, 6000)]);
        let at = cut(&pieces, &free).unwrap();
        let mut ranges: Vec<_> = at.iter().zip(pieces).filter(|p| p.1 > 0).map(|(a, n)| (*a, a + n)).collect();
        ranges.sort_unstable();
        assert!(ranges.windows(2).all(|w| w[0].1 <= w[1].0), "{ranges:?}");
        assert!(ranges.iter().all(|r| r.0 % ALIGN == 0 && free.iter().any(|f| f.0 <= r.0 && r.1 <= f.0 + f.1)), "{ranges:?}");
        assert!(cut(&[5000, 5000], &free).is_none());
    }
}
