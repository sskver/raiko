//! One pass with tokens of both conversations on the card (beside.rs). Matrices, hyper-connections, experts and the head know nothing of
//! conversations: they take rows, the first conversation's and then the other's. What belongs to one is launched for each, on its own rows.

use anyhow::{Context, Result, bail, ensure};

use crate::engine::gpu::Buffer;
use crate::model::KEEP;
use crate::model::dspine::READS;
use crate::engine::{ATTENTION_ROWS, Conversation, Dense, Engine, Memory, Mixer, NGRAM, RECURRENT_ROWS, Spot, attention, fit, pointers};
use crate::shape::*;

/// The rows of a pass that belong to one conversation: whose, the first, and how many.
struct Share<'a> {
    of: &'a Conversation,
    words: &'a Buffer,
    first: usize,
    t: usize,
}

impl Engine<'_> {
    /// Do both conversations only have text? Images have places of their own, and there is one table of places.
    pub fn plain(&self) -> bool {
        let text = |c: &Conversation| c.tokens.iter().all(|t| *t < VOCAB);
        self.other.as_ref().is_some_and(|o| text(o) && text(&self.c))
    }

    /// Are the two conversations on the card those of these prompts, up to their last token?
    pub fn holds(&self, a: &[usize], b: &[usize]) -> bool {
        let Some(other) = &self.other else { return false };
        let at = |c: &Conversation, p: &[usize]| !c.broken && p.len() == c.tokens.len() + 1 && p.starts_with(&c.tokens);
        at(&self.c, a) && at(other, b) || at(&self.c, b) && at(other, a)
    }

    /// `swap` between two conversations that only have text: nobody has to look at their places.
    pub fn swap_text(&mut self) -> Result<()> {
        self.swap()?;
        self.placed = self.c.tokens.len().min(self.straight);
        Ok(())
    }

    /// Takes 1 or more tokens of each conversation, `WIDE` together at the most, and leaves the logits after all of them on the GPU:
    /// first those of the one that `c` is, then the other's.
    pub fn forward_pair(&mut self, tokens: [&[usize]; 2]) -> Result<()> {
        let [ta, tb] = tokens.map(<[usize]>::len);
        let t = ta + tb;
        ensure!(ta > 0 && tb > 0 && fit(t) == t, "{ta} and {tb} tokens in one pass");
        ensure!(tokens.iter().all(|t| t.iter().all(|t| *t < VOCAB)), "images cannot share a pass");
        let other = self.other.as_ref().context("there is no other conversation")?;
        let ends = [self.c.tokens.len() + ta, other.tokens.len() + tb];
        ensure!(ends.iter().all(|n| *n <= self.half), "more than the {} tokens there is room for", self.half);
        ensure!(!self.c.broken && !other.broken, "the last pass failed: start over, or go back to a snapshot");
        // text is where it is counted, for both alike
        let most = ends[0].max(ends[1]);
        if self.straight < most {
            let straight = |(i, p): (usize, &[u32; 3])| *p == [i as u32; 3];
            ensure!(self.places.iter().enumerate().skip(self.straight).take(most - self.straight).all(straight), "an image has moved the places");
            self.straight = most;
        }
        self.placed = ends[0];

        let table = self.m.gguf.tensor("token_embd.weight")?;
        let (mut streams, mut words, mut row) = (vec![], vec![], vec![0.0; N]);
        for (c, new) in [&self.c, other].into_iter().zip(tokens) {
            let mut all = c.tokens[c.tokens.len().saturating_sub(NGRAM)..].to_vec();
            for &token in new {
                self.views.embed(self.m, table, token, &mut row);
                (0..HC).for_each(|_| streams.extend_from_slice(&row));
                all.push(token);
                words.extend(self.m.ngram(&all)?);
            }
        }
        self.c.broken = true;
        self.other.iter_mut().for_each(|o| o.broken = true);
        self.w.streams.write(0, &streams)?;
        self.w.words.write(0, &words)?;

        let (Some(other), Some(second)) = (&self.other, &self.second) else { bail!("there is no other conversation") };
        let shares = [Share { of: &self.c, words: &self.words, first: 0, t: ta }, Share { of: other, words: second, first: ta, t: tb }];
        let mut fresh = true;
        for (l, layer) in self.layers.iter().enumerate() {
            if l == self.m.ngram_layer {
                if fresh {
                    self.w.last.clear()?;
                    self.w.inject.clear()?;
                }
                self.ngram_pair(t, &shares)?;
                fresh = true;
            }
            let (Mixer::Recurrent { input, .. } | Mixer::Attention { input, .. }) = &layer.mixer;
            self.mix(t, &layer.mix[0], fresh, input.first_two())?;
            self.note_pair(l, false, &self.w.x, &shares)?;
            self.mixer_pair(t, l, &shares)?;
            self.note_pair(l, true, &self.w.iq, &shares)?;
            self.mix(t, &layer.mix[1], false, [&layer.router, &layer.shared_gate_up[0]])?;
            self.experts(t, layer)?;
            fresh = false;
        }
        self.mix(t, &self.head.0, fresh, self.head.1.each_ref())?;
        for s in &shares {
            s.of.notes.iter().try_for_each(|n| n.write(Spot::Hidden, s.of.tokens.len(), &self.w.x, s.first, s.t))?;
        }
        // SAFETY: both hold `t` rows
        unsafe { self.head([self.w.xq.ptr, self.w.xs.ptr], t)? };
        self.gpu.sync()?;
        ensure!(self.w.counter.read_f32(2)?[1].to_bits() == 0, "the blocks of a kernel gave up waiting for each other");
        for (c, new) in [Some(&mut self.c), self.other.as_mut()].into_iter().flatten().zip(tokens) {
            let chose = (c.tokens.len() + new.len()) / POOL > self.keep && self.keep <= KEEP;
            c.prev_scored.set(if chose { new.len() } else { 0 });
            c.prev_keep.set(self.keep);
            c.tokens.extend(new);
            (c.broken, c.kept, c.logged) = (false, new.len(), new.len());
        }
        Ok(())
    }

    /// Of the last pass, only the first tokens of each conversation stay.
    pub fn keep_pair(&mut self, [a, b]: [usize; 2]) -> Result<()> {
        self.keep(a);
        self.other.as_mut().context("there is no other conversation")?.keep(b);
        Ok(())
    }

    fn note_pair(&self, l: usize, query: bool, from: &Buffer, shares: &[Share]) -> Result<()> {
        for s in shares {
            let Some(notes) = &s.of.notes else { continue };
            Self::spots(l, query).try_for_each(|spot| notes.write(spot, s.of.tokens.len(), from, s.first, s.t))?;
        }
        Ok(())
    }

    fn ngram_pair(&self, t: usize, shares: &[Share]) -> Result<()> {
        let (s, n) = (&self.w, &self.ngram);
        // SAFETY: the parameters of dense.rs's `exact` and of ngram.rs, each from the first row of its conversation on
        unsafe {
            self.k.of(t).exact.launch(NGRAM_ROWS / 8, (256, 1), t * 256, &[n.input.ptr, s.words.ptr, s.rows.ptr, NGRAM_ROWS as u64])?;
            for h in shares {
                let at = |b: &Buffer, floats: usize| b.ptr + (h.first * floats * 4) as u64;
                let ([kn, qn, cn], pos) = (&n.norms, h.of.tokens.len() as u64);
                let args = [at(&s.streams, D), at(&s.last, N), at(&s.inject, HC), at(&s.rows, NGRAM_ROWS), kn.ptr, qn.ptr, cn.ptr, h.words.ptr, pos];
                self.k.ngram_gate.launch(h.t * HC, (1024, 1), 512, &args)?;
                self.k.ngram_conv.launch(h.t * 32, (256, 1), 0, &[at(&s.streams, D), h.words.ptr, n.conv.ptr, pos])?;
            }
        }
        Ok(())
    }

    fn mixer_pair(&self, t: usize, l: usize, shares: &[Share]) -> Result<()> {
        let (s, k) = (&self.w, &self.k.of(t));
        let input = |w: &Dense, rows: usize| {
            let kernel = match w { Dense::Eight(_) => &k.dense_2048, Dense::Six(_) => &k.six_2048 };
            let args = [&pointers(w.slice())[..], &[s.xq.ptr, s.xs.ptr, s.rows.ptr, rows as u64]].concat();
            // SAFETY: dense.rs's parameters
            unsafe { kernel.launch(480, (256, 1), t * N * 9 / 8, &args) }
        };
        let output = |w: &Dense| {
            let kernel = match w { Dense::Eight(_) => &k.dense_4096, Dense::Six(_) => &k.six_4096 };
            let args = [&pointers(w.slice())[..], &[s.y.ptr, s.ys.ptr, s.last.ptr, N as u64]].concat();
            // SAFETY: dense.rs's parameters
            unsafe { kernel.launch(if t > MAXT { 80 } else { 160 }, (256, 1), t * NVH * HS * 9 / 8, &args) }
        };
        match &self.layers[l].mixer {
            Mixer::Recurrent { input: i, output: o, rest: [gq, gs, conv, a, dt, norm] } => {
                input(i, RECURRENT_ROWS)?;
                for h in shares {
                    let Memory::Recurrent { history, state, log } = &h.of.memory[l] else { bail!("layer {l} has the memory of another kind") };
                    let at = |b: &Buffer, bytes: usize| b.ptr + (h.first * bytes) as u64;
                    let args = [
                        at(&s.rows, RECURRENT_ROWS * 4), at(&s.x, N * 4), gq.ptr, gs.ptr, conv.ptr, a.ptr, dt.ptr, norm.ptr, history.ptr, state.ptr,
                        at(&s.y, NVH * HS), at(&s.ys, NVH * HS / 8), log.ptr, s.parts.ptr, s.counter.ptr, h.of.logged as u64, 0, h.of.tokens.len() as u64,
                    ];
                    // SAFETY: recurrent.rs's parameters
                    unsafe { self.k.of(h.t).recurrent.launch(NVH * 2, (512, 1), h.t * (HS * 12 + 128), &args)? };
                }
                output(o)
            }
            Mixer::Attention { input: i, output: o, index, index_long: _, norms: [qn, kn, iqn, ikn] } => {
                input(i, ATTENTION_ROWS)?;
                // SAFETY: dense.rs's parameters
                unsafe { k.exact.launch(INDEX_ROWS / 8, (256, 1), t * 256, &[index.ptr, s.x.ptr, s.index.ptr, INDEX_ROWS as u64])? };
                for h in shares {
                    let Memory::Attention { k: keys, v: values, raw, pooled } = &h.of.memory[l] else { bail!("layer {l} has the memory of another kind") };
                    self.attend_share(l, h, [qn, kn, iqn, ikn], [keys, values, raw, pooled], self.home(attention(l)))?;
                }
                output(o)
            }
        }
    }

    /// Attention of one conversation's tokens, up to the input of the last matrix.
    fn attend_share(&self, l: usize, h: &Share, [qn, kn, iqn, ikn]: [&Buffer; 4], [keys, values, raw, pooled]: [&Buffer; 4], home: [u64; 3]) -> Result<()> {
        let (s, long, t, pos) = (&self.w, &self.long.1, h.t, h.of.tokens.len());
        let at = |b: &Buffer, bytes: usize| b.ptr + (h.first * bytes) as u64;
        let [rows, q, iq] = [at(&s.rows, ATTENTION_ROWS * 4), at(&s.q, NQH * HD * 4), at(&s.iq, IXH * IXD * 4)];
        let [shares, sums] = [at(&s.shares, NQH * SHARES * HD * 4), at(&s.sums, NQH * SHARES * 2 * 4)];
        let mut args = vec![
            rows, at(&s.index, INDEX_ROWS * 4), qn.ptr, kn.ptr, iqn.ptr, ikn.ptr, self.rope.ptr, q, keys.ptr, values.ptr, iq, raw.ptr, pooled.ptr, pos as u64,
        ];
        args.extend(home);
        let chooses = (pos + t) / POOL > self.keep;
        // as `mixer` does it: each conversation has its lists, and the drafter's are among them
        let notes = h.of.notes.as_ref().and_then(|n| READS.iter().position(|r| *r == l).map(|i| (n, &n.lists[i])));
        let save = notes.filter(|(n, _)| self.keep <= n.cap).map(|n| n.1);
        let list = save.unwrap_or(if self.keep <= KEEP { &h.of.prev_lists[attention(l)] } else { &long.list });
        let prepare = if chooses { (&self.k.index, IXH + 2) } else { (&self.k.prepare, NQH + NKV + IXH + 2) };
        // SAFETY: the parameters of attention.rs and choose.rs, each from the first row of this conversation on
        unsafe {
            prepare.0.launch(t * prepare.1, (256, 1), 32 + HD * 4, &args)?;
            if chooses {
                // `scores` only have to last until the list is there, and launches go in order
                self.score(t, pos, iq, pooled, false, None)?;
                self.choose_share(h, list, save.is_some())?;
                self.k.cells.launch(t * (NQH + NKV), (256, 1), 32 + HD * 4, &args)?;
            }
            let [own, ring, base] = home;
            let args = [q, keys.ptr, values.ptr, shares, sums, list.ptr, self.keep as u64, pos as u64, own, ring, base];
            self.k.attend.launch(t * NKV * SHARES, (256, 1), crate::engine::ATTEND_SHARED, &args)?;
            let args = [shares, sums, rows, at(&s.y, NQH * HD), at(&s.ys, NQH * HD / 8)];
            self.k.gather.launch(t * NQH, (256, 1), SHARES * 8, &args)?;
        }
        if let Some((n, _)) = notes {
            n.scored.set(if chooses && self.keep <= n.cap { t } else { 0 });
            n.scored_keep.set(self.keep);
        }
        Ok(())
    }

    /// `choose_beside` without the matrix: lists the blocks that one conversation's tokens look at. `save`: and their scores.
    fn choose_share(&self, h: &Share, list: &Buffer, save: bool) -> Result<()> {
        let (long, c, t, position) = (&self.long.1, h.of, h.t, h.of.tokens.len());
        let (parts, keep) = (self.choosers(t, position, self.keep), self.keep);
        let cap = (long.some.bytes / (t * 8)).min(8192);
        let scores = if save { list.ptr + (t * keep * 4) as u64 } else { 0 };
        let stride = (self.context / POOL) as u64;
        let [t64, keep64, parts64, cap64, pos] = [t, keep, parts, cap, position].map(|n| n as u64);
        // SAFETY: choose.rs's parameters
        unsafe {
            if parts > 1 && keep <= KEEP && cap >= keep * 4 {
                let known = c.prev_scored.get();
                let prev = if c.kept > 0 && c.kept <= known && c.prev_keep.get() == keep { list.ptr + ((c.kept - 1) * keep * 4) as u64 } else { 0 };
                let args = [long.scores.ptr, stride, prev, keep64, long.bounds.ptr, keep64, pos];
                self.k.choose_seed.launch(t, (256, 1), 1024 + 64 + 8 + 128 + 1024 * 8, &args)?;
                let args = [long.scores.ptr, stride, long.some.ptr, long.bounds.ptr, t64, keep64, pos, parts64, cap64];
                self.k.choose_filter.launch(t * parts, (256, 1), 1024 + 64 + 16, &args)?;
                let args = [long.scores.ptr, stride, long.some.ptr, long.bounds.ptr, list.ptr, scores, t64, keep64, pos, cap64];
                return self.k.choose_filter_final.launch(t, (256, 1), 1024 + 64 + 8 + keep.next_power_of_two() * 8, &args);
            }
            if !save && parts == 1 {
                return self.k.choose.launch(t, (256, 1), 1024 + 64 + 16, &[long.scores.ptr, stride, list.ptr, keep64, pos]);
            }
            self.k.choose_some.launch(t * parts, (256, 1), 1024 + 64 + 16, &[long.scores.ptr, stride, long.some.ptr, t64, keep64, pos, parts64])?;
            self.k.choose_final.launch(t, (256, 1), 1024 + 64 + 16, &[long.some.ptr, list.ptr, scores, t64, keep64, parts64])
        }
    }
}
