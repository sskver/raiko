//! Keys and values of long conversations: all finished blocks in pinned RAM, the newest in a ring on the card, and of the others those
//! that attention has wanted lately in slots. kernels/slots.rs finds and fetches them, without the CPU.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use anyhow::{Context, Result, ensure};

use crate::engine::cache::{Chunk, Shelf};
use crate::engine::gpu::{Buffer, Gpu, Kernel, Mark, Module, Side};
use crate::engine::kv_row;
use crate::engine::read::ATTEND;
use crate::shape::{IXD, POOL, WIDE};

/// Blocks whose rows lie together in RAM, as cache.rs has them: for each attention layer the keys, the values, the index.
pub const EACH: usize = 256;
/// So many finished blocks go to RAM at once: one copy each would be 20 calls for every 4 tokens.
const BATCH: usize = 64;
/// The ring needs room for the blocks on their way, the last 512 tokens for the drafter, and a pass with its undone drafts.
pub const LEAST_RING: usize = BATCH + 512 / POOL + 2 * WIDE;

/// What a layer has in its slots, see kernels/slots.rs.
struct Slots {
    table: Buffer,
    owner: Buffer,
    used: Buffer,
    state: Buffer,
}

/// Copying whole layers while others are computed. The slots of all layers are then room for some whole ones, a stage each.
struct Ahead {
    side: Side,
    /// passed once all before the pass is done, the copies to RAM too
    start: Mark,
    /// for each layer: once it is on its stage, and once nobody reads it any more
    ready: Vec<Mark>,
    free: Vec<Mark>,
}
/// How the pass that runs now gets its old blocks, if in whole layers: the first `blocks` are on the stages, all others in the rings.
struct Whole {
    blocks: usize,
    stages: usize,
    /// held only while it runs: the shelf wants its chunks for itself
    chunks: Vec<Rc<Chunk>>,
}

pub struct Far {
    gpu: Gpu,
    ahead: Ahead,
    whole: Option<Whole>,
    /// passes of so many tokens and more copy whole layers
    pub whole_from: usize,
    /// how many have
    pub wholes: usize,
    find: Kernel,
    find_pairs: Kernel,
    fetch: Kernel,
    keep: usize,
    slots: usize,
    ring: usize,
    /// bytes of the keys of a block, and of its values
    half: usize,
    layers: Vec<Slots>,
    missing: Buffer,
    late: Buffer,
    pub places: Buffer,
    /// has the finished blocks in RAM, and shares them with the cache
    shelf: Rc<RefCell<Shelf>>,
    /// where the conversation's chunks are, and the same for the kernels
    at: Vec<u64>,
    addresses: Buffer,
    /// blocks from the start that are in RAM, or will be before anything launched later runs. All others are in their `place`
    pub saved: usize,
    /// one more than the highest block ever written: undone drafts have overwritten what was in the ring before
    top: usize,
    launch: Cell<u32>,
}

impl Far {
    pub fn new(gpu: &Gpu, module: &Module, layers: usize, [context, keep, slots, ring]: [usize; 4], small: bool, shelf: Rc<RefCell<Shelf>>) -> Result<Self> {
        ensure!(ring >= LEAST_RING, "a ring of {ring} blocks, and {LEAST_RING} are the least");
        ensure!(slots >= 2 * keep, "{slots} slots, and two tokens may want {} blocks", 2 * keep);
        let blocks = context / POOL;
        let layer = || Ok(Slots { table: gpu.alloc(blocks * 4)?, owner: gpu.alloc(slots * 4)?, used: gpu.alloc(slots * 4)?, state: gpu.alloc(7 * 4)? });
        let mut far = Self {
            gpu: gpu.clone(),
            ahead: Ahead {
                side: gpu.side()?,
                start: gpu.new_mark()?,
                ready: (0..layers).map(|_| gpu.new_mark()).collect::<Result<_>>()?,
                free: (0..layers).map(|_| gpu.new_mark()).collect::<Result<_>>()?,
            },
            whole: None,
            whole_from: 4096,
            wholes: 0,
            find: module.kernel("slots_find")?,
            find_pairs: module.kernel("slots_find_pairs")?,
            fetch: module.kernel(if small { "phoenix_fetch_8" } else { "phoenix_fetch" })?,
            keep,
            slots,
            ring,
            half: POOL * kv_row(small),
            layers: (0..layers).map(|_| layer()).collect::<Result<_>>()?,
            missing: gpu.alloc(ATTEND * keep * 8)?,
            late: gpu.alloc(ATTEND * keep * 8)?,
            places: gpu.alloc(ATTEND * keep * 4)?,
            shelf,
            at: vec![],
            addresses: gpu.zeros(blocks.div_ceil(EACH) * 8)?,
            saved: 0,
            top: 0,
            launch: Cell::new(0),
        };
        far.reset()?;
        Ok(far)
    }

    /// Bytes of a layer in a chunk.
    fn layer(&self) -> usize {
        EACH * (2 * self.half + IXD * 2)
    }
    /// Nothing is written yet, and each of the first blocks will have the slot of its own number.
    pub fn reset(&mut self) -> Result<()> {
        // a pass that failed may have left copies on their way
        self.gpu.sync()?;
        self.whole = None;
        self.fill_slots(true)?;
        self.layers.iter().try_for_each(|l| l.state.clear())?;
        (self.saved, self.top) = (0, 0);
        self.launch.set(0);
        Ok(())
    }
    /// The first blocks have the slots of their own numbers, or all slots are empty.
    fn fill_slots(&self, own: bool) -> Result<()> {
        for l in &self.layers {
            let (blocks, slots) = (l.table.bytes / 4, l.owner.bytes / 4);
            let list = |n: usize, of: usize| (0..n).map(|i| if own && i < of { i as u32 } else { u32::MAX }).collect::<Vec<_>>();
            l.table.write(0, &list(blocks, slots))?;
            l.owner.write(0, &list(slots, blocks))?;
            l.used.clear()?;
        }
        Ok(())
    }
    /// Would all blocks of so many tokens have a slot of their own?
    pub fn fits(&self, tokens: usize) -> bool {
        tokens.div_ceil(POOL) <= self.slots
    }
    /// The blocks that `take_over` wants on the card, each in its `place`: all if they fit, otherwise those of the ring.
    pub fn wanted(&self, tokens: usize) -> std::ops::Range<usize> {
        let top = tokens.div_ceil(POOL);
        if self.fits(tokens) { 0..top } else { self.slots.max(top.saturating_sub(self.ring))..top }
    }
    /// Goes on with a conversation that the shelf has whole. The card has to have its index, and the `wanted` blocks.
    pub fn take_over(&mut self, tokens: &[usize]) -> Result<()> {
        self.reset()?;
        for (i, want) in tokens[..tokens.len() / POOL * POOL].chunks(EACH * POOL).enumerate() {
            let (chunk, known) = self.shelf.borrow_mut().chunk(i, want)?;
            ensure!(known == want.len(), "chunk {i} has {known} of {} tokens", want.len());
            self.move_to(i, &chunk)?;
        }
        if !self.fits(tokens.len()) {
            self.fill_slots(false)?;
        }
        (self.saved, self.top) = (tokens.len() / POOL, tokens.len().div_ceil(POOL));
        Ok(())
    }
    /// Tells the kernels where chunk `i` is, if it was somewhere else.
    fn move_to(&mut self, i: usize, chunk: &Chunk) -> Result<()> {
        let at = chunk.store.address().context("the shelf is not in RAM")?;
        if self.at.get(i) != Some(&at) {
            self.at.truncate(i);
            self.at.push(at);
            self.addresses.write(i * 8, &[at])?;
        }
        Ok(())
    }

    /// Where the kernels put a new block and find the newest: the first that has no slot of its own, the length of the ring, and
    /// where the layer's ring starts, in blocks from its first slot. The slots of all layers come before all rings.
    pub fn home(&self, l: usize) -> [u64; 3] {
        [self.slots as u64, self.ring as u64, (self.layers.len() * self.slots - l * self.slots + l * self.ring) as u64]
    }
    /// Where a block that is not in a slot of others is, in blocks from the layer's first slot.
    pub fn place(&self, l: usize, b: usize) -> usize {
        if b < self.slots { b } else { self.home(l)[2] as usize + (b - self.slots) % self.ring }
    }
    /// Are there blocks that are not at their number? They are in the ring, and later others were given up.
    pub fn full(&self) -> bool {
        self.top > self.slots
    }

    /// So many tokens, an even number, never want more blocks together than there are slots. With whole layers there is no limit.
    pub fn group(&self) -> usize {
        if self.whole.is_some() {
            return usize::MAX;
        }
        self.slots / self.keep / 2 * 2
    }

    /// Before a pass that writes tokens `len` to `len + t`; those before will stay. `rows`: the keys and values of each layer.
    pub fn before(&mut self, tokens: &[usize], t: usize, rows: &[[&Buffer; 3]]) -> Result<()> {
        let len = tokens.len();
        let done = len / POOL;
        let top = self.top.max((len + t).div_ceil(POOL));
        let stages = (rows.len() * self.slots / done.max(1)).min(rows.len());
        let whole = t > WIDE && t >= self.whole_from && done >= self.slots && stages > 0;
        ensure!(!self.full() || t > WIDE || t * self.keep <= self.slots, "{} slots, and {t} tokens may want {} blocks", self.slots, t * self.keep);
        if !self.saved.is_multiple_of(EACH) {
            // a snapshot may have taken the last chunk for itself since then, and the conversation got another
            let i = self.saved / EACH;
            let want = &tokens[i * EACH * POOL..self.saved * POOL];
            let (chunk, known) = self.shelf.borrow_mut().chunk(i, want)?;
            ensure!(known == want.len(), "the shelf has lost {} tokens of chunk {i}", want.len() - known);
            self.move_to(i, &chunk)?;
        }
        if done >= self.saved + if whole { 1 } else { BATCH } {
            for i in self.saved / EACH..done.div_ceil(EACH) {
                let want = &tokens[i * EACH * POOL..done.min((i + 1) * EACH) * POOL];
                let (chunk, known) = self.shelf.borrow_mut().chunk(i, want)?;
                self.move_to(i, &chunk)?;
                let end = i * EACH + want.len() / POOL;
                let mut b = i * EACH + known / POOL;
                ensure!(b >= self.saved || !self.full(), "the shelf has lost blocks that are not on the card");
                while b < end {
                    // as many as lie together in both places
                    let mut n = 1;
                    while b + n < end && self.place(0, b + n) == self.place(0, b) + n {
                        n += 1;
                    }
                    for (l, [k, v, index]) in rows.iter().enumerate() {
                        let (to, place) = (l * self.layer() + b % EACH * self.half, self.place(l, b) * self.half);
                        chunk.store.save(to, k, place, n * self.half)?;
                        chunk.store.save(to + EACH * self.half, v, place, n * self.half)?;
                        chunk.store.save(l * self.layer() + 2 * EACH * self.half + b % EACH * IXD * 2, index, b * IXD * 2, n * IXD * 2)?;
                    }
                    b += n;
                }
                self.shelf.borrow_mut().wrote(i, want)?;
            }
            self.saved = done;
        }
        self.top = top;
        // the first `slots` blocks are not in the ring
        ensure!(self.top < self.saved.max(self.slots) + self.ring, "blocks would leave the ring before they are in RAM");
        if whole {
            let chunk = |(i, want)| self.shelf.borrow_mut().chunk(i, want).map(|c| c.0);
            let chunks = tokens[..done * POOL].chunks(EACH * POOL).enumerate().map(chunk).collect::<Result<_>>()?;
            self.whole = Some(Whole { blocks: done, stages, chunks });
            self.wholes += 1;
            self.ahead.start.set(None)?;
            (0..stages).try_for_each(|l| self.copy_ahead(l, [rows[0][0], rows[0][1]]))?;
        }
        Ok(())
    }

    /// After a pass, once the GPU has done all of it.
    pub fn after(&mut self) -> Result<()> {
        if self.whole.take().is_none() {
            return self.fetched().map(|_| ());
        }
        // its layers lie where the slots are
        self.fill_slots(false)
    }

    /// Orders the copy of a layer to its stage. `slots`: the first layer's, where the room for the stages begins.
    fn copy_ahead(&self, l: usize, slots: [&Buffer; 2]) -> Result<()> {
        let (Some(w), a) = (&self.whole, &self.ahead) else { return Ok(()) };
        a.start.hold(Some(&a.side))?;
        if l >= w.stages {
            a.free[l - w.stages].hold(Some(&a.side))?;
        }
        for (c, first) in (0..w.blocks).step_by(EACH).enumerate() {
            let n = EACH.min(w.blocks - first);
            for (i, to) in slots.iter().enumerate() {
                a.side.load(&w.chunks[c].store, l * self.layer() + i * EACH * self.half, to, (l % w.stages * w.blocks + first) * self.half, n * self.half)?;
            }
        }
        a.ready[l].set(Some(&a.side))
    }
    /// If this pass copies whole layers: waits for layer `l`, and says where its keys and values are, in bytes from the first layer's
    /// slots, where its ring starts from there, and the first block that is in the ring.
    pub fn stage(&self, l: usize) -> Result<Option<(u64, u64, u64)>> {
        let Some(w) = &self.whole else { return Ok(None) };
        self.ahead.ready[l].hold(None)?;
        let at = l % w.stages * w.blocks;
        Ok(Some(((at * self.half) as u64, (self.layers.len() * self.slots + l * self.ring - at) as u64, w.blocks as u64)))
    }
    /// Nobody reads layer `l` any more: its stage is for the next that has none.
    pub fn leave_stage(&self, l: usize, slots: [&Buffer; 2]) -> Result<()> {
        let Some(w) = &self.whole else { return Ok(()) };
        self.ahead.free[l].set(None)?;
        if l + w.stages < self.layers.len() { self.copy_ahead(l + w.stages, slots) } else { Ok(()) }
    }

    /// Gets the listed blocks of a layer to the card and says in `places` where they are. Not in a pass that copies whole layers.
    /// `counts`: for the lists of pairs of tokens.
    pub fn bring(&self, l: usize, list: &Buffer, counts: Option<&Buffer>, rows: usize, places: &Buffer, [k, v]: [&Buffer; 2]) -> Result<()> {
        ensure!(rows * 4 <= places.bytes && rows * 8 <= self.missing.bytes, "a list of {rows} blocks");
        self.launch.set(self.launch.get() + 1);
        let s = &self.layers[l];
        let base = self.home(l)[2] as usize;
        let numbers = [rows, self.slots, self.ring, self.slots, self.top, self.launch.get() as usize, base].map(|n| n as u64);
        let mut args = [[&s.table, &s.owner, &s.used, &s.state, list, places, &self.missing, &self.late].map(|b| b.ptr).to_vec(), numbers.to_vec()].concat();
        // SAFETY: slots.rs's parameters
        unsafe {
            args.extend(counts.iter().flat_map(|c| [c.ptr, 2 * self.keep as u64]));
            let find = if counts.is_some() { &self.find_pairs } else { &self.find };
            find.launch(rows.div_ceil(256), (256, 1), 40, &args)?;
            let args = [s.state.ptr, self.missing.ptr, self.addresses.ptr, (l * self.layer()) as u64, (l * self.layer() + EACH * self.half) as u64, k.ptr, v.ptr];
            self.fetch.launch(rows.min(160), (256, 1), 0, &args)
        }
    }

    /// Blocks fetched so far, in all layers. Fails if there were ever too few slots.
    pub fn fetched(&self) -> Result<usize> {
        let states = self.layers.iter().map(|l| l.state.read_f32(4)).collect::<Result<Vec<_>>>()?;
        ensure!(states.iter().all(|s| s[3].to_bits() == 0), "too few slots for a pass");
        Ok(states.iter().map(|s| s[2].to_bits() as usize).sum())
    }
}

impl Drop for Far {
    fn drop(&mut self) {
        // nothing may be on its way when the memory goes
        let _ = self.gpu.sync();
    }
}
