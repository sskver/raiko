//! Keys and values of long conversations: all finished blocks in pinned RAM, the newest in a ring on the card, and of the others those
//! that attention has wanted lately in slots. kernels/slots.rs finds and fetches them, without the CPU.

use std::cell::Cell;

use anyhow::{Result, ensure};

use crate::gpu::{Buffer, Gpu, Kernel, Module, Place, Store};
use crate::read::ATTEND;
use crate::shape::{HD, IXD, NKV, POOL, WIDE};

/// Bytes of the keys of a block, and of its values.
const HALF: usize = POOL * NKV * HD * 2;
/// Blocks whose rows lie together in RAM, as cache.rs has them: for each attention layer the keys, the values, the index.
const EACH: usize = 256;
const LAYER: usize = EACH * (2 * HALF + IXD * 2);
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

pub struct Far {
    gpu: Gpu,
    find: Kernel,
    find_pairs: Kernel,
    fetch: Kernel,
    keep: usize,
    slots: usize,
    ring: usize,
    layers: Vec<Slots>,
    missing: Buffer,
    late: Buffer,
    pub places: Buffer,
    chunks: Vec<Store>,
    /// where they are, for the kernels
    addresses: Buffer,
    /// blocks from the start that are in RAM, or will be before anything launched later runs
    saved: usize,
    /// one more than the highest block ever written: undone drafts have overwritten what was in the ring before
    top: usize,
    launch: Cell<u32>,
}

impl Far {
    pub fn new(gpu: &Gpu, module: &Module, layers: usize, context: usize, keep: usize, slots: usize, ring: usize) -> Result<Self> {
        ensure!(ring >= LEAST_RING, "a ring of {ring} blocks, and {LEAST_RING} are the least");
        ensure!(slots >= 2 * keep, "{slots} slots, and two tokens may want {} blocks", 2 * keep);
        let blocks = context / POOL;
        let layer = || Ok(Slots { table: gpu.alloc(blocks * 4)?, owner: gpu.alloc(slots * 4)?, used: gpu.alloc(slots * 4)?, state: gpu.alloc(7 * 4)? });
        let mut far = Self {
            gpu: gpu.clone(),
            find: module.kernel("slots_find")?,
            find_pairs: module.kernel("slots_find_pairs")?,
            fetch: module.kernel("slots_fetch")?,
            keep,
            slots,
            ring,
            layers: (0..layers).map(|_| layer()).collect::<Result<_>>()?,
            missing: gpu.alloc(ATTEND * keep * 8)?,
            late: gpu.alloc(ATTEND * keep * 8)?,
            places: gpu.alloc(ATTEND * keep * 4)?,
            chunks: vec![],
            addresses: gpu.zeros(blocks.div_ceil(EACH) * 8)?,
            saved: 0,
            top: 0,
            launch: Cell::new(0),
        };
        far.reset()?;
        Ok(far)
    }

    /// Nothing is written yet, and each of the first blocks will have the slot of its own number.
    pub fn reset(&mut self) -> Result<()> {
        for l in &self.layers {
            let own = |n: usize, of: usize| (0..n as u32).map(|i| if (i as usize) < of { i } else { u32::MAX }).collect::<Vec<_>>();
            let (blocks, slots) = (l.table.bytes / 4, l.owner.bytes / 4);
            l.table.write(0, &own(blocks, slots))?;
            l.owner.write(0, &own(slots, blocks))?;
            l.used.clear()?;
            l.state.clear()?;
        }
        (self.saved, self.top) = (0, 0);
        self.launch.set(0);
        Ok(())
    }

    /// Where the kernels put a new block and find the newest: the first that has no slot of its own, and the length of the ring.
    pub fn home(&self) -> [u64; 2] {
        [self.slots as u64, self.ring as u64]
    }
    fn place(&self, b: usize) -> usize {
        if b < self.slots { b } else { self.slots + (b - self.slots) % self.ring }
    }
    /// Is anything no longer where `home` says?
    pub fn full(&self) -> bool {
        self.top > self.slots + self.ring
    }

    /// So many tokens, an even number, never want more blocks together than there are slots.
    pub fn group(&self) -> usize {
        self.slots / self.keep / 2 * 2
    }

    /// Before a pass that writes tokens `len` to `len + t`; those before will stay. `rows`: the keys and values of each layer.
    pub fn before(&mut self, len: usize, t: usize, rows: &[[&Buffer; 2]]) -> Result<()> {
        let done = len / POOL;
        ensure!(!self.full() || t > WIDE || t * self.keep <= self.slots, "{} slots, and {t} tokens may want {} blocks", self.slots, t * self.keep);
        if done >= self.saved + BATCH {
            while self.chunks.len() * EACH < done {
                let store = self.gpu.store(Place::Ram, rows.len() * LAYER)?;
                self.addresses.write(self.chunks.len() * 8, &[store.address().expect("it is in RAM")])?;
                self.chunks.push(store);
            }
            let mut b = self.saved;
            while b < done {
                // as many as lie together in both places
                let mut n = 1;
                while b + n < done && !(b + n).is_multiple_of(EACH) && self.place(b + n) == self.place(b) + n {
                    n += 1;
                }
                for (l, halves) in rows.iter().enumerate() {
                    for (i, from) in halves.iter().enumerate() {
                        self.chunks[b / EACH].save(l * LAYER + (i * EACH + b % EACH) * HALF, from, self.place(b) * HALF, n * HALF)?;
                    }
                }
                b += n;
            }
            self.saved = done;
        }
        self.top = self.top.max((len + t).div_ceil(POOL));
        ensure!(self.top < self.saved + self.ring || self.top <= self.slots + self.ring, "blocks would leave the ring before they are in RAM");
        Ok(())
    }

    /// Gets the listed blocks of a layer to the card, and says in `places` where they are. `counts`: for the lists of pairs of tokens.
    pub fn bring(&self, l: usize, list: &Buffer, counts: Option<&Buffer>, rows: usize, places: &Buffer, [k, v]: [&Buffer; 2]) -> Result<()> {
        ensure!(rows * 4 <= places.bytes && rows * 8 <= self.missing.bytes, "a list of {rows} blocks");
        self.launch.set(self.launch.get() + 1);
        let s = &self.layers[l];
        let numbers = [rows, self.slots, self.ring, self.slots, self.top, self.launch.get() as usize].map(|n| n as u64);
        let mut args = [[&s.table, &s.owner, &s.used, &s.state, list, places, &self.missing, &self.late].map(|b| b.ptr).to_vec(), numbers.to_vec()].concat();
        // SAFETY: slots.rs's parameters
        unsafe {
            args.extend(counts.iter().flat_map(|c| [c.ptr, 2 * self.keep as u64]));
            let find = if counts.is_some() { &self.find_pairs } else { &self.find };
            find.launch(rows.div_ceil(256), (256, 1), 40, &args)?;
            let args = [s.state.ptr, self.missing.ptr, self.addresses.ptr, (l * LAYER) as u64, (l * LAYER + EACH * HALF) as u64, k.ptr, v.ptr];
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
