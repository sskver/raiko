//! The image part on the GPU (kernels/eye.rs). Its weights are in RAM and visit the GPU a layer at a time, whenever there is
//! an image: there it only has room for what an image leaves between two layers.

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

use crate::engine::PTX;
use crate::engine::gpu::{Buffer, Gpu, Kernel, Place, Store};
use crate::model::image::{self, Dense, PATCH, Picture, Tap, turns_2d};
use crate::shape::{EYE_FF as FF, EYE_HEAD, EYE_HEADS, EYE_ROOM, EYE_W as W, N, TILE, TILE_GAIN, TILE_ROWS, TILE_STAGE};

/// Patches that go through a matrix at a time. Their results are the largest thing there is.
const PIECE: usize = 8 * TILE;
const RAW: usize = 3 * PATCH * PATCH;
/// Width of a token's four patches together.
const DEEP: usize = 4 * W;
/// The most rows that a matrix has.
const WIDEST: usize = if DEEP > FF { DEEP } else { FF };

/// Weights as the kernels want them, one after the other. Places are in bytes.
#[derive(Default)]
struct Blob(Vec<u16>);

impl Blob {
    fn start(&mut self) -> usize {
        self.0.resize(self.0.len().next_multiple_of(128), 0);
        self.0.len() * 2
    }
    fn floats(&mut self, v: &[f32], n: usize) -> usize {
        let at = self.start();
        self.0.extend(v.iter().copied().chain(std::iter::repeat_n(0.0, n - v.len())).flat_map(|v| [v.to_bits() as u16, (v.to_bits() >> 16) as u16]));
        at
    }
    /// A matrix for kernels/tile.rs and its bias, with empty rows and values that fill the tiles.
    fn dense(&mut self, d: &Dense) -> Matrix {
        let n = d.w.len() / d.b.len();
        let (width, rows) = (n.next_multiple_of(TILE_ROWS), d.b.len().next_multiple_of(TILE_ROWS));
        let w = self.start();
        self.0.resize(self.0.len() + width * rows, 0);
        self.0[w / 2..].par_chunks_exact_mut(width).zip(d.w.par_chunks_exact(n)).for_each(|(to, from)| {
            to.iter_mut().zip(from).for_each(|(to, v)| *to = half::f16::from_f32(v * TILE_GAIN).to_bits());
        });
        Matrix { w, b: self.floats(&d.b, rows), width, rows }
    }
}

/// Where a matrix and its bias are, and its sizes with what is empty.
#[derive(Clone, Copy)]
struct Matrix {
    w: usize,
    b: usize,
    width: usize,
    rows: usize,
}

/// Where a layer's weights are: at the same places in all of them.
struct Layout {
    norms: [[usize; 2]; 2],
    qkv: Matrix,
    out: Matrix,
    up: Matrix,
    down: Matrix,
}

struct Kernels {
    tile: Kernel,
    norm: Kernel,
    add: Kernel,
    gelu: Kernel,
    split: Kernel,
    attend: Kernel,
}

pub struct Eye {
    k: Kernels,
    /// what is left of the slow one: it knows the patches' places
    slow: image::Eye,
    layers: Store,
    /// bytes of a layer, and how many there are
    each: usize,
    count: usize,
    layout: Layout,
    /// what comes before and after the layers, always on the GPU
    ends: Buffer,
    patch: Matrix,
    norm: [usize; 2],
    merge: [Matrix; 2],
    /// patches there is room for
    room: usize,
    /// a layer's weights
    here: Buffer,
    /// f32 [patches][W]
    x: Buffer,
    /// f16 [patches][W]: what goes into a matrix
    n: Buffer,
    /// results of a matrix for a piece, and those after a GELU
    y: Buffer,
    h: Buffer,
    /// f16 [3][HEADS][patches][EYE_ROOM]
    split: Buffer,
    turns: Buffer,
    zeros: Buffer,
    /// 0, 1, 2, .., and the tiles of a piece
    index: Buffer,
    tasks: Buffer,
}

impl Eye {
    /// `most`: tokens of the largest image.
    pub fn new(gpu: &Gpu, path: &str, most: usize) -> Result<Self> {
        ensure!((image::FEWEST..=image::MOST).contains(&most), "images of {most} tokens: the model takes {} to {}", image::FEWEST, image::MOST);
        let mut slow = image::Eye::open(path)?;
        let (tiles, large) = (gpu.module(PTX, Some(168))?, gpu.module(PTX, Some(128))?);
        let k = Kernels {
            tile: tiles.kernel("tile_16")?,
            norm: large.kernel("eye_norm")?,
            add: large.kernel("eye_add")?,
            gelu: large.kernel("eye_gelu")?,
            split: large.kernel("eye_split")?,
            attend: large.kernel("eye_attend")?,
        };
        let weights = std::mem::take(&mut slow.layers);
        let count = weights.len();
        let mut all: Option<(Store, usize, Layout)> = None;
        for (l, layer) in weights.into_iter().enumerate() {
            let mut blob = Blob::default();
            let layout = Layout {
                norms: [0, 1].map(|i| [&layer.norms[i].w, &layer.norms[i].b].map(|v| blob.floats(v, W))),
                qkv: blob.dense(&layer.qkv),
                out: blob.dense(&layer.out),
                up: blob.dense(&layer.up),
                down: blob.dense(&layer.down),
            };
            let each = blob.start();
            if all.is_none() {
                all = Some((gpu.store(Place::Ram, each * count)?, each, layout));
            }
            let (store, _, _) = all.as_mut().context("no layers")?;
            store.fill::<u16>(each / 2 * count)?.values[l * each / 2..][..each / 2].copy_from_slice(&blob.0);
        }
        let (layers, each, layout) = all.context("an image part without layers")?;
        ensure!(layout.up.rows == FF && layout.qkv.rows == 3 * W, "kernels/eye.rs is made for other sizes");
        let mut blob = Blob::default();
        let patch = blob.dense(&slow.patch);
        let norm = [&slow.norm.w, &slow.norm.b].map(|v| blob.floats(v, W));
        let merge = [0, 1].map(|i| blob.dense(&slow.merge[i]));
        (slow.patch, slow.merge) = (Dense::default(), Default::default());
        // an image may be somewhat larger than asked for, as its sides are whole tokens
        let room = (most * 4 + 4 * image::LONGEST).next_multiple_of(TILE);
        Ok(Self {
            k,
            slow,
            layers,
            each,
            count,
            layout,
            ends: gpu.upload(&blob.0)?,
            patch,
            norm,
            merge,
            room,
            here: gpu.alloc(each)?,
            x: gpu.alloc(room * W * 4)?,
            n: gpu.alloc(room * W * 2)?,
            y: gpu.alloc(PIECE * WIDEST * 4)?,
            h: gpu.alloc(PIECE * WIDEST * 2)?,
            split: gpu.zeros(3 * EYE_HEADS * room * EYE_ROOM * 2)?,
            turns: gpu.alloc(room * EYE_HEAD * 4)?,
            zeros: gpu.zeros(DEEP * 4)?,
            index: gpu.upload(&(0..PIECE as u32).collect::<Vec<_>>())?,
            tasks: gpu.upload(&(0..PIECE as u32).step_by(TILE).flat_map(|i| [0, i, TILE as u32]).collect::<Vec<_>>())?,
        })
    }
    /// Bytes that it takes on the GPU.
    pub fn bytes(&self) -> usize {
        [&self.ends, &self.here, &self.x, &self.n, &self.y, &self.h, &self.split, &self.turns, &self.zeros, &self.index, &self.tasks].iter().map(|b| b.bytes).sum()
    }

    /// `t` rows, a piece at the most, through a matrix.
    fn tile(&self, from: &Buffer, m: Matrix, t: usize, x: u64, y: u64) -> Result<()> {
        let w = from.ptr + m.w as u64;
        ensure!(m.rows <= WIDEST && t <= PIECE, "{t} rows through a matrix of {}", m.rows);
        let args = [w, 0, w, 0, m.width as u64, m.rows as u64, self.tasks.ptr, self.index.ptr, x, m.width as u64, y];
        // the last tile may have fewer rows than it says: there is room for them, and nobody looks
        // SAFETY: the parameters of tile.rs
        unsafe { self.k.tile.launch(t.div_ceil(TILE) * m.rows / TILE_ROWS, (384, 1), 2 * TILE_STAGE, &args) }
    }
    fn norm(&self, from: &Buffer, [w, b]: [usize; 2], n: usize) -> Result<()> {
        // SAFETY: the parameters of eye.rs, as below
        unsafe { self.k.norm.launch(n, (256, 1), 64, &[self.x.ptr, from.ptr + w as u64, from.ptr + b as u64, self.n.ptr]) }
    }
    fn gelu(&self, b: u64, rows: usize, width: usize, exact: bool) -> Result<()> {
        // SAFETY: as above
        unsafe { self.k.gelu.launch(rows * width / 128, (128, 1), 0, &[self.y.ptr, b, self.h.ptr, width as u64, exact as u64]) }
    }

    /// The embeddings of a picture's tokens. `tap`, if there is one, sees what the layers do.
    pub fn look(&mut self, p: &Picture, mut tap: Option<&mut Tap>) -> Result<Vec<f32>> {
        let n = p.high * p.wide;
        ensure!(n <= self.room && n.is_multiple_of(4) && p.patches.len() == n * RAW, "an image of {n} patches, and there is room for {}", self.room);
        let pieces = |all: usize| (0..all).step_by(PIECE).map(move |at| (at, PIECE.min(all - at)));
        let at = |b: &Buffer, bytes: usize| b.ptr + bytes as u64;
        let see = |tap: &mut Option<&mut Tap>, name: &str| match tap {
            Some(tap) => tap(name, &self.x.read_f32(n * W)?),
            None => Ok(()),
        };
        let turns: Vec<f32> = turns_2d(p).chunks_exact(EYE_HEAD / 2).flat_map(|r| r.iter().map(|t| t.0).chain(r.iter().map(|t| t.1)).collect::<Vec<_>>()).collect();
        self.turns.write(0, &turns)?;
        self.n.write(0, &p.patches.par_iter().map(|v| half::f16::from_f32(*v).to_bits()).collect::<Vec<_>>())?;
        // the places, with the first matrix's bias
        let mut place = vec![0.0; n * W];
        self.slow.stand(p, &mut place);
        self.x.write(0, &place)?;
        let l = &self.layout;
        // SAFETY: the parameters of tile.rs and eye.rs; everything has room for `room` patches, or a piece of them
        unsafe {
            for (first, t) in pieces(n) {
                self.tile(&self.ends, self.patch, t, at(&self.n, first * RAW * 2), self.y.ptr)?;
                self.k.add.launch(t * W / 128, (128, 1), 0, &[at(&self.x, first * W * 4), self.y.ptr, at(&self.ends, self.patch.b)])?;
            }
            for i in 0..self.count {
                self.layers.load(i * self.each, &self.here, 0, self.each)?;
                self.norm(&self.here, l.norms[0], n)?;
                for (first, t) in pieces(n) {
                    self.tile(&self.here, l.qkv, t, at(&self.n, first * W * 2), self.y.ptr)?;
                    let args = [self.y.ptr, at(&self.here, l.qkv.b), self.turns.ptr, self.split.ptr, first as u64, self.room as u64];
                    self.k.split.launch(t * 3, (256, 1), 0, &args)?;
                }
                self.k.attend.launch(EYE_HEADS * n.div_ceil(128), (256, 1), SHARED, &[self.split.ptr, self.n.ptr, n as u64, self.room as u64])?;
                for (first, t) in pieces(n) {
                    self.tile(&self.here, l.out, t, at(&self.n, first * W * 2), self.y.ptr)?;
                    self.k.add.launch(t * W / 128, (128, 1), 0, &[at(&self.x, first * W * 4), self.y.ptr, at(&self.here, l.out.b)])?;
                }
                self.norm(&self.here, l.norms[1], n)?;
                for (first, t) in pieces(n) {
                    self.tile(&self.here, l.up, t, at(&self.n, first * W * 2), self.y.ptr)?;
                    self.gelu(at(&self.here, l.up.b), t, FF, false)?;
                    self.tile(&self.here, l.down, t, self.h.ptr, self.y.ptr)?;
                    self.k.add.launch(t * W / 128, (128, 1), 0, &[at(&self.x, first * W * 4), self.y.ptr, at(&self.here, l.down.b)])?;
                }
                see(&mut tap, &format!("block.{i}"))?;
            }
            self.norm(&self.ends, self.norm, n)?;
            let mut out = vec![];
            let bias = &self.slow.merged;
            for (first, t) in pieces(n / 4) {
                self.tile(&self.ends, self.merge[0], t, at(&self.n, first * DEEP * 2), self.y.ptr)?;
                self.gelu(at(&self.ends, self.merge[0].b), t, DEEP, true)?;
                self.tile(&self.ends, self.merge[1], t, self.h.ptr, self.y.ptr)?;
                out.extend(self.y.read_f32(t * N)?.chunks_exact(N).flat_map(|row| row.iter().zip(bias).map(|(v, b)| v + b)));
            }
            if let Some(tap) = &mut tap {
                tap("embeds", &out)?;
            }
            Ok(out)
        }
    }
}

/// Shared memory of `eye_attend`: 128 rows of keys and values, and 128 of queries, 88 f16 each.
const SHARED: usize = 256 * (EYE_ROOM + 8) * 2;
