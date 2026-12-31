//! The model's image part: a picture becomes patches of 16x16 pixels, 27 layers look at them, and each 2x2 of them end as a
//! token's embedding. The slow, plain version, that the GPU is checked against.

use std::collections::{HashMap, HashSet};
use std::f32::consts::{FRAC_2_SQRT_PI, SQRT_2};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Cursor;
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, ImageDecoder, ImageReader};
use rayon::prelude::*;

use crate::model::{Model, N, NROT, VOCAB};
use crate::model::gguf::{Gguf, Tensor};
use crate::model::reference::dot;

/// Pixels along a patch, and along a token.
pub const PATCH: usize = 16;
const SIDE: usize = 2 * PATCH;
/// Values of a patch.
const RAW: usize = 3 * PATCH * PATCH;
/// Width of the image part, and its heads.
const W: usize = 1152;
const HEADS: usize = 16;
const HEAD: usize = W / HEADS;
const FF: usize = 4304;
const DEPTH: usize = 27;
/// The learnt positions are a square of so many.
const GRID: usize = 48;
const EPS: f32 = 1e-6;
/// Tokens of an image: the model's own limits, and what we shrink to if not told otherwise.
pub const FEWEST: usize = 64;
pub const MOST: usize = 16384;
pub const USUAL: usize = 2048;
/// No picture is longer than so many times its other side: the model's own limit.
pub const LONGEST: usize = 200;

/// A picture as the model gets it.
pub struct Picture {
    /// in patches, both even
    pub high: usize,
    pub wide: usize,
    /// [patches][RAW], a token's four patches together
    pub patches: Vec<f32>,
}

impl Picture {
    /// From the bytes of a PNG, JPEG, WebP or GIF, shrunk to `most` tokens.
    pub fn open(bytes: &[u8], most: usize) -> Result<Self> {
        let mut decoder = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?.into_decoder()?;
        let turned = decoder.orientation()?;
        let mut picture = DynamicImage::from_decoder(decoder)?;
        picture.apply_orientation(turned);
        // what is see-through gets white behind it
        let picture = picture.into_rgba8();
        let (wide, high) = (picture.width() as usize, picture.height() as usize);
        let rgb = picture.pixels().flat_map(|p| [0, 1, 2].map(|c| {
            let (v, a) = (p[c] as u32, p[3] as u32);
            ((v * a + 255 * (255 - a) + 127) / 255) as u8
        }));
        Self::from_rgb(&rgb.collect::<Vec<_>>(), high, wide, most)
    }

    pub fn from_rgb(rgb: &[u8], high: usize, wide: usize, most: usize) -> Result<Self> {
        ensure!(high > 0 && wide > 0 && rgb.len() == high * wide * 3, "an image of {wide}x{high} pixels");
        let (h, w) = fit(high, wide, most);
        let rgb = resize(rgb, high, wide, h, w);
        let mut patches = Vec::with_capacity(h * w * 3);
        for (row, col) in places(h / PATCH, w / PATCH) {
            for c in 0..3 {
                for y in 0..PATCH {
                    let at = (row * PATCH + y) * w + col * PATCH;
                    patches.extend(rgb[at * 3..(at + PATCH) * 3].chunks_exact(3).map(|p| p[c] as f32 / 127.5 - 1.0));
                }
            }
        }
        Ok(Self { high: h / PATCH, wide: w / PATCH, patches })
    }
    pub fn tokens(&self) -> usize {
        self.high * self.wide / 4
    }
}

/// The token that stands for each token of an image where the model looks at n-grams.
pub const PAD: usize = 248056;
/// Tokens of images have numbers of their own: this bit, the image, and which of its tokens it is. So two images are never the
/// same text, to the cache or anyone else.
const MARK: usize = 1 << 63;
const INDEX: usize = MOST.ilog2() as usize;

/// Token `i` of an image, that is told from others by its `name`.
pub fn token(name: u64, i: usize) -> usize {
    debug_assert!(i < MOST);
    MARK | (name as usize) << INDEX & !MARK | i
}
/// The image's part of a token, and which of its tokens it is; nothing for text.
fn image_of(token: usize) -> Option<(usize, usize)> {
    (token & MARK != 0).then_some((token >> INDEX, token % MOST))
}
/// The token as the model's vocabulary has it.
pub fn plain(token: usize) -> usize {
    if image_of(token).is_some() { PAD } else { token }
}

/// Where a token is: time, row and column. All the same for text.
pub type Site = [u32; 3];

/// The cosines and then the sines that the first NROT values of a token at `place` are turned by.
pub fn turns(place: Site, base: f32) -> impl Iterator<Item = f32> {
    // time, row, column, and again, but the last goes by time once more
    let axis = |i: usize| if i < NROT / 2 - 2 || i % 3 < 2 { i % 3 } else { 0 };
    let angle = move |i: usize| place[axis(i)] as f32 * base.powf(-2.0 * i as f32 / NROT as f32);
    (0..NROT / 2).map(move |i| angle(i).cos()).chain((0..NROT / 2).map(move |i| angle(i).sin()))
}

/// An image of a request, that the image part may not have seen yet.
#[derive(Clone)]
pub struct Shot {
    name: u64,
    /// in tokens
    high: usize,
    wide: usize,
    most: usize,
    file: Arc<Vec<u8>>,
    /// if it had to be opened to learn its size, it need not be opened again
    opened: Arc<Mutex<Option<Picture>>>,
}

impl std::fmt::Debug for Shot {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "an image of {}x{} tokens", self.high, self.wide)
    }
}

impl Shot {
    /// What tells an image from others: its file, and how small it is made.
    pub fn name(file: &[u8], most: usize) -> u64 {
        let mut h = DefaultHasher::new();
        (file, most).hash(&mut h);
        h.finish()
    }
    /// `size`: high and wide in tokens, if they are known. Otherwise the file is opened, which fails if it is no image.
    pub fn new(file: Arc<Vec<u8>>, most: usize, size: Option<[usize; 2]>) -> Result<Self> {
        let name = Self::name(&file, most);
        let (size, picture) = match size {
            Some(size) => (size, None),
            None => {
                let p = Picture::open(&file, most)?;
                ([p.high / 2, p.wide / 2], Some(p))
            }
        };
        ensure!(size[0] * size[1] <= MOST, "an image of {}x{} tokens", size[0], size[1]);
        Ok(Self { name, high: size[0], wide: size[1], most, file, opened: Arc::new(Mutex::new(picture)) })
    }
    pub fn size(&self) -> [usize; 2] {
        [self.high, self.wide]
    }
    pub fn tokens(&self) -> impl Iterator<Item = usize> + use<> {
        let name = self.name;
        (0..self.high * self.wide).map(move |i| token(name, i))
    }
    fn picture(&self) -> Result<Picture> {
        let opened = self.opened.lock().unwrap_or_else(PoisonError::into_inner).take();
        opened.map_or_else(|| Picture::open(&self.file, self.most), Ok)
    }
}

/// What the image part has made of an image. High and wide in tokens.
pub struct View {
    pub high: usize,
    pub wide: usize,
    /// [tokens][N], or nothing as long as nobody has looked
    pub embeds: Vec<f32>,
}

/// The images that the tokens speak of.
#[derive(Default)]
pub struct Views {
    /// all there ever were: a size is small, and old conversations come back
    all: HashMap<usize, View>,
    /// those of the request that is being answered
    shots: HashMap<usize, Shot>,
    /// images with embeddings that can be made again, the one that was not used for the longest time first
    made: Vec<usize>,
}
/// Images whose embeddings are kept. One of the usual size takes 16 MB.
const KEPT: usize = 32;

impl Views {
    /// Takes an image, and says which tokens it is.
    pub fn add(&mut self, name: u64, view: View) -> Result<impl Iterator<Item = usize> + use<>> {
        let n = view.high * view.wide;
        ensure!(n > 0 && n <= MOST && view.embeds.len() == n * N, "an image of {}x{} tokens", view.high, view.wide);
        self.all.insert(token(name, 0) >> INDEX, view);
        Ok((0..n).map(move |i| token(name, i)))
    }
    /// Takes the images of a request, in place of the last one's. Nobody looks at them before a pass reads them.
    pub fn expect(&mut self, shots: &[Shot]) {
        self.shots = shots.iter().map(|s| (token(s.name, 0) >> INDEX, s.clone())).collect();
        for (image, s) in &self.shots {
            self.all.entry(*image).or_insert(View { high: s.high, wide: s.wide, embeds: vec![] });
        }
    }
    /// Has `look` make the embeddings of images among `tokens` that have none.
    pub fn see(&mut self, tokens: &[usize], look: &mut dyn FnMut(&Picture) -> Result<Vec<f32>>) -> Result<()> {
        let mut seen = HashSet::new();
        for (image, _) in tokens.iter().filter_map(|t| image_of(*t)) {
            if !seen.insert(image) {
                continue;
            }
            // without a shot it is one of `add`, and stays
            let Some(shot) = self.shots.get(&image) else { continue };
            let view = self.all.get_mut(&image).context("a token of an unknown image")?;
            if view.embeds.is_empty() {
                let picture = shot.picture()?;
                ensure!([picture.high, picture.wide] == [2 * view.high, 2 * view.wide], "an image has changed its size");
                view.embeds = look(&picture)?;
                ensure!(view.embeds.len() == view.high * view.wide * N, "an image with too few embeddings");
            }
            self.made.retain(|i| *i != image);
            self.made.push(image);
        }
        // those of this pass are the last ones
        for image in self.made.drain(..self.made.len().saturating_sub(KEPT.max(seen.len()))) {
            if let Some(view) = self.all.get_mut(&image) {
                view.embeds = vec![];
            }
        }
        Ok(())
    }
    fn get(&self, image: usize) -> Result<&View> {
        self.all.get(&image).context("a token of an unknown image")
    }
    /// Checks a token before a pass.
    pub fn check(&self, token: usize) -> Result<()> {
        match image_of(token) {
            Some((image, i)) => ensure!(i * N < self.get(image)?.embeds.len(), "nobody has looked at token {i} of an image"),
            None => ensure!(token < VOCAB, "token {token} is outside the vocabulary"),
        }
        Ok(())
    }
    /// A token's embedding. `table`: the model's, for text.
    pub fn embed(&self, m: &Model, table: &Tensor, token: usize, out: &mut [f32]) {
        match image_of(token).and_then(|(image, i)| self.all.get(&image)?.embeds.chunks_exact(N).nth(i)) {
            Some(row) => out.copy_from_slice(row),
            None => m.gguf.row(table, plain(token), out),
        }
    }
    /// Where `token` is, after another one and its place.
    pub fn place(&self, before: Option<(usize, Site)>, token: usize) -> Result<Site> {
        let after = |(token, place): (usize, Site)| {
            anyhow::Ok(match image_of(token) {
                // text goes on after the longer side
                Some((image, _)) => place[0] + self.get(image).map(|v| v.high.max(v.wide))? as u32,
                None => place[0] + 1,
            })
        };
        let Some((image, i)) = image_of(token) else { return Ok([before.map_or(Ok(0), after)?; 3]) };
        let start = match before {
            Some((_, place)) if i > 0 => place[0],
            _ => before.map_or(Ok(0), after)?,
        };
        let wide = self.get(image)?.wide;
        Ok([start, start + (i / wide) as u32, start + (i % wide) as u32])
    }
}

/// The size in pixels that an image is brought to, high and wide: whole tokens, the model's limits, and `most` tokens.
pub fn fit(high: usize, wide: usize, most: usize) -> (usize, usize) {
    // the model's authors refuse longer ones. We squeeze them
    let (high, wide) = (high.max(wide.div_ceil(LONGEST)), wide.max(high.div_ceil(LONGEST)));
    let side = SIDE as f64;
    let most = (most.clamp(FEWEST, MOST) * SIDE * SIDE) as f64;
    let fewest = (FEWEST * SIDE * SIDE) as f64;
    let (h, w) = (high as f64, wide as f64);
    let size = [h, w].map(|v| (v / side).round_ties_even() * side);
    let area = size[0] * size[1];
    let [h, w] = if area > most {
        let by = (h * w / most).sqrt();
        [h, w].map(|v| ((v / by / side).floor() * side).max(side))
    } else if area < fewest {
        let by = (fewest / (h * w)).sqrt();
        [h, w].map(|v| (v * by / side).ceil() * side)
    } else {
        size
    };
    (h as usize, w as usize)
}

/// Row and column of each patch, in the model's order: the four of a token one after the other.
pub fn places(high: usize, wide: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..high * wide).map(move |i| {
        let (token, y, x) = (i / 4, i / 2 % 2, i % 2);
        (token / (wide / 2) * 2 + y, token % (wide / 2) * 2 + x)
    })
}

/// What each of `to` pixels is made of: the first of `from` pixels, and the weights from there on. Bicubic, and as wide as the
/// picture shrinks. As Pillow does it, in whole numbers.
fn weights(from: usize, to: usize) -> Vec<(usize, Vec<i64>)> {
    let cubic = |x: f64| match x.abs() {
        x if x < 1.0 => (1.5 * x - 2.5) * x * x + 1.0,
        x if x < 2.0 => ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0,
        _ => 0.0,
    };
    let scale = from as f64 / to as f64;
    let wide = scale.max(1.0);
    (0..to).map(|i| {
        let center = (i as f64 + 0.5) * scale;
        let first = (center - 2.0 * wide + 0.5).max(0.0) as usize;
        let end = ((center + 2.0 * wide + 0.5) as usize).min(from);
        let w: Vec<f64> = (first..end).map(|j| cubic((j as f64 + 0.5 - center) / wide)).collect();
        let sum: f64 = w.iter().sum();
        (first, w.iter().map(|w| (w / sum * (1 << BITS) as f64).round() as i64).collect())
    }).collect()
}
const BITS: usize = 22;

fn resize(rgb: &[u8], high: usize, wide: usize, h: usize, w: usize) -> Vec<u8> {
    let mix = |weights: &[i64], at: &dyn Fn(usize) -> u8| {
        let sum: i64 = weights.iter().enumerate().map(|(j, w)| w * at(j) as i64).sum();
        ((sum + (1 << (BITS - 1))) >> BITS).clamp(0, 255) as u8
    };
    let mut rows = rgb.to_vec();
    if w != wide {
        let to = weights(wide, w);
        rows = vec![0; high * w * 3];
        rows.par_chunks_exact_mut(w * 3).zip(rgb.par_chunks_exact(wide * 3)).for_each(|(out, row)| {
            for (out, (first, ws)) in out.chunks_exact_mut(3).zip(&to) {
                (0..3).for_each(|c| out[c] = mix(ws, &|j| row[(first + j) * 3 + c]));
            }
        });
    }
    if h == high {
        return rows;
    }
    let mut out = vec![0; h * w * 3];
    out.par_chunks_exact_mut(w * 3).zip(weights(high, h)).for_each(|(out, (first, ws))| {
        out.iter_mut().enumerate().for_each(|(x, out)| *out = mix(&ws, &|j| rows[(first + j) * w * 3 + x]));
    });
    out
}

/// A matrix and what is added after it.
#[derive(Default)]
pub struct Dense {
    /// [outputs][inputs]
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Dense {
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let (n, m) = (self.w.len() / self.b.len(), self.b.len());
        let mut out = vec![0.0; x.len() / n * m];
        // a few rows at a time, so that they stay in the CPU's cache while the matrix goes by
        out.par_chunks_mut(m * 32).zip(x.par_chunks(n * 32)).for_each(|(out, x)| {
            for (i, (w, b)) in self.w.chunks_exact(n).zip(&self.b).enumerate() {
                for (out, x) in out.chunks_exact_mut(m).zip(x.chunks_exact(n)) {
                    out[i] = dot(w, x) + b;
                }
            }
        });
        out
    }
}

pub struct Norm {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Norm {
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        out.par_chunks_exact_mut(W).for_each(|x| {
            let mean = x.iter().sum::<f32>() / W as f32;
            x.iter_mut().for_each(|x| *x -= mean);
            let by = 1.0 / (dot(x, x) / W as f32 + EPS).sqrt();
            x.iter_mut().zip(&self.w).zip(&self.b).for_each(|((x, w), b)| *x = *x * by * w + b);
        });
        out
    }
}

pub struct Layer {
    pub norms: [Norm; 2],
    pub qkv: Dense,
    pub out: Dense,
    pub up: Dense,
    pub down: Dense,
}

/// The image part's weights, as floats.
pub struct Eye {
    pub patch: Dense,
    positions: Vec<f32>,
    pub layers: Vec<Layer>,
    pub norm: Norm,
    pub merge: [Dense; 2],
    /// the last matrix's bias once more
    pub merged: Vec<f32>,
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (FRAC_2_SQRT_PI / SQRT_2 * (x + 0.044715 * x * x * x)).tanh())
}

/// The exact one, that only the end has.
fn gelu(x: f32) -> f32 {
    // Abramowitz and Stegun 7.1.26: the error function to 1.5e-7
    let z = x.abs() as f64 / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = [1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592].iter().fold(0.0, |s, c| (s + c) * t);
    let below = 0.5 * poly * (-z * z).exp();
    (x as f64 * if x > 0.0 { 1.0 - below } else { below }) as f32
}

impl Eye {
    pub fn open(path: &str) -> Result<Self> {
        let g = Gguf::open(path)?;
        let expect = [
            ("clip.vision.embedding_length", W), ("clip.vision.feed_forward_length", FF), ("clip.vision.block_count", DEPTH),
            ("clip.vision.attention.head_count", HEADS), ("clip.vision.patch_size", PATCH), ("clip.vision.projection_dim", N),
            ("clip.vision.spatial_merge_size", 2),
        ];
        for (key, n) in expect {
            ensure!(g.num(key)? == n as f64, "{path}: {key} is {}, not {n}", g.num(key)?);
        }
        let floats = |name: &str, ne: &[usize]| -> Result<Vec<f32>> {
            let t: &Tensor = g.tensor(name)?;
            ensure!(t.ne[..ne.len()] == *ne && t.ne[ne.len()..].iter().all(|n| *n == 1), "{name} is {:?}, not {ne:?}", t.ne);
            let mut v = vec![0.0; ne.iter().product()];
            v.par_chunks_exact_mut(ne[0]).enumerate().for_each(|(r, row)| g.row(t, r, row));
            Ok(v)
        };
        let dense = |name: &str, n: usize, m: usize| anyhow::Ok(Dense { w: floats(&format!("{name}.weight"), &[n, m])?, b: floats(&format!("{name}.bias"), &[m])? });
        let norm = |name: &str| anyhow::Ok(Norm { w: floats(&format!("{name}.weight"), &[W])?, b: floats(&format!("{name}.bias"), &[W])? });
        // for a video's two frames. An image is there twice
        let mut patch = floats("v.patch_embd.weight", &[PATCH, PATCH, 3, W])?;
        patch.iter_mut().zip(floats("v.patch_embd.weight.1", &[PATCH, PATCH, 3, W])?).for_each(|(a, b)| *a += b);
        let layers = (0..DEPTH).map(|l| {
            let t = |name: &str| format!("v.blk.{l}.{name}");
            Ok(Layer {
                norms: [norm(&t("ln1"))?, norm(&t("ln2"))?],
                qkv: dense(&t("attn_qkv"), W, 3 * W)?,
                out: dense(&t("attn_out"), W, W)?,
                up: dense(&t("ffn_up"), W, FF)?,
                down: dense(&t("ffn_down"), FF, W)?,
            })
        });
        Ok(Self {
            patch: Dense { w: patch, b: floats("v.patch_embd.bias", &[W])? },
            positions: floats("v.position_embd.weight", &[W, GRID * GRID])?,
            layers: layers.collect::<Result<_>>()?,
            norm: norm("v.post_ln")?,
            merge: [dense("mm.0", 4 * W, 4 * W)?, dense("mm.2", 4 * W, N)?],
            merged: floats("mm.2.bias", &[N])?,
        })
    }

    /// Adds what the model learnt for each patch's place.
    pub fn stand(&self, p: &Picture, x: &mut [f32]) {
        // the learnt positions, stretched over the picture so that the corners meet
        let on = |at: usize, of: usize| {
            let at = if of > 1 { at as f32 * (GRID - 1) as f32 / (of - 1) as f32 } else { 0.0 };
            let first = (at as usize).min(GRID - 2);
            [(first, 1.0 - (at - first as f32)), (first + 1, at - first as f32)]
        };
        let places: Vec<_> = places(p.high, p.wide).collect();
        x.par_chunks_exact_mut(W).zip(places).for_each(|(x, (row, col))| {
            for (r, a) in on(row, p.high) {
                for (c, b) in on(col, p.wide) {
                    let from = &self.positions[(r * GRID + c) * W..][..W];
                    x.iter_mut().zip(from).for_each(|(x, v)| *x += a * b * v);
                }
            }
        });
    }

    /// The embeddings of a picture's tokens. `tap` sees the patches, and what each layer makes of them.
    pub fn look(&self, p: &Picture, tap: &mut Tap) -> Result<Vec<f32>> {
        let mut x = self.patch.run(&p.patches);
        tap("patches", &x)?;
        self.stand(p, &mut x);
        let turns = turns_2d(p);
        for (l, layer) in self.layers.iter().enumerate() {
            let y = layer.out.run(&attention(&layer.qkv.run(&layer.norms[0].run(&x)), &turns));
            x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
            let mut h = layer.up.run(&layer.norms[1].run(&x));
            h.par_iter_mut().for_each(|h| *h = gelu_tanh(*h));
            x.iter_mut().zip(layer.down.run(&h)).for_each(|(x, y)| *x += y);
            tap(&format!("block.{l}"), &x)?;
        }
        let mut h = self.merge[0].run(&self.norm.run(&x));
        h.par_iter_mut().for_each(|h| *h = gelu(*h));
        let out = self.merge[1].run(&h);
        tap("embeds", &out)?;
        Ok(out)
    }
}

/// The cosine and sine that each pair of a head's values is turned by, for all patches.
pub fn turns_2d(p: &Picture) -> Vec<(f32, f32)> {
        // the first half of a head's angles goes by the row, the second by the column
    places(p.high, p.wide)
            .flat_map(|(row, col)| {
                (0..HEAD / 2).map(move |i| {
                    let (at, i) = if i < HEAD / 4 { (row, i) } else { (col, i - HEAD / 4) };
                    let (sin, cos) = (at as f32 * 1e4f32.powf(-2.0 * i as f32 / (HEAD / 2) as f32)).sin_cos();
                    (cos, sin)
                })
            })
            .collect()
}

/// Every patch looks at every other. qkv: [patches][queries, keys, values].
fn attention(qkv: &[f32], turns: &[(f32, f32)]) -> Vec<f32> {
    let n = qkv.len() / (3 * W);
    let mut out = vec![0.0; n * W];
    for h in 0..HEADS {
        let part = |which: usize| -> Vec<f32> { qkv.chunks_exact(3 * W).flat_map(|row| &row[which * W + h * HEAD..][..HEAD]).copied().collect() };
        let [mut q, mut k, v] = [part(0), part(1), part(2)];
        for x in [&mut q, &mut k] {
            for (x, turns) in x.chunks_exact_mut(HEAD).zip(turns.chunks_exact(HEAD / 2)) {
                let (a, b) = x.split_at_mut(HEAD / 2);
                for ((a, b), (cos, sin)) in a.iter_mut().zip(b).zip(turns) {
                    (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
                }
            }
        }
        out.par_chunks_exact_mut(W).zip(q.par_chunks_exact(HEAD)).for_each(|(out, q)| {
            let mut score: Vec<f32> = k.chunks_exact(HEAD).map(|k| dot(q, k) / (HEAD as f32).sqrt()).collect();
            let most = score.iter().copied().fold(f32::MIN, f32::max);
            score.iter_mut().for_each(|s| *s = (*s - most).exp());
            let sum: f32 = score.iter().sum();
            let out = &mut out[h * HEAD..][..HEAD];
            for (v, s) in v.chunks_exact(HEAD).zip(&score) {
                out.iter_mut().zip(v).for_each(|(out, v)| *out += s / sum * v);
            }
        });
    }
    out
}

/// How far `ours` is off, as part of the whole.
fn off(ours: &[f32], right: &[f32]) -> f64 {
    let sum = |v: &mut dyn Iterator<Item = f64>| v.map(|v| v * v).sum::<f64>().sqrt();
    sum(&mut ours.iter().zip(right).map(|(a, b)| (a - b) as f64)) / sum(&mut right.iter().map(|v| *v as f64))
}

/// Sees the patches, and what each layer makes of them.
pub type Tap<'a> = dyn FnMut(&str, &[f32]) -> Result<()> + 'a;
/// Makes embeddings of a picture.
pub type Look<'a> = dyn FnMut(&Picture, &mut Tap) -> Result<Vec<f32>> + 'a;

/// Compares with what the authors' code has made of DIR/NAME-0.png ..: `case` is DIR/NAME.safetensors.
pub fn compare(case: &str, most_off: f64, look: &mut Look) -> Result<()> {
    const PIXELS: f64 = 0.004;
    let right = crate::model::tensors::Tensors::open(case)?;
    let stem = case.strip_suffix(".safetensors").context("a case is NAME.safetensors")?;
    let grid = right.numbers("grid")?;
    let pixels = right.floats("pixels")?;
    let mut at = 0;
    for (i, g) in grid.chunks_exact(3).enumerate() {
        let path = format!("{stem}-{i}.png");
        let mut p = Picture::open(&std::fs::read(&path).with_context(|| path.clone())?, USUAL)?;
        ensure!([1, p.high, p.wide] == *g, "{path} is {}x{} patches, not {g:?}", p.high, p.wide);
        let count = p.high * p.wide;
        // the authors' has two frames of each channel: both are the picture
        let theirs: Vec<f32> = pixels[at * RAW * 2..(at + count) * RAW * 2].chunks_exact(2 * PATCH * PATCH).flat_map(|c| &c[..PATCH * PATCH]).copied().collect();
        let most = p.patches.iter().zip(&theirs).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let pixels_off = off(&p.patches, &theirs);
        ensure!(pixels_off < PIXELS, "{path}: pixels are {pixels_off:.5} off");
        // the layers get the same pixels, so that only they are compared
        p.patches = theirs;
        let start = std::time::Instant::now();
        let (mut worst, mut last) = ((0.0, String::new()), 0.0);
        look(&p, &mut |name, ours| {
            let width = ours.len() * if name == "embeds" { 4 } else { 1 } / count;
            let from = if name == "embeds" { at / 4 } else { at };
            let right = &right.floats(name)?[from * width..][..ours.len()];
            last = off(ours, right);
            if last > worst.0 {
                worst = (last, name.to_string());
            }
            ensure!(last < most_off, "{path}: {name} is {last:.5} off");
            Ok(())
        })?;
        println!(
            "{path}: {} tokens, pixels {pixels_off:.5} off (one by {:.0} of 255), worst layer {:.6} ({}), embeddings {last:.6}, {:.1} s",
            count / 4, most * 127.5, worst.0, worst.1, start.elapsed().as_secs_f64()
        );
        at += count;
    }
    ensure!(at * RAW * 2 == pixels.len(), "{case} has more images than {at} patches");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_the_models() {
        // what Qwen2VLImageProcessor makes of them
        assert_eq!(fit(800, 1280, USUAL), (800, 1280));
        assert_eq!(fit(14, 20, USUAL), (224, 320));
        assert_eq!(fit(2000, 3000, USUAL), (1152, 1760));
        assert_eq!(fit(120, 1600, USUAL), (128, 1600));
    }

    #[test]
    fn any_size_fits() {
        for (h, w) in [(1, 1), (1, 9000), (30000, 2), (17, 17), (5000, 5000), (33, 6600), (100_000, 100_000)] {
            for most in [0, 100, USUAL, usize::MAX / SIDE / SIDE] {
                let (a, b) = fit(h, w, most);
                assert!(a > 0 && b > 0 && a % SIDE == 0 && b % SIDE == 0, "{h}x{w}: {a}x{b}");
                assert!(a * b <= (most.clamp(FEWEST, MOST) + LONGEST * 2) * SIDE * SIDE, "{h}x{w} in {most}: {a}x{b}");
            }
        }
    }

    #[test]
    fn four_patches_a_token() {
        let p: Vec<_> = places(4, 4).collect();
        assert_eq!(p[..6], [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3)]);
        assert_eq!(p[8], (2, 0));
    }

    #[test]
    fn images_have_places() {
        let mut views = Views::default();
        let view = |high: usize, wide: usize| View { high, wide, embeds: vec![0.0; high * wide * N] };
        let mut text = vec![1, 2];
        text.extend(views.add(u64::MAX, view(2, 3)).unwrap());
        text.push(3);
        text.extend(views.add(7, view(2, 1)).unwrap());
        text.push(4);
        let mut places: Vec<Site> = vec![];
        for (i, &t) in text.iter().enumerate() {
            views.check(t).unwrap();
            places.push(views.place(i.checked_sub(1).map(|b| (text[b], places[b])), t).unwrap());
        }
        let right = [[0; 3], [1; 3], [2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4], [5; 3], [6, 6, 6], [6, 7, 6], [8; 3]];
        assert_eq!(places, right);
        assert_eq!(text.iter().filter(|t| plain(**t) == PAD).count(), 8);
        assert!(views.check(token(8, 0)).is_err() && views.check(token(7, 2)).is_err() && views.check(VOCAB).is_err());
    }

    #[test]
    fn turns_go_by_time_row_and_column() {
        let of = |place| turns(place, 1e7).take(NROT / 2).collect::<Vec<_>>();
        let zero = of([0; 3]);
        let moved = [[9, 0, 0], [0, 9, 0], [0, 0, 9]].map(|p| of(p).iter().zip(&zero).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect::<Vec<_>>());
        // the slowest turn too little to see in a cosine
        assert_eq!(moved[0][..4], [0, 3, 6, 9]);
        assert_eq!(moved[1][..4], [1, 4, 7, 10]);
        assert_eq!(moved[2][..4], [2, 5, 8, 11]);
    }

    #[test]
    fn one_color_stays() {
        let p = Picture::from_rgb(&[200; 50 * 90 * 3], 50, 90, USUAL).unwrap();
        assert!(p.patches.iter().all(|v| *v == 200.0 / 127.5 - 1.0));
    }

    #[test]
    fn broken_ones_are_errors() {
        assert!(Picture::open(b"", USUAL).is_err());
        assert!(Picture::open(b"\x89PNG\r\n\x1a\nno more", USUAL).is_err());
    }
}
