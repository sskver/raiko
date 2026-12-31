//! Read-only GGUF: maps every shard and indexes tensors by name.

use std::collections::BTreeMap;
use std::fs::File;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;

use crate::model::quant::Type;

pub struct Tensor {
    pub name: String,
    pub ty: Type,
    pub ne: [usize; 4],
    shard: usize,
    offset: usize,
    pub bytes: usize,
}

impl Tensor {
    pub fn rows(&self) -> usize {
        self.ne[1..].iter().product()
    }
}

#[derive(Default)]
pub struct Gguf {
    maps: Vec<Mmap>,
    pub tensors: BTreeMap<String, Tensor>,
    nums: BTreeMap<String, f64>,
    strs: BTreeMap<String, String>,
    ints: BTreeMap<String, Vec<u64>>,
    lists: BTreeMap<String, Vec<String>>,
}

struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.data.len());
        let s = &self.data[self.at..end.context("file ends early")?];
        self.at += n;
        Ok(s)
    }
    fn array<const K: usize>(&mut self) -> Result<[u8; K]> {
        Ok(self.take(K)?.try_into()?)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn len(&mut self) -> Result<usize> {
        Ok(self.u64()?.try_into()?)
    }
    fn string(&mut self) -> Result<String> {
        let n = self.len()?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn number(&mut self, ty: u32) -> Result<f64> {
        Ok(match ty {
            0 | 7 => self.array::<1>()?[0] as f64,
            1 => i8::from_le_bytes(self.array()?) as f64,
            2 => u16::from_le_bytes(self.array()?) as f64,
            3 => i16::from_le_bytes(self.array()?) as f64,
            4 => self.u32()? as f64,
            5 => i32::from_le_bytes(self.array()?) as f64,
            6 => f32::from_le_bytes(self.array()?) as f64,
            10 => self.u64()? as f64,
            11 => i64::from_le_bytes(self.array()?) as f64,
            12 => f64::from_le_bytes(self.array()?),
            _ => bail!("unknown metadata type {ty}"),
        })
    }
}

const STRING: u32 = 8;
const ARRAY: u32 = 9;

impl Gguf {
    /// Opens the file, and the other shards beside it when it is named `-00001-of-0000N`.
    pub fn open(path: &str) -> Result<Self> {
        let mut g = Self::default();
        g.load(path)?;
        if let Some((stem, count)) = path.strip_suffix(".gguf").and_then(|p| p.split_once("-00001-of-")) {
            for i in 2..=count.parse::<usize>().context("shard count in the file name")? {
                g.load(&format!("{stem}-{i:05}-of-{count}.gguf"))?;
            }
        }
        Ok(g)
    }

    fn load(&mut self, path: &str) -> Result<()> {
        let file = File::open(path).with_context(|| format!("cannot open {path}"))?;
        // SAFETY: model files are not changed while raiko runs
        let map = unsafe { Mmap::map(&file) }.with_context(|| format!("cannot map {path}"))?;
        self.parse(&map).with_context(|| format!("reading {path}"))?;
        self.maps.push(map);
        Ok(())
    }

    fn parse(&mut self, data: &[u8]) -> Result<()> {
        let mut c = Cursor { data, at: 0 };
        ensure!(c.take(4)? == b"GGUF", "not a GGUF file");
        let version = c.u32()?;
        ensure!(version == 3, "GGUF version {version}, raiko reads 3");
        let (n_tensors, n_keys) = (c.len()?, c.len()?);
        for _ in 0..n_keys {
            let key = c.string()?;
            match c.u32()? {
                STRING => {
                    let s = c.string()?;
                    self.strs.insert(key, s);
                }
                ARRAY => {
                    let (ty, n) = (c.u32()?, c.len()?);
                    let (mut v, mut texts) = (Vec::new(), Vec::new());
                    for _ in 0..n {
                        match ty {
                            STRING => texts.push(c.string()?),
                            10 | 11 => v.push(c.u64()?), // exact: the n-gram hash needs every bit
                            _ => v.push(c.number(ty)? as i64 as u64),
                        }
                    }
                    if ty == STRING {
                        self.lists.insert(key, texts);
                    } else {
                        self.ints.insert(key, v);
                    }
                }
                ty => {
                    let v = c.number(ty)?;
                    self.nums.insert(key, v);
                }
            }
        }
        let shard = self.maps.len();
        let mut found = Vec::new();
        for _ in 0..n_tensors {
            let name = c.string()?;
            let dims = c.u32()? as usize;
            ensure!(dims <= 4, "{name} has {dims} dimensions");
            let mut ne = [1; 4];
            for n in &mut ne[..dims] {
                *n = c.len()?;
            }
            let ty = Type::from_id(c.u32()?).with_context(|| name.clone())?;
            let bytes = ty.bytes(ne[0]).with_context(|| name.clone())? * ne[1] * ne[2] * ne[3];
            found.push(Tensor { name, ty, ne, shard, offset: c.len()?, bytes });
        }
        let body = c.at.next_multiple_of(32);
        for mut t in found {
            t.offset += body;
            ensure!(t.offset + t.bytes <= data.len(), "{} goes past the end", t.name);
            if let Some(old) = self.tensors.insert(t.name.clone(), t) {
                bail!("{} is there twice", old.name);
            }
        }
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).with_context(|| format!("missing tensor {name}"))
    }
    pub fn data(&self, t: &Tensor) -> &[u8] {
        &self.maps[t.shard][t.offset..t.offset + t.bytes]
    }
    /// Row `r` as floats.
    pub fn row(&self, t: &Tensor, r: usize, out: &mut [f32]) {
        let n = t.bytes / t.rows();
        t.ty.decode(&self.data(t)[r * n..(r + 1) * n], out);
    }
    pub fn num(&self, key: &str) -> Result<f64> {
        self.nums.get(key).copied().with_context(|| format!("missing key {key}"))
    }
    pub fn str(&self, key: &str) -> Result<&str> {
        self.strs.get(key).map(String::as_str).with_context(|| format!("missing key {key}"))
    }
    pub fn ints(&self, key: &str) -> Result<&[u64]> {
        self.ints.get(key).map(Vec::as_slice).with_context(|| format!("missing key {key}"))
    }
    pub fn list(&self, key: &str) -> Result<&[String]> {
        self.lists.get(key).map(Vec::as_slice).with_context(|| format!("missing key {key}"))
    }
}
