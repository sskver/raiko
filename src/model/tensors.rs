//! Safetensors files, as the drafters come in.

use std::collections::HashMap;
use std::fs::File;

use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use memmap2::Mmap;
use rayon::prelude::*;

pub struct Tensors {
    map: Mmap,
    /// the type of its values, and the bytes they take
    tensors: HashMap<String, (String, std::ops::Range<usize>)>,
}

impl Tensors {
    pub fn open(path: &str) -> Result<Self> {
        let file = File::open(path).with_context(|| path.to_string())?;
        // SAFETY: nobody changes a model file while we run
        let map = unsafe { Mmap::map(&file)? };
        let size = map.first_chunk().map(|n| u64::from_le_bytes(*n) as usize).context("an empty file")?;
        let head = map.get(8..).and_then(|m| m.get(..size)).with_context(|| format!("the header of {path} is cut off"))?;
        let head: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(head)?;
        let mut tensors = HashMap::new();
        for (name, t) in head.iter().filter(|(name, _)| *name != "__metadata__") {
            let at = |i: usize| t["data_offsets"][i].as_u64().map(|v| v as usize + 8 + size).context("a tensor without a place");
            let place = at(0)?..at(1)?;
            ensure!(place.start <= place.end && place.end <= map.len(), "{name} is cut off");
            tensors.insert(name.clone(), (t["dtype"].as_str().unwrap_or_default().to_string(), place));
        }
        Ok(Self { map, tensors })
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }
    fn get(&self, name: &str) -> Result<(&str, &[u8])> {
        let (kind, place) = self.tensors.get(name).with_context(|| format!("the drafter has no {name}"))?;
        Ok((kind, &self.map[place.clone()]))
    }
    /// The bytes of a tensor that must have `expect` dtype.
    pub fn bytes(&self, name: &str, expect: &str) -> Result<&[u8]> {
        let (kind, bytes) = self.get(name)?;
        ensure!(kind == expect, "{name} is {kind}, not {expect}");
        Ok(bytes)
    }
    /// The bytes of a tensor that must be bf16.
    pub fn raw(&self, name: &str) -> Result<&[u8]> {
        self.bytes(name, "BF16")
    }
    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let (kind, bytes) = self.get(name)?;
        Ok(match kind {
            "BF16" => bytes.par_chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            "F32" => bytes.par_chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            _ => bail!("{name} is {kind}, not floats"),
        })
    }
    pub fn numbers(&self, name: &str) -> Result<Vec<usize>> {
        let (kind, bytes) = self.get(name)?;
        let size = match kind {
            "I32" => 4,
            "I64" => 8,
            _ => bail!("{name} is {kind}, not whole numbers"),
        };
        // none are negative
        Ok(bytes.chunks_exact(size).map(|b| b.iter().rev().fold(0, |n, b| n << 8 | *b as usize)).collect())
    }
}
