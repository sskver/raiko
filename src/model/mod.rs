//! Qwen4-35B-A3B, or Qwen3.8-Flash-Next if raiko was built for that, and nothing else.

pub mod dspine;
pub mod gguf;
pub mod grids;
pub mod image;
pub mod pack;
pub mod quant;
pub mod reference;
pub mod tensors;
pub mod tokens;

use std::collections::BTreeMap;

use anyhow::{Result, bail, ensure};

use crate::model::gguf::{Gguf, Tensor};

pub use crate::shape::*;

/// Index blocks that attention looks at.
pub const KEEP: usize = 512;

// n-gram embedding
pub const PLE_HEADS: usize = 16;
pub const PLE_DIM: usize = N / PLE_HEADS;

/// Tokens in the longest n-gram.
pub const NGRAM: usize = 3;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Recurrent,
    Attention,
}

pub struct Model {
    pub gguf: Gguf,
    /// what each layer mixes tokens with
    pub layers: Vec<Kind>,
    /// the layer before which the n-gram embedding is added
    pub ngram_layer: usize,
    pub eps: f32,
    pub rope_base: f32,
}

impl Model {
    /// Fails unless every size is the one above.
    pub fn open(path: &str) -> Result<Self> {
        let gguf = Gguf::open(path)?;
        let arch = gguf.str("general.architecture")?;
        ensure!(arch == "qwen4exp", "a {arch} model, raiko only runs Qwen4-35B-A3B and Qwen3.8-Flash-Next");
        for (key, want) in [
            ("embedding_length", N),
            ("attention.head_count", NQH),
            ("attention.head_count_kv", NKV),
            ("attention.key_length", HD),
            ("rope.dimension_count", NROT),
            ("expert_feed_forward_length", FF),
            ("expert_shared_feed_forward_length", FF),
            ("attention.indexer.head_count", IXH),
            ("attention.indexer.key_length", IXD),
            ("ssm.group_count", NKH),
            ("ssm.time_step_rank", NVH),
            ("ssm.conv_kernel", 4),
            ("ple.conv_kernel", 4),
            ("ple.ngram_size", NGRAM),
            ("expert_count", NEXP),
            ("expert_used_count", TOPK),
            ("hyper_connection.count", HC),
            ("hyper_connection.low_rank", LR),
            ("ssm.state_size", HS),
            ("attention.indexer.top_k", KEEP * POOL),
        ] {
            let got = gguf.num(&format!("qwen4exp.{key}"))?;
            ensure!(got == want as f64, "{key} is {got}, raiko needs {want}");
        }
        for (key, want) in [("head_offsets", PLE_HEADS), ("head_vocab_sizes", PLE_HEADS), ("layer_multipliers", 3)] {
            ensure!(gguf.ints(&format!("qwen4exp.ple.{key}"))?.len() == want, "ple.{key} does not hold {want} values");
        }
        // the last layers are for MTP, which raiko does not use
        let count = (gguf.num("qwen4exp.block_count")? - gguf.num("qwen4exp.nextn_predict_layers").unwrap_or(0.0)) as usize;
        let layers: Vec<Kind> = match gguf.ints("qwen4exp.attention.recurrent_layers") {
            Ok(r) => {
                ensure!(r.len() >= count, "recurrent_layers says nothing about some of the {count} layers");
                r[..count].iter().map(|r| if *r != 0 { Kind::Recurrent } else { Kind::Attention }).collect()
            }
            // older files say that every so many layers the last one is attention
            Err(_) => {
                let every = gguf.num("qwen4exp.full_attention_interval")? as usize;
                ensure!(every > 0, "full_attention_interval is 0");
                (1..=count).map(|l| if l.is_multiple_of(every) { Kind::Attention } else { Kind::Recurrent }).collect()
            }
        };
        ensure!(count > 0, "a model without layers");
        for (l, ratio) in gguf.ints("qwen4exp.attention.compress_ratios")?.iter().enumerate().take(count) {
            ensure!(layers[l] == Kind::Recurrent || *ratio == POOL as u64, "layer {l} has index blocks of {ratio} tokens, raiko needs {POOL}");
        }
        let ngram = gguf.ints("qwen4exp.ple.layers")?;
        ensure!(ngram.len() == 1 && (1..count as u64).contains(&ngram[0]), "n-gram embeddings at layers {ngram:?}, raiko needs one, not at the first");
        let m = Self {
            ngram_layer: ngram[0] as usize,
            layers,
            eps: gguf.num("qwen4exp.attention.layer_norm_rms_epsilon")? as f32,
            rope_base: gguf.num("qwen4exp.rope.freq_base")? as f32,
            gguf,
        };
        m.check_shapes()?;
        Ok(m)
    }

    pub fn layer(&self, l: usize, name: &str) -> Result<&Tensor> {
        self.gguf.tensor(&format!("blk.{l}.{name}"))
    }

    /// A matrix whose outputs are those of two others, one after the other. Older files have the two instead.
    pub fn joined(&self, l: usize, name: &str) -> Result<Vec<&Tensor>> {
        if let Ok(t) = self.layer(l, name) {
            return Ok(vec![t]);
        }
        let two = match name {
            "attn_qkv_gate.weight" => ["attn_qkv.weight", "attn_gate.weight"],
            "ssm_beta_alpha.weight" => ["ssm_beta.weight", "ssm_alpha.weight"],
            "hc_attn_down_inject.weight" => ["hc_attn_down.weight", "hc_attn_inject.weight"],
            "hc_ffn_down_inject.weight" => ["hc_ffn_down.weight", "hc_ffn_inject.weight"],
            _ => bail!("missing tensor blk.{l}.{name}"),
        };
        two.iter().map(|name| self.layer(l, name)).collect()
    }

    /// The n-gram embedding of the last token, for which NGRAM tokens are enough: 2- and 3-grams, hashed into rows of a table.
    pub fn ngram(&self, tokens: &[usize]) -> Result<Vec<f32>> {
        let g = &self.gguf;
        let mult = g.ints("qwen4exp.ple.layer_multipliers")?;
        let offset = g.ints("qwen4exp.ple.head_offsets")?;
        let size = g.ints("qwen4exp.ple.head_vocab_sizes")?;
        let eos = g.num("qwen4exp.ple.eos_token_id")? as usize;
        let mut back = tokens.iter().rev().map(|t| image::plain(*t));
        let mut hash = (back.next().unwrap_or(eos) as u64).wrapping_mul(mult[0]);
        // from an end of text on back, all tokens read as end of text
        let mut back = back.take_while(|&t| t != eos).chain(std::iter::repeat(eos));

        let table = g.tensor("per_layer_token_embd.weight")?;
        let mut e = vec![0.0; N];
        for (n, e) in e.chunks_exact_mut(PLE_HEADS / 2 * PLE_DIM).enumerate() {
            hash ^= (back.next().unwrap_or(eos) as u64).wrapping_mul(mult[n + 1]);
            for (j, e) in e.chunks_exact_mut(PLE_DIM).enumerate() {
                let h = n * PLE_HEADS / 2 + j;
                g.row(table, (hash % size[h] + offset[h]) as usize, e);
            }
        }
        Ok(e)
    }

    fn check_shapes(&self) -> Result<()> {
        let check = |t: &Tensor, want: [usize; 3]| {
            ensure!(t.ne[..3] == want, "{} is {:?}, raiko needs {want:?}", t.name, &t.ne[..3]);
            Ok(())
        };
        for (name, a, b) in [
            ("token_embd.weight", N, VOCAB),
            ("output.weight", N, VOCAB),
            ("output_hc_norm.weight", D, 1),
            ("output_hc_down.weight", D, LR),
            ("output_hc_up.weight", LR, D),
        ] {
            check(self.gguf.tensor(name)?, [a, b, 1])?;
        }
        let table = self.gguf.tensor("per_layer_token_embd.weight")?;
        ensure!(table.ne[0] == PLE_DIM, "the n-gram table is {} wide, raiko needs {PLE_DIM}", table.ne[0]);
        for (l, kind) in self.layers.iter().enumerate() {
            let mut want = vec![
                ("hc_attn_norm.weight", D, 1, 1),
                ("hc_attn_down_inject.weight", D, LR + HC, 1),
                ("hc_attn_up.weight", LR, D, 1),
                ("hc_ffn_norm.weight", D, 1, 1),
                ("hc_ffn_down_inject.weight", D, LR + HC, 1),
                ("hc_ffn_up.weight", LR, D, 1),
                ("ffn_gate_inp.weight", N, NEXP, 1),
                ("ffn_gate_inp_shexp.weight", N, 1, 1),
                ("ffn_gate_exps.weight", N, FF, NEXP),
                ("ffn_up_exps.weight", N, FF, NEXP),
                ("ffn_down_exps.weight", FF, N, NEXP),
                ("ffn_gate_shexp.weight", N, FF, 1),
                ("ffn_up_shexp.weight", N, FF, 1),
                ("ffn_down_shexp.weight", FF, N, 1),
            ];
            want.extend(if *kind == Kind::Attention {
                vec![
                    ("attn_q.weight", N, NQH * 2 * HD, 1),
                    ("attn_k.weight", N, NKV * HD, 1),
                    ("attn_v.weight", N, NKV * HD, 1),
                    ("attn_output.weight", NQH * HD, N, 1),
                    ("attn_q_norm.weight", HD, 1, 1),
                    ("attn_k_norm.weight", HD, 1, 1),
                    ("indexer.q_proj.weight", N, IXH * IXD, 1),
                    ("indexer.k_proj.weight", N, IXD, 1),
                    ("indexer.q_norm.weight", IXD, 1, 1),
                    ("indexer.k_norm.weight", IXD, 1, 1),
                ]
            } else {
                vec![
                    ("attn_qkv_gate.weight", N, NCH + NVH * HS, 1),
                    ("ssm_beta_alpha.weight", N, 2 * NVH, 1),
                    ("ssm_conv1d.weight", 4, NCH, 1),
                    ("ssm_a", NVH, 1, 1),
                    ("ssm_dt.bias", NVH, 1, 1),
                    ("ssm_norm.weight", HS, 1, 1),
                    ("ssm_out.weight", NVH * HS, N, 1),
                ]
            });
            if l == self.ngram_layer {
                want.extend([
                    ("ple_key.weight", N, D, 1),
                    ("ple_value.weight", N, N, 1),
                    ("ple_conv1d.weight", 4, D, 1),
                    ("ple_norm_key.weight", D, 1, 1),
                    ("ple_norm_query.weight", D, 1, 1),
                    ("ple_norm_conv.weight", D, 1, 1),
                ]);
            }
            for (name, a, b, c) in want {
                let parts = self.joined(l, name)?;
                match parts[..] {
                    [t] => check(t, [a, b, c])?,
                    // the second part's rows: the gate's, the alphas or the inject weights
                    _ => {
                        let second = match name {
                            "attn_qkv_gate.weight" => NVH * HS,
                            "ssm_beta_alpha.weight" => NVH,
                            _ => HC,
                        };
                        check(parts[0], [a, b - second, c])?;
                        check(parts[1], [a, second, c])?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn print_info(&self) -> Result<()> {
        let (mut experts, mut dense, mut head, mut mtp, mut host) = (0, 0, 0, 0, 0);
        let mut types = BTreeMap::new();
        for (name, t) in &self.gguf.tensors {
            *types.entry(t.ty).or_insert(0) += t.bytes;
            *match name.as_str() {
                "per_layer_token_embd.weight" | "token_embd.weight" => &mut host,
                "output.weight" => &mut head,
                n if n.starts_with(&format!("blk.{}.", self.layers.len())) => &mut mtp,
                n if n.contains("_exps.") => &mut experts,
                _ => &mut dense,
            } += t.bytes;
        }
        let line = |name: &str, bytes: usize| println!("  {name:<9}{:7.2} GiB", bytes as f64 / (1u64 << 30) as f64);
        let attention = self.layers.iter().filter(|k| **k == Kind::Attention).count();
        let kv = (attention * 2 * (2 * NKV * HD + IXD / POOL)) << 17;
        let state = (self.layers.len() - attention) * 4 * (NVH * HS * HS + 3 * NCH);
        println!("{}", self.gguf.str("general.name")?);
        for (ty, bytes) in types {
            line(&format!("{ty:?}"), bytes);
        }
        println!("VRAM");
        line("experts", experts);
        line("dense", dense);
        line("head", head);
        line("state", state);
        line("K/V 128K", kv);
        line("total", experts + dense + head + state + kv);
        println!("RAM");
        line("tables", host);
        println!("not used");
        line("MTP", mtp);
        Ok(())
    }
}
