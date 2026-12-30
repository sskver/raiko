//! Qwen4-35B-A3B, and nothing else.

use std::collections::BTreeMap;

use anyhow::{Result, ensure};

use crate::gguf::{Gguf, Tensor};

pub const N: usize = 2048; // width
pub const HC: usize = 4; // hyper-connection streams
pub const D: usize = N * HC;
pub const LR: usize = 256; // the hyper-connections' low rank
pub const NL: usize = 40;
pub const VOCAB: usize = 248320;

pub const NEXP: usize = 256;
pub const TOPK: usize = 8;
pub const FF: usize = 512;

// recurrent layers: key heads, value heads, head size, convolution channels (q, k, v)
pub const NKH: usize = 16;
pub const NVH: usize = 32;
pub const HS: usize = 128;
pub const NCH: usize = (2 * NKH + NVH) * HS;

// attention layers: query heads, key/value heads, head size, rotated values
pub const NQH: usize = 16;
pub const NKV: usize = 2;
pub const HD: usize = 256;
pub const NROT: usize = 64;

// their sparse index: heads, head size, tokens a block, blocks kept
pub const IXH: usize = 4;
pub const IXD: usize = 128;
pub const POOL: usize = 4;
pub const KEEP: usize = 512;

// n-gram embedding
pub const PLE_LAYER: usize = 1;
pub const PLE_HEADS: usize = 16;
pub const PLE_DIM: usize = 128;

pub fn is_attention(layer: usize) -> bool {
    layer % 4 == 3
}

/// Tokens in the longest n-gram.
pub const NGRAM: usize = 3;

pub struct Model {
    pub gguf: Gguf,
    pub eps: f32,
    pub rope_base: f32,
}

impl Model {
    /// Fails unless every size is the one above.
    pub fn open(path: &str) -> Result<Self> {
        let gguf = Gguf::open(path)?;
        let arch = gguf.str("general.architecture")?;
        ensure!(arch == "qwen4exp", "a {arch} model, raiko only runs Qwen4-35B-A3B");
        for (key, want) in [
            ("block_count", NL + 1), // the last one is the MTP layer
            ("embedding_length", N),
            ("attention.head_count", NQH),
            ("attention.head_count_kv", NKV),
            ("attention.key_length", HD),
            ("rope.dimension_count", NROT),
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
        let m = Self {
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

    /// The n-gram embedding of the last token, for which NGRAM tokens are enough: 2- and 3-grams, hashed into rows of a table.
    pub fn ngram(&self, tokens: &[usize]) -> Result<Vec<f32>> {
        let g = &self.gguf;
        let mult = g.ints("qwen4exp.ple.layer_multipliers")?;
        let offset = g.ints("qwen4exp.ple.head_offsets")?;
        let size = g.ints("qwen4exp.ple.head_vocab_sizes")?;
        let eos = g.num("qwen4exp.ple.eos_token_id")? as usize;
        let mut back = tokens.iter().rev().copied();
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
        for l in 0..NL {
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
            want.extend(if is_attention(l) {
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
            if l == PLE_LAYER {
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
                check(self.layer(l, name)?, [a, b, c])?;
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
                n if n.starts_with(&format!("blk.{NL}.")) => &mut mtp,
                n if n.contains("_exps.") => &mut experts,
                _ => &mut dense,
            } += t.bytes;
        }
        let line = |name: &str, bytes: usize| println!("  {name:<9}{:7.2} GiB", bytes as f64 / (1u64 << 30) as f64);
        // K/V as int8 with an f16 scale per 64 values, and the index's f16 block keys
        let kv = (NL / 4 * (2 * NKV * (HD + 2 * HD / 64) + 2 * IXD / POOL)) << 18;
        let state = (NL - NL / 4) * 4 * (NVH * HS * HS + 3 * NCH);
        println!("{}", self.gguf.str("general.name")?);
        for (ty, bytes) in types {
            line(&format!("{ty:?}"), bytes);
        }
        println!("VRAM");
        line("experts", experts);
        line("dense", dense);
        line("head", head);
        line("state", state);
        line("K/V 256K", kv);
        line("total", experts + dense + head + state + kv);
        println!("RAM");
        line("tables", host);
        println!("not used");
        line("MTP", mtp);
        Ok(())
    }
}
