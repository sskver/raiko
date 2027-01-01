//! Every size that the kernels and the program that starts them must agree on. Both compile this file, so a size is
//! written once. They are fixed when raiko is built, which is what lets the kernels be fast; `Model::open` compares them
//! with the model file. Which layer does what is not here: the file says so.
//!
//! For a model of the same parts in other sizes: change them here, build, and run `raiko test`. The assertions at the end
//! name kernels that only work with the sizes they have now. A new kind of layer needs a kernel, a `Kind` in src/model/mod.rs
//! and its place in src/model/reference.rs, src/engine/mod.rs and src/engine/read.rs.
#![allow(dead_code)]

// ---- the model ----

// Qwen4-35B-A3B, or Qwen3.8-Flash-Next with the feature `flash`
const FLASH: bool = cfg!(feature = "flash");
const fn size(small: usize, flash: usize) -> usize {
    if FLASH { flash } else { small }
}

pub const N: usize = size(2048, 2560); // width
pub const HC: usize = 4; // hyper-connection streams
pub const D: usize = N * HC;
pub const LR: usize = size(256, 320); // the hyper-connections' low rank
pub const VOCAB: usize = 248320;

pub const NEXP: usize = size(256, 512);
pub const TOPK: usize = size(8, 10);
pub const FF: usize = size(512, 640);

// recurrent layers: key heads, value heads, head size, convolution channels (q, k, v)
pub const NKH: usize = 16;
pub const NVH: usize = size(32, 48);
pub const HS: usize = 128;
pub const NCH: usize = (2 * NKH + NVH) * HS;

// attention layers: query heads, key/value heads, head size, rotated values
pub const NQH: usize = size(16, 24);
pub const NKV: usize = 2;
pub const HD: usize = 256;
pub const NROT: usize = 64;

// their sparse index: heads, head size, tokens a block
pub const IXH: usize = 4;
pub const IXD: usize = 128;
pub const POOL: usize = 4;

// rows of the matrices with several outputs: a layer's input matrix, the index's, the n-gram layer's, the router's with
// the shared expert's gate
pub const RECURRENT_ROWS: usize = NCH + NVH * HS;
pub const ATTENTION_ROWS: usize = NQH * 2 * HD + 2 * NKV * HD;
pub const INDEX_ROWS: usize = (IXH + 1) * IXD;
pub const NGRAM_ROWS: usize = D + N;
/// Experts of a token, the shared one included.
pub const PICKS: usize = TOPK + 1;

// ---- how raiko works ----

/// Tokens a short pass can take.
pub const MAXT: usize = 8;
/// Or exactly this many: the matrices take them at once, all else in two halves.
pub const WIDE: usize = 2 * MAXT;
/// Rows of the rings with the last tokens' n-gram values and raw index keys, a position's at position % RING.
pub const RING: usize = 2048;
/// The same for the recurrent layers' convolutions. Nothing has to move this way, and dropping the last few tokens takes
/// no work.
pub const HISTORY: usize = 32;
/// What a token does to a recurrent head's state: its key, delta for every column, and the factor.
pub const LOG: usize = 2 * HS + 4;
/// Rows for a GPU block of the experts' `down`, 16 threads each: 79 blocks for 80 cores.
pub const DOWN_ROWS: usize = 26;
/// Ints before the experts in what `route` leaves for the other two kernels.
pub const PLAN: usize = 4;
/// GPU blocks of `route`: 8 rows each of the router and the shared expert's gate, then of its two matrices.
pub const ROUTE_BLOCKS: usize = NEXP / 8 + 1 + FF / 8;
/// DSpine 2: the tokens it drafts, those its bridges choose from, and how many of them count.
pub const SPINE_ROWS: usize = 7;
/// The tokens the drafter may choose: the first ones, and the last, which are the special ones. Common ones have low numbers: in 15 steps
/// of an agent 0.05% were neither among these nor earlier in the text.
pub const SPINE_WORDS: usize = 96 * 1024;
pub const SPINE_SPECIAL: usize = 320;
/// Values that share a weight of its small convolutions, and how many such groups there are.
pub const SPINE_GROUP: usize = 16;
pub const SPINE_GROUPS: usize = N / SPINE_GROUP;
pub const SPINE_CORE: usize = 8192;
pub const SPINE_PICKS: usize = 16;
/// Tokens its last part chooses from, how many of those a draft can come from, and the numbers it leaves of each draft.
pub const SPINE_CANDIDATES: usize = 256;
/// The same for the model's own head, which has to be sure of its best.
pub const CANDIDATES: usize = 512;
pub const SPINE_BEST: usize = 20;
pub const SPINE_OUT: usize = 3 + 2 * SPINE_BEST;
/// Steps of how sure it is of a draft: tenths up to 0.9, then up to 0.97 and 1.
pub const SPINE_SURE: usize = 11;
/// Its value head's number in the model's recurrent states. It has the two that share a key head next to each other; in a
/// GGUF, and so in raiko, they are NKH apart. Mixed up, all still runs, and drafts worse.
pub const fn spine_head(h: usize) -> usize {
    h / 2 + h % 2 * NKH
}
/// Bytes of a token's keys in an attention layer, and of its values: f16, or int8 with an f16 scale for each head. The room behind the
/// scales is for loads of 16 bytes.
pub const KV_ROW: usize = NKV * HD * 2;
pub const KV_ROW_8: usize = (NKV * HD + NKV * 2).next_multiple_of(16);
/// Tokens that `chunk_run` takes at once.
pub const CHUNK: usize = 64;
/// GPU blocks that share the cells of a token and a key/value head: 32 with cells, and one for the newest.
pub const SHARES: usize = 33;
/// The same for a pair of tokens (`attention_pair`), 64 cells after 64 in turn. Each leaves only one result, for what a
/// result takes to write and read is worth 64 cells.
pub const PAIR_SHARES: usize = 12;
/// Lanes that share a row of logits (kernels/top.rs).
pub const LANES: usize = 4096;

// what a GPU block of kernels/tile.rs takes: tokens, rows, values of a row at a time; bytes from a row to the next (8
// values more, so that the lanes read other banks), and of a stage; and how much larger it makes the weights, which
// would lose bits as f16
pub const TILE: usize = 192;
pub const TILE_ROWS: usize = 128;
pub const TILE_VALUES: usize = 64;
pub const TILE_PITCH: usize = (TILE_VALUES + 8) * 2;
pub const TILE_STAGE: usize = (TILE + TILE_ROWS) * TILE_PITCH;
pub const TILE_GAIN: f32 = 64.0;
/// The most tokens of a block of kernels/few.rs.
pub const FEW: usize = 32;
/// Where kernels/few.rs leaves the sums of the second half of the columns, if it takes the halves apart: after so many tokens.
pub const SPLIT: usize = 320;
/// Rows of beta and alpha, and of the router, with the empty ones that fill the tile.
/// Rows of a hyper-connection's down matrix in long passes, the same way.
pub const LOW_ROWS: usize = LR.next_multiple_of(TILE_ROWS);
pub const GATE_ROWS: usize = (2 * NVH).next_multiple_of(TILE_ROWS);
pub const ROUTER_ROWS: usize = (NEXP + 1).next_multiple_of(TILE_ROWS);

// the image part: its width, its heads and theirs, how much room a head's values get so that they fill tensor cores, and
// the width in between, with the empty rows that fill a tile
pub const EYE_W: usize = 1152;
pub const EYE_HEADS: usize = 16;
pub const EYE_HEAD: usize = EYE_W / EYE_HEADS;
pub const EYE_ROOM: usize = EYE_HEAD.next_multiple_of(16);
pub const EYE_FF: usize = 4304usize.next_multiple_of(TILE_ROWS);

// What the kernels take for granted, and would silently get wrong with other sizes.
#[cfg(not(feature = "flash"))]
const _: () = {
    assert!(N.is_multiple_of(1024) && FF.is_multiple_of(256), "rows are split into chunks of 512 and 32 values");
    assert!(HC == 4 && LR.is_multiple_of(TILE_ROWS), "kernels/read.rs reads 4 inject weights at once, and tiles do the rest of down");
    assert!(HS == 128 && NVH == 32 && NKH == 16, "kernels/recurrent.rs is laid out for these heads");
    assert!(NQH == 8 * NKV && HD == 256, "8 query heads of two tokens fill the tensor cores' 16 rows");
    assert!(IXH == 4 && IXD == 128, "kernels/choose.rs puts 4 heads into a matrix");
    assert!(NEXP <= 256 && TOPK == 8, "an expert's number is a byte, and a lane has a pick");
    assert!(HISTORY >= WIDE + 3 && CHUNK == 64, "three rows of history before a short pass; 8 warps in kernels/chunks.rs");
    assert!(NVH == 2 * NKH, "chunk_solve does two value heads at once");
};
