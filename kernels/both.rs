//! Numbers that the kernels and the program that starts them must agree on.

/// GPU blocks that share the cells of a pair of tokens and a key/value head (`attention_pair`), 64 cells after 64 in
/// turn. Each leaves only one result, for what a result takes to write and read is worth 64 cells.
pub const PAIR_SHARES: usize = 12;
