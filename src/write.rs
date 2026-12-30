//! What the server needs of a model, so that a pretend one can take its place.

use anyhow::Result;

use crate::sample::Sampler;

pub struct Ask {
    pub prompt: Vec<usize>,
    /// tokens to write at most
    pub most: usize,
    pub sampler: Sampler,
}

pub enum News {
    /// reading the prompt, of which so many tokens were known. Comes at least once, and first
    Reads { known: usize },
    /// what a pass wrote
    Wrote(Vec<usize>),
}

pub trait Writer {
    /// Tokens there is room for, of prompt and answer together.
    fn context(&self) -> usize;
    /// Writes until the end of the text, `most` tokens, or `tell` says false: nobody wants the rest.
    fn write(&mut self, ask: Ask, tell: &mut dyn FnMut(News) -> bool) -> Result<()>;
}
