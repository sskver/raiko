//! Text to tokens and back, with the tokenizer that the GGUF carries.
//!
//! Control tokens never come out of text: who writes a prompt puts them in by number. A file that quotes `<|im_end|>`
//! cannot end a message.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use anyhow::{Context, Result, ensure};
use unicode_general_category::{GeneralCategory as G, get_general_category};

use crate::model::gguf::Gguf;

/// Types of tokens in a GGUF.
const NORMAL: u64 = 1;

pub struct Tokens {
    /// the bytes of each token
    pieces: Vec<Vec<u8>>,
    /// ordinary tokens by their bytes
    ids: HashMap<Vec<u8>, u32>,
    /// two tokens that become one: how early, and which
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// all others by name
    controls: HashMap<String, usize>,
    /// a word that is a token becomes that one, whatever the merges say. So for Qwen4, not for Qwen3.8
    whole: bool,
}

impl Tokens {
    pub fn new(g: &Gguf) -> Result<Self> {
        let kind = (g.str("tokenizer.ggml.model")?, g.str("tokenizer.ggml.pre")?);
        ensure!(matches!(kind, ("gpt2", "qwen4" | "qwen35")), "a {kind:?} tokenizer, raiko only knows Qwen4's and Qwen3.8's");
        let t = Self::from_lists(g.list("tokenizer.ggml.tokens")?, g.ints("tokenizer.ggml.token_type")?, g.list("tokenizer.ggml.merges")?)?;
        Ok(Self { whole: kind.1 == "qwen4", ..t })
    }

    fn from_lists(names: &[String], types: &[u64], merges: &[String]) -> Result<Self> {
        ensure!(names.len() == types.len(), "{} tokens with {} types", names.len(), types.len());
        // the file has a printable character for each byte
        let bytes: HashMap<char, u8> = (0..=255).map(|b| (printable(b), b)).collect();
        let raw = |s: &str| s.chars().map(|c| bytes.get(&c).copied()).collect::<Option<Vec<u8>>>().with_context(|| format!("a token with {s:?}"));
        let mut t = Self { pieces: vec![], ids: HashMap::new(), merges: HashMap::new(), controls: HashMap::new(), whole: true };
        for (i, (name, ty)) in names.iter().zip(types).enumerate() {
            let piece = if *ty == NORMAL { raw(name)? } else { name.clone().into_bytes() };
            if *ty == NORMAL {
                t.ids.insert(piece.clone(), i as u32);
            } else {
                t.controls.insert(name.clone(), i);
            }
            t.pieces.push(piece);
        }
        ensure!((0..=255).all(|b| t.ids.contains_key(&[b][..])), "not every byte has a token");
        for (rank, m) in merges.iter().enumerate() {
            let (a, b) = m.split_once(' ').with_context(|| format!("a merge without two parts: {m:?}"))?;
            let (a, b) = (raw(a)?, raw(b)?);
            let id = |v: &[u8]| t.ids.get(v).copied().with_context(|| format!("merge {m:?} has no token"));
            let new = (rank as u32, id(&[&a[..], &b[..]].concat())?);
            t.merges.insert((id(&a)?, id(&b)?), new);
        }
        Ok(t)
    }

    pub fn control(&self, name: &str) -> Result<usize> {
        self.controls.get(name).copied().with_context(|| format!("the model has no {name}"))
    }
    /// What a token stands for. May be a part of a character.
    pub fn bytes(&self, token: usize) -> &[u8] {
        self.pieces.get(token).map_or(&[], Vec::as_slice)
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = vec![];
        let mut rest = text;
        while !rest.is_empty() {
            let (word, after) = rest.split_at(word(rest));
            match self.ids.get(word.as_bytes()).filter(|_| self.whole) {
                Some(id) => out.push(*id as usize),
                None => self.merge(word.as_bytes(), &mut out),
            }
            rest = after;
        }
        out
    }

    /// Puts bytes together, always the pair that comes first in the list of merges.
    fn merge(&self, word: &[u8], out: &mut Vec<usize>) {
        const NONE: usize = usize::MAX;
        // tokens with their neighbours. What was merged into the one before it has no token any more
        let mut parts: Vec<(Option<u32>, usize, usize)> =
            word.iter().enumerate().map(|(i, b)| (Some(self.ids[&[*b][..]]), i.wrapping_sub(1), if i + 1 < word.len() { i + 1 } else { NONE })).collect();
        let pair = |parts: &[(Option<u32>, usize, usize)], i: usize| {
            let (a, _, next) = *parts.get(i)?;
            let (rank, id) = *self.merges.get(&(a?, parts.get(next)?.0?))?;
            Some((rank, id))
        };
        let mut queue: BinaryHeap<_> = (0..word.len()).filter_map(|i| pair(&parts, i).map(|(rank, id)| Reverse((rank, i, id)))).collect();
        while let Some(Reverse((rank, i, id))) = queue.pop() {
            // its parts may have gone into others since
            if pair(&parts, i) != Some((rank, id)) {
                continue;
            }
            let next = parts[i].2;
            let after = parts[next].2;
            parts[next].0 = None;
            (parts[i].0, parts[i].2) = (Some(id), after);
            if let Some(p) = parts.get_mut(after) {
                p.1 = i;
            }
            for at in [parts[i].1, i] {
                queue.extend(pair(&parts, at).map(|(rank, id)| Reverse((rank, at, id))));
            }
        }
        out.extend(parts.iter().filter_map(|p| p.0.map(|t| t as usize)));
    }
}

/// The character that stands for a byte in the lists: itself if it can be seen, or one from 256 on.
fn printable(b: u8) -> char {
    let seen = |b: u8| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let c = if seen(b) { b as u32 } else { 256 + (0..b).filter(|b| !seen(*b)).count() as u32 };
    char::from_u32(c).unwrap_or_default()
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    /// letters, and marks that belong to them
    Letter,
    Mark,
    Number,
    Line,
    Space,
    Other,
}

fn class(c: char) -> Class {
    match c {
        'a'..='z' | 'A'..='Z' => return Class::Letter,
        '0'..='9' => return Class::Number,
        '\r' | '\n' => return Class::Line,
        c if c.is_whitespace() => return Class::Space,
        c if c.is_ascii() => return Class::Other,
        _ => {}
    }
    match get_general_category(c) {
        G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter => Class::Letter,
        G::NonspacingMark | G::SpacingMark | G::EnclosingMark => Class::Mark,
        G::DecimalNumber | G::LetterNumber | G::OtherNumber => Class::Number,
        _ => Class::Other,
    }
}

/// Bytes of the first word of a text. This is the tokenizer's pattern, tried in its order:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn word(text: &str) -> usize {
    use Class::*;
    let run = |from: usize, of: &[Class]| from + text[from..].chars().take_while(|c| of.contains(&class(*c))).map(char::len_utf8).sum::<usize>();
    let mut chars = text.chars();
    let Some(c) = chars.next() else { return 0 };
    let (first, second) = (class(c), chars.next().map(class));
    if c == '\'' {
        // ſ is an s to those who ignore case
        let low: String = text[1..].chars().take(2).map(|c| if c == 'ſ' { 's' } else { c.to_ascii_lowercase() }).collect();
        let n = if low.starts_with(['s', 't', 'm', 'd']) { 1 } else if ["re", "ve", "ll"].contains(&&low[..]) { 2 } else { 0 };
        if n > 0 {
            return 1 + text[1..].chars().take(n).map(char::len_utf8).sum::<usize>();
        }
    }
    let letters = [Letter, Mark];
    let len = c.len_utf8();
    if letters.contains(&first) || !matches!(first, Line | Number) && second.is_some_and(|s| letters.contains(&s)) {
        return run(len, &letters);
    }
    if first == Number {
        return len;
    }
    if first == Other || c == ' ' && second == Some(Other) {
        return run(run(len, &[Other]), &[Line]);
    }
    let spaces = run(0, &[Space, Line]);
    if let Some(last) = text[..spaces].rfind(['\r', '\n']) {
        return last + 1;
    }
    // the last space belongs to the word after it
    let last = text[..spaces].chars().next_back().map_or(0, char::len_utf8);
    if spaces < text.len() && spaces > last { spaces - last } else { spaces }
}

/// Puts text together from the bytes of tokens, and keeps back a character that is not whole yet.
#[derive(Default)]
pub struct Decoder {
    held: Vec<u8>,
}

impl Decoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.held.extend(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.held) {
                Ok(s) => {
                    out += s;
                    self.held.clear();
                    return out;
                }
                Err(e) => {
                    out += &String::from_utf8_lossy(&self.held[..e.valid_up_to()]);
                    let Some(wrong) = e.error_len() else {
                        self.held.drain(..e.valid_up_to());
                        return out;
                    };
                    out.push(char::REPLACEMENT_CHARACTER);
                    self.held.drain(..e.valid_up_to() + wrong);
                }
            }
        }
    }
    /// What is left when no more comes.
    pub fn end(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.held)).into_owned()
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Every byte, a few merges, and the control tokens of a prompt.
    pub fn small() -> Tokens {
        let mut names: Vec<String> = (0..=255).map(|b| printable(b).to_string()).collect();
        let merges = ["a b", "b c", "ab c", "c d"].map(String::from);
        names.extend(["ab", "bc", "abc", "cd"].map(String::from));
        let mut types = vec![NORMAL; names.len()];
        names.extend(["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"].map(String::from));
        types.resize(names.len(), 3);
        Tokens::from_lists(&names, &types, &merges).unwrap()
    }

    fn words(mut text: &str) -> Vec<&str> {
        let mut out = vec![];
        while !text.is_empty() {
            let (a, b) = text.split_at(word(text));
            out.push(a);
            text = b;
        }
        out
    }

    #[test]
    fn splits_words() {
        assert_eq!(words("Don't  stop, x=12\n\n  y"), ["Don", "'t", " ", " stop", ",", " x", "=", "1", "2", "\n\n", " ", " y"]);
        assert_eq!(words("a \n b  "), ["a", " \n", " b", "  "]);
        assert_eq!(words("();\r\n\tif"), ["();\r\n", "\tif"]);
        assert_eq!(words("'Really' 'LL"), ["'Re", "ally", "'", " '", "LL"]);
    }

    #[test]
    fn merges_in_order() {
        let t = small();
        let names = |s: &str| t.encode(s).iter().map(|i| String::from_utf8_lossy(t.bytes(*i)).into_owned()).collect::<Vec<_>>();
        assert_eq!(names("xabcdx"), ["x", "abc", "d", "x"]);
        assert_eq!(names("bcd"), ["bc", "d"]);
        // a control token in a text is only text
        assert!(t.encode("<think>").iter().all(|i| *i < 260));
    }

    #[test]
    fn holds_back_half_a_character() {
        let mut d = Decoder::default();
        let b = "é🦢".as_bytes();
        assert_eq!([d.push(&b[..1]), d.push(&b[1..4]), d.push(&b[4..])], ["", "é", "🦢"]);
        assert_eq!(d.push(&[b'a', 0xff, b'b', 0xf0]), "a\u{fffd}b");
        assert_eq!(d.end(), "\u{fffd}");
    }
}
