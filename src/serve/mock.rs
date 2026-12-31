//! A pretend model, to test the server without a GPU. It plays texts as the tokens that the real one would write.
//! `mock:NAME` in the last message picks one of them.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, bail};

use crate::engine::write::{Ask, News, Writer};
use crate::model::image::plain;
use crate::model::tokens::{Decoder, Tokens};

const THOUGHTS: &str = "They want to see whether the server works. I only play a text.";

/// Names, and what the answer is after the thoughts.
const PLAYS: [(&str, &str); 9] = [
    ("hello", "Hello from raiko's mock model. No GPU was used for this."),
    ("tool", "I run a command.<tool_call>\n<function=Bash>\n<parameter=command>\necho hello from the mock\n</parameter>\n<parameter=description>\nSay hello\n</parameter>\n</function>\n</tool_call>"),
    ("tools", "<tool_call>\n<function=Bash>\n<parameter=command>\necho one\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=Bash>\n<parameter=command>\necho two\n</parameter>\n</function>\n</tool_call>"),
    ("broken", "This call has no end.<tool_call>\n<function=Bash>\n<parameter=command>\necho\n</function>\n</tool_call>"),
    ("half", "A call that breaks off.<tool_call>\n<function=Bash>\n<parameter=description>\nx\n</parameter>\nnonsense\n</function>\n</tool_call>"),
    ("emoji", "\n\n🦢 👩‍💻 é ő 漢字 🇭🇺\n\n"),
    ("quote", "A prompt ends with `im_end`, and `</b>` ends bold text."),
    ("done", "The tool has answered. That is all."),
    ("fail", ""),
];

pub struct Mock {
    pub t: Arc<Tokens>,
    pub context: usize,
    /// tokens a second
    pub reads: f64,
    pub writes: f64,
    /// conversations it could go on with
    pub seen: Vec<Vec<usize>>,
}

impl Mock {
    /// Tokens of a play, with those of control for their names.
    fn tokens(&self, mut s: &str) -> Result<Vec<usize>> {
        let mut out = vec![];
        while let Some((at, name)) = ["<tool_call>", "</tool_call>"].iter().filter_map(|n| Some((s.find(n)?, n))).min() {
            out.extend(self.t.encode(&s[..at]));
            out.push(self.t.control(name)?);
            s = &s[at + name.len()..];
        }
        out.extend(self.t.encode(s));
        Ok(out)
    }

    /// What came since the last answer.
    fn last(&self, prompt: &[usize]) -> Result<String> {
        let end = self.t.control("</think>")?;
        let before = &prompt[..prompt.len() - 3.min(prompt.len())];
        let from = before.iter().rposition(|t| *t == end).unwrap_or(0);
        Ok(Decoder::default().push(&before[from..].iter().flat_map(|t| self.t.bytes(plain(*t))).copied().collect::<Vec<_>>()))
    }
}

impl Writer for Mock {
    fn context(&self) -> usize {
        self.context
    }

    fn write(&mut self, ask: Ask, tell: &mut dyn FnMut(News) -> bool) -> Result<()> {
        // like the real cache: a conversation is known as a whole, or up to where its last answer began
        let common = |a: &[usize]| a.iter().zip(&ask.prompt).take_while(|(a, b)| a == b).count();
        let known = self.seen.iter().map(|s| common(s)).max().unwrap_or(0).min(ask.prompt.len() - 1);
        let time = (ask.prompt.len() - known) as f64 / self.reads;
        let mut left = time;
        loop {
            if !tell(News::Reads { known }) {
                let read = known + ((time - left.max(0.0)) * self.reads) as usize;
                self.seen.push(ask.prompt[..read.min(ask.prompt.len())].to_vec());
                return Ok(());
            }
            if left <= 0.0 {
                break;
            }
            // a long pass takes about so long
            std::thread::sleep(Duration::from_secs_f64(left.min(1.5)));
            left -= 1.5;
        }
        // the prompt may have the first part of the answer already
        let [start, think, answer] = ["<|im_start|>", "<think>", "</think>"].map(|n| self.t.control(n));
        let (start, think, answer) = (start?, think?, answer?);
        let from = ask.prompt.iter().rposition(|t| *t == start).unwrap_or(0);
        let from = from + ask.prompt[from..].iter().position(|t| *t == think).map_or(0, |i| i + 1);
        let from = from + (ask.prompt.get(from) == Some(&answer)) as usize;
        let (prompt, done) = ask.prompt.split_at(from);
        let last = self.last(prompt)?;
        let wanted = last.rsplit_once("mock:").map(|(_, n)| n.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default());
        let after_tool = last.contains("<|im_start|>tool\n");
        let name = if after_tool { "done" } else { wanted.unwrap_or("hello") };
        let mut text = vec![];
        if prompt.last() != Some(&answer) {
            text.extend(self.t.encode(THOUGHTS));
            text.push(answer);
        }
        // thinks until somebody ends it
        let ponders = name == "ponder" && prompt.last() != Some(&answer);
        let ended = done.iter().position(|t| *t == answer);
        let endless = name == "endless" || ponders && ended.is_none();
        if let Some(at) = ended.filter(|_| ponders) {
            text = [&done[..=at], &self.t.encode("So this is my answer.")].concat();
        } else if ponders {
            text.pop();
        }
        match PLAYS.iter().find(|p| p.0 == name) {
            Some(("fail", _)) => bail!("the mock was asked to fail"),
            Some((_, play)) => text.extend(self.tokens(play)?),
            None if endless || ponders => {}
            None if name == "settings" => {
                let s = &ask.sampler;
                text.extend(self.t.encode(&format!("{} {} {} {}", s.temperature, s.top_p, s.top_k, ask.most)));
            }
            None => text.extend(self.t.encode(&format!("The mock has no {name:?}."))),
        }
        let more = self.t.encode(" and on");
        if !endless {
            text.push(self.t.control("<|im_end|>")?);
        }
        while endless && text.len() < done.len() {
            text.extend(&more);
        }
        text.drain(..done.len().min(text.len()));
        let mut wrote = vec![];
        // passes keep one to four tokens
        for size in [1, 3, 2, 4].into_iter().cycle() {
            while endless && text.len() < size {
                text.extend(&more);
            }
            let size = size.min(text.len()).min(ask.most - wrote.len());
            if size == 0 {
                break;
            }
            std::thread::sleep(Duration::from_secs_f64(size as f64 / self.writes));
            let new: Vec<usize> = text.drain(..size).collect();
            wrote.extend(&new);
            if !tell(News::Wrote(new)) {
                break;
            }
        }
        self.seen.push([ask.prompt, wrote].concat());
        if self.seen.len() > 8 {
            self.seen.remove(0);
        }
        Ok(())
    }
}
