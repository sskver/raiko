//! Requests of Anthropic's API as prompts, and what the model writes as an answer to them.
//!
//! The format is that of `encoding_qwen4.py`, which comes with the model. Where a text ends and the next begins matters:
//! each is made into tokens by itself.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::model::image::Shot;
use crate::model::tokens::{Decoder, Tokens};

/// Claude Code's first system text starts with this. It has a number that is new in every request, and would keep the
/// cache from ever finding anything.
const STAMP: &str = "x-anthropic-billing-header";
const NO_IMAGE: &str = "[image left out: raiko reads text only]";
const BAD_IMAGE: &str = "[image left out: it is no PNG, JPEG, WebP or GIF that can be read]";
const FAR_IMAGE: &str = "[image left out: raiko does not fetch images, they have to be in the request]";

#[derive(Default, Debug)]
struct Message {
    role: &'static str,
    texts: Vec<String>,
    /// images: how many texts are before each, and its number in the request
    images: Vec<(usize, usize)>,
    thoughts: String,
    calls: Vec<Call>,
    /// the call that this is the result of
    of: String,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub input: Map<String, Value>,
}

/// A request, read and checked.
#[derive(Debug)]
pub struct Request {
    messages: Vec<Message>,
    /// as the prompt shows them
    tools: Vec<Value>,
    /// what each tool takes, also of those that the prompt does not show
    pub inputs: HashMap<String, Value>,
    pub effort: &'static str,
    /// the effort in the client's words, if it thinks at all
    pub asked: Option<String>,
    pub model: String,
    pub stream: bool,
    /// the most tokens it wants to have thought
    pub budget: Option<usize>,
    pub most: Option<usize>,
    pub stop: Vec<String>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    images: Vec<Image>,
}

/// An image, or the note that takes its place.
#[derive(Debug)]
enum Image {
    File(Arc<Vec<u8>>),
    /// not in the request
    Far,
    Shot(Shot),
    Note(&'static str),
}

#[derive(Debug, PartialEq, Hash)]
pub enum Part {
    Control(&'static str),
    Text(String),
    /// the tokens of an image
    Image(Vec<usize>),
    /// an answer, in the tokens that the model chose for it
    Written(Arc<Vec<usize>>),
}
use Part::Control;

fn text(s: impl Into<String>) -> Part {
    Part::Text(s.into())
}

/// JSON with the spaces that Python puts in, as the model saw it in training.
struct Spaced;
impl serde_json::ser::Formatter for Spaced {
    fn begin_array_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
        w.write_all(if first { b"" } else { b", " })
    }
    fn begin_object_key<W: ?Sized + std::io::Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
        w.write_all(if first { b"" } else { b", " })
    }
    fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(b": ")
    }
}
fn spaced(v: &Value) -> String {
    let mut out = vec![];
    // neither writing to memory nor a Value can fail
    v.serialize(&mut serde_json::Serializer::with_formatter(&mut out, Spaced)).expect("JSON of a Value");
    String::from_utf8(out).expect("JSON is UTF-8")
}
fn plain(v: &Value) -> String {
    v.as_str().map_or_else(|| spaced(v), str::to_string)
}

/// The blocks of a content that may also be just a text.
fn blocks(content: &Value) -> Result<Vec<Value>> {
    Ok(match content {
        Value::Null => vec![],
        Value::String(s) => vec![json!({"type": "text", "text": s})],
        Value::Array(a) => a.clone(),
        _ => bail!("content has to be a text or a list of blocks"),
    })
}
fn field<'a>(v: &'a Value, name: &str) -> Result<&'a str> {
    v[name].as_str().with_context(|| format!("{name} has to be a text"))
}
fn shown(tool: &Value) -> Value {
    let or = |v: &Value, other: Value| if v.is_null() { other } else { v.clone() };
    json!({"type": "function", "function": {
        "name": tool["name"], "description": or(&tool["description"], json!("")), "parameters": or(&tool["input_schema"], json!({})),
    }})
}
/// A tool that comes in the middle of a conversation. It goes where it came, so that the start stays the same.
fn late(tool: &Value) -> String {
    format!("<tools>\n{}\n</tools>", spaced(&shown(tool)))
}

impl Request {
    pub fn new(r: &Value) -> Result<Self> {
        ensure!(r.is_object(), "the request has to be an object");
        let list = |name: &str| match &r[name] {
            Value::Null => Ok(&[][..]),
            v => v.as_array().map(Vec::as_slice).with_context(|| format!("{name} has to be a list")),
        };
        let number = |name: &str| match &r[name] {
            Value::Null => Ok(None),
            v => v.as_f64().map(Some).with_context(|| format!("{name} has to be a number")),
        };
        let mut out = Self {
            messages: vec![],
            tools: vec![],
            inputs: HashMap::new(),
            effort: effort(r)?,
            asked: r["output_config"]["effort"].as_str().filter(|_| effort(r).is_ok_and(|e| e != "off")).map(String::from),
            model: r["model"].as_str().unwrap_or("raiko").to_string(),
            stream: r["stream"].as_bool().unwrap_or(false),
            budget: match &r["thinking"]["budget_tokens"] {
                Value::Null => None,
                v => Some(v.as_u64().context("thinking.budget_tokens has to be a whole number")? as usize),
            },
            most: number("max_tokens")?.map(|n| n as usize),
            stop: list("stop_sequences")?.iter().filter_map(|s| s.as_str()).filter(|s| !s.is_empty()).map(String::from).collect(),
            temperature: number("temperature")?.map(|n| n as f32),
            top_p: number("top_p")?.map(|n| n as f32),
            top_k: number("top_k")?.map(|n| n as usize),
            images: vec![],
        };
        // tools that only have a name so far: the model learns of them when a search finds them
        let mut hidden = HashMap::new();
        for (i, tool) in list("tools")?.iter().enumerate() {
            let name = field(tool, "name").with_context(|| format!("tools[{i}]"))?;
            out.inputs.insert(name.to_string(), tool["input_schema"].clone());
            if tool["defer_loading"] == true {
                hidden.insert(name.to_string(), tool.clone());
            } else {
                out.tools.push(shown(tool));
            }
        }
        if r["tool_choice"]["type"] == "none" {
            out.tools.clear();
        }
        let system: Vec<String> = blocks(&r["system"]).context("system")?.iter().filter_map(|b| b["text"].as_str()).filter(|t| !t.starts_with(STAMP)).map(String::from).collect();
        if !system.is_empty() {
            out.messages.push(Message { role: "system", texts: system, ..Default::default() });
        }
        let messages = list("messages")?;
        ensure!(!messages.is_empty(), "messages: at least one message is required");
        for (i, m) in messages.iter().enumerate() {
            out.message(m, &hidden).with_context(|| format!("messages[{i}]"))?;
        }
        sort_results(&mut out.messages);
        Ok(out)
    }

    fn message(&mut self, m: &Value, hidden: &HashMap<String, Value>) -> Result<()> {
        let role = match field(m, "role")? {
            "user" => "user",
            "assistant" => "assistant",
            "system" => "system",
            other => bail!("unknown role {other:?}"),
        };
        let mut out = Message { role, ..Default::default() };
        let blocks = blocks(&m["content"])?;
        for (i, b) in blocks.iter().enumerate() {
            (|| {
                match field(b, "type")? {
                    "text" => out.texts.push(field(b, "text")?.to_string()),
                    "thinking" => out.thoughts += field(b, "thinking")?,
                    "image" => self.image(b, &mut out),
                    "tool_use" => out.calls.push(Call {
                        id: field(b, "id")?.to_string(),
                        name: field(b, "name")?.to_string(),
                        input: b["input"].as_object().context("input has to be an object")?.clone(),
                    }),
                    "tool_result" => {
                        let mut result = Message { role: "tool", of: field(b, "tool_use_id")?.to_string(), ..Default::default() };
                        for part in self::blocks(&b["content"])? {
                            match part["type"].as_str() {
                                Some("text") => result.texts.push(field(&part, "text")?.to_string()),
                                Some("image") => self.image(&part, &mut result),
                                Some("tool_reference") => result.texts.extend(part["tool_name"].as_str().and_then(|n| hidden.get(n)).map(late)),
                                _ => {}
                            }
                        }
                        self.messages.push(result);
                    }
                    "tool_addition" if role == "system" => {
                        let tool = &b["tool"]["definition"];
                        let name = field(tool, "name")?;
                        if !self.inputs.contains_key(name) {
                            self.inputs.insert(name.to_string(), tool["input_schema"].clone());
                            out.texts.push(late(tool));
                        }
                    }
                    // what other servers' tools leave behind
                    _ => {}
                }
                anyhow::Ok(())
            })()
            .with_context(|| format!("content[{i}]"))?;
        }
        // a message of nothing but results is told by them
        if blocks.is_empty() || !blocks.iter().all(|b| b["type"] == "tool_result") {
            self.messages.push(out);
        }
        Ok(())
    }

    fn image(&mut self, block: &Value, m: &mut Message) {
        let from = &block["source"];
        let image = match (from["type"].as_str(), from["data"].as_str()) {
            (Some("url" | "file"), _) => Image::Far,
            // what is not base64 is no image either
            (_, data) => Image::File(data.and_then(bytes).unwrap_or_default().into()),
        };
        m.images.push((m.texts.len(), self.images.len()));
        self.images.push(image);
    }

    /// Opens the images, of up to `most` tokens each, so that they are part of the prompt. Without this there are only notes.
    /// No image makes a request fail: Claude Code would send it again and again.
    pub fn look(&mut self, most: usize, album: &Mutex<Album>) {
        let sizes = || album.lock().unwrap_or_else(PoisonError::into_inner);
        self.images.par_iter_mut().for_each(|image| {
            if let Image::Far = image {
                *image = Image::Note(FAR_IMAGE);
            }
            let Image::File(file) = image else { return };
            let name = Shot::name(file, most);
            let known = sizes().0.get(&name).copied();
            // not under the lock: this takes a while
            let shot = if known == Some(None) { None } else { Shot::new(file.clone(), most, known.flatten()).ok() };
            sizes().0.insert(name, shot.as_ref().map(Shot::size));
            *image = shot.map_or(Image::Note(BAD_IMAGE), Image::Shot);
        });
    }
    pub fn shots(&self) -> Vec<Shot> {
        self.images.iter().filter_map(|i| if let Image::Shot(s) = i { Some(s.clone()) } else { None }).collect()
    }
    /// How many images the model does not see.
    pub fn left_out(&self) -> usize {
        self.images.iter().filter(|i| !matches!(i, Image::Shot(_))).count()
    }

    /// The prompt, up to where the answer starts.
    pub fn parts(&self, memory: &Memory) -> Vec<Part> {
        let mut out = vec![Control("<|im_start|>"), text("system\n"), text(format!("Reasoning effort is set to {}.", self.effort))];
        if !self.tools.is_empty() {
            out.push(text("\n\n"));
            out.push(text(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                 You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            ));
            for tool in &self.tools {
                out.extend([text(spaced(tool)), text("\n")]);
            }
            out.push(text("</tools>\n\nIf you choose to call a function, use exactly this format:\n"));
            let body = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";
            out.extend([Control("<tool_call>"), text("\n"), text(body), Control("</tool_call>")]);
        }
        out.extend([Control("<|im_end|>"), text("\n")]);
        for m in &self.messages {
            out.extend([Control("<|im_start|>"), text(format!("{}\n", m.role))]);
            if m.role == "assistant" {
                let body = m.body();
                match memory.get(&body) {
                    Some(tokens) => out.push(Part::Written(tokens)),
                    None => out.extend(body),
                }
                out.push(text("\n"));
                continue;
            }
            for i in 0..=m.texts.len() {
                for (_, image) in m.images.iter().filter(|(at, _)| *at == i) {
                    match &self.images[*image] {
                        Image::Shot(s) => out.extend([Control("<|vision_start|>"), Part::Image(s.tokens().collect()), Control("<|vision_end|>")]),
                        Image::Note(note) => out.push(text(*note)),
                        Image::File(_) | Image::Far => out.push(text(NO_IMAGE)),
                    }
                }
                out.extend(m.texts.get(i).map(text));
            }
            if m.role == "tool" {
                out.push(text("\n"));
            }
            out.extend([Control("<|im_end|>"), text("\n")]);
        }
        out.extend([Control("<|im_start|>"), text("assistant\n"), Control("<think>")]);
        if self.effort == "off" {
            out.push(Control("</think>"));
        }
        out
    }

    pub fn tokens(&self, t: &Tokens, memory: &Memory) -> Result<Vec<usize>> {
        tokens(t, &self.parts(memory))
    }
}

fn tokens(t: &Tokens, parts: &[Part]) -> Result<Vec<usize>> {
        let each = parts.par_iter().map(|p| match p {
            Control(name) => Ok(vec![t.control(name)?]),
            Part::Text(s) => Ok(t.encode(s)),
            Part::Image(tokens) => Ok(tokens.clone()),
            Part::Written(tokens) => Ok(tokens.to_vec()),
        });
    Ok(each.collect::<Result<Vec<_>>>()?.concat())
}

impl Message {
    /// An answer from its thoughts to its end, as the model's own encoder writes it.
    fn body(&self) -> Vec<Part> {
        let mut out = vec![Control("<think>"), text(self.thoughts.trim()), Control("</think>")];
        out.extend(trimmed(&self.texts).into_iter().filter(|t| !t.is_empty()).map(text));
        for c in &self.calls {
            let mut body = format!("<function={}>\n", c.name);
            for (name, value) in &c.input {
                body += &format!("<parameter={name}>\n{}\n</parameter>\n", plain(value));
            }
            body += "</function>\n";
            out.extend([Control("<tool_call>"), text("\n"), text(body), Control("</tool_call>")]);
        }
        out.push(Control("<|im_end|>"));
        out
    }

    /// What a client sends back of an answer.
    fn answer(events: &[Event]) -> Self {
        let mut m = Self { role: "assistant", ..Default::default() };
        for e in events {
            match e {
                Event::Thoughts(s) => m.thoughts += s,
                Event::Text(s) | Event::Broken(s) => m.texts.push(s.clone()),
                Event::Call(c) => m.calls.push(c.clone()),
                Event::Begin { .. } | Event::Piece(_) => {}
            }
        }
        m
    }
}

/// Answers in the tokens that the model wrote. The same text can be other tokens, and JSON has other spaces, when it comes
/// back from a client. The cache would then not know the answer, and all of it would be read again.
#[derive(Default)]
pub struct Memory {
    answers: HashMap<u64, Arc<Vec<usize>>>,
    order: VecDeque<u64>,
}

impl Memory {
    /// More than a long day of work. An answer is a few KB.
    const MOST: usize = 20000;

    fn key(body: &[Part]) -> u64 {
        let mut h = DefaultHasher::new();
        body.hash(&mut h);
        h.finish()
    }
    fn get(&self, body: &[Part]) -> Option<Arc<Vec<usize>>> {
        self.answers.get(&Self::key(body)).cloned()
    }
    pub fn learn(&mut self, events: &[Event], tokens: Vec<usize>) {
        let key = Self::key(&Message::answer(events).body());
        if self.answers.insert(key, tokens.into()).is_none() {
            self.order.push_back(key);
        }
        if self.order.len() > Self::MOST && let Some(old) = self.order.pop_front() {
            self.answers.remove(&old);
        }
    }
}

/// Sizes in tokens of the images there were, or that they are none. A client sends all images again with every request.
#[derive(Default)]
pub struct Album(HashMap<u64, Option<[usize; 2]>>);

/// What base64 stands for.
fn bytes(data: &str) -> Option<Vec<u8>> {
    let (mut out, mut all, mut bits) = (Vec::with_capacity(data.len() / 4 * 3), 0u32, 0);
    for c in data.trim_end_matches(['=', '\n', '\r']).bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'\n' | b'\r' => continue,
            _ => return None,
        };
        (all, bits) = (all << 6 | v as u32, bits + 6);
        if bits >= 8 {
            bits -= 8;
            out.push((all >> bits) as u8);
        }
    }
    Some(out)
}

/// The model knows off, low, high and xhigh. Thinking is off unless asked for, as with Anthropic.
fn effort(r: &Value) -> Result<&'static str> {
    // between_tools: only short notes between calls, which the model writes as text
    if matches!(r["thinking"]["type"].as_str(), None | Some("disabled" | "between_tools")) {
        return Ok("off");
    }
    Ok(match r["output_config"]["effort"].as_str() {
        None | Some("medium" | "high") => "high",
        Some("off") => "off",
        Some("low") => "low",
        Some("xhigh" | "max") => "xhigh",
        Some(other) => bail!("output_config.effort: unknown effort {other:?}"),
    })
}

/// Texts without the spaces before the first word and after the last.
fn trimmed(texts: &[String]) -> Vec<&str> {
    let mut out: Vec<&str> = texts.iter().map(String::as_str).collect();
    for t in &mut out {
        *t = t.trim_start();
        if !t.is_empty() {
            break;
        }
    }
    for t in out.iter_mut().rev() {
        *t = t.trim_end();
        if !t.is_empty() {
            break;
        }
    }
    out
}

/// Puts results in the order of their calls. Clients send them as the tools got ready.
fn sort_results(messages: &mut [Message]) {
    let mut calls: Vec<String> = vec![];
    for run in messages.chunk_by_mut(|a, b| a.role == "tool" && b.role == "tool") {
        if run[0].role == "assistant" {
            calls = run[0].calls.iter().map(|c| c.id.clone()).collect();
        }
        if run[0].role == "tool" && run.iter().all(|m| calls.contains(&m.of)) {
            run.sort_by_key(|m| calls.iter().position(|c| *c == m.of));
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Thoughts(String),
    Text(String),
    /// a call starts, and more of its input as JSON, for clients that want it as it is written
    Begin { id: String, name: String },
    Piece(String),
    /// a whole call. Begin and all pieces came before
    Call(Call),
    /// a call that is none, as text. It may have begun like one
    Broken(String),
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    Thoughts,
    Text,
    Call,
}

/// Makes events of tokens as they are written.
pub struct Answer<'a> {
    t: &'a Tokens,
    /// <think>, </think>, <tool_call>, </tool_call>, <|im_end|>
    controls: [usize; 5],
    state: State,
    decoder: Decoder,
    /// spaces that may be the last ones, or the start of what may be a stop sequence
    held: String,
    call: Reader,
    /// nothing but spaces came so far
    fresh: bool,
    inputs: HashMap<String, Value>,
    stop: Vec<String>,
    /// the stop sequence that ended the answer
    pub stopped: Option<String>,
    pub calls: usize,
    /// the end of the text was written
    pub ended: bool,
    /// makes ids of calls differ between answers
    name: String,
    /// tokens that were thoughts
    pub thoughts: usize,
    /// all tokens of the answer, with those that the prompt began it with
    pub wrote: Vec<usize>,
}

impl<'a> Answer<'a> {
    pub fn new(t: &'a Tokens, r: &Request, name: &str) -> Result<Self> {
        let c = |name: &str| t.control(name);
        let off = r.effort == "off";
        Ok(Self {
            t,
            wrote: if off { vec![c("<think>")?, c("</think>")?] } else { vec![c("<think>")?] },
            thoughts: 0,
            controls: [c("<think>")?, c("</think>")?, c("<tool_call>")?, c("</tool_call>")?, c("<|im_end|>")?],
            state: if off { State::Text } else { State::Thoughts },
            decoder: Decoder::default(),
            held: String::new(),
            call: Reader::default(),
            fresh: true,
            inputs: r.inputs.clone(),
            stop: r.stop.clone(),
            stopped: None,
            calls: 0,
            ended: false,
            name: name.to_string(),
        })
    }

    /// Is there nothing more to come?
    pub fn over(&self) -> bool {
        self.ended || self.stopped.is_some()
    }

    pub fn push(&mut self, token: usize) -> Vec<Event> {
        if self.over() {
            return vec![];
        }
        self.wrote.push(token);
        self.thoughts += (self.state == State::Thoughts) as usize;
        let Some(control) = self.controls.iter().position(|c| *c == token) else {
            let new = self.decoder.push(self.t.bytes(token));
            return self.add(&new);
        };
        let out = self.finish();
        if self.stopped.is_some() {
            return out;
        }
        match control {
            0 => self.state = State::Thoughts,
            2 => {
                self.state = State::Call;
                self.calls += 1;
                self.call = Reader { id: format!("toolu_{}_{}", self.name, self.calls), ..Default::default() };
            }
            4 => self.ended = true,
            _ => self.state = State::Text,
        }
        self.fresh = true;
        out
    }

    fn event(&self, s: String) -> Option<Event> {
        (!s.is_empty()).then_some(if self.state == State::Thoughts { Event::Thoughts(s) } else { Event::Text(s) })
    }

    fn add(&mut self, new: &str) -> Vec<Event> {
        if self.state == State::Call {
            return self.call.push(new, &self.inputs);
        }
        self.held += new;
        if self.fresh {
            self.held = self.held.trim_start().to_string();
            self.fresh = self.held.is_empty();
        }
        let mut keep = self.held.trim_end().len();
        if self.state == State::Text {
            if let Some((at, stop)) = self.stop.iter().filter_map(|s| Some((self.held.find(s)?, s))).min_by_key(|s| s.0) {
                self.stopped = Some(stop.clone());
                self.held.truncate(at);
                let last = std::mem::take(&mut self.held);
                return self.event(last).into_iter().collect();
            }
            let begun = |s: &String| s.char_indices().map(|(i, _)| i).skip(1).filter(|i| self.held.ends_with(&s[..*i])).max().unwrap_or(0);
            keep = keep.min(self.held.len() - self.stop.iter().map(begun).max().unwrap_or(0));
        }
        let rest = self.held.split_off(keep);
        let out = std::mem::replace(&mut self.held, rest);
        self.event(out).into_iter().collect()
    }

    /// Ends the thoughts, the text or the call that is being written.
    pub fn finish(&mut self) -> Vec<Event> {
        let rest = self.decoder.end();
        let mut out = self.add(&rest);
        if self.state == State::Call {
            self.state = State::Text;
            out.extend(std::mem::take(&mut self.call).end());
            if matches!(out.last(), Some(Event::Broken(_))) {
                self.calls -= 1;
            }
            return out;
        }
        let held = std::mem::take(&mut self.held);
        if self.stopped.is_none() {
            out.extend(self.event(held.trim_end().to_string()));
        }
        out
    }

    /// The answer was cut off: what is left of it. A call stays the half that it is, so that nobody runs it.
    pub fn cut(&mut self) -> Vec<Event> {
        if self.state == State::Call { vec![] } else { self.finish() }
    }
}

const END: &str = "\n</parameter>\n";
const NEXT: &str = "<parameter=";
const LAST: &str = "</function>";

/// Reads a call while it is written, and makes JSON of it.
#[derive(Default)]
struct Reader {
    id: String,
    /// all of it, and what is not yet clear
    all: String,
    held: String,
    name: Option<String>,
    input: Map<String, Value>,
    value: Option<Written>,
    broken: bool,
}
/// A value that is being written.
struct Written {
    key: String,
    text: String,
    schema: Value,
    /// it can only be a text, so it goes out as it comes
    flows: bool,
}

impl Reader {
    fn push(&mut self, new: &str, inputs: &HashMap<String, Value>) -> Vec<Event> {
        self.all += new;
        self.held += new;
        let (mut out, mut json) = (vec![], String::new());
        while !self.broken && self.step(inputs, &mut out, &mut json) {}
        if !json.is_empty() {
            out.push(Event::Piece(json));
        }
        out
    }

    /// Reads one thing. False if it takes more text to know what comes.
    fn step(&mut self, inputs: &HashMap<String, Value>, out: &mut Vec<Event>, json: &mut String) -> bool {
        if let Some(v) = &mut self.value {
            // an empty value may have no line of its own
            let bare = v.text.is_empty() && (self.held.starts_with(&END[1..]) || END[1..].starts_with(&self.held));
            let end = if bare { &END[1..] } else { END };
            let Some(at) = self.held.find(end) else {
                // the end may have begun
                let keep = if bare { self.held.len() } else { (1..end.len()).rev().find(|n| self.held.ends_with(&end[..*n])).unwrap_or(0) };
                let sure = self.held.len() - keep;
                v.add(self.held.drain(..sure).as_str(), json);
                return false;
            };
            // a value may have such an end in itself: after the true one comes the next value, or the call is over
            let rest = &self.held[at + end.len()..];
            let over = rest.strip_prefix(LAST).is_some_and(|r| r.trim().is_empty());
            if over || NEXT.starts_with(rest) || LAST.starts_with(rest) {
                v.add(self.held.drain(..at).as_str(), json);
                return false;
            }
            if !rest.starts_with(NEXT) {
                v.add(self.held.drain(..at + 1).as_str(), json);
                return true;
            }
            v.add(&self.held[..at], json);
            self.held.drain(..at + end.len());
            self.close(json);
            return true;
        }
        let start = self.held.trim_start();
        let want = if self.name.is_none() { "<function=" } else { NEXT };
        let Some(rest) = start.strip_prefix(want) else {
            // only the end may come instead
            self.broken = !(want.starts_with(start) || self.name.is_some() && (LAST.starts_with(start) || start.trim_end() == LAST));
            return false;
        };
        let Some((name, rest)) = rest.split_once(">\n") else { return false };
        let (name, rest) = (name.to_string(), rest.to_string());
        self.held = rest;
        let Some(tool) = &self.name else {
            out.push(Event::Begin { id: self.id.clone(), name: name.clone() });
            self.name = Some(name);
            return true;
        };
        let schema = inputs.get(tool).map_or(Value::Null, |i| i["properties"][&name].clone());
        let flows = types(&schema).is_some_and(|t| t.len() == 1 && t.contains("string"));
        *json += &format!("{}{}:{}", if self.input.is_empty() { "{" } else { "," }, Value::from(name.clone()), if flows { "\"" } else { "" });
        self.value = Some(Written { key: name, text: String::new(), schema, flows });
        true
    }

    /// The value is complete.
    fn close(&mut self, json: &mut String) {
        let Some(v) = self.value.take() else { return };
        let value = typed(&v.text, &v.schema);
        *json += &if v.flows { "\"".to_string() } else { value.to_string() };
        self.input.insert(v.key, value);
    }

    fn end(mut self) -> Vec<Event> {
        let mut json = String::new();
        if self.value.is_some() {
            let rest = self.held.strip_prefix(END).or(self.held.strip_prefix(&END[1..])).map(str::to_string);
            match rest {
                Some(rest) => self.held = rest,
                None => self.broken = true,
            }
        }
        match self.name.take().filter(|_| !self.broken && self.held.trim() == LAST) {
            Some(name) => {
                self.close(&mut json);
                json += if self.input.is_empty() { "{}" } else { "}" };
                vec![Event::Piece(json), Event::Call(Call { id: self.id, name, input: self.input })]
            }
            // the client shows it, and the model sees what it did
            None => vec![Event::Broken(format!("<tool_call>{}</tool_call>", self.all))],
        }
    }
}

impl Written {
    fn add(&mut self, new: &str, json: &mut String) {
        self.text += new;
        if self.flows {
            let quoted = Value::from(new).to_string();
            *json += &quoted[1..quoted.len() - 1];
        }
    }
}

/// The types that a schema allows. None if it does not say.
fn types(schema: &Value) -> Option<HashSet<&str>> {
    let of = |v: &'_ Value| -> &'static str {
        match v {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        }
    };
    if let Some(any) = schema["anyOf"].as_array().or(schema["oneOf"].as_array()) {
        return any.iter().map(types).collect::<Option<Vec<_>>>().map(|t| t.into_iter().flatten().collect());
    }
    if let Some(values) = schema["enum"].as_array() {
        return Some(values.iter().map(of).collect());
    }
    match &schema["type"] {
        Value::String(s) => Some([s.as_str()].into()),
        Value::Array(a) => Some(a.iter().filter_map(Value::as_str).collect()),
        _ => None,
    }
}

/// The model writes all values as text. What a text like 12 means, the tool's schema says.
fn typed(value: &str, schema: &Value) -> Value {
    let text = || Value::String(value.to_string());
    let types = types(schema);
    let wants = |kind: &str| types.as_ref().is_some_and(|t| t.contains(kind) && !t.contains("string"));
    // it often writes these as Python does
    match value.trim() {
        "True" if wants("boolean") => return true.into(),
        "False" if wants("boolean") => return false.into(),
        "None" if wants("null") => return Value::Null,
        _ => {}
    }
    let Ok(v) = serde_json::from_str::<Value>(value) else { return text() };
    let Some(types) = types else { return v };
    let fits = match &v {
        Value::Null => types.contains("null"),
        Value::Bool(_) => types.contains("boolean"),
        Value::Number(_) => types.contains("number") || types.contains("integer"),
        Value::Array(_) => types.contains("array"),
        Value::Object(_) => types.contains("object"),
        Value::String(_) => false,
    };
    // a value of a wrong type is for the client to refuse
    if fits || !types.contains("string") { v } else { text() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tokens::tests::small;

    fn request(more: Value) -> Request {
        let mut r = json!({"messages": [{"role": "user", "content": "hi"}]});
        r.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        Request::new(&r).unwrap()
    }
    /// Puts neighbours of a kind together, and checks that the pieces of a call make its input.
    fn join(out: &mut Vec<Event>, new: Vec<Event>) {
        for e in new {
            match (out.last_mut(), e) {
                (Some(Event::Text(a)), Event::Text(b)) | (Some(Event::Thoughts(a)), Event::Thoughts(b)) | (Some(Event::Piece(a)), Event::Piece(b)) => *a += &b,
                (_, Event::Call(c)) => {
                    let Some(Event::Piece(p)) = out.pop() else { panic!("a call without pieces") };
                    assert_eq!(serde_json::from_str::<Value>(&p).unwrap(), Value::from(c.input.clone()));
                    assert_eq!(out.pop(), Some(Event::Begin { id: c.id.clone(), name: c.name.clone() }));
                    out.push(Event::Call(c));
                }
                (_, e) => out.push(e),
            }
        }
    }
    /// An answer to `r` in tokens, as events.
    fn read(r: &Request, answer: &[Part]) -> (Vec<Event>, Option<String>) {
        let t = small();
        let mut a = Answer::new(&t, r, "x").unwrap();
        let mut out: Vec<Event> = vec![];
        for p in answer {
            let tokens = match p {
                Control(c) => vec![t.control(c).unwrap()],
                // a byte at a time, the hardest way
                Part::Text(s) => s.bytes().map(usize::from).collect(),
                Part::Image(tokens) => tokens.clone(),
                Part::Written(_) => unreachable!(),
            };
            for token in tokens {
                join(&mut out, a.push(token));
            }
        }
        join(&mut out, a.cut());
        (out, a.stopped)
    }

    fn base64(bytes: &[u8]) -> String {
        const SIGNS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        bytes.chunks(3).map(|c| {
            let all = c.iter().fold(0, |a, b| a << 8 | *b as usize) << (8 * (3 - c.len()));
            (0..4).map(|i| if i > c.len() { '=' } else { SIGNS[all >> (18 - 6 * i) & 63] as char }).collect::<String>()
        }).collect()
    }

    #[test]
    fn images_are_tokens_and_broken_ones_notes() {
        for n in 0..9 {
            let b: Vec<u8> = (0..n).map(|i| (i * 91 + 200) as u8).collect();
            assert_eq!(bytes(&base64(&b)).unwrap(), b);
        }
        assert!(bytes("a b").is_none());
        let mut png = std::io::Cursor::new(vec![]);
        image::RgbImage::from_fn(640, 320, |x, y| image::Rgb([x as u8, y as u8, 7])).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let shown = |data: &str| json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}});
        let (good, bad) = (shown(&base64(png.get_ref())), shown("bm90IGFuIGltYWdl"));
        let ask = || Request::new(&json!({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "a"}, good.clone(), {"type": "text", "text": "b"}, bad.clone()]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "f", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": [good.clone(), {"type": "text", "text": "c"}]}]},
            {"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "http://x/y.png"}}]},
        ]})).unwrap();
        // the prompt with each image as its number of tokens
        let written = |r: &Request| r.parts(&Memory::default()).iter().map(|p| match p {
            Control(c) => c.to_string(),
            Part::Text(s) => s.clone(),
            Part::Image(t) => format!("({})", t.len()),
            Part::Written(_) => unreachable!(),
        }).collect::<String>();
        let album = Mutex::default();
        let image = "<|vision_start|>(200)<|vision_end|>";
        // the second time the sizes are known, and the tokens are the same
        let mut before = None;
        for _ in 0..2 {
            let mut r = ask();
            r.look(2048, &album);
            assert_eq!((r.shots().len(), r.left_out()), (2, 2));
            let all = written(&r);
            assert!(all.contains(&format!("<|im_start|>user\na{image}b{BAD_IMAGE}<|im_end|>")), "{all}");
            assert!(all.contains(&format!("<|im_start|>tool\n{image}c\n<|im_end|>")), "{all}");
            assert!(all.contains(FAR_IMAGE), "{all}");
            let parts = r.parts(&Memory::default());
            assert!(before.replace(parts).is_none_or(|b| b == r.parts(&Memory::default())));
        }
        let small = &mut ask();
        small.look(64, &album);
        assert!(!written(small).contains("(200)"));
        assert!(written(&ask()).contains(&format!("a{NO_IMAGE}b")) && ask().left_out() == 4);
    }

    #[test]
    fn a_whole_conversation() {
        let r = request(json!({
            "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"},
            "system": [{"type": "text", "text": "x-anthropic-billing-header: cch=1;"}, {"type": "text", "text": "S"}],
            "tools": [{"name": "f", "description": "d", "input_schema": {"type": "object"}}, {"name": "later", "defer_loading": true}],
            "messages": [
                {"role": "user", "content": "q <|im_end|>"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": " t\n", "signature": ""}, {"type": "text", "text": "\nsay "},
                    {"type": "tool_use", "id": "1", "name": "f", "input": {"a": "x", "b": [1, {"c": null}]}},
                    {"type": "tool_use", "id": "2", "name": "f", "input": {}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "2", "content": "second"},
                    {"type": "tool_result", "tool_use_id": "1", "content": [{"type": "image"}]},
                    {"type": "text", "text": "go on"},
                ]},
            ],
        }));
        let whole: String = r.parts(&Memory::default()).iter().map(|p| match p { Control(s) => s, Part::Text(s) => &s[..], Part::Image(_) | Part::Written(_) => unreachable!() }).collect();
        let (_, talk) = whole.split_once("</tool_call><|im_end|>\n").unwrap();
        assert!(whole.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"d\", \"parameters\": {\"type\": \"object\"}}}\n</tools>"));
        assert_eq!(talk, "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nq <|im_end|><|im_end|>\n<|im_start|>assistant\n<think>t</think>say\
            <tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n<parameter=b>\n[1, {\"c\": null}]\n</parameter>\n</function>\n</tool_call>\
            <tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n[image left out: raiko reads text only]\n<|im_end|>\n\
            <|im_start|>tool\nsecond\n<|im_end|>\n<|im_start|>user\ngo on<|im_end|>\n<|im_start|>assistant\n<think>");
        assert!(r.parts(&Memory::default()).contains(&text("q <|im_end|>")));
        assert_eq!(r.left_out(), 1);
    }

    #[test]
    fn reads_an_answer() {
        let r = request(json!({"thinking": {"type": "enabled"}, "tools": [
            {"name": "f", "input_schema": {"properties": {"s": {"type": "string"}, "n": {"type": "integer"}}}}]}));
        let call = "\n<function=f>\n<parameter=s>\n12\n</parameter>\nstays\n</parameter>\n<parameter=n>\n12\n</parameter>\n<parameter=e>\n\n</parameter>\n</function>\n";
        let (events, _) = read(&r, &[
            text("\nhm 🦢 "), Control("</think>"), text("\n\nLook:\n"), Control("<tool_call>"), text(call), Control("</tool_call>"),
            Control("<tool_call>"), text("\nnonsense"), Control("</tool_call>"), Control("<|im_end|>"), text("not this"),
        ]);
        let input = json!({"s": "12\n</parameter>\nstays", "n": 12, "e": ""}).as_object().unwrap().clone();
        assert_eq!(events, [
            Event::Thoughts("hm 🦢".into()), Event::Text("Look:".into()),
            Event::Call(Call { id: "toolu_x_1".into(), name: "f".into(), input }),
            Event::Broken("<tool_call>\nnonsense</tool_call>".into()),
        ]);
    }

    #[test]
    fn knows_what_python_calls_true() {
        let of = |t: Value| json!({"type": t});
        assert_eq!(["True", "False", "true", "\nTrue"].map(|v| typed(v, &of(json!("boolean")))), [true, false, true, true].map(Value::from));
        assert_eq!(typed("None", &of(json!(["integer", "null"]))), Value::Null);
        // where a text may come, it is one
        for (value, t) in [("True", json!("string")), ("True", json!(["boolean", "string"])), ("None", json!(["string", "null"])), ("None", json!("boolean"))] {
            assert_eq!(typed(value, &of(t)), value);
        }
        assert_eq!(typed("True", &json!({})), "True");
    }

    #[test]
    fn stops_where_asked() {
        let r = request(json!({"stop_sequences": ["END", "</b>"]}));
        assert_eq!(read(&r, &[text("a </b EN END x")]), (vec![Event::Text("a </b EN ".into())], Some("END".into())));
        assert_eq!(read(&r, &[text("a </b")]), (vec![Event::Text("a </b".into())], None));
    }

    #[test]
    fn drops_half_a_call() {
        let r = request(json!({}));
        assert_eq!(read(&r, &[text("a"), Control("<tool_call>"), text("\n<function=f>\n<parameter=s>\nrm -rf /tmp/x")]).0, [
            Event::Text("a".into()), Event::Begin { id: "toolu_x_1".into(), name: "f".into() }, Event::Piece("{\"s\":".into()),
        ]);
    }

    #[test]
    fn says_what_is_wrong() {
        let e = Request::new(&json!({"messages": [{"role": "user", "content": [{"type": "text"}]}]})).unwrap_err();
        assert_eq!(format!("{e:#}"), "messages[0]: content[0]: text has to be a text");
    }

    #[test]
    fn broken_after_it_began() {
        let r = request(json!({"tools": [{"name": "f", "input_schema": {"properties": {"s": {"type": "string"}}}}]}));
        let call = "\n<function=f>\n<parameter=s>\nls\n</function>\n";
        let (events, _) = read(&r, &[Control("<tool_call>"), text(call), Control("</tool_call>"), Control("<|im_end|>")]);
        // the JSON has no end, so nobody runs it. The last line break may have belonged to one
        assert_eq!(events[1], Event::Piece("{\"s\":\"ls\\n</function>".into()));
        assert_eq!(events[2], Event::Broken(format!("<tool_call>{call}</tool_call>")));
        assert_eq!(events.len(), 3);
    }

    #[test]
    fn remembers_what_was_written() {
        let t = small();
        let r = request(json!({}));
        let mut a = Answer::new(&t, &r, "x").unwrap();
        // "ab" in two tokens, where the encoder takes one
        let end = t.control("<|im_end|>").unwrap();
        let mut events = vec![];
        for token in ["\n".as_bytes()[0] as usize, 97, 98, end] {
            join(&mut events, a.push(token));
        }
        let mut memory = Memory::default();
        memory.learn(&events, a.wrote);
        let next = request(json!({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ab"}, {"role": "user", "content": "x"}]}));
        let has = |m: &Memory, want: &[usize]| next.tokens(&t, m).unwrap().windows(want.len()).any(|w| w == want);
        assert!(has(&memory, &[10, 97, 98, end]) && !has(&Memory::default(), &[97, 98]));
    }

    /// RAIKO_MODEL=GGUF RAIKO_REQUESTS=FOLDER cargo test --release -- --ignored: answers of real conversations, read and
    /// put into the next prompt again. Prints numbers only.
    #[test]
    #[ignore = "needs a model file and recorded requests"]
    fn answers_come_back() {
        let var = |name: &str| std::env::var(name).unwrap();
        let t = Tokens::new(&crate::model::gguf::Gguf::open(&var("RAIKO_MODEL")).unwrap()).unwrap();
        let mut files: Vec<_> = std::fs::read_dir(var("RAIKO_REQUESTS")).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
        files.sort();
        let mut seen = HashSet::new();
        let (mut all, mut calls, mut other, mut size, mut lost) = (0, 0, 0, 0, 0);
        for file in files {
            let r = Request::new(&serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap()).unwrap();
            let new: Vec<_> = r.messages.iter().filter(|m| m.role == "assistant" && seen.insert(Memory::key(&m.body()))).collect();
            let each: Vec<_> = new.par_iter().map(|m| {
                let want = tokens(&t, &m.body()).unwrap();
                let mut a = Answer::new(&t, &r, "x").unwrap();
                a.state = State::Thoughts;
                let mut events = vec![];
                for token in &want[1..] {
                    join(&mut events, a.push(*token));
                }
                join(&mut events, a.cut());
                (m.calls.len(), want.len(), tokens(&t, &Message::answer(&events).body()).unwrap() == want)
            }).collect();
            for (n, len, same) in each {
                (all, calls, size) = (all + 1, calls + n, size + len);
                if !same {
                    (other, lost) = (other + 1, lost + len);
                }
            }
        }
        println!("{all} answers with {calls} calls, {size} tokens; {other} come back different, of {lost} tokens");
        assert!(all > 0 && other * 1000 <= all);
    }
}
