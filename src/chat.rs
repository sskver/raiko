//! Requests of Anthropic's API as prompts, and what the model writes as an answer to them.
//!
//! The format is that of `encoding_qwen4.py`, which comes with the model. Where a text ends and the next begins matters:
//! each is made into tokens by itself.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::tokens::{Decoder, Tokens};

/// Claude Code's first system text starts with this. It has a number that is new in every request, and would keep the
/// cache from ever finding anything.
const STAMP: &str = "x-anthropic-billing-header";
const NO_IMAGE: &str = "[image left out: raiko reads text only]";

#[derive(Default, Debug)]
struct Message {
    role: &'static str,
    texts: Vec<String>,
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
    pub model: String,
    pub stream: bool,
    pub most: Option<usize>,
    pub stop: Vec<String>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub images: usize,
}

#[derive(Debug, PartialEq)]
pub enum Part {
    Control(&'static str),
    Text(String),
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
            model: r["model"].as_str().unwrap_or("raiko").to_string(),
            stream: r["stream"].as_bool().unwrap_or(false),
            most: number("max_tokens")?.map(|n| n as usize),
            stop: list("stop_sequences")?.iter().filter_map(|s| s.as_str()).filter(|s| !s.is_empty()).map(String::from).collect(),
            temperature: number("temperature")?.map(|n| n as f32),
            top_p: number("top_p")?.map(|n| n as f32),
            top_k: number("top_k")?.map(|n| n as usize),
            images: 0,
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
                    "image" => {
                        self.images += 1;
                        out.texts.push(NO_IMAGE.to_string());
                    }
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
                                Some("image") => {
                                    self.images += 1;
                                    result.texts.push(NO_IMAGE.to_string());
                                }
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

    /// The prompt, up to where the answer starts.
    pub fn parts(&self) -> Vec<Part> {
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
                out.extend([Control("<think>"), text(m.thoughts.trim()), Control("</think>")]);
                out.extend(trimmed(&m.texts).into_iter().map(text));
                for c in &m.calls {
                    let mut body = format!("<function={}>\n", c.name);
                    for (name, value) in &c.input {
                        body += &format!("<parameter={name}>\n{}\n</parameter>\n", plain(value));
                    }
                    body += "</function>\n";
                    out.extend([Control("<tool_call>"), text("\n"), text(body), Control("</tool_call>")]);
                }
            } else {
                out.extend(m.texts.iter().map(text));
                if m.role == "tool" {
                    out.push(text("\n"));
                }
            }
            out.extend([Control("<|im_end|>"), text("\n")]);
        }
        out.extend([Control("<|im_start|>"), text("assistant\n"), Control("<think>")]);
        if self.effort == "off" {
            out.push(Control("</think>"));
        }
        out
    }

    pub fn tokens(&self, t: &Tokens) -> Result<Vec<usize>> {
        let parts = self.parts();
        let each = parts.par_iter().map(|p| match p {
            Control(name) => Ok(vec![t.control(name)?]),
            Part::Text(s) => Ok(t.encode(s)),
        });
        Ok(each.collect::<Result<Vec<_>>>()?.concat())
    }
}

/// The model knows off, low, high and xhigh. Thinking is off unless asked for, as with Anthropic.
fn effort(r: &Value) -> Result<&'static str> {
    if matches!(r["thinking"]["type"].as_str(), None | Some("disabled")) {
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

#[derive(Debug, PartialEq)]
pub enum Event {
    Thoughts(String),
    Text(String),
    Call(Call),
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
    /// spaces that may be the last ones, the start of what may be a stop sequence, or a call that is not complete
    held: String,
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
}

impl<'a> Answer<'a> {
    pub fn new(t: &'a Tokens, r: &Request, name: &str) -> Result<Self> {
        let c = |name: &str| t.control(name);
        Ok(Self {
            t,
            controls: [c("<think>")?, c("</think>")?, c("<tool_call>")?, c("</tool_call>")?, c("<|im_end|>")?],
            state: if r.effort == "off" { State::Text } else { State::Thoughts },
            decoder: Decoder::default(),
            held: String::new(),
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
        let mut out = vec![];
        if self.over() {
            return out;
        }
        let Some(control) = self.controls.iter().position(|c| *c == token) else {
            let new = self.decoder.push(self.t.bytes(token));
            out.extend(self.add(&new));
            return out;
        };
        out.extend(self.finish());
        if self.stopped.is_some() {
            return out;
        }
        match control {
            0 => self.state = State::Thoughts,
            2 => self.state = State::Call,
            4 => self.ended = true,
            _ => self.state = State::Text,
        }
        self.fresh = true;
        out
    }

    fn event(&self, s: String) -> Option<Event> {
        (!s.is_empty()).then_some(if self.state == State::Thoughts { Event::Thoughts(s) } else { Event::Text(s) })
    }

    fn add(&mut self, new: &str) -> Option<Event> {
        self.held += new;
        if self.state == State::Call {
            return None;
        }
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
                return self.event(last);
            }
            let begun = |s: &String| s.char_indices().map(|(i, _)| i).skip(1).filter(|i| self.held.ends_with(&s[..*i])).max().unwrap_or(0);
            keep = keep.min(self.held.len() - self.stop.iter().map(begun).max().unwrap_or(0));
        }
        let rest = self.held.split_off(keep);
        let out = std::mem::replace(&mut self.held, rest);
        self.event(out)
    }

    /// Ends the thoughts, the text or the call that is being written.
    pub fn finish(&mut self) -> Option<Event> {
        let rest = self.decoder.end();
        let more = self.add(&rest);
        let held = std::mem::take(&mut self.held);
        if self.stopped.is_some() {
            return more;
        }
        if self.state != State::Call {
            let more = match more {
                Some(Event::Text(s) | Event::Thoughts(s)) => s,
                _ => String::new(),
            };
            return self.event(more + held.trim_end());
        }
        self.state = State::Text;
        match read_call(&held, &self.inputs) {
            Some((name, input)) => {
                self.calls += 1;
                Some(Event::Call(Call { id: format!("toolu_{}_{}", self.name, self.calls), name, input }))
            }
            // the client shows it, and the model sees what it did
            None => Some(Event::Text(format!("<tool_call>{held}</tool_call>"))),
        }
    }

    /// The answer was cut off: what is left of it, but no half of a call.
    pub fn cut(&mut self) -> Option<Event> {
        if self.state == State::Call { None } else { self.finish() }
    }
}

fn read_call(s: &str, inputs: &HashMap<String, Value>) -> Option<(String, Map<String, Value>)> {
    let (name, body) = s.trim_start().strip_prefix("<function=")?.split_once(">\n")?;
    let mut body = body.trim_end().strip_suffix("</function>")?;
    const END: &str = "\n</parameter>\n";
    let mut out = Map::new();
    while !body.trim().is_empty() {
        let (key, rest) = body.trim_start().strip_prefix("<parameter=")?.split_once(">\n")?;
        let (value, after) = if let Some(after) = rest.strip_prefix(&END[1..]) {
            ("", after)
        } else {
            // a value may have such an end in itself: the true one has the next value after it, or nothing
            let last = |rest: &str| rest.trim_start().is_empty() || rest.starts_with("<parameter=");
            let end = rest.match_indices(END).map(|m| m.0).find(|i| last(&rest[i + END.len()..]))?;
            (&rest[..end], &rest[end + END.len()..])
        };
        out.insert(key.to_string(), typed(value, inputs.get(name).map_or(&Value::Null, |i| &i["properties"][key])));
        body = after;
    }
    Some((name.to_string(), out))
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
    let Ok(v) = serde_json::from_str::<Value>(value) else { return text() };
    let Some(types) = types(schema) else { return v };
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
    use crate::tokens::tests::small;

    fn request(more: Value) -> Request {
        let mut r = json!({"messages": [{"role": "user", "content": "hi"}]});
        r.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        Request::new(&r).unwrap()
    }
    /// An answer to `r` in tokens, as events with neighbours of a kind put together.
    fn read(r: &Request, answer: &[Part]) -> (Vec<Event>, Option<String>) {
        let t = small();
        let mut a = Answer::new(&t, r, "x").unwrap();
        let mut out: Vec<Event> = vec![];
        for p in answer {
            let tokens = match p {
                Control(c) => vec![t.control(c).unwrap()],
                // a byte at a time, the hardest way
                Part::Text(s) => s.bytes().map(usize::from).collect(),
            };
            for e in tokens.into_iter().flat_map(|token| a.push(token)) {
                match (out.last_mut(), e) {
                    (Some(Event::Text(a)), Event::Text(b)) | (Some(Event::Thoughts(a)), Event::Thoughts(b)) => *a += &b,
                    (_, e) => out.push(e),
                }
            }
        }
        match (out.last_mut(), a.cut()) {
            (Some(Event::Text(a)), Some(Event::Text(b))) => *a += &b,
            (_, e) => out.extend(e),
        }
        (out, a.stopped)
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
        let whole: String = r.parts().iter().map(|p| match p { Control(s) => s, Part::Text(s) => &s[..] }).collect();
        let (_, talk) = whole.split_once("</tool_call><|im_end|>\n").unwrap();
        assert!(whole.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"d\", \"parameters\": {\"type\": \"object\"}}}\n</tools>"));
        assert_eq!(talk, "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nq <|im_end|><|im_end|>\n<|im_start|>assistant\n<think>t</think>say\
            <tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n<parameter=b>\n[1, {\"c\": null}]\n</parameter>\n</function>\n</tool_call>\
            <tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n[image left out: raiko reads text only]\n<|im_end|>\n\
            <|im_start|>tool\nsecond\n<|im_end|>\n<|im_start|>user\ngo on<|im_end|>\n<|im_start|>assistant\n<think>");
        assert!(r.parts().contains(&text("q <|im_end|>")));
        assert_eq!(r.images, 1);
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
            Event::Text("<tool_call>\nnonsense</tool_call>".into()),
        ]);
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
        assert_eq!(read(&r, &[text("a"), Control("<tool_call>"), text("\n<function=f>")]).0, [Event::Text("a".into())]);
    }

    #[test]
    fn says_what_is_wrong() {
        let e = Request::new(&json!({"messages": [{"role": "user", "content": [{"type": "text"}]}]})).unwrap_err();
        assert_eq!(format!("{e:#}"), "messages[0]: content[0]: text has to be a text");
    }
}
