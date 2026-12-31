//! Anthropic's Messages API. All answers are written on the thread that has the GPU (src/serve/turns.rs says whose turn it is);
//! all else happens on the threads of the connections.

pub mod chat;
pub mod http;
pub mod look;
pub mod mock;
pub mod turns;

use std::io::Result as Sent;
use std::net::TcpListener;
use std::sync::{Mutex, Once};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde_json::{Value, json};

use crate::engine::sample::Sampler;
use crate::engine::write::{Ask, News, Writer};
use crate::model::tokens::Tokens;
use crate::serve::chat::{Album, Answer, Event, Memory, Request};
use crate::serve::http::{Call, Reply};
use crate::serve::turns::{Job, Rules};

/// How often to look whether the client is still there, and how long it hears nothing at most.
const LOOK: Duration = Duration::from_millis(250);
const QUIET: Duration = Duration::from_secs(5);

pub struct Options {
    pub key: Option<String>,
    /// for requests that do not say
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    /// for requests that think and name no effort, or "medium", which the model does not have
    pub effort: &'static str,
    /// the most tokens of an image, if the model may see any
    pub images: Option<usize>,
}

struct Server<'a> {
    t: &'a Tokens,
    o: Options,
    context: usize,
    jobs: Mutex<Sender<Job>>,
    memory: Mutex<Memory>,
    album: Mutex<Album>,
    count: AtomicU64,
    start: u64,
}

/// Answers requests until the program is stopped.
pub fn serve(writer: &mut dyn Writer, t: &Tokens, listener: &TcpListener, o: Options, rules: Rules) -> Result<()> {
    let (jobs, queue) = channel::<Job>();
    let start = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64;
    let s = Server { t, o, context: writer.context(), jobs: jobs.into(), memory: Mutex::default(), album: Mutex::default(), count: 0.into(), start };
    std::thread::scope(|threads| {
        threads.spawn(|| http::listen(listener, &|call, reply| s.answer(&call, reply), &|e| error("invalid_request_error", e)));
        turns::run(writer, &queue, &rules);
    });
    Ok(())
}

fn error(kind: &str, message: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

/// How an answer ended.
struct End {
    reason: &'static str,
    sequence: Option<String>,
    known: usize,
    wrote: usize,
    thoughts: usize,
    events: Vec<Event>,
}

impl End {
    fn usage(&self, prompt: usize) -> Value {
        // no request is known as a whole, so input_tokens is never 0
        json!({"input_tokens": prompt - self.known, "cache_creation_input_tokens": 0, "cache_read_input_tokens": self.known, "output_tokens": self.wrote})
    }
}

enum Step {
    /// nothing new
    Quiet,
    Events(Vec<Event>),
}

impl Server<'_> {
    fn answer(&self, call: &Call, reply: &mut Reply) -> Sent<()> {
        if (&call.method[..], &call.path[..]) == ("GET", "/health") {
            return reply.json(200, &json!({"status": "ok"}));
        }
        if self.o.key.as_ref().is_some_and(|k| !same(k, &call.key)) {
            return reply.json(401, &error("authentication_error", "wrong or missing API key"));
        }
        match (&call.method[..], &call.path[..]) {
            ("GET", "/v1/models") => reply.json(200, &json!({"data": [self.model("raiko")], "has_more": false, "first_id": "raiko", "last_id": "raiko"})),
            // there is only one, whatever a client calls it
            ("GET", path) if let Some(name) = path.strip_prefix("/v1/models/") => reply.json(200, &self.model(name)),
            ("POST", "/v1/messages" | "/v1/messages/count_tokens") => {
                let read = serde_json::from_slice(&call.body).context("the request is not JSON").and_then(|v| Request::new(&v)).map(|mut r| {
                    if r.effort != "off" && matches!(r.asked.as_deref(), None | Some("medium")) {
                        r.effort = self.o.effort;
                    }
                    if let Some(most) = self.o.images {
                        r.look(most, &self.album);
                    }
                    r
                });
                let (r, prompt) = match read.and_then(|r| r.tokens(self.t, &self.memory()).map(|p| (r, p))) {
                    Ok(r) => r,
                    Err(e) => return reply.json(400, &error("invalid_request_error", &format!("{e:#}"))),
                };
                if call.path.ends_with("count_tokens") {
                    return reply.json(200, &json!({"input_tokens": prompt.len()}));
                }
                self.message(&r, prompt, reply)
            }
            (method, path) => reply.json(404, &error("not_found_error", &format!("raiko has no {method} {path}"))),
        }
    }

    fn memory(&self) -> std::sync::MutexGuard<'_, Memory> {
        self.memory.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What the model can do, in Anthropic's words. "medium" and "max" work too, but as other efforts.
    fn model(&self, id: &str) -> Value {
        let is = |supported: bool| json!({"supported": supported});
        let (yes, no) = (is(true), is(false));
        json!({
            "type": "model", "id": id, "display_name": "Qwen4-35B-A3B on raiko", "created_at": "1970-01-01T00:00:00Z",
            "lifecycle": "active", "deprecated_at": null, "retires_at": null, "line": null,
            "max_input_tokens": self.context - 1, "max_tokens": self.context - 1,
            "capabilities": {
                "effort": {"supported": true, "low": yes, "medium": no, "high": yes, "xhigh": yes, "max": no},
                "thinking": {"supported": true, "types": {"adaptive": yes, "enabled": yes, "disabled": yes, "between_tools": yes}},
                "image_input": is(self.o.images.is_some()), "pdf_input": no, "batch": no, "citations": no, "code_execution": no, "structured_outputs": no,
                "context_management": no, "server_tools": {"supported": false, "web_search": no, "code_execution": no},
            },
        })
    }

    fn message(&self, r: &Request, prompt: Vec<usize>, reply: &mut Reply) -> Sent<()> {
        let size = prompt.len();
        if size >= self.context {
            // Claude Code knows these words, and makes the conversation shorter
            return reply.json(400, &error("invalid_request_error", &format!("prompt is too long: {size} tokens > {} maximum", self.context - 1)));
        }
        if r.most == Some(0) {
            return reply.json(400, &error("invalid_request_error", "max_tokens: has to be at least 1"));
        }
        if r.left_out() > 0 {
            let why = if self.o.images.is_some() { "they could not be read" } else { "without --mmproj raiko reads text only" };
            look::say("server", &format!("left out {} images: {why}", r.left_out()));
        }
        if let Some(asked) = r.asked.as_ref().filter(|a| *a != r.effort) {
            static ONCE: Once = Once::new();
            ONCE.call_once(|| look::say("server", &format!("the model has no effort {asked:?}, {:?} is used", r.effort)));
        }
        let start = Instant::now();
        let number = self.count.fetch_add(1, Ordering::Relaxed);
        let name = format!("{:x}_{number}", self.start);
        let answer = match Answer::new(self.t, r, &name) {
            Ok(a) => a,
            Err(e) => return reply.json(500, &error("api_error", &format!("{e:#}"))),
        };
        let sampler = Sampler {
            temperature: r.temperature.unwrap_or(self.o.temperature),
            top_p: r.top_p.unwrap_or(self.o.top_p),
            // 0 is what some clients say for "all"
            top_k: r.top_k.filter(|k| *k > 0).unwrap_or(self.o.top_k),
            seed: self.start.wrapping_add(number),
        };
        let (news, hears) = channel();
        let most = r.most.unwrap_or(usize::MAX).min(self.context - size);
        let job = Job { ask: Ask { prompt, images: r.shots(), most, sampler }, news, whole: most, known: None, thoughts: (r.effort != "off").then_some(0), budget: r.budget, loops: None };
        // the other end is there as long as the program runs, and nobody panics with the lock
        self.jobs.lock().map_err(|_| std::io::ErrorKind::Other)?.send(job).map_err(|_| std::io::ErrorKind::Other)?;

        let mut message = json!({
            "id": format!("msg_{name}"), "type": "message", "role": "assistant", "model": r.model, "content": [],
            "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": size, "output_tokens": 0},
        });
        let end = if r.stream {
            reply.events()?;
            self.stream(&message, size, answer, hears, reply)?
        } else {
            let end = self.follow(answer, hears, size, &mut |_| if reply.gone() { Err(std::io::ErrorKind::BrokenPipe.into()) } else { Ok(()) })?;
            match end {
                Err(e) => {
                    reply.json(500, &error("api_error", &e))?;
                    None
                }
                Ok(end) => {
                    message["content"] = end.events.iter().filter_map(block).collect();
                    message["stop_reason"] = end.reason.into();
                    message["stop_sequence"] = json!(end.sequence);
                    message["usage"] = end.usage(size);
                    reply.json(200, &message)?;
                    Some(end)
                }
            }
        };
        if let Some(e) = end {
            look::bar(false, |b| b.answers += 1);
            look::say("server", &format!("read {} and knew {}, wrote {} ({} of them thoughts): {}, {:.1} s", size - e.known, e.known, e.wrote, e.thoughts, e.reason, start.elapsed().as_secs_f32()));
        }
        Ok(())
    }

    /// Hands on what the model writes until the answer ends. The outer error: the client is gone. The inner: the model failed.
    fn follow(&self, mut a: Answer, hears: Receiver<Result<News>>, size: usize, step: &mut dyn FnMut(Step) -> Sent<()>) -> Sent<Result<End, String>> {
        let (mut known, mut wrote) = (0, 0);
        let mut all = vec![];
        loop {
            match hears.recv_timeout(LOOK) {
                Err(RecvTimeoutError::Timeout) => step(Step::Quiet)?,
                Ok(Ok(News::Reads { known: k })) => {
                    known = k;
                    step(Step::Quiet)?;
                }
                Ok(Ok(News::Wrote(tokens))) => {
                    let mut events = vec![];
                    for t in tokens {
                        wrote += 1;
                        join(&mut events, a.push(t));
                        if a.over() {
                            break;
                        }
                    }
                    join(&mut all, events.clone());
                    step(Step::Events(events))?;
                    look::bar(false, |b| b.full = (size + wrote) as f64 / self.context as f64 * 1e2);
                }
                Ok(Err(e)) => return Ok(Err(format!("{e:#}"))),
                Err(RecvTimeoutError::Disconnected) => break,
            }
            if a.over() {
                break;
            }
        }
        let rest = a.cut();
        join(&mut all, rest.clone());
        step(Step::Events(rest))?;
        if a.ended {
            self.memory().learn(&all, std::mem::take(&mut a.wrote));
        }
        let reason = match () {
            _ if a.stopped.is_some() => "stop_sequence",
            _ if !a.ended => "max_tokens",
            _ if a.calls > 0 => "tool_use",
            _ => "end_turn",
        };
        Ok(Ok(End { reason, sequence: a.stopped, known, wrote, thoughts: a.thoughts, events: all }))
    }

    /// Sends an answer as Anthropic's events.
    fn stream(&self, message: &Value, size: usize, a: Answer, hears: Receiver<Result<News>>, reply: &mut Reply) -> Sent<Option<End>> {
        // the name of an event is also its type
        let put = |out: &mut String, v: Value| *out += &format!("event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap_or_default());
        let mut out = String::new();
        put(&mut out, json!({"type": "message_start", "message": message}));
        reply.send(&out)?;
        let (mut index, mut open, mut sent) = (0, None, Instant::now());
        // a call that is being sent, and whether one ended as none
        let (mut begun, mut broken) = (false, false);
        let end = self.follow(a, hears, size, &mut |step| {
            let mut out = String::new();
            let Step::Events(events) = step else {
                if reply.gone() {
                    return Err(std::io::ErrorKind::BrokenPipe.into());
                }
                if sent.elapsed() > QUIET {
                    put(&mut out, json!({"type": "ping"}));
                    reply.send(&out)?;
                    sent = Instant::now();
                }
                return Ok(());
            };
            for e in events {
                let (kind, block, delta) = match &e {
                    Event::Thoughts(s) => ("thinking", block(&Event::Thoughts(String::new())), json!({"type": "thinking_delta", "thinking": s})),
                    // half of this call was sent already: its JSON has no end, and the client tells the model
                    Event::Broken(_) if begun => {
                        broken = true;
                        continue;
                    }
                    Event::Text(s) | Event::Broken(s) => ("text", block(&Event::Text(String::new())), json!({"type": "text_delta", "text": s})),
                    Event::Begin { id, name } => {
                        begun = true;
                        ("tool_use", Some(json!({"type": "tool_use", "id": id, "name": name, "input": {}})), Value::Null)
                    }
                    Event::Piece(s) => ("tool_use", None, json!({"type": "input_json_delta", "partial_json": s})),
                    Event::Call(_) => {
                        begun = false;
                        continue;
                    }
                };
                if let Some(block) = block.filter(|_| open != Some(kind) || kind == "tool_use") {
                    if open.is_some() {
                        put(&mut out, json!({"type": "content_block_stop", "index": index}));
                        index += 1;
                    }
                    open = Some(kind);
                    put(&mut out, json!({"type": "content_block_start", "index": index, "content_block": block}));
                }
                if !delta.is_null() {
                    put(&mut out, json!({"type": "content_block_delta", "index": index, "delta": delta}));
                }
            }
            if !out.is_empty() {
                reply.send(&out)?;
                sent = Instant::now();
            }
            Ok(())
        })?;
        let mut out = String::new();
        let end = match end {
            Err(e) => {
                put(&mut out, error("api_error", &e));
                None
            }
            Ok(mut end) => {
                if broken && end.reason == "end_turn" {
                    end.reason = "tool_use";
                }
                if open.is_some() {
                    put(&mut out, json!({"type": "content_block_stop", "index": index}));
                }
                put(&mut out, json!({"type": "message_delta", "delta": {"stop_reason": end.reason, "stop_sequence": end.sequence}, "usage": end.usage(size)}));
                put(&mut out, json!({"type": "message_stop"}));
                Some(end)
            }
        };
        reply.send(&out)?;
        Ok(end)
    }
}

/// Takes the same time for all keys of a length.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

/// Adds events, and puts neighbours of a kind together.
fn join(out: &mut Vec<Event>, new: Vec<Event>) {
    for e in new {
        match (out.last_mut(), e) {
            (Some(Event::Text(a)), Event::Text(b)) | (Some(Event::Thoughts(a)), Event::Thoughts(b)) | (Some(Event::Piece(a)), Event::Piece(b)) => *a += &b,
            (_, e) => out.push(e),
        }
    }
}

/// A block of an answer that is sent as a whole.
fn block(e: &Event) -> Option<Value> {
    Some(match e {
        Event::Thoughts(s) => json!({"type": "thinking", "thinking": s, "signature": ""}),
        Event::Text(s) | Event::Broken(s) => json!({"type": "text", "text": s}),
        Event::Call(c) => json!({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input}),
        Event::Begin { .. } | Event::Piece(_) => return None,
    })
}
