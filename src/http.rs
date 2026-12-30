//! As much of HTTP as an API needs. Each connection has its own thread and carries one request.

use std::io::{BufRead, BufReader, Error, ErrorKind, Read, Result, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

use serde_json::Value;

/// A conversation of a million tokens with many images fits.
const BODY: usize = 256 << 20;
const HEAD: u64 = 64 << 10;
/// Clients that stop in the middle of a request, or do not take the answer, are given up.
const PATIENCE: Duration = Duration::from_secs(60);

pub struct Call {
    pub method: String,
    /// without what comes after a ?
    pub path: String,
    /// from `authorization: Bearer` or `x-api-key`
    pub key: String,
    pub body: Vec<u8>,
}

pub struct Reply(TcpStream);

impl Reply {
    pub fn json(&mut self, status: u16, v: &Value) -> Result<()> {
        let body = v.to_string();
        let name = match status {
            200 => "OK",
            400 => "Bad Request",
            401 => "Unauthorized",
            404 => "Not Found",
            413 => "Content Too Large",
            _ => "Internal Server Error",
        };
        let head = format!("HTTP/1.1 {status} {name}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", body.len());
        self.0.write_all((head + &body).as_bytes())
    }
    /// Starts a stream of events. It ends with the connection.
    pub fn events(&mut self) -> Result<()> {
        self.0.write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\nconnection: close\r\n\r\n")
    }
    /// Sends events that are already put as text.
    pub fn send(&mut self, events: &str) -> Result<()> {
        self.0.write_all(events.as_bytes())
    }
    /// Did the client hang up?
    pub fn gone(&self) -> bool {
        let _ = self.0.set_read_timeout(Some(Duration::from_millis(1)));
        match self.0.peek(&mut [0]) {
            Ok(n) => n == 0,
            Err(e) => !matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted),
        }
    }
}

fn wrong(what: &str) -> Error {
    Error::new(ErrorKind::InvalidData, what)
}

fn read(stream: &TcpStream) -> Result<Option<Call>> {
    let mut r = BufReader::new(stream);
    let line = |r: &mut dyn BufRead| {
        let mut s = String::new();
        r.take(HEAD).read_line(&mut s)?;
        if s.ends_with('\n') { Ok(s.trim_end().to_string()) } else { Err(wrong("a line of the request is cut off")) }
    };
    if r.fill_buf()?.is_empty() {
        // connected and left, as those do who only look whether somebody is there
        return Ok(None);
    }
    let first = line(&mut r)?;
    let mut words = first.split(' ');
    let (Some(method), Some(path), Some("HTTP/1.1" | "HTTP/1.0")) = (words.next(), words.next(), words.next()) else {
        return Err(wrong("this is not HTTP/1.1"));
    };
    let path = path.split('?').next().unwrap_or_default();
    let (mut key, mut size, mut chunked, mut waits, mut head) = (String::new(), 0, false, false, 0);
    loop {
        let line = line(&mut r)?;
        head += line.len() as u64;
        if line.is_empty() {
            break;
        }
        if head > HEAD {
            return Err(wrong("the headers are too long"));
        }
        let (name, value) = line.split_once(':').ok_or_else(|| wrong("a header without a colon"))?;
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "authorization" => key = value.strip_prefix("Bearer ").unwrap_or_default().to_string(),
            "x-api-key" if key.is_empty() => key = value.to_string(),
            "content-length" => size = value.parse().map_err(|_| wrong("content-length is not a number"))?,
            "transfer-encoding" => chunked = value.eq_ignore_ascii_case("chunked"),
            "expect" => waits = value.eq_ignore_ascii_case("100-continue"),
            _ => {}
        }
    }
    if waits {
        (&*stream).write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    let mut body = vec![];
    loop {
        if chunked {
            let line = line(&mut r)?;
            size = usize::from_str_radix(line.split(';').next().unwrap_or_default().trim(), 16).map_err(|_| wrong("a chunk without its size"))?;
        }
        if size > BODY - body.len() {
            return Err(Error::new(ErrorKind::FileTooLarge, "the request is larger than 256 MB"));
        }
        if (&mut r).take(size as u64).read_to_end(&mut body)? < size {
            return Err(wrong("the request is cut off"));
        }
        if !chunked {
            break;
        }
        // the end of the chunk, or, after the last, whatever headers come late
        while !line(&mut r)?.is_empty() {}
        if size == 0 {
            break;
        }
    }
    Ok(Some(Call { method: method.to_string(), path: path.to_string(), key, body }))
}

/// Answers for as long as the program runs. `wrong` puts what is wrong with a request as the API does.
pub fn listen(listener: &TcpListener, answer: &(dyn Fn(Call, &mut Reply) -> Result<()> + Sync), error: &(dyn Fn(&str) -> Value + Sync)) {
    std::thread::scope(|threads| {
        for stream in listener.incoming() {
            let Ok(stream) = stream else {
                // out of files, most likely: some will be closed soon
                std::thread::sleep(Duration::from_millis(100));
                continue;
            };
            threads.spawn(move || {
                // tokens go out as they come. None of these can fail on a socket that is open
                let _ = (stream.set_nodelay(true), stream.set_read_timeout(Some(PATIENCE)), stream.set_write_timeout(Some(PATIENCE)));
                let call = read(&stream);
                let mut reply = Reply(stream);
                // an error from here on means that the client is gone
                let _ = match call {
                    Ok(Some(call)) => answer(call, &mut reply),
                    Ok(None) => Ok(()),
                    Err(e) => reply.json(if e.kind() == ErrorKind::FileTooLarge { 413 } else { 400 }, &error(&e.to_string())),
                };
            });
        }
    });
}
