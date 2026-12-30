//! What the server shows: in a terminal the banner, colours and a line at the bottom with how it goes, elsewhere plain
//! lines. Other commands print as they always did.

use std::io::{IsTerminal, Write};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The name, two pixels to a character. The cursor comes after it.
const BANNER: [&str; 4] = [
    "          ▀ █          ",
    "█▄▀▀  ▀▀▄ █ █ ▄▀ ▄▀▀▄  ",
    "█    ▄▀▀█ █ █▀▄  █  █  ",
    "▀     ▀▀▀ ▀ ▀  ▀  ▀▀   ",
];

/// Colours, as red, green and blue, and as the nearest of 256.
struct Ink(u8, u8, u8, u8);
const VOID: Ink = Ink(0x0b, 0x0a, 0x0c, 232);
const BONE: Ink = Ink(0xe8, 0xe4, 0xd8, 254);
const CRIMSON: Ink = Ink(0xe5, 0x38, 0x3b, 167);
/// only for "ready"
const STRIKE: Ink = Ink(0xf5, 0xd9, 0x0a, 220);
const ASH: Ink = Ink(0x8a, 0x86, 0x8f, 245);

struct Look {
    /// a terminal, that knows all colours or only 256
    terminal: Option<bool>,
    /// the line at the bottom, once there is something to say
    bar: Option<Bar>,
    drawn: Option<Instant>,
    /// tell how each answer was written
    details: bool,
}
#[derive(Clone, Default)]
pub struct Bar {
    /// tokens a second of the last answer, or the one being written
    pub speed: f64,
    /// all tokens written since the start, and read, and the seconds that took. Neither counts what was known, nor waiting
    pub wrote: (usize, f64),
    pub read: (usize, f64),
    pub answers: usize,
    /// how full the context is, in percent
    pub full: f64,
}

impl Bar {
    fn text(&self) -> String {
        let number = |v: f64| if v > 0.0 { format!("{v:.0}") } else { "-".to_string() };
        let mean = |(tokens, seconds): (usize, f64)| number(if seconds > 0.0 { tokens as f64 / seconds } else { 0.0 });
        format!(
            " raiko ▌ write {} tok/s, avg {} ▌ read avg {} tok/s ▌ {} req ▌ kv {:.0}% ",
            number(self.speed), mean(self.wrote), mean(self.read), self.answers, self.full
        )
    }
}

/// None: not the server.
static LOOK: Mutex<Option<Look>> = Mutex::new(None);

impl Look {
    fn ink(&self, s: &str, front: &Ink, back: Option<&Ink>) -> String {
        let Some(all) = self.terminal else { return s.to_string() };
        let code = |i: &Ink, place: u8| if all { format!("\x1b[{place};2;{};{};{}m", i.0, i.1, i.2) } else { format!("\x1b[{place};5;{}m", i.3) };
        format!("{}{}{s}\x1b[0m", code(front, 38), back.map_or(String::new(), |b| code(b, 48)))
    }
    fn bar(&mut self) -> String {
        let (Some(bar), Some(_)) = (&self.bar, self.terminal) else { return String::new() };
        self.drawn = Some(Instant::now());
        let line = bar.text();
        // cut off at the edge: a second line would not be wiped
        format!("\x1b[?7l{}\x1b[?7h", self.ink(&line, &VOID, Some(&BONE)))
    }
    /// Lines go where the bar was, and the bar after them.
    fn put(&mut self, text: &str) {
        let wipe = if self.terminal.is_some() { "\r\x1b[K" } else { "" };
        let out = format!("{wipe}{text}{}", self.bar());
        // nobody to tell if this fails
        let _ = std::io::stderr().lock().write_all(out.as_bytes());
    }
    fn line(&self, part: &str, text: &str, front: &Ink) -> String {
        let head = format!("INFO {} [{part}]", clock());
        format!("{} {}\n", self.ink(&head, &ASH, None), self.ink(text, front, None))
    }
}

fn with(f: impl FnOnce(&mut Look)) -> bool {
    // a thread that failed while it printed does not matter to the others
    let mut look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    look.as_mut().map(f).is_some()
}

/// From here on this is the server.
pub fn start(details: bool) {
    let var = |name: &str| std::env::var(name).unwrap_or_default();
    let terminal = std::io::stderr().is_terminal() && var("NO_COLOR").is_empty() && var("TERM") != "dumb";
    let all = ["truecolor", "24bit"].contains(&var("COLORTERM").as_str());
    let mut look = Look { terminal: terminal.then_some(all), bar: None, drawn: None, details };
    if terminal {
        let row = |(i, name): (usize, &&str)| {
            // the last row is half as high
            let (cursor, version) = if i < 3 { ("████", "") } else { ("▀▀▀▀", concat!("  ", env!("CARGO_PKG_VERSION"))) };
            format!("  {}{}{}\n", look.ink(name, &BONE, None), look.ink(cursor, &CRIMSON, None), look.ink(version, &ASH, None))
        };
        let rows: String = BANNER.iter().enumerate().map(row).collect();
        look.put(&format!("\n{rows}\n"));
    }
    *LOOK.lock().unwrap_or_else(|e| e.into_inner()) = Some(look);
}

/// A line of what happened. `part` of the program says it.
pub fn say(part: &str, text: &str) {
    if !with(|look| look.put(&look.line(part, text, &BONE))) {
        eprintln!("{text}");
    }
}

/// How an answer was written: passes, drafts and the cache. The server only says it if asked to.
pub fn detail(text: &str) {
    if !with(|look| {
        if look.details {
            look.put(&look.line("engine", text, &ASH));
        }
    }) {
        eprintln!("{text}");
    }
}

/// The server takes requests.
pub fn ready(text: &str) {
    with(|look| {
        look.bar = Some(Bar::default());
        look.put(&look.line("server", text, &STRIKE));
    });
}

/// Changes the line at the bottom, and draws it a few times a second at most.
pub fn bar(now: bool, change: impl FnOnce(&mut Bar)) {
    with(|look| {
        if let Some(bar) = &mut look.bar {
            change(bar);
            if look.terminal.is_some() && (now || look.drawn.is_none_or(|d| d.elapsed() > Duration::from_millis(200))) {
                look.put("");
            }
        }
    });
}

/// Month, day and time here.
fn clock() -> String {
    /// C's `struct tm`
    #[repr(C)]
    #[derive(Default)]
    struct Time {
        sec: i32,
        min: i32,
        hour: i32,
        day: i32,
        month: i32,
        rest: [i32; 4],
        offset: i64,
        zone: usize,
    }
    unsafe extern "C" {
        fn localtime_r(seconds: *const i64, out: *mut Time) -> *mut Time;
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
    let mut t = Time::default();
    // SAFETY: both are valid, and Time is laid out as in glibc on x86-64
    unsafe { localtime_r(&now, &mut t) };
    format!("{:02}-{:02} {:02}:{:02}:{:02}", t.month + 1, t.day, t.hour, t.min, t.sec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bar_tells_means_of_all_tokens() {
        assert_eq!(Bar::default().text(), " raiko ▌ write - tok/s, avg - ▌ read avg - tok/s ▌ 0 req ▌ kv 0% ");
        // 100 tokens in 1 s and 900 in 3 s are 250 a second, not the 200 between their speeds
        let bar = Bar { speed: 281.4, wrote: (1000, 4.0), read: (69000, 14.0), answers: 3, full: 26.2 };
        assert_eq!(bar.text(), " raiko ▌ write 281 tok/s, avg 250 ▌ read avg 4929 tok/s ▌ 3 req ▌ kv 26% ");
    }
}
