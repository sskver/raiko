//! Looks for barriers in compiled kernels that only some threads of a warp reach. LLVM may copy `bar.sync` into both ways of
//! an `if`: a warp whose threads take both waits forever, and the GPU says 100% at 54 W. It depends on the data, so tests may
//! not see it.
//!
//! What can differ between the threads of a warp comes from their number, and spreads from there. This only follows registers,
//! so it may complain where all is well, but what it lets pass is right as long as threads read the same from the same place.

use std::collections::HashMap;

/// What a register holds, for the threads of a warp.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Holds {
    Same,
    /// the thread's number times 2^this, and perhaps something that is the same and a multiple of 2^(this + 5)
    Number(u32),
    Mixed,
}
use Holds::{Mixed, Number, Same};

impl Holds {
    fn or(self, other: Self) -> Self {
        if self == other { self } else { Mixed }
    }
}

struct Line<'a> {
    at: usize,
    guard: Option<&'a str>,
    op: &'a str,
    /// registers and numbers, those that are written first
    args: Vec<&'a str>,
    writes: usize,
}

fn lines<'a>(body: &[(usize, &'a str)]) -> Vec<Line<'a>> {
    let sign = |c: char| !(c.is_ascii_alphanumeric() || "%_$.-".contains(c));
    body.iter().map(|(at, line)| {
        let line = line.split("//").next().unwrap_or_default().trim();
        let (guard, rest) = match line.strip_prefix('@') {
            Some(l) => l.split_once(char::is_whitespace).map_or((None, l), |(g, r)| (Some(g.trim_start_matches('!')), r.trim())),
            None => (None, line),
        };
        let (op, rest) = rest.split_once(char::is_whitespace).unwrap_or((rest.trim_end_matches(';'), ""));
        let args: Vec<&str> = rest.split(sign).filter(|a| !a.is_empty()).collect();
        let reads = ["st.", "bar.", "bra", "brx", "ret", "prefetch", "red."].iter().any(|o| op.starts_with(o));
        // results are one register, {several}, or two predicates with a | between them
        let first = if rest.trim_start().starts_with('{') { rest.split('}').next() } else { rest.split(',').next() };
        let writes = if reads { 0 } else { first.unwrap_or_default().split(sign).filter(|a| !a.is_empty()).count() };
        Line { at: *at, guard, op, args, writes }
    }).collect()
}

fn holds(line: &Line, known: &HashMap<&str, Holds>) -> Holds {
    let op = line.op;
    // each thread has its own, whatever it is made from
    if ["shfl", "atom", "wmma", "call"].iter().any(|o| op.starts_with(o)) {
        return Mixed;
    }
    let of = |a: &str| match a {
        "%tid.x" => Number(0),
        "%laneid" | "%clock" | "%clock64" => Mixed,
        a if a.starts_with("%lanemask") => Mixed,
        a => known.get(a).copied().unwrap_or(Same),
    };
    let from: Vec<Holds> = line.args[line.writes.min(line.args.len())..].iter().map(|a| of(a)).chain(line.guard.map(of)).collect();
    if op.starts_with("vote") || from.iter().all(|h| *h == Same) {
        return Same;
    }
    let number = |i: usize| line.args.get(i).and_then(|a| a.parse::<i64>().ok());
    if let (Some(Number(by)), None) = (from.first().copied(), line.guard) {
        let whole = 32i64 << by.min(40);
        match (op.split('.').next().unwrap_or_default(), number(2)) {
            ("mov" | "cvt", _) if from.len() == 1 => return Number(by),
            ("shr", Some(n)) if n >= by as i64 + 5 => return Same,
            ("shl", Some(n)) if (0..32).contains(&n) => return Number(by + n as u32),
            ("mul", Some(n)) if n > 0 && n.count_ones() == 1 => return Number(by + n.trailing_zeros()),
            ("add", Some(n)) if n % whole == 0 => return Number(by),
            ("and", Some(n)) if n % whole == 0 => return Same,
            ("setp", Some(n)) => {
                let first = if op.contains(".gt") || op.contains(".le") || op.contains(".hi") || op.contains(".ls") { n + 1 } else { n };
                if !op.contains(".eq") && !op.contains(".ne") && first % whole == 0 {
                    return Same;
                }
            }
            _ => {}
        }
    }
    Mixed
}

/// Blocks that are reached from `from` before `end`.
fn between(from: &[usize], end: usize, next: &[Vec<usize>]) -> Vec<usize> {
    let (mut seen, mut open) = (vec![false; next.len()], from.to_vec());
    let mut out = vec![];
    while let Some(b) = open.pop() {
        if b != end && !std::mem::replace(&mut seen[b], true) {
            out.push(b);
            open.extend(&next[b]);
        }
    }
    out
}

/// The first block after each one that all ways from it come through. The last of `next` is the end.
fn joins(next: &[Vec<usize>]) -> Vec<usize> {
    let n = next.len();
    let end = n - 1;
    let mut before = vec![vec![]; n];
    next.iter().enumerate().for_each(|(b, to)| to.iter().for_each(|t| before[*t].push(b)));
    // in the order they are left, from the end backwards
    let (mut order, mut seen, mut open) = (vec![], vec![false; n], vec![(end, 0)]);
    seen[end] = true;
    while let Some((b, i)) = open.pop() {
        if let Some(p) = before[b].get(i) {
            open.push((b, i + 1));
            if !std::mem::replace(&mut seen[*p], true) {
                open.push((*p, 0));
            }
        } else {
            order.push(b);
        }
    }
    let mut rank = vec![0; n];
    order.iter().enumerate().for_each(|(i, b)| rank[*b] = i);
    let mut join = vec![usize::MAX; n];
    join[end] = end;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().rev().skip(1) {
            let mut new = usize::MAX;
            for &t in next[b].iter().filter(|t| join[**t] != usize::MAX) {
                let mut a = t;
                while new != usize::MAX && a != new {
                    if rank[a] < rank[new] { a = join[a] } else { new = join[new] }
                }
                new = a;
            }
            changed |= join[b] != new;
            join[b] = new;
        }
    }
    // a loop without an end
    join.iter_mut().filter(|j| **j == usize::MAX).for_each(|j| *j = end);
    join
}

/// Lines of `body` with a barrier that not all threads of a warp may reach, and those with the branch before it.
fn wrong(body: &[(usize, &str)]) -> Vec<(usize, usize)> {
    let (mut names, mut tables) = (HashMap::new(), HashMap::<&str, Vec<&str>>::new());
    let mut table = None;
    let mut blocks: Vec<Vec<Line>> = vec![vec![]];
    for line in lines(body) {
        if let Some(name) = line.op.strip_suffix(':').filter(|n| n.starts_with('$') && line.args.is_empty()) {
            names.insert(name, blocks.len());
            blocks.push(vec![]);
        } else if let Some(name) = line.op.strip_suffix(':').filter(|_| line.args.first() == Some(&".branchtargets")) {
            table = Some(name);
        } else if let (Some(name), true) = (table, line.op.starts_with('$')) {
            tables.entry(name).or_default().push(line.op.trim_end_matches([',', ';']));
        } else if !line.op.is_empty() && !line.op.starts_with(['.', '{', '}', ')', '(']) {
            table = None;
            let ends = line.op.starts_with("br") || line.op == "ret";
            blocks.last_mut().unwrap().push(line);
            if ends {
                blocks.push(vec![]);
            }
        }
    }
    let end = blocks.len();
    let next: Vec<Vec<usize>> = blocks.iter().enumerate().map(|(b, lines)| {
        let mut to = vec![];
        let last = lines.last();
        if let Some(l) = last.filter(|l| l.op.starts_with("bra")) {
            to.push(names[l.args[0]]);
        } else if let Some(l) = last.filter(|l| l.op.starts_with("brx")) {
            to.extend(tables[l.args[1]].iter().map(|t| names[t]));
        }
        if last.is_none_or(|l| l.guard.is_some() || !l.op.starts_with("br") && l.op != "ret") {
            to.push(b + 1);
        } else if last.is_some_and(|l| l.op == "ret") {
            to.push(end);
        }
        to
    }).chain([vec![]]).collect();
    let join = joins(&next);

    // where each register is written
    let mut made: HashMap<&str, Vec<&Line>> = HashMap::new();
    blocks.iter().flatten().for_each(|l| l.args[..l.writes.min(l.args.len())].iter().for_each(|a| made.entry(a).or_default().push(l)));
    // may its value depend on the way that was taken? Not if all ways make the same of the same
    let once = |a: &str| made.get(a).is_none_or(|m| m.len() == 1);
    let depends = |a: &str| !once(a) && {
        let first = made[a][0];
        first.guard.is_some() || made[a].iter().any(|l| (l.op, &l.args, l.guard) != (first.op, &first.args, None)) || !first.args[first.writes..].iter().all(|a| once(a))
    };
    let depends: HashMap<&str, bool> = made.keys().map(|a| (*a, depends(a))).collect();
    let mut known: HashMap<&str, Holds> = HashMap::new();
    let mut parted: Vec<Option<usize>> = vec![None; end + 1];
    loop {
        let mut changed = false;
        for (b, lines) in blocks.iter().enumerate() {
            for l in lines {
                let new = holds(l, &known);
                for a in &l.args[..l.writes.min(l.args.len())] {
                    // threads that came another way have another of its values
                    let new = if parted[b].is_some() && depends[a] { Mixed } else { new };
                    let old = known.get(a).copied();
                    let both = old.map_or(new, |o| o.or(new));
                    if old != Some(both) {
                        known.insert(a, both);
                        changed = true;
                    }
                }
                let by = l.guard.or_else(|| l.args.first().filter(|_| l.op.starts_with("brx")).copied());
                if l.op.starts_with("br") && by.is_some_and(|g| known.get(g).is_some_and(|h| *h != Same)) {
                    for r in between(&next[b], join[b], &next) {
                        if parted[r].is_none() {
                            parted[r] = Some(l.at);
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let bars = blocks.iter().enumerate().filter_map(|(b, lines)| Some((lines, parted[b]?)));
    bars.flat_map(|(lines, from)| lines.iter().filter(|l| l.op.starts_with("bar.")).map(move |l| (l.at, from))).collect()
}

/// All that is wrong with the kernels of a PTX file, in words.
pub fn check(ptx: &str) -> Vec<String> {
    let mut out = vec![];
    let mut kernel: Option<(&str, Vec<(usize, &str)>)> = None;
    let mut deep = 0;
    for (i, line) in ptx.lines().enumerate() {
        let brace = line.split("//").next().unwrap_or_default().trim();
        deep += (brace == "{") as usize;
        if let Some((_, name)) = line.split_once(".entry ") {
            (kernel, deep) = (Some((name.trim_end_matches(['(', ')', ' ']), vec![])), 0);
        } else if brace == "}" && deep > 1 {
            deep -= 1;
        } else if brace == "}" {
            deep = 0;
            if let Some((name, body)) = kernel.take() {
                out.extend(wrong(&body).iter().map(|(bar, branch)| format!("{name}: only some threads of a warp may reach the barrier in line {bar}, after the branch in line {branch}")));
            }
        } else if let Some((_, body)) = &mut kernel {
            body.push((i + 1, line));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kernel with a barrier in both ways of a branch by %p1, or after them.
    fn kernel(p1: &str, inside: bool) -> String {
        let bar = "\tbar.sync 0;\n";
        let (each, after) = if inside { (bar, "") } else { ("", bar) };
        format!(
            ".visible .entry k(\n)\n{{\n\tmov.u32 %r1, %tid.x;\n\tld.param.u32 %r9, [k_param_0];\n{p1}\n\t@%p1 bra \t$L__BB0_1;\n\
             \tmov.b32 %r5, 7;\n{each}\tbra.uni \t$L__BB0_2;\n$L__BB0_1:\n\tmov.b32 %r5, 8;\n{each}$L__BB0_2:\n{after}\
             \tsetp.eq.u32 %p2, %r5, 7;\n\t@%p2 bra \t$L__BB0_3;\n{after}$L__BB0_3:\n\tret;\n}}\n"
        )
    }

    #[test]
    fn finds_barriers_that_some_threads_miss() {
        // all threads of a warp take the same way
        for same in ["\tsetp.lt.u32 %p1, %r9, 5;", "\tsetp.gt.u32 %p1, %r1, 127;", "\tshr.u32 %r2, %r1, 5;\n\tsetp.eq.u32 %p1, %r2, 3;"] {
            assert_eq!(check(&kernel(same, true)), [""; 0], "{same}");
            assert_eq!(check(&kernel(same, false)), [""; 0], "{same}");
        }
        for mixed in ["\tsetp.gt.u32 %p1, %r1, 100;", "\tsetp.lt.u32 %p1, %r1, %r9;", "\tshr.u32 %r2, %r1, 3;\n\tsetp.eq.u32 %p1, %r2, 3;"] {
            assert_eq!(check(&kernel(mixed, true)).len(), 2, "{mixed}");
            // the first is reached by all. The second depends on %r5, which says what way a thread took
            assert_eq!(check(&kernel(mixed, false)).len(), 1, "{mixed}");
        }
    }

    #[test]
    fn the_same_value_from_both_ways_is_no_way() {
        let k = kernel("\tsetp.eq.u32 %p1, %r1, 0;", false).replace("%r5, 8", "%r5, 7");
        assert_eq!(check(&k), [""; 0]);
    }
}
