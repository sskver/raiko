mod bench;
mod cache;
mod chat;
mod check;
mod copy;
mod dspine;
mod engine;
mod far;
mod gguf;
mod gpu;
mod http;
mod lab;
mod mock;
mod model;
mod pack;
mod quant;
mod read;
mod reference;
mod sample;
mod serve;
mod spine;
mod tensors;
mod tokens;
mod write;
#[path = "../kernels/shape.rs"]
mod shape;

use std::cell::Cell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};

use cache::Cache;
use copy::Copies;
use engine::Engine;
use gpu::{Gpu, Place};
use model::Model;
use sample::Sampler;
use spine::{How, Spine};
use reference::Reference;

const USAGE: &str = "\
raiko info MODEL                      sizes and memory plan
raiko ref MODEL IDS [-n N] [-d FILE]  greedy text on the CPU; IDS is 1,2,3; -d writes every layer's values
raiko run MODEL IDS [-n N] [-d DRAFTER] [-s SURE] [-g GPU] [--temp T] [--top-p P] [--top-k K] [--seed S]
               [--drafts drawn|likeliest] [--endless yes] [--slow yes] [--copy no]
                                      text on the GPU, for one or more prompts (IDS:IDS, IDS: numbers
                                      with commas, or @FILE); DRAFTER: the
                                      model.safetensors of DSpine 2; SURE: how likely a draft must be right to be tried
all of these on the GPU also take [-c CONTEXT], the tokens there is room for, [-r TOKENS], how
many a long pass takes, [--profile yes], what those spend their time on, and [-k BLOCKS], how many index
blocks attention looks at (512; fewer only for tests), [--cache GB], room for conversations to go on with (0), and
[--cache-in ram|vram], where that is
raiko serve MODEL --mock yes [-c CONTEXT] [--host 127.0.0.1] [--port 8090] [--key-file FILE] [--reads N] [--writes N]
                                      Anthropic's API. Only with a pretend model so far, that reads and writes N
                                      tokens a second. Others than this machine need the key in FILE
raiko prompt MODEL REQUEST...         the tokens that requests of Anthropic's API (JSON files) become, a line each
raiko test MODEL [-d DRAFTER] [--truth FILE] [-g GPU]
                                      all of the checks below, about two minutes; for after every change
raiko check MODEL IDS [-t SIZES] [-g GPU]
                                      compares every layer with the CPU's; SIZES (1,3,8): tokens in each pass
raiko read MODEL IDS [-g GPU]         reads prompts in long and short passes and compares
raiko judge MODEL IDS [--truth FILE] [-g GPU]
                                      compares both with the CPU, or with what it wrote to FILE before
raiko truth MODEL IDS FILE [-n TOKENS] [-k BLOCKS] [--noise PART]
                                      the CPU's results for `judge`, about 3 tokens a second; with --noise 0.001 every
                                      layer is wrong by a thousandth, to see what that grows into
raiko undo MODEL IDS [-g GPU]         takes back wrong tokens and expects no trace of them
raiko pairs MODEL IDS, raiko chunks MODEL IDS
                                      compare the kernels for many tokens with those for one, and with f64
raiko passes MODEL IDS [-d DRAFTER]
                                      what the passes that write text spend their time on, or what its drafts do
raiko replay MODEL IDS [-t SIZES]     the same passes with their kernels in another order: what does it cost that all is cold?
raiko stamps MODEL IDS [-t SIZES] [-d DRAFTER]     the clock at each step of some kernels, in all their blocks
raiko walk MODEL TEXTS -d DRAFTER
                                      drafts at every token of texts that the model wrote, each the prompt's length and then
                                      all tokens, for walk.py: what a way to use drafts is worth, the same every time
raiko work MODEL IDS:IDS -d DRAFTER [-n TOKENS]
                                      the benchmark: writes after each prompt three times, and tells the medians, how long the passes
                                      are, and where the time goes
raiko heads MODEL TEXTS -d DRAFTER [-n LAST]
                                        does the 4-bit head find the same best tokens as the whole one?
raiko far MODEL IDS [-d DRAFTER] [-t SLOTS,RING]
                                      are old keys and values in RAM the same as on the card? With numbers: for reading IDS
raiko logits MODEL TEXTS --truth FILE [-n LAST]
                                      what comes after each token of texts, all of it, to FILE.0 ..
raiko live MODEL IDS -d DRAFTER       what DSpine 2 is told after wrong drafts, against a run without any
raiko spoil MODEL TEXTS -d DRAFTER    breaks each thing it is told, and expects that to cost drafts
raiko cache MODEL IDS:IDS [-d DRAFTER] [-g GPU]
                                      leaves conversations, comes back, and expects the same to the last bit
raiko spine MODEL DRAFTER CASES        compares the DSpine 2 drafter, on CPU and GPU, with what its authors' code makes of saved inputs
raiko lab [-g GPU] [-k limits|tile|attention|small|switch|load|copy|ram|slots|ties]
                                      experiments that need no model, see LAB.md
raiko bench MODEL [-g GPU] [-k NAME] [-p PTX]
                                      times the kernels (dense, mix, experts, or all); -p adds others to compare with";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["info", path] => Model::open(path)?.print_info(),
        ["ref", path, ids, ref rest @ ..] => {
            let (mut n, mut dump) = (16, None);
            for o in rest.chunks(2) {
                match o {
                    ["-n", v] => n = v.parse().context("-n")?,
                    ["-d", v] => dump = Some(*v),
                    _ => bail!("{USAGE}"),
                }
            }
            run_reference(&Model::open(path)?, &numbers(ids)?, n, dump)
        }
        [cmd @ ("run" | "check" | "undo" | "read" | "judge" | "pairs" | "chunks" | "passes" | "live" | "replay" | "stamps" | "walk" | "spoil" | "work" | "logits" | "heads" | "far" | "cache"), path, ids, ref rest @ ..] => {
            let (mut n, mut gpu, mut sizes, mut drafter) = (64, 0, vec![1, 3, 16], None);
            let mut sampler = Sampler { temperature: 0.0, top_p: 0.95, top_k: 20, seed: 1 };
            let (mut sure, mut likeliest, mut endless) = (None, false, false);
            let (mut slow, mut copy, mut context, mut keep) = (false, true, 131072, model::KEEP);
            let mut known = None;
            let (mut most, mut profile, mut room, mut place) = (read::MOST, false, 0.0, Place::Ram);
            for o in rest.chunks(2) {
                match o {
                    ["-n", v] => n = v.parse().context("-n")?,
                    ["-g", v] => gpu = v.parse().context("-g")?,
                    ["-d", v] => drafter = Some(*v),
                    ["--temp", v] => sampler.temperature = v.parse().context("--temp")?,
                    ["--top-p", v] => sampler.top_p = v.parse().context("--top-p")?,
                    ["--top-k", v] => sampler.top_k = v.parse().context("--top-k")?,
                    ["--seed", v] => sampler.seed = v.parse().context("--seed")?,
                    ["--drafts", v @ ("drawn" | "likeliest")] => likeliest = *v == "likeliest",
                    ["-c", v] => context = v.parse().context("-c")?,
                    ["-r", v] => most = v.parse().context("-r")?,
                    ["--truth", v] => known = Some(*v),
                    ["--profile", v] => profile = *v == "yes",
                    ["-k", v] => keep = v.parse().context("-k")?,
                    ["--cache", v] => room = v.parse::<f64>().context("--cache")?,
                    ["--cache-in", v @ ("ram" | "vram")] => place = if *v == "ram" { Place::Ram } else { Place::Vram },
                    ["--copy", v] => copy = *v != "no",
                    ["--slow", v] => slow = *v == "yes",
                    ["--endless", v] => endless = *v == "yes",
                    ["-s", v] => sure = Some(v.parse().context("-s")?),
                    ["-t", v] => sizes = numbers(v)?,
                    _ => bail!("{USAGE}"),
                }
            }
            let m = Model::open(path)?;
            let prompts = ids.split(':').map(numbers).collect::<Result<Vec<_>>>()?;
            let ids = &prompts[0];
            let start = Instant::now();
            let gpu = Gpu::open(gpu)?;
            let mut e = Engine::new(gpu.clone(), &m, context, keep, most)?;
            e.laps = profile.then(Default::default);
            let spine = drafter.map(|path| open_drafter(&mut e, &m, path)).transpose()?;
            eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f32());
            let mut cache = (room > 0.0).then(|| Cache::new(&gpu, place, (room * 1e9) as usize));
            if cmd == "cache" {
                return check::cache(&mut e, spine.as_ref(), &prompts, place);
            }
            if cmd == "read" {
                return prompts.iter().try_for_each(|p| check::read(&mut e, p));
            }
            if let (Some(spine), "live") = (&spine, cmd) {
                return check::live(&mut e, spine, ids);
            }
            if let ("walk" | "spoil", spine) = (cmd, &spine) {
                let spine = spine.as_ref().context("this needs -d DRAFTER")?;
                return if cmd == "walk" { check::walk(&mut e, spine, &prompts) } else { check::spoil(&mut e, spine, &prompts) };
            }
            if cmd == "passes" {
                if let Some(spine) = &spine {
                    return check::drafting(&mut e, spine, ids);
                }
                return check::passes(&mut e, ids);
            }
            if cmd == "stamps" {
                return sizes.iter().try_for_each(|t| check::stamps(&mut e, ids, *t, spine.as_ref()));
            }
            if cmd == "replay" {
                return sizes.iter().try_for_each(|t| check::replay(&mut e, ids, *t));
            }
            if cmd == "chunks" {
                return check::chunks(&mut e, ids);
            }
            if cmd == "pairs" {
                return check::pairs(&mut e, ids);
            }
            if cmd == "judge" {
                return check::judge(&mut e, &m, ids, known);
            }
            if cmd == "far" {
                if let [slots, ring] = sizes[..] {
                    return check::far_read(&mut e, spine.as_ref(), &prompts[0], usize::MAX, slots, ring);
                }
                return check::far(&mut e, spine.as_ref(), &prompts[0]);
            }
            if cmd == "heads" {
                return check::heads(&mut e, &prompts, n);
            }
            if cmd == "logits" {
                return check::write_logits(&mut e, &prompts, n, known.context("this needs --truth FILE to write to")?);
            }
            if cmd == "undo" {
                return check::undo(&mut e, ids);
            }
            if cmd == "work" {
                let mut o = Options { n, sampler, sure, likeliest, endless, slow, copy, watch: false };
                return work(&mut e, &m, &prompts, &mut o, spine.as_ref());
            }
            if cmd == "run" {
                let mut o = Options { n, sampler, sure, likeliest, endless, slow, copy, watch: false };
                let (mut tokens, mut time) = (0, 0.0);
                for prompt in &prompts {
                    let w = generate(&mut e, &m, prompt, &mut o, spine.as_ref(), &mut cache)?;
                    println!("{}", w.text.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
                    tokens += w.tokens;
                    time += w.time;
                }
                eprintln!("all: wrote {tokens} at {:.1} tok/s", tokens as f64 / time);
                return Ok(());
            }
            check::run(&mut e, &m, ids, &sizes)
        }
        ["serve", path, ref rest @ ..] => {
            let (mut host, mut port, mut key, mut mock, mut context) = ("127.0.0.1", 8090u16, None, false, 131072);
            let (mut reads, mut writes) = (4500.0, 240.0);
            for o in rest.chunks(2) {
                match o {
                    ["--host", v] => host = v,
                    ["--port", v] => port = v.parse().context("--port")?,
                    ["--key-file", v] => key = Some(std::fs::read_to_string(v).with_context(|| v.to_string())?.trim().to_string()),
                    ["--mock", v] => mock = *v == "yes",
                    ["-c", v] => context = v.parse().context("-c")?,
                    ["--reads", v] => reads = v.parse().context("--reads")?,
                    ["--writes", v] => writes = v.parse().context("--writes")?,
                    _ => bail!("{USAGE}"),
                }
            }
            ensure!(mock, "the server does not have the real model yet: --mock yes");
            ensure!(reads > 0.0 && writes > 0.0, "--reads and --writes have to be more than 0");
            ensure!(key.as_ref().is_none_or(|k| !k.is_empty()), "the key file is empty");
            let listener = std::net::TcpListener::bind((host, port)).with_context(|| format!("cannot listen on {host}:{port}"))?;
            let at = listener.local_addr()?;
            ensure!(key.is_some() || at.ip().is_loopback(), "{host} can be reached from other machines: --key-file FILE");
            let g = gguf::Gguf::open(path)?;
            let t = std::sync::Arc::new(tokens::Tokens::new(&g)?);
            let or = |name: &str, other: f64| g.num(&format!("general.sampling.{name}")).unwrap_or(other);
            let o = serve::Options { key, temperature: or("temp", 1.0) as f32, top_p: or("top_p", 0.95) as f32, top_k: or("top_k", 20.0) as usize };
            eprintln!("mock model, {context} tokens, listening on http://{at}");
            serve::serve(&mut mock::Mock { t: t.clone(), context, reads, writes, seen: vec![] }, &t, &listener, o)
        }
        ["prompt", path, ref files @ ..] => {
            let t = tokens::Tokens::new(&gguf::Gguf::open(path)?)?;
            for file in files {
                let r = serde_json::from_slice(&std::fs::read(file).with_context(|| file.to_string())?)?;
                let ids = chat::Request::new(&r).and_then(|r| r.tokens(&t)).with_context(|| file.to_string())?;
                println!("{}", ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            }
            Ok(())
        }
        ["test", path, ref rest @ ..] => {
            let (mut gpu, mut drafter, mut known) = (0, None, None);
            for o in rest.chunks(2) {
                match o {
                    ["-g", v] => gpu = v.parse().context("-g")?,
                    ["-d", v] => drafter = Some(*v),
                    ["--truth", v] => known = Some(*v),
                    _ => bail!("{USAGE}"),
                }
            }
            let m = Model::open(path)?;
            let gpu = Gpu::open(gpu)?;
            let mut e = Engine::new(gpu.clone(), &m, 32768, model::KEEP, read::MOST)?;
            let spine = drafter.map(|path| open_drafter(&mut e, &m, path)).transpose()?;
            check::all(&mut e, &m, known, spine.as_ref())
        }
        ["spine", path, file, ref cases @ ..] => {
            let m = Model::open(path)?;
            let file = tensors::Tensors::open(file)?;
            let slow = dspine::SpineReference::new(&file, &m)?;
            cases.iter().try_for_each(|case| dspine::compare(case, 1e-4, |seen, tap| slow.draft(seen, tap)))?;
            drop(slow);
            println!("the same on the GPU");
            let gpu = Gpu::open(0)?;
            let e = Engine::new(gpu.clone(), &m, 8192, model::KEEP, read::MOST)?;
            let spine = spine::Spine::new(&gpu, &file, &m, false)?;
            let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
            cases.iter().try_for_each(|case| {
                dspine::compare(case, 0.1, |seen, tap| {
                    let (inputs, _own) = spine.place(seen)?;
                    Ok(spine.draft(&e, &inputs, How { sampler: &mut sampler, likeliest: true, least: 0.0, told: &[] }, Some(tap))?.iter().map(|d| d.token).collect())
                })
            })
        }
        ["truth", path, ids, file, ref rest @ ..] => {
            let (mut n, mut keep, mut noise) = (usize::MAX, model::KEEP, 0.0);
            for o in rest.chunks(2) {
                match o {
                    ["-n", v] => n = v.parse().context("-n")?,
                    ["-k", v] => keep = v.parse().context("-k")?,
                    ["--noise", v] => noise = v.parse().context("--noise")?,
                    _ => bail!("{USAGE}"),
                }
            }
            let ids = numbers(ids)?;
            check::write_truth(&Model::open(path)?, &ids[..n.min(ids.len())], keep, noise, file)
        }
        ["lab", ref rest @ ..] => {
            let (mut gpu, mut only) = (0, None);
            for o in rest.chunks(2) {
                match o {
                    ["-g", v] => gpu = v.parse().context("-g")?,
                    ["-k", v] => only = Some(*v),
                    _ => bail!("{USAGE}"),
                }
            }
            lab::run(&Gpu::open(gpu)?, only)
        }
        ["bench", path, ref rest @ ..] => {
            let (mut gpu, mut only, mut other) = (0, None, None);
            for o in rest.chunks(2) {
                match o {
                    ["-g", v] => gpu = v.parse().context("-g")?,
                    ["-k", v] => only = Some(*v),
                    ["-p", v] => other = Some(*v),
                    _ => bail!("{USAGE}"),
                }
            }
            bench::run(&Model::open(path)?, gpu, only, other)
        }
        _ => bail!("{USAGE}"),
    }
}

fn open_drafter<'a>(e: &mut Engine, m: &'a Model, path: &str) -> Result<Spine<'a>> {
    e.take_notes()?;
    let spine = Spine::new(&e.gpu, &tensors::Tensors::open(path)?, m, true)?;
    e.quick = Some(spine.head.clone());
    Ok(spine)
}

/// Numbers with commas between them, or @FILE with those.
fn numbers(s: &str) -> Result<Vec<usize>> {
    if let Some(path) = s.strip_prefix('@') {
        return numbers(&std::fs::read_to_string(path).with_context(|| path.to_string())?);
    }
    s.split(',').map(|t| t.trim().parse().with_context(|| format!("not a number: {t:?}"))).collect()
}

/// Tokens at the end of a prompt that start the answer. Clients may leave out what the answer began with (its thoughts), so
/// the next prompt may only be the same up to here.
const ANSWER: usize = 5;

/// Drafts end where all of them together are kept less often. Between 0.2 and 0.4 it hardly matters.
const LEAST: f32 = 0.3;

struct Written {
    text: Vec<usize>,
    /// the first one is from reading
    tokens: usize,
    time: f64,
    rounds: Vec<Round>,
}
struct Round {
    /// tokens in the pass
    size: usize,
    /// drafting, launching the pass, waiting for its logits, and choosing
    ms: [f64; 4],
    /// the GPU, from the first to the last thing of the drafts and of the pass
    busy: [f64; 2],
}

/// The benchmark. A prompt is read once and written after three times, and once more to ask the GPU.
fn work(e: &mut Engine, m: &Model, prompts: &[Vec<usize>], o: &mut Options, spine: Option<&Spine>) -> Result<()> {
    const RUNS: usize = 3;
    let seed = o.sampler.seed;
    let mut cache = Some(Cache::new(&e.gpu, Place::Ram, 8_000_000_000));
    let (mut tokens, mut time, mut most, mut least) = (0, 0.0, 0.0, 0.0);
    let (mut rounds, mut watched) = (vec![], vec![]);
    for prompt in prompts {
        let mut runs = vec![];
        for run in 0..=RUNS {
            (o.watch, o.sampler.seed) = (run == RUNS, seed);
            runs.push(generate(e, m, prompt, o, spine, &mut cache)?);
        }
        ensure!(runs.iter().all(|r| r.text == runs[0].text), "the runs differ in their texts");
        watched.extend(runs.pop().unwrap().rounds);
        runs.sort_by(|a, b| a.time.total_cmp(&b.time));
        (least, most) = (least + runs[0].time, most + runs[RUNS - 1].time);
        let median = runs.swap_remove(RUNS / 2);
        println!("after {:>6}: {:>4} tokens at {:.1} tok/s", prompt.len(), median.tokens, median.tokens as f64 / median.time);
        (tokens, time) = (tokens + median.tokens, time + median.time);
        rounds.extend(median.rounds);
    }
    let speed = |time: f64| tokens as f64 / time;
    println!("all: {tokens} tokens at {:.1} tok/s, {:.1} to {:.1}", speed(time), speed(most), speed(least));
    println!("{} rounds. tokens in the pass, rounds, share of them, ms for the pass, for the round, share of the time", rounds.len());
    for size in 1..=shape::WIDE {
        let of: Vec<_> = rounds.iter().filter(|r| r.size == size).collect();
        if !of.is_empty() {
            let (n, all) = (of.len() as f64, of.iter().flat_map(|r| r.ms).sum::<f64>());
            let pass = of.iter().map(|r| r.ms[1] + r.ms[2]).sum::<f64>();
            let share = n / rounds.len() as f64;
            println!("  {size:>2} {n:>5} {:>5.1}% {:>6.2} {:>6.2} {:>5.1}%", share * 1e2, pass / n, all / n, all / time / 10.0);
        }
    }
    let mean = |of: &[Round], f: &dyn Fn(&Round) -> f64| of.iter().map(f).sum::<f64>() / of.len() as f64;
    let [draft, launch, wait, choose] = [0, 1, 2, 3].map(|i| mean(&rounds, &|r| r.ms[i]));
    println!("a round: drafts {draft:.3} ms, launching the pass {launch:.3}, waiting for it {wait:.3}, choosing {choose:.3}; all {:.3}", time * 1e3 / rounds.len() as f64);
    let (d, p) = (mean(&watched, &|r| r.busy[0]), mean(&watched, &|r| r.busy[1]));
    println!("the GPU, from first to last: drafts {d:.3} ms, pass {p:.3}");
    Ok(())
}

struct Options {
    n: usize,
    sampler: Sampler,
    /// how likely all drafts up to one must be right for it to be tried
    sure: Option<f32>,
    /// draft the likeliest tokens instead of drawing them
    likeliest: bool,
    /// go on after the end of the text
    endless: bool,
    /// ask the GPU how long it was busy
    watch: bool,
    /// read the prompt in short passes, as text is written
    slow: bool,
    /// draft what came after the same words before
    copy: bool,
}

fn generate(e: &mut Engine, m: &Model, prompt: &[usize], o: &mut Options, spine: Option<&Spine>, cache: &mut Option<Cache>) -> Result<Written> {
    let end = m.gguf.num("tokenizer.ggml.eos_token_id")? as usize;
    let picks = o.sampler.top_k.max(1);
    let start = Instant::now();
    let marks = [prompt.len().saturating_sub(ANSWER)];
    let known = cache::read_prompt(e, cache.as_mut(), prompt, &marks, o.slow)?;
    if let Some(laps) = &e.laps {
        let (_, mut sums) = laps.take();
        sums.sort_by(|a, b| b.1.total_cmp(&a.1));
        sums.iter().filter(|s| !s.0.is_empty()).for_each(|(name, time)| eprintln!("  {:>7.1} us a token  {name}", time * 1e6 / (prompt.len() - known) as f64));
    }
    let first = o.sampler.target(&e.top(1, picks)?[0]);
    let mut out = vec![o.sampler.draw(&first)];
    let read = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let (mut kept, mut drafting, mut drafted) = (vec![0; shape::WIDE], 0.0, 0);
    // copied drafts, and how many of the drafter's are kept in a pass of late
    let mut copies = o.copy.then(|| {
        let mut c = Copies::new();
        c.extend(prompt);
        c.extend(&out);
        c
    });
    // passes with the drafter's and copied drafts after them, and how many of the latter were kept
    let (mut extended, mut further) = (0, 0);
    let mut copied = (0, 0, 0);
    let gpu = e.gpu.clone();
    let watched = |f: &mut dyn FnMut() -> Result<()>| if o.watch { gpu.time(f) } else { f().map(|_| 0.0) };
    let mut rounds = vec![];
    while out.len() < o.n && (o.endless || !out.contains(&end)) {
        let pass = Instant::now();
        let anchor = out[out.len() - 1];
        let mut drafts = copies.as_ref().map_or(vec![], |c| c.draft(spine.is_some()));
        let copy = !drafts.is_empty();
        let mut busy = [0.0; 2];
        let mut laps = vec![pass.elapsed()];
        if let Some(s) = spine.filter(|_| !copy) {
            let least = o.sure.unwrap_or(LEAST);
            let (sampler, likeliest) = (&mut o.sampler, o.likeliest);
            busy[0] = watched(&mut || {
                drafts = s.drafts(e, anchor, How { sampler: &mut *sampler, likeliest, least, told: &[] })?;
                Ok(())
            })?;
            drafting += pass.elapsed().as_secs_f64();
            let more = copies.as_ref().filter(|_| drafts.len() == shape::SPINE_ROWS).map_or(vec![], |c| c.further(&drafts));
            extended += !more.is_empty() as usize;
            drafts.extend(more);
        }
        let tokens: Vec<usize> = std::iter::once(anchor).chain(drafts.iter().map(|d| d.token)).collect();
        let mut best = vec![];
        busy[1] = watched(&mut || {
            laps.push(pass.elapsed());
            e.forward(&tokens, tokens.len(), None, None)?;
            laps.push(pass.elapsed());
            best = e.top(tokens.len(), picks)?;
            laps.push(pass.elapsed());
            Ok(())
        })?;
        let rows: Vec<_> = best.iter().map(|best| o.sampler.target(best)).collect();
        let mut new = o.sampler.verify(&drafts, &rows);
        if let Some(i) = new.iter().position(|t| *t == end).filter(|_| !o.endless) {
            // what was drafted after the end is not part of the conversation
            new.truncate(i + 1);
        }
        e.keep(new.len());
        let right = new.iter().zip(&drafts).take_while(|(a, b)| **a == b.token).count();
        if copy {
            copied = (copied.0 + 1, copied.1 + drafts.len(), copied.2 + right);
        } else if spine.is_some() {
            further += right.saturating_sub(shape::SPINE_ROWS);
        }
        if let Some(c) = &mut copies {
            c.learn(drafts.len(), right);
            c.extend(&new);
        }
        drafted += drafts.len();
        kept[new.len() - 1] += 1;
        out.extend(new);
        laps.push(pass.elapsed());
        let ms = |i: usize| laps[i].as_secs_f64() * 1e3;
        rounds.push(Round { size: tokens.len(), ms: [ms(1), ms(2) - ms(1), ms(3) - ms(2), ms(4) - ms(3)], busy: busy.map(f64::from) });
    }
    let wrote = start.elapsed().as_secs_f64();
    let mut kept_note = String::new();
    if let Some(cache) = cache {
        let start = Instant::now();
        cache.save(e, false)?;
        let (n, size, ms) = (cache.snapshots(), cache.taken as f64 / 1e9, start.elapsed().as_secs_f64() * 1e3);
        kept_note = format!("; knew {known}; cache: {n} snapshots, {size:.2} GB, {ms:.1} ms for the last");
    }
    let (n, passes) = (out.len() - 1, kept.iter().sum::<usize>());
    if !o.endless {
        out.truncate(out.iter().position(|t| *t == end).map_or(out.len(), |i| i + 1));
    }
    let new = prompt.len() - known;
    eprintln!("read {new} at {:.0} tok/s, {:.0} ms; wrote {n} at {:.1} tok/s{kept_note}", new as f64 / read, read * 1e3, n as f64 / wrote);
    eprintln!(
        "  {passes} passes of {:.1} ms, {:.2} tokens each; {drafted} drafts, {:.1} ms a pass; passes by drafts kept: {kept:?}",
        wrote * 1e3 / passes as f64, n as f64 / passes as f64, drafting * 1e3 / passes as f64
    );
    if extended > 0 {
        eprintln!("  copied after the drafter's in {extended} passes: {further} kept");
    }
    if copied.0 > 0 {
        eprintln!("  copied in {} passes: {} drafts, {} kept", copied.0, copied.1, copied.2);
    }
    Ok(Written { text: out, tokens: n, time: wrote, rounds })
}

fn argmax(v: &[f32]) -> usize {
    (0..v.len()).fold(0, |a, b| if v[b] > v[a] { b } else { a })
}

fn run_reference(m: &Model, prompt: &[usize], n: usize, dump: Option<&str>) -> Result<()> {
    let pos = Cell::new(0);
    let mut r = Reference::new(m);
    if let Some(path) = dump {
        // a text line "name layer position count", then the floats
        let mut f = BufWriter::new(File::create(path).with_context(|| format!("cannot write {path}"))?);
        let pos = &pos;
        r.tap = Some(Box::new(move |name, layer, v| {
            let bytes: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
            let head = writeln!(f, "{name} {layer} {} {}", pos.get(), v.len());
            head.and_then(|_| f.write_all(&bytes)).expect("writing the dump");
        }));
    }
    let start = Instant::now();
    let mut nll = 0.0;
    let mut logits: Vec<f32> = vec![];
    for (i, &t) in prompt.iter().enumerate() {
        if i > 0 {
            // how surprised the model is by the prompt: a wrong layer shows here at once
            let max = logits[argmax(&logits)];
            nll += logits.iter().map(|v| ((v - max) as f64).exp()).sum::<f64>().ln() - (logits[t] - max) as f64;
        }
        pos.set(i);
        logits = r.step(t)?;
    }
    if prompt.len() > 1 {
        eprintln!("prompt: {} tokens, {:.3} nats a token", prompt.len(), nll / (prompt.len() - 1) as f64);
    }
    for i in 0..n {
        let t = argmax(&logits);
        print!("{}{t}", if i > 0 { "," } else { "" });
        std::io::stdout().flush()?;
        if i + 1 < n {
            pos.set(prompt.len() + i);
            logits = r.step(t)?;
        }
    }
    println!();
    let steps = pos.get() + 1;
    eprintln!("{steps} steps, {:.2} s each", start.elapsed().as_secs_f64() / steps as f64);
    Ok(())
}
