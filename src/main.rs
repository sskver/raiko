mod bench;
mod cache;
mod check;
mod copy;
mod dflash;
mod draft;
mod dspine;
mod engine;
mod gguf;
mod gpu;
mod lab;
mod model;
mod pack;
mod quant;
mod read;
mod reference;
mod sample;
mod spine;
mod tensors;
#[path = "../kernels/shape.rs"]
mod shape;

use std::cell::Cell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use anyhow::{Context, Result, bail};

use cache::Cache;
use copy::Copies;
use dflash::{DraftModel, DraftReference};
use draft::Drafter;
use engine::Engine;
use gpu::{Gpu, Place};
use model::Model;
use sample::Sampler;
use spine::{How, Spine};
use reference::Reference;

const USAGE: &str = "\
raiko info MODEL                      sizes and memory plan
raiko ref MODEL IDS [-n N] [-d FILE]  greedy text on the CPU; IDS is 1,2,3; -d writes every layer's values
raiko run MODEL IDS [-n N] [-d DRAFTER | --spine DSPINE2] [-s SURE] [-g GPU] [--temp T] [--top-p P] [--top-k K] [--seed S]
               [--drafts drawn|likeliest] [--endless yes] [--slow yes] [--copy no]
                                      text on the GPU, for one or more prompts (IDS:IDS, IDS: numbers
                                      with commas, or @FILE); DRAFTER: a DFlash 2
                                      model.safetensors; SURE: how likely a draft must be right to be tried
all of these on the GPU also take [-c CONTEXT], the tokens there is room for, [-r TOKENS], how
many a long pass takes, [--profile yes], what those spend their time on, and [-k BLOCKS], how many index
blocks attention looks at (512; fewer only for tests), [--cache GB], room for conversations to go on with (0), and
[--cache-in ram|vram], where that is
raiko test MODEL [-d DRAFTER] [--spine DSPINE2] [--truth FILE] [-g GPU]
                                      all of the checks below, about two minutes; for after every change
raiko check MODEL IDS [-d DRAFTER] [-t SIZES] [-g GPU]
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
raiko passes MODEL IDS [--spine DSPINE2]
                                      what the passes that write text spend their time on, or what its drafts do
raiko walk MODEL TEXTS [-d DRAFTER] [--spine DSPINE2]
                                      drafts at every token of texts that the model wrote, each the prompt's length and then
                                      all tokens, for walk.py: what a way to use drafts is worth, the same every time
raiko live MODEL IDS --spine DRAFTER   what DSpine 2 is told after wrong drafts, against a run without any
raiko cache MODEL IDS:IDS [-d DRAFTER] [-g GPU]
                                      leaves conversations, comes back, and expects the same to the last bit
raiko spine MODEL DRAFTER CASES        compares the DSpine 2 drafter, on CPU and GPU, with what its authors' code makes of saved inputs
raiko lab [-g GPU] [-k limits|tile|attention|small|graph|copy]       experiments that need no model, see LAB.md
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
        [cmd @ ("run" | "check" | "undo" | "read" | "judge" | "pairs" | "chunks" | "passes" | "live" | "walk" | "cache"), path, ids, ref rest @ ..] => {
            let (mut n, mut gpu, mut sizes, mut drafter) = (64, 0, vec![1, 3, 16], None);
            let mut spined = None;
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
                    ["--spine", v] => spined = Some(*v),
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
            let mut spine = None;
            if let Some(path) = spined {
                e.take_notes()?;
                spine = Some(Spine::new(&gpu, &tensors::Tensors::open(path)?, &m, true)?);
            }
            let file = drafter.map(DraftModel::open).transpose()?;
            let mut drafter = file.as_ref().map(|f| Drafter::new(&gpu, f, &m)).transpose()?;
            eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f32());
            let mut cache = (room > 0.0).then(|| Cache::new(&gpu, place, (room * 1e9) as usize));
            if cmd == "cache" {
                return check::cache(&mut e, &mut drafter, &prompts, place);
            }
            if cmd == "read" {
                return prompts.iter().try_for_each(|p| check::read(&mut e, p));
            }
            if let (Some(spine), "live") = (&spine, cmd) {
                return check::live(&mut e, spine, ids);
            }
            if cmd == "walk" {
                return check::walk(&mut e, (drafter.as_mut(), spine.as_ref()), &prompts);
            }
            if cmd == "passes" {
                if let Some(spine) = &spine {
                    return check::drafting(&mut e, spine, ids);
                }
                return check::passes(&mut e, ids);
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
            if cmd == "undo" {
                return check::undo(&mut e, ids);
            }
            if cmd == "run" {
                let mut o = Options { n, sampler, sure, likeliest, endless, slow, copy };
                let (mut tokens, mut time) = (0, 0.0);
                for prompt in &prompts {
                    let (n, t) = generate(&mut e, &m, prompt, &mut o, (&mut drafter, &spine), &mut cache)?;
                    tokens += n;
                    time += t;
                }
                eprintln!("all: wrote {tokens} at {:.1} tok/s", tokens as f64 / time);
                return Ok(());
            }
            if let (Some(gpu), Some(file)) = (&mut drafter, &file) {
                return check::drafts(&mut e, gpu, &mut DraftReference::new(file, &m)?, ids, &sizes);
            }
            check::run(&mut e, &m, ids, &sizes)
        }
        ["test", path, ref rest @ ..] => {
            let (mut gpu, mut drafter, mut known, mut spined) = (0, None, None, None);
            for o in rest.chunks(2) {
                match o {
                    ["--spine", v] => spined = Some(*v),
                    ["-g", v] => gpu = v.parse().context("-g")?,
                    ["-d", v] => drafter = Some(*v),
                    ["--truth", v] => known = Some(*v),
                    _ => bail!("{USAGE}"),
                }
            }
            let m = Model::open(path)?;
            let gpu = Gpu::open(gpu)?;
            let mut e = Engine::new(gpu.clone(), &m, 32768, model::KEEP, read::MOST)?;
            let file = drafter.map(DraftModel::open).transpose()?;
            let mut drafter = file.as_ref().map(|f| Drafter::new(&gpu, f, &m)).transpose()?;
            let mut spine = None;
            if let Some(path) = spined {
                e.take_notes()?;
                spine = Some(Spine::new(&gpu, &tensors::Tensors::open(path)?, &m, true)?);
            }
            check::all(&mut e, &m, &mut drafter, file.as_ref(), known, spine.as_ref())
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

struct Options {
    n: usize,
    sampler: Sampler,
    /// how likely all drafts up to one must be right for it to be tried
    sure: Option<f32>,
    /// draft the likeliest tokens instead of drawing them
    likeliest: bool,
    /// go on after the end of the text
    endless: bool,
    /// read the prompt in short passes, as text is written
    slow: bool,
    /// draft what came after the same words before
    copy: bool,
}

fn generate(e: &mut Engine, m: &Model, prompt: &[usize], o: &mut Options, (drafter, spine): (&mut Option<Drafter>, &Option<Spine>), cache: &mut Option<Cache>) -> Result<(usize, f64)> {
    let end = m.gguf.num("tokenizer.ggml.eos_token_id")? as usize;
    let picks = o.sampler.top_k.max(1);
    let start = Instant::now();
    let marks = [prompt.len().saturating_sub(ANSWER)];
    let known = cache::read_prompt(e, drafter.as_mut(), cache.as_mut(), prompt, &marks, o.slow)?;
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
    let (mut usual, mut copied) = (if drafter.is_some() || spine.is_some() { 2.0 } else { 0.5 }, (0, 0, 0));
    while out.len() < o.n && (o.endless || !out.contains(&end)) {
        let pass = Instant::now();
        let anchor = out[out.len() - 1];
        let mut drafts = copies.as_mut().map_or(vec![], |c| copy::fitting(c.draft(shape::WIDE - 1)));
        // the drafter takes time, so it is only asked if it promises more
        let copy = copy::expected(&drafts) > usual;
        if !copy {
            drafts.clear();
        }
        if !copy && (drafter.is_some() || spine.is_some()) {
            drafts = match (drafter.as_ref(), spine) {
                (_, Some(s)) => s.drafts(e, anchor, How { sampler: &mut o.sampler, likeliest: o.likeliest, least: o.sure.unwrap_or(0.3), told: &[] })?,
                (Some(d), _) => d.draft(e, anchor, &mut o.sampler, o.likeliest, &[])?,
                _ => vec![],
            };
            // DSpine 2 ends them itself. This must not look at what was drawn, or the drafts would change the odds
            let (mut chance, least) = (1.0, if spine.is_some() { 0.0 } else { o.sure.unwrap_or(0.35) });
            let likely = |d: &&sample::Draft| {
                chance *= d.sure;
                chance >= least
            };
            drafts.truncate(drafts.iter().take_while(likely).count());
            drafting += pass.elapsed().as_secs_f64();
        }
        let tokens: Vec<usize> = std::iter::once(anchor).chain(drafts.iter().map(|d| d.token)).collect();
        e.forward(&tokens, tokens.len(), None, None)?;
        let rows: Vec<_> = e.top(tokens.len(), picks)?.iter().map(|best| o.sampler.target(best)).collect();
        let mut new = o.sampler.verify(&drafts, &rows);
        if let Some(i) = new.iter().position(|t| *t == end).filter(|_| !o.endless) {
            // what was drafted after the end is not part of the conversation
            new.truncate(i + 1);
        }
        e.keep(new.len());
        if let Some(d) = drafter {
            d.context(e, new.len())?;
        }
        let right = new.iter().zip(&drafts).take_while(|(a, b)| **a == b.token).count();
        if copy {
            copied = (copied.0 + 1, copied.1 + drafts.len(), copied.2 + right);
        } else if drafter.is_some() || spine.is_some() {
            usual += (right as f32 - usual) * 0.05;
        }
        if let Some(c) = &mut copies {
            if copy {
                c.learn(drafts.len(), right);
            }
            c.extend(&new);
        }
        drafted += drafts.len();
        kept[new.len() - 1] += 1;
        out.extend(new);
    }
    let wrote = start.elapsed().as_secs_f64();
    let mut kept_note = String::new();
    if let Some(cache) = cache {
        let start = Instant::now();
        cache.save(e, drafter.as_ref(), false)?;
        let (n, size, ms) = (cache.snapshots(), cache.taken as f64 / 1e9, start.elapsed().as_secs_f64() * 1e3);
        kept_note = format!("; knew {known}; cache: {n} snapshots, {size:.2} GB, {ms:.1} ms for the last");
    }
    let (n, passes) = (out.len() - 1, kept.iter().sum::<usize>());
    if !o.endless {
        out.truncate(out.iter().position(|t| *t == end).map_or(out.len(), |i| i + 1));
    }
    println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    let new = prompt.len() - known;
    eprintln!("read {new} at {:.0} tok/s, {:.0} ms; wrote {n} at {:.1} tok/s{kept_note}", new as f64 / read, read * 1e3, n as f64 / wrote);
    eprintln!(
        "  {passes} passes of {:.1} ms, {:.2} tokens each; {drafted} drafts, {:.1} ms a pass; passes by drafts kept: {kept:?}",
        wrote * 1e3 / passes as f64, n as f64 / passes as f64, drafting * 1e3 / passes as f64
    );
    if copied.0 > 0 {
        eprintln!("  copied in {} passes: {} drafts, {} kept", copied.0, copied.1, copied.2);
    }
    Ok((n, wrote))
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
