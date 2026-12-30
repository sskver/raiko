mod bench;
mod check;
mod dflash;
mod draft;
mod engine;
mod gguf;
mod gpu;
mod model;
mod pack;
mod quant;
mod reference;

use std::cell::Cell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use anyhow::{Context, Result, bail};

use dflash::{DraftModel, DraftReference};
use draft::Drafter;
use engine::Engine;
use gpu::Gpu;
use model::Model;
use reference::Reference;

const USAGE: &str = "\
raiko info MODEL                      sizes and memory plan
raiko ref MODEL IDS [-n N] [-d FILE]  greedy text on the CPU; IDS is 1,2,3; -d writes every layer's values
raiko run MODEL IDS [-n N] [-d DRAFTER] [-s SURE] [-g GPU]
                                      greedy text on the GPU; DRAFTER: a DFlash 2 model.safetensors;
                                      SURE: how likely a draft must be right to be tried
raiko check MODEL IDS [-d DRAFTER] [-t SIZES] [-g GPU]
                                      compares every layer with the CPU's; SIZES (1,3,8): tokens in each pass
raiko undo MODEL IDS [-g GPU]         takes back wrong tokens and expects no trace of them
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
        [cmd @ ("run" | "check" | "undo"), path, ids, ref rest @ ..] => {
            let (mut n, mut gpu, mut sizes, mut drafter, mut sure) = (64, 0, vec![1, 3, 8], None, 0.35);
            for o in rest.chunks(2) {
                match o {
                    ["-n", v] => n = v.parse().context("-n")?,
                    ["-g", v] => gpu = v.parse().context("-g")?,
                    ["-d", v] => drafter = Some(*v),
                    ["-s", v] => sure = v.parse().context("-s")?,
                    ["-t", v] => sizes = numbers(v)?,
                    _ => bail!("{USAGE}"),
                }
            }
            let (m, ids) = (Model::open(path)?, numbers(ids)?);
            let start = Instant::now();
            let gpu = Gpu::open(gpu)?;
            let mut e = Engine::new(gpu.clone(), &m)?;
            let file = drafter.map(DraftModel::open).transpose()?;
            let mut drafter = file.as_ref().map(|f| Drafter::new(&gpu, f, &m)).transpose()?;
            eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f32());
            if cmd == "undo" {
                return check::undo(&mut e, &ids);
            }
            if cmd == "run" {
                return generate(&mut e, &ids, n, sure, drafter);
            }
            if let (Some(gpu), Some(file)) = (&mut drafter, &file) {
                return check::drafts(&mut e, gpu, &mut DraftReference::new(file, &m)?, &ids, &sizes);
            }
            check::run(&mut e, &m, &ids, &sizes)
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

fn numbers(s: &str) -> Result<Vec<usize>> {
    s.split(',').map(|t| t.trim().parse().with_context(|| format!("not a number: {t:?}"))).collect()
}

/// Greedy text, with drafts if there is a drafter.
fn generate(e: &mut Engine, prompt: &[usize], n: usize, sure: f32, mut drafter: Option<Drafter>) -> Result<()> {
    let start = Instant::now();
    for t in prompt.chunks(engine::MAXT) {
        e.forward(t, 1, None, None)?;
        if let Some(d) = &mut drafter {
            d.context(e, t.len())?;
        }
    }
    let read = start.elapsed().as_secs_f64();
    let mut out = vec![e.top(1, 1)?[0][0].0];
    let (mut passes, mut kept, mut spent) = (0, vec![0; engine::MAXT], 0.0);
    let (mut drafting, mut drafted) = (0.0, 0);
    while out.len() < n {
        let start = Instant::now();
        let mut tokens = vec![out[out.len() - 1]];
        if let Some(d) = &drafter {
            // as long as all of them are likely enough to be right
            let mut chance = 1.0;
            let likely = |d: &&(usize, f32)| {
                chance *= d.1;
                chance >= sure
            };
            tokens.extend(d.draft(e, tokens[0])?.iter().take_while(likely).map(|d| d.0));
            drafting += start.elapsed().as_secs_f64();
        }
        e.forward(&tokens, tokens.len(), None, None)?;
        let best = e.top(tokens.len(), 1)?;
        let right = tokens[1..].iter().zip(&best).take_while(|(t, b)| **t == b[0].0).count();
        e.keep(right + 1);
        out.extend(best[..=right].iter().map(|b| b[0].0));
        if let Some(d) = &mut drafter {
            d.context(e, right + 1)?;
        }
        spent += start.elapsed().as_secs_f64();
        drafted += tokens.len() - 1;
        passes += 1;
        kept[right] += 1;
    }
    println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    eprintln!("read {} tokens at {:.0} tok/s", prompt.len(), prompt.len() as f64 / read);
    eprintln!(
        "wrote {} in {passes} passes, {:.2} a pass, {:.1} ms each: {:.1} tok/s",
        out.len() - 1, (out.len() - 1) as f64 / passes as f64, spent * 1e3 / passes as f64, (out.len() - 1) as f64 / spent
    );
    eprintln!("{drafted} drafts, {:.1} ms a pass; passes by drafts kept: {kept:?}", drafting * 1e3 / passes as f64);
    Ok(())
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
