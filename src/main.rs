mod bench;
mod check;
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

use engine::Engine;
use gpu::Gpu;
use model::Model;
use reference::Reference;

const USAGE: &str = "\
raiko info MODEL                      sizes and memory plan
raiko ref MODEL IDS [-n N] [-d FILE]  greedy text on the CPU; IDS is 1,2,3; -d writes every layer's values
raiko run MODEL IDS [-n N] [-g GPU]  greedy text on the GPU
raiko check MODEL IDS [-t SIZES] [-g GPU]
                                      compares every layer with the CPU's; SIZES (1,3,8): tokens in each pass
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
        [cmd @ ("run" | "check"), path, ids, ref rest @ ..] => {
            let (mut n, mut gpu, mut sizes) = (64, 0, vec![1, 3, 8]);
            for o in rest.chunks(2) {
                match o {
                    ["-n", v] => n = v.parse().context("-n")?,
                    ["-g", v] => gpu = v.parse().context("-g")?,
                    ["-t", v] => sizes = numbers(v)?,
                    _ => bail!("{USAGE}"),
                }
            }
            let (m, ids) = (Model::open(path)?, numbers(ids)?);
            let start = Instant::now();
            let mut e = Engine::new(Gpu::open(gpu)?, &m)?;
            eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f32());
            if cmd == "check" { check::run(&mut e, &m, &ids, &sizes) } else { generate(&mut e, &ids, n) }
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

fn generate(e: &mut Engine, prompt: &[usize], n: usize) -> Result<()> {
    let start = Instant::now();
    let mut logits = vec![];
    for t in prompt.chunks(engine::MAXT) {
        logits = e.forward(t, None, None)?;
    }
    let read = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut out = vec![];
    for i in 0..n {
        out.push(argmax(&logits).to_string());
        if i + 1 < n {
            logits = e.forward(&[argmax(&logits)], None, None)?;
        }
    }
    let wrote = start.elapsed().as_secs_f64();
    println!("{}", out.join(","));
    eprintln!("read {} tokens at {:.0} tok/s, wrote {n} at {:.1} tok/s", e.len() + 1 - n, prompt.len() as f64 / read, (n - 1) as f64 / wrote);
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
