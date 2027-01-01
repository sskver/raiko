#[cfg(test)]
#[path = "../barriers.rs"]
mod barriers;
mod engine;
mod lab;
mod model;
mod serve;
#[path = "../kernels/shape.rs"]
mod shape;

use std::cell::Cell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};

use engine::{Engine, Mixers};
use engine::cache::Cache;
use engine::gpu::{Gpu, Place};
use engine::sample::Sampler;
use engine::spine::{How, Spine};
use engine::write::{Options, Round, generate};
use engine::{cache, read, spine, write};
use lab::{bench, check, comeback, picks};
use model::Model;
use model::reference::Reference;
use model::{dspine, gguf, image, tensors, tokens};
use serve::{chat, look, mock, turns};
#[cfg(feature = "flash")]
use engine::flash;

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
[--cache-in ram|vram], where that is; [--kv f16|int8], how keys and values are kept (f16). int8 takes half the memory and rounds;
[--mixers 6|8], the bits of the mixers' matrices (8, but 6 for `serve`);
[--mixers-file FILE], pre-packed 6-bit mixer planes (safetensors) instead of quantizing Q8_0;
[--embed-in ram|vram], where the drafter's 540 MB embedding table lives (vram, or auto for `serve`)
raiko serve MODEL [-d DRAFTER] [-s SURE] [-g GPU] [-c CONTEXT] [--cache GB] [--kv auto|f16|int8] [--mixers 6|8] [--mixers-file FILE] [--embed-in auto|ram|vram] [--kv-vram GB] [--mmproj FILE] [--image-tokens N] [--host 127.0.0.1] [--port 8090] [--key-file FILE]
               [--effort low|high|xhigh] [--stats yes]
               [--turn SECONDS] [--parallel N] [--thoughts N] [--loops yes|no] [--mock yes] [--reads N] [--writes N]
                                      Anthropic's API. Others than this machine need the key in FILE. The cache has 8 GB
                                      of RAM if not told otherwise, and the context is what fits into half of that. If the
                                      GPU has no room for all of it, old keys and values are only in RAM: it has --kv-vram GB
                                      of them, or as much as is free. --effort: for requests
                                      that name none, or `medium`, which the model does not have; high if not told. --turn: with several
                                      requests at once each is written for so long, then the next, N of them at the most (4);
                                      0, if not told, writes each to its end. --thoughts:
                                      ends thoughts after N tokens (28000), or three quarters of max_tokens, so that there is
                                      an answer; 0 never does. --loops: ends thoughts that repeat themselves (yes). --stats: passes, drafts
                                      and the cache for each answer. --mock: a pretend model that needs no GPU, and reads
                                      and writes N tokens a second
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
raiko analyze MODEL IDS [-t SIZES] [-d DRAFTER]     where the time of such passes is lost: what each kernel takes, how much of it is
                                      reading, how many cores have work, and how long they wait for the last one
raiko first MODEL IDS [-t SIZES] [-d DRAFTER]     what the time goes by with until the first token, when so many come after
                                      a conversation that the cache knows, as a tool's result does
raiko rows MODEL TEXTS -d DRAFTER     are the first drafts the same if fewer are prepared, and what does it save?
raiko two MODEL IDS:IDS [-t SIZES]     what a pass would be worth that has so many tokens of each of two conversations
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
raiko far MODEL IDS [-d DRAFTER] [-t SLOTS,RING,TOKENS | 0,RING]
                                      are old keys and values in RAM the same as on the card? With numbers: for reading IDS,
                                      whole layers in passes from TOKENS on. 0: only says how many slots have room
raiko logits MODEL TEXTS --truth FILE [-n LAST]
                                      what comes after each token of texts, all of it, to FILE.0 ..
raiko live MODEL IDS -d DRAFTER       what DSpine 2 is told after wrong drafts, against a run without any
raiko spoil MODEL TEXTS -d DRAFTER    breaks each thing it is told, and expects that to cost drafts
raiko cache MODEL IDS:IDS [-d DRAFTER] [-g GPU] [-t SLOTS,RING] [--cache GB]
                                      leaves conversations, comes back, and expects the same to the last bit. With SLOTS and
                                      RING: long ones, with old keys and values in RAM
raiko pair MODEL IDS:IDS [-d DRAFTER] [-g GPU] [-c CONTEXT] [--kv f16|int8]
                                      passes with tokens of two conversations: does each get what it gets alone, and what is it worth?
                                      With more than two texts: answers of -n tokens to each and the next, by turns and at once.
                                      With one: two requests that are easy to take for each other
raiko hot MODEL IDS:IDS -t SLOTS,RING [-d DRAFTER] [-g GPU] [-c CONTEXT] [--kv f16|int8] [--cache GB]
                                      conversations that take turns, two of them on the card: does each go on as if it were
                                      alone, and how long does a turn take to begin? RING 0: nothing in RAM
raiko picks MODEL IDS -t STARTS [-n TOKENS] [--out FILE], raiko picks FILE
                                      which index blocks attention looks at after each of STARTS, token by token, and what
                                      a cache for keys and values from RAM would have to fetch
raiko spine MODEL DRAFTER CASES        compares the DSpine 2 drafter, on CPU and GPU, with what its authors' code makes of saved inputs
raiko image MMPROJ CASES               compares the image part on the CPU with what its authors' code makes of saved images
raiko eye MMPROJ CASES                 the same on the GPU, with the time it takes
raiko pictures MODEL CASES             whole prompts with images, against the authors' code with the original weights
raiko layers MODEL IDS [-n N] [-k BLOCKS] [-l LAYERS] [--truth FILE] [--slots N] [--from ram|file]  only with the feature flash: its
                                      layers, CPU and GPU
raiko write MODEL IDS|text:FILE [-n N] [-k BLOCKS] [-t SIZE] [--truth FILE] [--slots N] [--from ram|file]  the same for all of it, and text
raiko lab [-g GPU] [-k limits|tile|few|choose|attention|small|switch|load|copy|ram|slots|ties]
                                      experiments that need no model, see LAB.md
raiko bench MODEL [-g GPU] [-k NAME] [-p PTX]
                                      times the kernels (dense, mix, experts, or all); -p adds others to compare with";

/// Tokens of context that the GPU has room for beside all else.
const ON_CARD: usize = 131072;
/// The newest blocks of keys and values that stay on the GPU: those of a long pass, of the drafter, and on their way to RAM.
const RING: usize = 2304;
/// Bytes of the GPU that stay free.
const SPARE: usize = 300 << 20;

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
        [cmd @ ("run" | "check" | "undo" | "read" | "judge" | "pairs" | "chunks" | "passes" | "analyze" | "rows" | "two" | "pair" | "hot" | "first" | "live" | "replay" | "stamps" | "walk" | "spoil" | "work" | "logits" | "heads" | "far" | "cache" | "picks"), path, ids, ref rest @ ..] => {
            let (mut n, mut gpu, mut sizes, mut drafter) = (64, 0, vec![1, 3, 16], None);
            let mut sampler = Sampler { temperature: 0.0, top_p: 0.95, top_k: 20, seed: 1 };
            let (mut sure, mut likeliest, mut endless) = (None, false, false);
            let (mut slow, mut copy, mut context, mut keep) = (false, true, 131072, model::KEEP);
            let (mut known, mut out, mut small, mut six, mut mixers_file) = (None, None, false, false, None);
            let (mut most, mut profile, mut room, mut place, mut embed_in) = (read::MOST, false, 0.0, Place::Ram, Place::Vram);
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
                    ["--out", v] => out = Some(*v),
                    ["--profile", v] => profile = *v == "yes",
                    ["-k", v] => keep = v.parse().context("-k")?,
                    ["--cache", v] => room = v.parse::<f64>().context("--cache")?,
                    ["--cache-in", v @ ("ram" | "vram")] => place = if *v == "ram" { Place::Ram } else { Place::Vram },
                    ["--copy", v] => copy = *v != "no",
                    ["--kv", v @ ("f16" | "int8")] => small = *v == "int8",
                    ["--mixers", v @ ("6" | "8")] => six = *v == "6",
                    ["--mixers-file", v] => mixers_file = Some(*v),
                    ["--embed-in", v @ ("ram" | "vram")] => embed_in = if *v == "ram" { Place::Ram } else { Place::Vram },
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
            let mixers = match mixers_file { Some(p) => Mixers::File(std::rc::Rc::new(tensors::Tensors::open(p)?)), None if six => Mixers::Six, None => Mixers::Eight };
            let mut e = Engine::new(gpu.clone(), &m, context, keep, most, small, mixers)?;
            if (cmd, sizes.first()) != ("far", Some(&0)) {
                e.use_card()?;
            }
            e.laps = profile.then(Default::default);
            let spine = drafter.map(|path| open_drafter(&mut e, &m, path, embed_in)).transpose()?;
            eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f32());
            let mut cache = (room > 0.0).then(|| Cache::new(&gpu, place, (room * 1e9) as usize));
            if cmd == "cache" {
                if let [slots @ (1024..), ring] = sizes[..] {
                    let room = if room > 0.0 { (room * 1e9) as usize } else { 8 << 30 };
                    return comeback::run(&mut e, spine.as_ref(), &prompts, [slots, ring], room);
                }
                return check::cache(&mut e, spine.as_ref(), &prompts, place);
            }
            if cmd == "pair" && prompts.len() == 1 {
                return lab::pair::writer(e, &m, spine, &prompts[0], n);
            }
            if cmd == "pair" {
                return if prompts.len() > 2 { lab::pair::write(&mut e, &m, spine.as_ref(), &prompts, n) } else { lab::pair::run(&mut e, spine.as_ref(), &prompts) };
            }
            if cmd == "hot" {
                let [slots, ring] = sizes[..] else { bail!("-t SLOTS,RING") };
                let room = if room > 0.0 { (room * 1e9) as usize } else { 8 << 30 };
                return lab::hot::run(&mut e, spine.as_ref(), &prompts, [slots, ring], room);
            }
            if cmd == "picks" {
                let records = picks::record(&mut e, ids, &sizes, n)?;
                if let Some(path) = out {
                    picks::save(&records, path)?;
                }
                picks::report(&records);
                return Ok(());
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
            if cmd == "rows" {
                return lab::rows::run(&mut e, spine.as_ref(), &prompts);
            }
            if cmd == "two" {
                return lab::two::run(&mut e, &prompts, &sizes);
            }
            if cmd == "first" {
                return lab::first::run(&mut e, spine.as_ref(), ids, &sizes);
            }
            if cmd == "analyze" {
                return lab::analyze::run(&mut e, ids, &sizes, spine.as_ref());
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
                if let [0, ring] = sizes[..] {
                    return check::slots(&mut e, ring);
                }
                if let [slots @ (1024..), ring, whole_from] = sizes[..] {
                    return check::far_read(&mut e, spine.as_ref(), &prompts[0], usize::MAX, slots, ring, whole_from);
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
                let mut o = Options { n, sampler, sure, likeliest, endless, slow, copy, watch: false, marks: vec![] };
                return work(&mut e, &m, &prompts, &mut o, spine.as_ref());
            }
            if cmd == "run" {
                let mut o = Options { n, sampler, sure, likeliest, endless, slow, copy, watch: false, marks: vec![] };
                let (mut tokens, mut time) = (0, 0.0);
                for prompt in &prompts {
                    let w = generate(&mut e, &m, prompt, &mut o, spine.as_ref(), &mut cache, &mut |_| true)?.context("stopped")?;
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
            let (mut host, mut port, mut key, mut mock, mut context, mut kv_vram) = ("127.0.0.1", 8090u16, None, false, None, None);
            let (mut reads, mut writes) = (4500.0, 240.0);
            let (mut gpu, mut drafter, mut sure, mut room) = (0, None, None, 8.0);
            let (mut stats, mut effort, mut small, mut six, mut mixers_file, mut embed_in) = (false, "high", None, true, None, None);
            let (mut turn, mut parallel, mut thoughts, mut loops) = (0.0, 4, 28000, true);
            let (mut mmproj, mut image_tokens) = (None, image::USUAL);
            for o in rest.chunks(2) {
                match o {
                    ["--host", v] => host = v,
                    ["--port", v] => port = v.parse().context("--port")?,
                    ["--key-file", v] => key = Some(std::fs::read_to_string(v).with_context(|| v.to_string())?.trim().to_string()),
                    ["--mock", v] => mock = *v == "yes",
                    ["-c", v] => context = Some(v.parse::<usize>().context("-c")?),
                    ["--kv", v @ ("auto" | "f16" | "int8")] => small = (*v != "auto").then_some(*v == "int8"),
                    ["--mixers", v @ ("6" | "8")] => six = *v == "6",
                    ["--mixers-file", v] => mixers_file = Some(*v),
                    ["--embed-in", v @ ("auto" | "ram" | "vram")] => embed_in = (*v != "auto").then_some(if *v == "ram" { Place::Ram } else { Place::Vram }),
                    ["--kv-vram", v] => kv_vram = Some(v.parse::<f64>().context("--kv-vram")?),
                    ["-g", v] => gpu = v.parse().context("-g")?,
                    ["-d", v] => drafter = Some(*v),
                    ["-s", v] => sure = Some(v.parse().context("-s")?),
                    ["--cache", v] => room = v.parse::<f64>().context("--cache")?,
                    ["--effort", v] => effort = ["low", "high", "xhigh"].into_iter().find(|e| e == v).context("--effort low, high or xhigh")?,
                    ["--turn", v] => turn = v.parse::<f64>().context("--turn")?,
                    ["--parallel", v] => parallel = v.parse::<usize>().context("--parallel")?,
                    ["--mmproj", v] => mmproj = Some(*v),
                    ["--image-tokens", v] => image_tokens = v.parse::<usize>().context("--image-tokens")?,
                    ["--thoughts", v] => thoughts = v.parse::<usize>().context("--thoughts")?,
                    ["--loops", v @ ("yes" | "no")] => loops = *v == "yes",
                    ["--stats", v] => stats = *v == "yes",
                    ["--reads", v] => reads = v.parse().context("--reads")?,
                    ["--writes", v] => writes = v.parse().context("--writes")?,
                    _ => bail!("{USAGE}"),
                }
            }
            ensure!((0.0..=3600.0).contains(&turn) && parallel > 0, "--turn takes seconds, up to an hour, and --parallel at least 1");
            ensure!((image::FEWEST..=image::MOST).contains(&image_tokens), "--image-tokens: the model takes {} to {}", image::FEWEST, image::MOST);
            ensure!(reads > 0.0 && writes > 0.0, "--reads and --writes have to be more than 0");
            ensure!(key.as_ref().is_none_or(|k| !k.is_empty()), "the key file is empty");
            let listener = std::net::TcpListener::bind((host, port)).with_context(|| format!("cannot listen on {host}:{port}"))?;
            let at = listener.local_addr()?;
            ensure!(key.is_some() || at.ip().is_loopback(), "{host} can be reached from other machines: --key-file FILE");
            look::start(stats);
            let rules = |t: &tokens::Tokens| {
                let [end, answer, call] = ["<|im_end|>", "</think>", "<tool_call>"].map(|n| t.control(n));
                let (end, answer) = (end?, answer?);
                let closing = [t.encode("\n\nI have thought about this long enough; time to give my answer."), vec![answer]].concat();
                anyhow::Ok(turns::Rules { turn: std::time::Duration::from_secs_f64(turn), parallel, end, thoughts, loops, ends: [answer, call?], closing })
            };
            let options = |g: &gguf::Gguf| {
                let or = |name: &str, other: f64| g.num(&format!("general.sampling.{name}")).unwrap_or(other);
                let o = serve::Options { key, temperature: or("temp", 1.0) as f32, top_p: or("top_p", 0.95) as f32, top_k: or("top_k", 20.0) as usize, effort, images: mmproj.map(|_| image_tokens) };
                look::say("server", &format!("unless a request says otherwise: temperature {}, top_p {}, top_k {}", o.temperature, o.top_p, o.top_k));
                o
            };
            if mock {
                let g = gguf::Gguf::open(path)?;
                let context = context.unwrap_or(ON_CARD);
                let t = std::sync::Arc::new(tokens::Tokens::new(&g)?);
                look::say("engine", &format!("a mock model, no GPU, with room for {context} tokens"));
                let o = options(&g);
                look::ready(&format!("listening on http://{at}"));
                return serve::serve(&mut mock::Mock { t: t.clone(), context, reads, writes, seen: vec![] }, &t, &listener, o, rules(&t)?);
            }
            let m = Model::open(path)?;
            let t = tokens::Tokens::new(&m.gguf)?;
            let start = Instant::now();
            let gpu = Gpu::open(gpu)?;
            let limit = m.gguf.num("qwen4exp.context_length")? as usize;
            let attentions = m.layers.iter().filter(|k| **k == model::Kind::Attention).count();
            let context = context.unwrap_or_else(|| cache::longest((room * 1e9) as usize, attentions, small == Some(true)).clamp(ON_CARD, limit)).next_multiple_of(shape::POOL);
            ensure!(context <= limit, "-c {context}: the model is made for {limit} tokens at the most");
            let mixers = match mixers_file { Some(p) => Mixers::File(std::rc::Rc::new(tensors::Tensors::open(p)?)), None if six => Mixers::Six, None => Mixers::Eight };
            let mut e = Engine::new(gpu.clone(), &m, context, model::KEEP, read::MOST, small == Some(true), mixers).with_context(|| format!("starting with room for {context} tokens (-c)"))?;
            // before anybody asks how much room is left
            e.eye = mmproj.map(|path| engine::eye::Eye::new(&gpu, path, image_tokens)).transpose()?;
            let mut spine = drafter.map(|path| open_drafter(&mut e, &m, path, embed_in.unwrap_or(Place::Vram))).transpose()?;
            let mut cache = (room > 0.0).then(|| Cache::new(&gpu, Place::Ram, (room * 1e9) as usize));
            // blocks of keys and values that each attention layer has on the GPU, if not all
            let slots_of = |e: &Engine| match kv_vram {
                None => e.slots_left(RING, SPARE),
                Some(gb) => {
                    let blocks = (gb * 1e9) as usize / (attentions * shape::POOL * e.kv_row() * 2);
                    Ok((blocks < context / shape::POOL).then_some(blocks.saturating_sub(RING) / 256 * 256))
                }
            };
            let mut slots = slots_of(&e);
            // Move the drafter's 540 MB embedding table to RAM only if doing so lets the WHOLE context fit on the card
            // (first checking f16 before falling back to int8, then checking int8).
            let can_move = embed_in.is_none() && kv_vram.is_none();
            if can_move && !matches!(slots, Ok(None)) {
                if let Some(s) = &mut spine {
                    if e.fits_with(SPARE, s.embed_bytes())? {
                        s.embed_to_ram()?;
                        slots = slots_of(&e);
                    }
                }
            }
            // f16 is exact and a little faster, but int8 is worth more than either once there is no room for all
            if small.is_none() && !matches!(slots, Ok(None)) {
                e.use_int8()?;
                slots = slots_of(&e);
            }
            if can_move && !matches!(slots, Ok(None)) {
                if let Some(s) = &mut spine {
                    if e.fits_with(SPARE, s.embed_bytes())? {
                        s.embed_to_ram()?;
                        slots = slots_of(&e);
                    }
                }
            }
            let slots = slots?;
            if let Some(slots) = slots {
                let least = shape::WIDE * model::KEEP;
                ensure!(slots >= least, "{slots} blocks of old keys and values on the GPU, and a pass may want {least}: a smaller context (-c), or more --kv-vram");
                let cache = cache.as_ref().with_context(|| format!("a context of {context} tokens has old keys and values in RAM: --cache"))?;
                let needs = cache.needs(&e, context);
                ensure!(needs as f64 <= room * 1e9, "a context of {context} tokens needs --cache {:.0} or more", (needs as f64 / 1e9).ceil());
                e.use_ram(slots, RING, cache.shelf(&e))?;
            } else {
                e.use_card()?;
            }
            if let Some(cache) = &mut cache {
                cache.prepare(&e, context)?;
            }
            look::say("engine", &format!("loaded in {:.1} s, room for {context} tokens, keys and values in {}", start.elapsed().as_secs_f32(), if e.small { "int8" } else { "f16" }));
            if spine.as_ref().is_some_and(Spine::embed_in_ram) {
                look::say("drafter", "embedding table in RAM");
            }
            if let Some(slots) = slots {
                look::say("engine", &format!("up to {} tokens stay on the GPU, longer conversations have old keys and values in RAM", slots * shape::POOL));
            }
            if let Some(half) = e.beside().filter(|_| cache.is_some()) {
                look::say("engine", &format!("two conversations of up to {half} tokens each can stay on the GPU together"));
            }
            if room > 0.0 {
                look::say("cache", &format!("up to {room} GB of RAM for conversations"));
            }
            let o = options(&m.gguf);
            look::ready(&format!("listening on http://{at}"));
            serve::serve(&mut write::Raiko { e, m: &m, spine, cache, sure }, &t, &listener, o, rules(&t)?)
        }
        ["picks", file] => {
            picks::report(&picks::load(file)?);
            Ok(())
        }
        ["prompt", path, ref files @ ..] => {
            let t = tokens::Tokens::new(&gguf::Gguf::open(path)?)?;
            for file in files {
                let r = serde_json::from_slice(&std::fs::read(file).with_context(|| file.to_string())?)?;
                let ids = chat::Request::new(&r).and_then(|r| r.tokens(&t, &chat::Memory::default())).with_context(|| file.to_string())?;
                println!("{}", ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            }
            Ok(())
        }
        ["test", path, ref rest @ ..] => {
            let (mut gpu, mut drafter, mut known, mut small, mut six, mut mixers_file, mut embed_in) = (0, None, None, false, false, None, Place::Vram);
            for o in rest.chunks(2) {
                match o {
                    ["-g", v] => gpu = v.parse().context("-g")?,
                    ["-d", v] => drafter = Some(*v),
                    ["--kv", v @ ("f16" | "int8")] => small = *v == "int8",
                    ["--mixers", v @ ("6" | "8")] => six = *v == "6",
                    ["--mixers-file", v] => mixers_file = Some(*v),
                    ["--embed-in", v @ ("ram" | "vram")] => embed_in = if *v == "ram" { Place::Ram } else { Place::Vram },
                    ["--truth", v] => known = Some(*v),
                    _ => bail!("{USAGE}"),
                }
            }
            let m = Model::open(path)?;
            let gpu = Gpu::open(gpu)?;
            let mixers = match mixers_file { Some(p) => Mixers::File(std::rc::Rc::new(tensors::Tensors::open(p)?)), None if six => Mixers::Six, None => Mixers::Eight };
            let mut e = Engine::new(gpu.clone(), &m, 32768, model::KEEP, read::MOST, small, mixers)?;
            e.use_card()?;
            let spine = drafter.map(|path| open_drafter(&mut e, &m, path, embed_in)).transpose()?;
            check::all(&mut e, &m, known, spine.as_ref())
        }
        ["image", path, ref cases @ ..] => {
            let eye = image::Eye::open(path)?;
            cases.iter().try_for_each(|case| image::compare(case, 1e-3, &mut |p, tap| eye.look(p, tap)))
        }
        ["eye", path, ref cases @ ..] => {
            let mut eye = engine::eye::Eye::new(&Gpu::open(0)?, path, image::USUAL)?;
            println!("{:.0} MB on the GPU", eye.bytes() as f64 / 1e6);
            for case in cases {
                image::compare(case, 0.05, &mut |p, tap| eye.look(p, Some(tap)))?;
                // without anybody looking at the layers, twice: the time counts
                image::compare(case, 0.05, &mut |p, tap| {
                    let out = eye.look(p, None)?;
                    let start = Instant::now();
                    let again = eye.look(p, None)?;
                    println!("  {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
                    ensure!(out == again, "another result the second time");
                    tap("embeds", &out)?;
                    Ok(out)
                })?;
            }
            Ok(())
        }
        ["pictures", path, ref cases @ ..] => {
            let m = Model::open(path)?;
            let gpu = Gpu::open(0)?;
            let mut e = Engine::new(gpu, &m, 8192, model::KEEP, read::MOST, false, Mixers::Eight)?;
            e.use_card()?;
            lab::pictures::compare(&mut e, cases)
        }
        ["spine", path, file, ref cases @ ..] => {
            let m = Model::open(path)?;
            let file = tensors::Tensors::open(file)?;
            let slow = dspine::SpineReference::new(&file, &m)?;
            cases.iter().try_for_each(|case| dspine::compare(case, 1e-4, |seen, tap| slow.draft(seen, tap)))?;
            drop(slow);
            println!("the same on the GPU");
            let gpu = Gpu::open(0)?;
            let mut e = Engine::new(gpu.clone(), &m, 8192, model::KEEP, read::MOST, false, Mixers::Eight)?;
            e.use_card()?;
            let spine = spine::Spine::new(&gpu, &file, &m, false, Place::Vram)?;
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
        #[cfg(feature = "flash")]
        ["layers", path, ids, ref rest @ ..] => {
            let (mut n, mut gpu, mut keep, mut only, mut known, mut slots, mut home) = (24, 0, model::KEEP, None, None, model::NEXP, flash::Home::Ram);
            for o in rest.chunks(2) {
                match o {
                    ["-n", v] => n = v.parse().context("-n")?,
                    ["-g", v] => gpu = v.parse().context("-g")?,
                    ["-k", v] => keep = v.parse().context("-k")?,
                    ["-l", v] => only = Some(numbers(v)?),
                    ["--slots", v] => slots = v.parse().context("--slots")?,
                    ["--from", "ram"] => home = flash::Home::Ram,
                    ["--from", "file"] => home = flash::Home::File,
                    ["--truth", v] => known = Some(*v),
                    _ => bail!("{USAGE}"),
                }
            }
            let ids = numbers(ids)?;
            flash::layers(&Gpu::open(gpu)?, &Model::open(path)?, &ids[..n.min(ids.len())], keep, only, known, (slots, home))
        }
        #[cfg(feature = "flash")]
        ["write", path, ids, ref rest @ ..] => {
            let (mut n, mut gpu, mut keep, mut known, mut slots, mut home, mut size) = (32, 0, model::KEEP, None, model::NEXP / 2, flash::Home::Ram, shape::MAXT);
            for o in rest.chunks(2) {
                match o {
                    ["-n", v] => n = v.parse().context("-n")?,
                    ["-g", v] => gpu = v.parse().context("-g")?,
                    ["-k", v] => keep = v.parse().context("-k")?,
                    ["-t", v] => size = v.parse().context("-t")?,
                    ["--truth", v] => known = Some(*v),
                    ["--slots", v] => slots = v.parse().context("--slots")?,
                    ["--from", "ram"] => home = flash::Home::Ram,
                    ["--from", "file"] => home = flash::Home::File,
                    _ => bail!("{USAGE}"),
                }
            }
            let (gpu, m) = (Gpu::open(gpu)?, Model::open(path)?);
            // numbers, or a file with a text
            let ids = match ids.strip_prefix("text:") {
                Some(path) => tokens::Tokens::new(&m.gguf)?.encode(&std::fs::read_to_string(path).with_context(|| path.to_string())?),
                None => numbers(ids)?,
            };
            write_flash(&mut flash::Flash::new(&gpu, &m, 4096, keep, slots, home)?, &m, &ids, n, size, known)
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

fn open_drafter<'a>(e: &mut Engine, m: &'a Model, path: &str, embed_in: Place) -> Result<Spine<'a>> {
    e.take_notes()?;
    let spine = Spine::new(&e.gpu, &tensors::Tensors::open(path)?, m, true, embed_in)?;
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
            runs.push(generate(e, m, prompt, o, spine, &mut cache, &mut |_| true)?.context("stopped")?);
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

/// Reads tokens in passes of `size`, then writes `n` more, always the likeliest. `known`: what `raiko truth` wrote for the same tokens.
#[cfg(feature = "flash")]
fn write_flash(e: &mut flash::Flash, m: &Model, prompt: &[usize], n: usize, size: usize, known: Option<&str>) -> Result<()> {
    let want = known.map(std::fs::read).transpose()?.unwrap_or_default();
    let want: Vec<f32> = want.chunks_exact(4).skip(1).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let (start, mut errors) = (Instant::now(), vec![]);
    for part in prompt.chunks(size) {
        let at = e.tokens.len();
        e.forward(part)?;
        for (got, want) in e.hidden(part.len())?.chunks_exact(shape::N).zip(want.chunks_exact(shape::N + 1).skip(at)) {
            let sum = |f: &dyn Fn(usize) -> f32| (0..shape::N).map(|i| (f(i) as f64).powi(2)).sum::<f64>();
            errors.push((sum(&|i| got[i] - want[i + 1]) / sum(&|i| want[i + 1])).sqrt());
        }
    }
    println!("tokens: {prompt:?}");
    println!("read {} tokens in {:.1} s, {} experts fetched", prompt.len(), start.elapsed().as_secs_f64(), e.missed()?);
    if !errors.is_empty() {
        println!("last hidden states against the CPU's: {:.3?}", errors);
        errors.sort_by(f64::total_cmp);
        println!("middle {:.4}, 90% {:.4}, worst {:.4}", errors[errors.len() / 2], errors[errors.len() * 9 / 10], errors[errors.len() - 1]);
    }
    let words = tokens::Tokens::new(&m.gguf)?;
    let (start, before, mut text, mut wrote) = (Instant::now(), e.missed()?, vec![], vec![]);
    for i in 0..n {
        let token = argmax(&e.logits()?);
        text.extend_from_slice(words.bytes(token));
        wrote.push(token);
        if i + 1 < n {
            e.forward(&[token])?;
        }
    }
    println!("wrote {n} tokens at {:.2} tok/s, {:.1} experts fetched for each", n as f64 / start.elapsed().as_secs_f64(), (e.missed()? - before) as f64 / n as f64);
    println!("wrote: {wrote:?}");
    println!("{}", String::from_utf8_lossy(&text));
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
