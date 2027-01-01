//! `raiko analyze`: where the time of a pass goes. The launches of a real pass are done again with the same arguments, by the same
//! kernels with a stopwatch in each, which is put into their PTX here. So every kernel has one, new ones too, and those that work never do.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, ensure};

use super::check::kind;
use crate::engine::spine::{How, Spine};
use crate::engine::sample::Sampler;
use crate::engine::cache::Cache;
use crate::engine::gpu::Place;
use crate::engine::{Engine, PTX};
use crate::shape::WIDE;

/// Blocks of a launch that have room for their times.
const BLOCKS: usize = 4096;
/// Of each: the core, its clock at the start and when the last thread is done, and the card's timer at the start.
const WORDS: usize = 4;
const CORES: usize = 80;
const MHZ: f64 = 1380.0;
/// What memory gives, GB/s (LAB.md).
const MEMORY: f64 = 805.0;

/// The same kernels, each of which notes for every block when it started and ended.
fn with_stopwatch(ptx: &str) -> Result<String> {
    let start = "\t.reg .b32 %w_t, %w_b, %w_s;\n\t.reg .b64 %w_a, %w_o, %w_c, %w_n, %w_x;\n\t.reg .pred %w_f, %w_r;\n\
        \tmov.u32 %w_t, %tid.x;\n\tmov.u32 %w_b, %ctaid.x;\n\tmov.u32 %w_s, %smid;\n\tmov.u64 %w_c, %clock64;\n\tmov.u64 %w_n, %globaltimer;\n\
        \tsetp.eq.u32 %w_f, %w_t, 0;\n\tsetp.lt.u32 %w_r, %w_b, BLOCKS;\n\tand.pred %w_f, %w_f, %w_r;\n\
        \tmov.u64 %w_a, raiko_watch;\n\tcvta.global.u64 %w_a, %w_a;\n\tcvta.to.global.u64 %w_a, %w_a;\n\tmul.wide.u32 %w_o, %w_b, 32;\n\tadd.s64 %w_a, %w_a, %w_o;\n\
        \tcvt.u64.u32 %w_x, %w_s;\n\t@%w_f st.global.u64 [%w_a], %w_x;\n\t@%w_f st.global.u64 [%w_a+8], %w_c;\n\t@%w_f st.global.u64 [%w_a+24], %w_n;\n"
        .replace("BLOCKS", &BLOCKS.to_string());
    let end = "\tmov.u64 %w_c, %clock64;\n\t@%w_r atom.global.max.u64 %w_x, [%w_a+16], %w_c;\n";
    let mut out = String::with_capacity(ptx.len() * 11 / 10);
    // functions that kernels call have none
    let (mut entry, mut inside, mut entries, mut ends) = (false, false, 0, 0);
    for line in ptx.lines() {
        entry |= line.contains(".entry ");
        inside &= !line.starts_with(".func");
        if inside && line.trim() == "ret;" {
            out.push_str(end);
            ends += 1;
        }
        out.push_str(line);
        out.push('\n');
        if line.starts_with(".address_size") {
            out.push_str(&format!(".visible .global .align 8 .b64 raiko_watch[{}];\n", BLOCKS * WORDS));
        }
        if entry && line == "{" {
            out.push_str(&start);
            (entry, inside, entries) = (false, true, entries + 1);
        }
    }
    // some have more than one
    ensure!(entries > 0 && entries <= ends, "{entries} kernels with {ends} ends");
    Ok(out)
}

/// What all launches of a kernel took, us.
#[derive(Default)]
struct Sum {
    launches: usize,
    blocks: usize,
    /// in the pass, from the end of the launch before
    time: f64,
    /// from the first block's start to the last one's end, done again
    span: f64,
    /// cores that had a block, and the time all of them had one
    cores: usize,
    busy: f64,
    /// from when the middle core was done to the end
    late: f64,
}

/// Where the time of passes of `sizes` tokens goes, long ones too, and that of a round of drafts.
pub fn run(e: &mut Engine, prompt: &[usize], sizes: &[usize], spine: Option<&Spine>) -> Result<()> {
    e.reset()?;
    let most = sizes.iter().max().map_or(0, |t| t + 1).max(2 * WIDE);
    ensure!(prompt.len() > most + 1000, "a text of 1000 tokens more than the largest pass");
    let n = crate::engine::read::pass(prompt.len() - most, e.long.1.most);
    e.read(&prompt[..n], None)?;
    // a long pass cannot be taken back, so each starts from here
    let mut cache = Cache::new(&e.gpu.clone(), Place::Ram, 8 << 30);
    cache.save(e, false)?;
    let mut back = |e: &mut Engine| -> Result<()> {
        e.c.broken = true;
        let known = cache.resume(e, &prompt[..n + 1])?;
        ensure!(known == n, "back at {known} tokens and not {n}");
        e.gpu.sync()
    };
    let gpu = e.gpu.clone();
    let ptx = with_stopwatch(PTX)?;
    // blocks of 1024 threads need the smaller of the two
    let modules = [gpu.module(&ptx, Some(64))?, gpu.module(&ptx, Some(128))?, gpu.module(&ptx, Some(168))?];
    let watches = [modules[0].global("raiko_watch")?, modules[1].global("raiko_watch")?, modules[2].global("raiko_watch")?];
    let mut what: Vec<(String, usize)> = sizes.iter().map(|t| (format!("a pass of {t} tokens"), *t)).collect();
    if spine.is_some() {
        what.push(("a round of drafts".into(), 0));
    }
    for (title, t) in what {
        let long = t > WIDE;
        ensure!(!long || crate::engine::read::pass(t, e.long.1.most) == t, "{t} tokens are not one pass");
        let called = |name: &str, blocks: &str| if long { name.to_string() } else { kind(name, blocks == "640", t).to_string() };
        let once = |e: &mut Engine| -> Result<()> {
            if long {
                e.read(&prompt[n..n + t], None)?;
            } else if t > 0 {
                e.forward(&prompt[n..n + t], t, None, None)?;
                e.keep(0);
            } else {
                let mut sampler = Sampler { temperature: 0.0, top_p: 1.0, top_k: 20, seed: 1 };
                let how = How { sampler: &mut sampler, likeliest: true, least: 0.0, told: &[] };
                spine.context("no drafter")?.drafts(e, prompt[n], how)?;
            }
            Ok(())
        };
        back(e)?;
        once(e)?;
        // the middle of many, for a single time says little
        const TIMES: usize = 15;
        let (mut times, mut names) = (vec![], vec![]);
        for _ in 0..TIMES {
            if long {
                back(e)?;
            }
            let seen = gpu.watch(|| once(e))?;
            times.push(seen.iter().map(|s| s.1 as f64 * 1e3).collect::<Vec<_>>());
            names = seen.iter().map(|(name, _)| {
                let (name, blocks) = name.split_once(" in ").unwrap_or((name, ""));
                called(name, blocks)
            }).collect();
        }
        ensure!(times.iter().all(|t| t.len() == names.len()), "not the same launches each time");
        let mut sums = BTreeMap::<String, Sum>::new();
        for (i, name) in names.iter().enumerate() {
            let mut all: Vec<f64> = times.iter().map(|t| t[i]).collect();
            all.sort_by(f64::total_cmp);
            sums.entry(name.clone()).or_default().time += all[TIMES / 2];
        }
        let whole: f64 = sums.values().map(|s| s.time).sum();

        if long {
            back(e)?;
        }
        let launches = gpu.record(|| once(e))?;
        // each core's clock against the card's timer, which goes in steps: the largest difference is the nearest
        let mut zero = HashMap::<u64, f64>::new();
        let mut noted = vec![];
        for l in launches.iter().filter(|l| l.blocks <= BLOCKS) {
            let which = if l.name.starts_with("tile_") || l.name.starts_with("few_") { 2 } else { (l.block.0 * l.block.1 < 1024) as usize };
            watches[which].clear()?;
            let kernel = modules[which].kernel(&l.name)?;
            // SAFETY: the same kernel with the same arguments, whose buffers are all still there
            unsafe { kernel.launch(l.blocks, l.block, l.shared, &l.args)? };
            gpu.sync()?;
            let words = watches[which].read_f32(l.blocks * WORDS * 2)?;
            let words: Vec<u64> = words.chunks_exact(2).map(|v| v[0].to_bits() as u64 | (v[1].to_bits() as u64) << 32).collect();
            for r in words.chunks_exact(WORDS) {
                let ahead = r[3] as f64 / 1e3 - r[1] as f64 / MHZ;
                zero.entry(r[0]).and_modify(|z| *z = z.max(ahead)).or_insert(ahead);
            }
            noted.push((called(&l.name, &l.blocks.to_string()), words));
        }
        for (name, words) in noted {
            // for each core, when it had blocks
            let mut cores = BTreeMap::<u64, Vec<[f64; 2]>>::new();
            for r in words.chunks_exact(WORDS) {
                cores.entry(r[0]).or_default().push([r[1], r[2]].map(|c| c as f64 / MHZ + zero[&r[0]]));
            }
            let all = || cores.values().flatten();
            let first = all().map(|b| b[0]).fold(f64::INFINITY, f64::min);
            let last = all().map(|b| b[1]).fold(0.0, f64::max);
            let (mut busy, mut ends) = (0.0, vec![]);
            for blocks in cores.values_mut() {
                blocks.sort_by(|a, b| a[0].total_cmp(&b[0]));
                let mut until = 0.0;
                for [from, to] in blocks.iter() {
                    busy += (to - from.max(until)).max(0.0);
                    until = until.max(*to);
                }
                ends.push(until);
            }
            // a core without a block is done from the start
            ends.resize(CORES.max(ends.len()), first);
            ends.sort_by(f64::total_cmp);
            let s = sums.entry(name).or_default();
            s.launches += 1;
            s.blocks += words.len() / WORDS;
            s.span += last - first;
            s.cores += cores.len();
            s.busy += busy / CORES as f64;
            s.late += last - ends[CORES / 2];
        }
        // different experts in each layer
        let mut used = vec![];
        if !long {
            // the replays have left their traces
            back(e)?;
        }
        if t > 0 && !long {
            e.forward(&prompt[n..n + t], t, None, Some(&mut |name: &str, _: usize, mut v: Vec<f32>| {
                if name == "experts" {
                    v.sort_by(f32::total_cmp);
                    v.dedup();
                    used.push(v.len());
                }
                Ok(())
            }))?;
            e.keep(0);
        }
        let mut rows: Vec<(String, Sum, f64)> = sums.into_iter().map(|(name, s)| {
            let bytes = if t > 0 && !long { e.reads(&name, t, &used) } else { 0 };
            (name, s, bytes as f64 / MEMORY / 1e3)
        }).collect();
        rows.sort_by(|a, b| (b.1.time - b.2).total_cmp(&(a.1.time - a.2)));
        println!("\n{title}: {:.2} ms, with an event after each launch. ms, most to win first", whole / 1e3);
        println!("  {:<30}{:>8}{:>8}{:>9}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}", "", "launches", "time", "reading", "over", "blocks", "cores", "busy", "late", "gaps");
        for (name, s, reading) in rows.iter().filter(|r| r.1.time >= 0.005 * whole) {
            print!("  {name:<30}{:>8}{:>8.3}{:>9.3}{:>8.3}", s.launches, s.time / 1e3, reading / 1e3, (s.time - reading) / 1e3);
            if s.launches > 0 {
                let each = |v: usize| v as f64 / s.launches as f64;
                print!("{:>8.0}{:>8.0}{:>7.0}%{:>8.3}{:>8.3}", each(s.blocks), each(s.cores), s.busy / s.span * 100.0, s.late / 1e3, (s.time - s.span) / 1e3);
            }
            println!();
        }
        let sum = |f: &dyn Fn(&(String, Sum, f64)) -> f64| rows.iter().map(f).sum::<f64>() / 1e3;
        println!("  {:<30}{:>8}{:>8.3}{:>9.3}{:>8.3}", "all", rows.iter().map(|r| r.1.launches).sum::<usize>(), whole / 1e3, sum(&|r| r.2), sum(&|r| r.1.time - r.2));
    }
    println!("\nreading: the bytes a kernel needs at {MEMORY} GB/s, 0 where nobody has counted them. busy: how much of the time from the first start to\nthe last end the {CORES} cores had a block. late: from when half of the cores were done to the end. gaps: outside of the blocks");
    e.c.broken = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_kernel_gets_a_stopwatch() {
        let ptx = super::with_stopwatch(super::PTX).unwrap();
        if let Ok(path) = std::env::var("STOPWATCH_PTX") {
            std::fs::write(path, &ptx).unwrap();
        }
        assert_eq!(ptx.matches("mov.u64 %w_n, %globaltimer;").count(), super::PTX.matches(".entry ").count());
    }
}
