//! Experiments on the GPU that need no model. LAB.md says what came of them.

pub mod analyze;
pub mod bench;
pub mod books;
pub mod check;
pub mod comeback;
pub mod first;
pub mod hot;
pub mod pair;
pub mod picks;
pub mod pictures;
pub mod rows;
pub mod two;

use std::time::Instant;

use anyhow::{Result, bail, ensure};

use crate::engine::best_of_lanes;
use crate::engine::gpu::{Buffer, Gpu, Place, Store};
use crate::model::reference::top;
use crate::shape::{LANES, N, NEXP, POOL, SPINE_CORE as CORE, SPINE_PICKS, SPINE_ROWS as ROWS, TOPK, VOCAB};

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/lab.ptx"));

pub fn run(gpu: &Gpu, only: Option<&str>) -> Result<()> {
    println!("{}", gpu.name()?);
    if only.is_none_or(|o| o == "limits") {
        limits(gpu)?;
    }
    if only == Some("choose") {
        choose(gpu)?;
    }
    if only == Some("few") {
        few(gpu)?;
    }
    if only.is_none_or(|o| o == "tile") {
        tile(gpu)?;
    }
    if only.is_none_or(|o| o == "attention") {
        attention(gpu, false)?;
        attention(gpu, true)?;
    }
    if only.is_none_or(|o| o == "small") {
        small(gpu)?;
    }
    if only.is_none_or(|o| o == "switch") {
        switch(gpu)?;
    }
    if only.is_none_or(|o| o == "load") {
        load(gpu)?;
    }
    if only.is_none_or(|o| o == "copy") {
        copy(gpu)?;
    }
    if only.is_none_or(|o| o == "ram") {
        ram(gpu)?;
    }
    if only.is_none_or(|o| o == "slots") {
        slots(gpu)?;
    }
    if only == Some("books") {
        crate::lab::books::run(gpu, PTX)?;
    }
    if only.is_none_or(|o| o == "ties") {
        ties(gpu)?;
    }
    Ok(())
}

/// How fast does a kernel read scattered blocks of keys and values from pinned RAM by itself?
fn ram(gpu: &Gpu) -> Result<()> {
    const BLOCK: usize = 8192;
    const TIMES: usize = 24;
    let sizes = [5, 20, 60, 150, 300, 1000, 7000];
    let kernel = gpu.module(PTX, Some(64))?.kernel("lab_gather")?;
    let to = gpu.zeros(sizes[sizes.len() - 1] * BLOCK)?;
    let mut x = 1u32;
    for gb in [1, 8] {
        let bytes = gb << 30;
        let store = gpu.store(Place::Ram, bytes)?;
        // SAFETY: `store` has that many bytes, and nobody else knows of them yet
        let words = unsafe { std::slice::from_raw_parts_mut(store.address().expect("it is in RAM") as *mut u32, bytes / 4) };
        std::thread::scope(|s| {
            for (i, part) in words.chunks_mut(bytes / 4 / 16).enumerate() {
                s.spawn(move || part.iter_mut().enumerate().for_each(|(j, w)| *w = (i * (bytes / 4 / 16) + j) as u32));
            }
        });
        let from = store.address().expect("it is in RAM");
        println!("scattered blocks of 4 KB of keys and 4 KB of values out of {gb} GB of pinned RAM");
        println!("  blocks    us a launch, middle / worst    GB/s    us each, {TIMES} in a row    GB/s");
        for n in sizes {
            // other blocks each time, so that no cache has them
            let lists: Vec<Vec<u32>> = (0..TIMES)
                .map(|_| {
                    let mut next = || {
                        x ^= x << 13;
                        x ^= x >> 17;
                        x ^= x << 5;
                        x % (bytes / BLOCK) as u32
                    };
                    (0..n).map(|_| next()).collect()
                })
                .collect();
            let on_gpu = lists.iter().map(|l| gpu.upload(l)).collect::<Result<Vec<_>>>()?;
            // SAFETY: the list has `n` blocks of `from`, and `to` has room for them
            let launch = |l: &Buffer| unsafe { kernel.launch(n, (256, 1), 0, &[l.ptr, from, to.ptr]) };
            let row = gpu.time(|| on_gpu.iter().try_for_each(launch))? * 1e3 / TIMES as f32;
            let mut each = vec![];
            for (list, on_gpu) in lists.iter().zip(&on_gpu) {
                to.clear()?;
                each.push(gpu.time(|| launch(on_gpu))? * 1e3);
                let got = to.read_f32(n * BLOCK / 4)?;
                for (got, b) in got.chunks_exact(BLOCK / 4).zip(list) {
                    let start = (*b as usize / 256 * (2 << 20) + *b as usize % 256 * 4096) / 4;
                    let right = (0..BLOCK / 4).all(|i| got[i].to_bits() as usize == start + i % 1024 + i / 1024 * (1 << 18));
                    ensure!(right, "block {b} is wrong");
                }
            }
            each.sort_unstable_by(f32::total_cmp);
            let speed = |us: f32| (n * BLOCK) as f32 / us / 1e3;
            let middle = each[TIMES / 2];
            println!("  {n:>6} {middle:>15.1} / {:<12.1} {:>7.1} {row:>17.1} {:>16.1}", each[TIMES - 1], speed(middle), speed(row));
        }
    }
    Ok(())
}

/// Of equal ones the lowest number has to win wherever something is picked, and every time. Real texts hardly ever have equal ones, so these
/// are made up: few different values, with many equal ones right where the last is taken.
fn ties(gpu: &Gpu) -> Result<()> {
    const TIMES: usize = 20;
    let module = gpu.module(PTX, Some(128))?;
    let mut x = 1u32;
    let mut below = move |n: usize| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x as usize % n
    };
    let bits = |b: &Buffer| -> Result<Vec<u32>> { Ok(b.read_f32(b.bytes / 4)?.iter().map(|v| v.to_bits()).collect()) };
    // the same out of every launch
    let steady = |what: &str, out: &[&Buffer], launch: &dyn Fn() -> Result<()>| -> Result<()> {
        let mut first = None;
        for i in 0..TIMES {
            out.iter().try_for_each(|b| b.clear())?;
            launch()?;
            let now = out.iter().map(|b| bits(b)).collect::<Result<Vec<_>>>()?;
            ensure!(first.get_or_insert_with(|| now.clone()) == &now, "{what}: launch {i} picks others");
        }
        Ok(())
    };
    for levels in [2, 5, 40, 700, 60_000] {
        let mut some = |n: usize| -> Vec<f32> { (0..n).map(|_| below(levels) as f32 * (20.0 / levels as f32)).collect() };

        let logits = some(8 * (NEXP + 1));
        let (from, ids, weight) = (gpu.upload(&logits)?, gpu.zeros(8 * TOPK * 4)?, gpu.zeros(8 * (TOPK + 1) * 4)?);
        let kernel = module.kernel("read_pick")?;
        // SAFETY: here and below the kernels' parameters, with room for all they write
        steady("experts", &[&ids, &weight], &|| unsafe { kernel.launch(1, (256, 1), 0, &[from.ptr, (NEXP + 1) as u64, ids.ptr, weight.ptr, 8]) })?;
        for (row, got) in logits.chunks_exact(NEXP + 1).zip(bits(&ids)?.chunks_exact(TOPK)) {
            ensure!(top(&row[..NEXP], TOPK).iter().map(|i| *i as u32).eq(got.iter().copied()), "experts: {got:?} with {levels} values");
        }

        const KEEP: usize = 512;
        let scores = some(3000);
        let (from, list) = (gpu.upload(&scores)?, gpu.zeros(KEEP * 4)?);
        let kernel = module.kernel("choose_best")?;
        steady("blocks", &[&list], &|| unsafe { kernel.launch(1, (256, 1), 1024 + 64 + 16, &[from.ptr, 3000, list.ptr, KEEP as u64, 3000 * POOL as u64 - 1]) })?;
        let (mut want, mut got) = (top(&scores, KEEP), bits(&list)?);
        want.sort_unstable();
        got.sort_unstable();
        ensure!(want.iter().map(|i| *i as u32).eq(got), "other blocks with {levels} values");

        let mut logits = some(VOCAB);
        if levels == 2 {
            // a lane of top.rs keeps two of the first three, and the fourth must not take the place of the third
            logits.fill(0.0);
            for i in [5, 5 + LANES, 5 + 2 * LANES, 10 + 2 * LANES] {
                logits[i] = 1.0;
            }
        }
        let (from, out) = (gpu.upload(&logits)?, gpu.zeros(5 * LANES * 4)?);
        let kernel = module.kernel("top")?;
        steady("tokens", &[&out], &|| unsafe { kernel.launch(LANES / 256, (256, 1), 0, &[from.ptr, out.ptr]) })?;
        let sure = (1..=20).filter(|k| {
            let best = best_of_lanes(&out.read_f32(5 * LANES).unwrap(), *k);
            assert!(best.as_ref().is_none_or(|b| b.iter().map(|b| b.0).eq(top(&logits, *k))), "the {k} best tokens of {levels} values are others");
            best.is_some()
        });
        let sure = sure.count();

        let (logits, embeds) = (some((ROWS - 1) * CORE), some(CORE * N));
        let half: Vec<u16> = embeds.iter().map(|v| half::bf16::from_f32(v + 0.1).to_bits()).collect();
        let (from, embed, told) = (gpu.upload(&logits)?, gpu.upload(&half)?, gpu.zeros((ROWS - 1) * N * 4)?);
        let (kernel, sharp) = (module.kernel("spine_guess")?, 0.7f32);
        steady("the drafter's guesses", &[&told], &|| unsafe { kernel.launch(ROWS - 1, (256, 1), 160, &[from.ptr, embed.ptr, told.ptr, sharp.to_bits() as u64]) })?;
        for (row, got) in logits.chunks_exact(CORE).zip(told.read_f32((ROWS - 1) * N)?.chunks_exact(N)) {
            let picks = top(row, SPINE_PICKS);
            let p: Vec<f32> = picks.iter().map(|i| ((row[*i] - row[picks[0]]) * sharp).exp()).collect();
            for (c, got) in got.iter().enumerate() {
                let want = picks.iter().zip(&p).map(|(i, p)| p * half::bf16::from_bits(half[i * N + c]).to_f32()).sum::<f32>() / p.iter().sum::<f32>();
                ensure!((want - got).abs() <= 1e-4 * want.abs() + 1e-5, "the drafter's guess with {levels} values: {got} and not {want}");
            }
        }
        println!("{levels:>6} different values: the lowest number wins, {TIMES} times the same; the lanes were enough for {sure} of the 1 to 20 best tokens");
    }
    Ok(())
}

/// The kernels of slots.rs alone: after each launch every wanted block must be where they say, and their tables must agree. Then
/// their times, and how many blocks they miss next to giving up the longest unused.
fn slots(gpu: &Gpu) -> Result<()> {
    const NONE: u32 = u32::MAX;
    const KEEP: usize = 512;
    const EACH: usize = 256; // blocks in a chunk
    const HALF: usize = 4096; // bytes of a block's keys
    let module = gpu.module(PTX, Some(64))?;
    let (find, fetch) = (module.kernel("slots_find")?, module.kernel("phoenix_fetch")?);
    println!("tokens slots  own  blocks: missing a launch, by the longest unused; us to find, to fetch (the middle)");
    let mut x = 1u32;
    let mut below = move |n: usize| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x as usize % n
    };
    // (tokens in a pass, slots, blocks, how many launches, how many of 20 blocks are any). All of 20: nearly every slot is wanted at once
    let cases: [(usize, usize, usize, usize, usize); 8] = [
        (1, 1024, 5000, 200, 1),
        (4, 1500, 5000, 100, 1),
        (4, 2500, 5000, 100, 1),
        (4, 8192, 40_000, 60, 1),
        (4, 49152, 270_000, 12, 1),
        (16, 8192, 70_000, 30, 1),
        (16, 8192, 300_000, 20, 20),
        (4, 16384, 16_000, 20, 1),
    ];
    for (tokens, slots, blocks, launches, any) in cases {
        let ring = 300;
        let full = slots.min(blocks);
        let own = slots;
        let store = gpu.store(Place::Ram, blocks.div_ceil(EACH) * EACH * HALF * 2)?;
        let base = store.address().expect("it is in RAM");
        // SAFETY: `store` has that many bytes, and nobody else knows of them yet
        let words = unsafe { std::slice::from_raw_parts_mut(base as *mut u32, store_words(blocks)) };
        words.iter_mut().enumerate().for_each(|(i, w)| *w = i as u32);
        // keys of a chunk, then its values
        let right = |b: usize, values: bool, i: usize| ((b / EACH * 2 + values as usize) * EACH + b % EACH) * HALF / 4 + i;
        let chunks: Vec<u64> = (0..blocks.div_ceil(EACH)).map(|c| base + (c * EACH * HALF * 2) as u64).collect();
        let chunks = gpu.upload(&chunks)?;
        // at the start the first blocks are in their own slots, and the newest in the ring
        let place = |b: usize| if b < own { b } else { slots + (b - own) % ring };
        let mut keys = vec![0u32; (slots + ring) * HALF / 4];
        let mut values = keys.clone();
        for b in (0..full).chain((own.max(blocks - ring.min(blocks)))..blocks) {
            for i in 0..HALF / 4 {
                keys[place(b) * HALF / 4 + i] = right(b, false, i) as u32;
                values[place(b) * HALF / 4 + i] = right(b, true, i) as u32;
            }
        }
        let (k, v) = (gpu.upload(&keys)?, gpu.upload(&values)?);
        let start: Vec<u32> = (0..blocks as u32).map(|b| if (b as usize) < own { b } else { NONE }).collect();
        let (table, owner) = (gpu.upload(&start)?, gpu.upload(&(0..slots as u32).map(|b| if (b as usize) < blocks { b } else { NONE }).collect::<Vec<_>>())?);
        let (used, state) = (gpu.zeros(slots * 4)?, gpu.zeros(28)?);
        let rows = tokens * KEEP;
        let (places, missing, late) = (gpu.zeros(rows * 4)?, gpu.zeros(rows * 8)?, gpu.zeros(rows * 8)?);
        let read = |b: &Buffer| -> Result<Vec<u32>> { Ok(b.read_f32(b.bytes / 4)?.iter().map(|v| v.to_bits()).collect()) };
        // the longest unused, for comparison
        let mut last: std::collections::BTreeMap<usize, usize> = (0..full).map(|b| (b, 0)).collect();
        let (mut worst, mut count, mut times) = (0, 0, [vec![], vec![]]);
        let mut now = start;
        let mut hot: Vec<usize> = (0..KEEP * 3).map(|_| below(blocks)).collect();
        for launch in 1..=launches {
            // blocks that are wanted for a while, and some new ones
            for _ in 0..60 {
                let i = below(hot.len());
                hot[i] = below(blocks);
            }
            let mut lists = vec![];
            for _ in 0..tokens {
                let mut list = std::collections::BTreeSet::new();
                while list.len() < KEEP {
                    list.insert(if below(20) < any { below(blocks) } else { hot[below(hot.len())] });
                }
                lists.extend(list.into_iter().map(|b| b as u32));
            }
            let on_gpu = gpu.upload(&lists)?;
            let numbers = [rows, slots, ring, own, blocks, launch, slots].map(|n| n as u64);
            let args = [[&table, &owner, &used, &state, &on_gpu, &places, &missing, &late].map(|b| b.ptr).to_vec(), numbers.to_vec()].concat();
            // SAFETY: slots.rs's parameters
            times[0].push(gpu.time(|| unsafe { find.launch(rows / 256, (256, 1), 40, &args) })? * 1e3);
            let args = [state.ptr, missing.ptr, chunks.ptr, 0, (EACH * HALF) as u64, k.ptr, v.ptr];
            // SAFETY: the same
            times[1].push(gpu.time(|| unsafe { fetch.launch(160, (256, 1), 0, &args) })? * 1e3);

            let in_ring = |b: usize| b >= own && b + ring > blocks;
            let wanted: std::collections::BTreeSet<usize> = lists.iter().map(|b| *b as usize).filter(|b| !in_ring(*b)).collect();
            let should = wanted.iter().filter(|b| now[**b] == NONE).count();
            let [_, got, _, short, 0, 0, 0] = read(&state)?[..] else { bail!("launch {launch}: the counters are not back at 0") };
            ensure!(short == 0, "too few slots");
            ensure!(got as usize == should, "launch {launch}: {got} missing blocks and not {should}");
            count += should;
            worst += wanted.iter().filter(|b| !last.contains_key(b)).count();
            last.extend(wanted.iter().map(|b| (*b, launch)));
            while last.len() > slots {
                let old = *last.iter().min_by_key(|l| l.1).unwrap().0;
                last.remove(&old);
            }
            now = read(&table)?;
            let owners = read(&owner)?;
            for (b, slot) in now.iter().enumerate().filter(|b| *b.1 != NONE) {
                ensure!(owners.get(*slot as usize) == Some(&(b as u32)), "launch {launch}: block {b} is not in slot {slot}");
            }
            ensure!(now.iter().filter(|s| **s != NONE).count() == full, "launch {launch}: a slot is lost");
            let found = read(&places)?;
            let (k, v) = (read(&k)?, read(&v)?);
            for (b, place) in lists.iter().zip(&found) {
                let at = *place as usize * HALF / 4;
                let same = |of: &[u32], values: bool| of.get(at..at + HALF / 4).is_some_and(|w| w.iter().enumerate().all(|(i, w)| *w as usize == right(*b as usize, values, i)));
                ensure!(same(&k, false) && same(&v, true), "launch {launch}: block {b} is not at {place}");
            }
        }
        let [a, b] = times.map(|mut t| { t.sort_unstable_by(f32::total_cmp); t[t.len() / 2] });
        let n = launches as f64;
        println!("{tokens:>6} {slots:>5} {blocks:>7}: {:>6.1} {:>6.1}; {a:>6.1} {b:>6.1}", count as f64 / n, worst as f64 / n);
    }
    Ok(())
}
fn store_words(blocks: usize) -> usize {
    blocks.div_ceil(256) * 256 * 2048
}

/// The best of 5 runs after a first one, in ms.
fn best(gpu: &Gpu, run: impl Fn() -> Result<()>) -> Result<f32> {
    run()?;
    let mut time = f32::INFINITY;
    for _ in 0..5 {
        time = time.min(gpu.time(&run)?);
    }
    Ok(time)
}

/// Does going from one kernel to another take time, or from one share of the L1 for shared memory to another?
fn switch(gpu: &Gpu) -> Result<()> {
    const LAUNCHES: usize = 100;
    let out = gpu.zeros(4096)?;
    let module = &gpu.module(PTX, Some(168))?;
    let kernels = [module.kernel("lab_float")?, module.kernel("lab_int8")?, module.kernel("lab_tensor_4")?];
    // the middle of 15, in us a launch, for launches that take turns: (kernel, KB of shared memory)
    let time = |turns: &[(usize, usize)], blocks: usize, n: u64| -> Result<f64> {
        let mut all = vec![];
        for _ in 0..15 {
            gpu.sync()?;
            let start = Instant::now();
            for i in 0..LAUNCHES {
                let (k, kb) = turns[i % turns.len()];
                // SAFETY: lab.rs's parameters, and no kernel uses more than its 32 KB
                unsafe { kernels[k].launch(blocks, (256, 1), kb * 1024, &[out.ptr, if k == 2 { n / 4 } else { n }])? };
            }
            gpu.sync()?;
            all.push(start.elapsed().as_secs_f64() * 1e6 / LAUNCHES as f64);
        }
        all.sort_by(f64::total_cmp);
        Ok(all[all.len() / 2])
    };
    println!("us a launch, {LAUNCHES} in a row: taking turns, against the mean of each alone");
    for (blocks, n) in [(80, 0u64), (160, 0), (160, 40), (160, 200)] {
        println!("  {blocks} blocks, n {n}");
        for (what, turns) in [
            ("float, int8; 32 KB", &[(0, 32), (1, 32)][..]),
            ("float, tensor; 32 KB", &[(0, 32), (2, 32)]),
            ("float alone; 1 KB, 32 KB", &[(0, 1), (0, 32)]),
            ("float alone; 1 KB, 48 KB", &[(0, 1), (0, 48)]),
            ("float alone; 16 KB, 48 KB", &[(0, 16), (0, 48)]),
            ("float, int8; 1 KB, 32 KB", &[(0, 1), (1, 32)]),
            ("all three; 1, 16, 48 KB", &[(0, 1), (1, 32), (2, 48)]),
        ] {
            let alone = turns.iter().map(|t| time(&[*t], blocks, n)).sum::<Result<f64>>()? / turns.len() as f64;
            let both = time(turns, blocks, n)?;
            println!("    {what:<28} {both:>6.2} against {alone:>6.2}: {:+.2}", both - alone);
        }
    }
    Ok(())
}

/// The loads that `mix` starts with, alone, of 81 pairs of matrices as in a pass.
fn load(gpu: &Gpu) -> Result<()> {
    const PAIRS: usize = 81;
    const BYTES: usize = 4_300_000 / 4096 * 4096;
    let (weights, scales) = (gpu.zeros(PAIRS * BYTES)?, gpu.zeros(PAIRS * BYTES / 16)?);
    let (more, out) = (gpu.zeros(9 * 65536 * 4)?, gpu.zeros(4096)?);
    let module = &gpu.module(PTX, Some(64))?;
    let kernel = module.kernel("lab_load")?;
    let time = |order: u64, blocks: usize, threads: u32, same: bool| -> Result<f32> {
        let mut all = vec![];
        for _ in 0..25 {
            all.push(gpu.time(|| {
                (0..PAIRS).try_for_each(|i| {
                    let at = if same { 0 } else { i * BYTES };
                    // SAFETY: lab.rs's parameters, and no order reads more than BYTES
                    unsafe { kernel.launch(blocks, (threads, 1), 0, &[weights.ptr + at as u64, scales.ptr + at as u64 / 16, order, more.ptr, out.ptr]) }
                })
            })? * 1e3 / PAIRS as f32);
        }
        all.sort_by(f32::total_cmp);
        Ok(all[all.len() / 2])
    };
    println!("us a launch, 4.19 MB of weights; at 880 GB/s 4.8, and an empty launch takes about 2");
    println!("  {:<58} cold    in L2", "");
    for (what, order, blocks, threads) in [
        ("as mix has them", 0u64, 64, 1024u32),
        ("each block's together", 1, 64, 1024),
        ("each block's together, warps start at other places", 2, 64, 1024),
        ("each block's together, on 80 blocks of 832", 1, 80, 832),
        ("as mix, and the scales", 8, 64, 1024),
        ("as mix, the scales, and a token's streams first", 12, 64, 1024),
        ("each block's together, scales, streams first", 13, 64, 1024),
    ] {
        println!("  {what:<58} {:>4.1}    {:>4.1}", time(order, blocks, threads, false)?, time(order, blocks, threads, true)?);
    }
    Ok(())
}

fn limits(gpu: &Gpu) -> Result<()> {
    let out = gpu.zeros(4096)?;
    let say = |name: &str, amount: f64, unit: &str, ms: f32| println!("  {name:<58} {:>7.1} {unit}", amount / ms as f64 / 1e9);
    println!("products (T/s)");
    let module = &gpu.module(PTX, Some(168))?;
    for threads in [128, 256, 384] {
        let (blocks, n) = (80 * 1024 / threads, 4000u64);
        let warps = (blocks * threads / 32) as f64;
        for (name, per_warp, what) in [
            ("lab_tensor", 4.0 * 4096.0, "tensor cores, all in registers"),
            ("lab_tensor_1", 2.0 * 4096.0, "3 loads from shared memory for 2 products"),
            ("lab_tensor_2", 4.0 * 4096.0, "4 loads for 4"),
            ("lab_tensor_4", 8.0 * 4096.0, "6 loads for 8"),
            ("lab_tensor_6", 12.0 * 4096.0, "8 loads for 12, as tile.rs"),
            ("lab_int8", 32.0 * 32.0 * 4.0, "int8"),
            ("lab_float", 32.0 * 32.0, "f32"),
        ] {
            let kernel = module.kernel(name)?;
            // SAFETY: lab.rs's parameters
            let ms = best(gpu, || unsafe { kernel.launch(blocks, (threads as u32, 1), 32 * 1024, &[out.ptr, n]) })?;
            say(&format!("{what}, {threads} threads a block"), warps * per_warp * n as f64, "T/s", ms);
        }
    }
    println!("warps' swaps between lanes, a clock and core at 1380 MHz");
    for (name, what) in [("lab_shuffle", "alone"), ("lab_shuffle_add", "each with an addition")] {
        let (kernel, blocks, n) = (module.kernel(name)?, 160, 20000u64);
        // SAFETY: lab.rs's parameters
        let ms = best(gpu, || unsafe { kernel.launch(blocks, (256, 1), 32 * 1024, &[out.ptr, n]) })?;
        println!("  {what:<58} {:>7.2}", blocks as f64 * 8.0 * 8.0 * n as f64 / 80.0 / (ms as f64 * 1.38e6));
    }
    println!("reading (GB/s)");
    for (name, bytes, what) in [("lab_shared_16", 16.0, "shared memory, 16 bytes a lane"), ("lab_shared_8", 8.0, "shared memory, 8 bytes a lane"), ("lab_shared_4", 4.0, "shared memory, 4 bytes a lane"),
        ("lab_shared_store_16", 16.0, "storing 16 bytes a lane"), ("lab_shared_store_8", 8.0, "storing 8"), ("lab_shared_store_4", 4.0, "storing 4")] {
        let kernel = module.kernel(name)?;
        let (blocks, n) = (320, 4000u64);
        // SAFETY: lab.rs's parameters
        let ms = best(gpu, || unsafe { kernel.launch(blocks, (256, 1), 32 * 1024, &[out.ptr, n]) })?;
        say(what, (blocks * 256) as f64 * 4.0 * bytes * n as f64 * 1e3, "GB/s", ms);
    }
    let small = gpu.zeros(8192)?;
    for bytes in [16, 8, 4, 2] {
        let (kernel, blocks, n) = (module.kernel(&format!("lab_l1_{bytes}"))?, 320, 4000u64);
        // SAFETY: lab.rs's parameters
        let ms = best(gpu, || unsafe { kernel.launch(blocks, (256, 1), 0, &[small.ptr, out.ptr, n]) })?;
        let loads = blocks as f64 * 8.0 * 4.0 * n as f64 / 80.0 / (ms as f64 * 1.38e6);
        say(&format!("L1 cache, {bytes} bytes a lane; {loads:.2} loads of a warp a clock and core"), (blocks * 256) as f64 * 4.0 * bytes as f64 * n as f64 * 1e3, "GB/s", ms);
    }
    let memory = gpu.alloc(24 << 30)?;
    for (what, bytes, rounds, apart) in [
        ("4 MB, from L2", 4u64 << 20, 1000u64, 1u64),
        ("1 GB in order", 1 << 30, 4, 1),
        ("1 GB, each 4 KB on another page", 1 << 30, 4, 513),
        ("24 GB in order", 24 << 30, 1, 1),
        ("24 GB, each 4 KB on another page", 24 << 30, 1, 513),
        ("24 GB, each 4 KB 32 MB on", 24 << 30, 1, 8193),
    ] {
        for (name, lines) in [("lab_memory_4", 4), ("lab_memory_1", 1)] {
            let kernel = module.kernel(name)?;
            for blocks in [160, 320] {
                // SAFETY: lab.rs's parameters
                let ms = best(gpu, || unsafe { kernel.launch(blocks, (256, 1), 0, &[memory.ptr, bytes, rounds, apart, out.ptr]) })?;
                say(&format!("{what}, {lines} lines a load, {blocks} blocks"), (bytes * rounds) as f64 * 1e3, "GB/s", ms);
            }
        }
    }
    Ok(())
}

/// kernels/tile.rs and variants of it, on numbers that mean nothing. The shapes are those of the model.
fn tile(gpu: &Gpu) -> Result<()> {
    let module = gpu.module(PTX, Some(168))?;
    let mut x = 1u32;
    let mut noise = |n: usize| -> Vec<u32> {
        (0..n).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x }).collect()
    };
    let weights = gpu.upload(&noise(256 << 20 >> 2))?;
    let small = gpu.upload(&vec![0x1400_1400u32; 32 << 20 >> 2])?;
    let input = gpu.upload(&noise(64 << 20 >> 2).iter().map(|v| v & 0x3fff_3fff).collect::<Vec<_>>())?;
    let y = gpu.alloc(1 << 30)?;
    for (what, width, rows, matrices, tokens) in [
        ("dense 2048 -> 12288, 1536 tokens", 2048usize, 12288usize, 1usize, 1536usize),
        ("dense 2048 -> 12288, 8184 tokens", 2048, 12288, 1, 8184),
        ("dense 4096 -> 2048, 1536 tokens", 4096, 2048, 1, 1536),
        ("dense 256 -> 8192, 1536 tokens", 256, 8192, 1, 1536),
        ("router 2048 -> 384, 8184 tokens", 2048, 384, 1, 8184),
        ("n-gram 2048 -> 10240, 8184 tokens", 2048, 10240, 1, 8184),
        ("experts 2048 -> 1024, 256 tokens each", 2048, 1024, 64, 256),
        ("experts 2048 -> 1024, 48 tokens each", 2048, 1024, 256, 48),
        ("experts 512 -> 2048, 256 tokens each", 512, 2048, 64, 256),
    ] {
        let total = matrices * tokens;
        let index: Vec<u32> = (0..total).map(|i| (if matrices > 1 { i * 577 % 8184 } else { i }) as u32).collect();
        let tasks: Vec<u32> = (0..matrices)
            .flat_map(|e| (0..tokens).step_by(192).flat_map(move |f| [e as u32, (e * tokens + f) as u32, (tokens - f).min(192) as u32]))
            .collect();
        let blocks = tasks.len() / 3 * rows / 128;
        let (index, tasks) = (gpu.upload(&index)?, gpu.upload(&tasks)?);
        let names: &[&str] = if matrices > 1 {
            &["tile_5", "lab_tile_5_store_16", "lab_tile_5_store_8", "lab_tile_5_store_4"]
        } else if width.is_multiple_of(1024) {
            &["tile_8", "tile_six", "lab_tile_8_make_16", "lab_tile_8_make_8", "lab_tile_8_make_4", "lab_tile_8_store_16", "lab_tile_8_store_8", "lab_tile_8_store_4", "tile_16"]
        } else {
            &["tile_8", "lab_tile_8_make_16", "lab_tile_8_make_8", "lab_tile_8_make_4", "lab_tile_8_store_16", "lab_tile_8_store_8", "lab_tile_8_store_4", "tile_16"]
        };
        println!("{what}");
        for name in names {
            let kernel = module.kernel(name)?;
            let args = [weights.ptr, weights.ptr, small.ptr, small.ptr, width as u64, rows as u64, tasks.ptr, index.ptr, input.ptr, width as u64, y.ptr];
            // SAFETY: tile.rs's parameters; the largest y is 8184 x 12288 floats
            let ms = best(gpu, || unsafe { kernel.launch(blocks, (384, 1), 2 * (192 + 128) * 144, &args) })?;
            println!("  {name:<24} {:>8.3} ms {:>6.1} T/s", ms, (total * rows * width) as f64 / ms as f64 / 1e9);
        }
    }
    Ok(())
}

/// kernels/few.rs against tile.rs, with as many tokens as a short prompt has. Results must be the same to the bit.
fn few(gpu: &Gpu) -> Result<()> {
    let module = gpu.module(PTX, Some(168))?;
    let mut x = 1u32;
    let mut noise = |n: usize| -> Vec<u32> {
        (0..n).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x }).collect()
    };
    let weights = gpu.upload(&noise(512 << 20 >> 2))?;
    let small = gpu.upload(&vec![0x1400_1400u32; 32 << 20 >> 2])?;
    let input = gpu.upload(&noise(64 << 20 >> 2).iter().map(|v| v & 0x3fff_3fff).collect::<Vec<_>>())?;
    let y = gpu.alloc(256 << 20)?;
    for (what, bits, width, rows, matrices, tokens) in [
        ("experts 2048 -> 1024", 4, 2048usize, 1024usize, 256usize, &[8usize, 32][..]),
        ("experts 2048 -> 1024", 5, 2048, 1024, 256, &[1, 4, 8, 16, 17, 32]),
        ("experts 512 -> 2048", 5, 512, 2048, 256, &[4, 8, 16, 32]),
        ("experts 512 -> 2048", 6, 512, 2048, 256, &[1, 8, 17, 32]),
        ("router 2048 -> 384", 16, 2048, 384, 1, &[128, 256, 512, 1536]),
        ("n-gram 2048 -> 10240", 16, 2048, 10240, 1, &[128, 256]),
        ("mix down 8192 -> 256", 8, 8192, 256, 1, &[48, 95, 128, 192, 256, 295, 384, 512, 768, 1536, 7680]),
        ("recurrent gates 2048 -> 128", 8, 2048, 128, 1, &[48, 95, 128, 256, 295, 512, 1024]),
        ("mixer in 2048 -> 12288", 8, 2048, 12288, 1, &[1, 8, 21, 28, 53, 60, 128, 200, 256, 512]),
        ("mixer in 2048 -> 12288 (6 bits)", 60, 2048, 12288, 1, &[1, 8, 21, 28, 53, 60, 128, 200, 256, 512]),
        ("mixer out 4096 -> 2048", 8, 4096, 2048, 1, &[1, 8, 21, 28, 53, 60, 128, 200, 256, 512, 1536]),
        ("mixer out 4096 -> 2048 (6 bits)", 60, 4096, 2048, 1, &[1, 8, 21, 28, 53, 60, 128, 200, 256, 512, 1536]),
        ("mix up 256 -> 8192", 8, 256, 8192, 1, &[128, 256, 512]),
        ("shared down 512 -> 2048", 8, 512, 2048, 1, &[128, 256, 512]),
    ] {
        for &tokens in tokens {
            let total = matrices * tokens;
            let most = (64 << 20) / width / 2;
            let index = gpu.upload(&(0..total).map(|i| (if matrices > 1 { i * 577 % 512 } else { i } % most) as u32).collect::<Vec<_>>())?;
            println!("{what}, {tokens} tokens each");
            let tag = if bits == 60 { "six".to_string() } else { bits.to_string() };
            let mut want: Vec<u32> = vec![];
            let mut all = vec![(format!("tile_{tag}"), 192, 384, 2 * (192 + 128) * 144)];
            if matrices == 1 {
                all.extend([96, 48].map(|step| (format!("tile_{tag}"), step, 384, 2 * (192 + 128) * 144)));
            }
            let shared = |tokens: usize| 2 * (tokens + 128) * 144;
            if matrices == 1 {
                all.extend([16, 32].map(|n| (format!("few_{tag}_{n}"), n, 256, shared(n))));
                let halves: &[usize] = if bits == 8 { &[16, 32] } else { &[16] };
                all.extend(halves.iter().map(|&n| (format!("few_{tag}_{n}_half"), n, 256, 2 * (n + 64) * 144)));
            } else if tokens <= 32 {
                all.push((format!("few_{tag}_long"), 32, 384, shared(32)));
                all.push((format!("few_{tag}"), 32, 256, shared(32)));
            }
            for (name, step, threads, shared) in all {
                let tasks: Vec<u32> = (0..matrices)
                    .flat_map(|e| (0..tokens).step_by(step).flat_map(move |f| [e as u32, (e * tokens + f) as u32, (tokens - f).min(step) as u32]))
                    .collect();
                let blocks = tasks.len() / 3 * rows / if name.ends_with("_half") { 64 } else { 128 };
                let tasks = gpu.upload(&tasks)?;
                let kernel = module.kernel(&name)?;
                // any bits are Q8 weights, but not all are good f16
                let from = if bits == 16 { &input } else { &weights };
                let args = [from.ptr, weights.ptr, small.ptr, small.ptr, width as u64, rows as u64, tasks.ptr, index.ptr, input.ptr, width as u64, y.ptr];
                // SAFETY: tile.rs's parameters, and y has room for 512 tokens of 12288 rows and more of fewer
                let run = || unsafe { kernel.launch(blocks, (threads as u32, 1), shared, &args) };
                // the times jump, so many of them
                let ms = best(gpu, run)?.min(best(gpu, run)?).min(best(gpu, run)?).min(best(gpu, run)?);
                let got: Vec<u32> = y.read_f32(total * rows)?.iter().map(|v| v.to_bits()).collect();
                if want.is_empty() {
                    want = got.clone();
                }
                let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                y.write(0, &vec![0x7fc0_1234u32; total * rows])?;
                println!("  {name:<16} {step:>4} a block {blocks:>5} blocks {ms:>8.3} ms  {wrong} differ");
            }
        }
    }
    Ok(())
}

/// The search for the best index blocks: one core a token, many, and the exact lower-bound filter with fallback.
fn choose(gpu: &Gpu) -> Result<()> {
    const KEEP: usize = 512;
    const CAP: usize = 8192;
    const T: usize = 8;
    let module = gpu.module(PTX, Some(64))?;
    let (one, some, last) = (module.kernel("choose_best")?, module.kernel("choose_some")?, module.kernel("choose_final")?);
    let (seed_k, filter_k, ffinal_k) = (module.kernel("choose_seed")?, module.kernel("choose_filter")?, module.kernel("choose_filter_final")?);
    let most = 1 << 18;
    let (list, room, bounds) = (gpu.zeros(T * KEEP * 4)?, gpu.alloc(T * 32 * KEEP * 8)?, gpu.zeros(T * 4 * 4)?);
    let mut x = 7u32;
    let mut next_u32 = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x };
    // realistic correlated multi-token scores (50% shared heavy-tailed peak across tokens), plus ties, zeros, and sudden shift
    let base_scores: Vec<f32> = (0..most).map(|_| {
        let u = next_u32() as f32 / u32::MAX as f32;
        if u > 0.995 { 10.0 + u * 5.0 } else { (u - 0.5).max(0.0) }
    }).collect();
    let correlated: Vec<f32> = (0..T * most).map(|i| {
        let b = base_scores[i % most];
        let noise = (next_u32() as f32 / u32::MAX as f32 - 0.5) * 2.0;
        (b + noise).max(0.0)
    }).collect();
    let cases: [(&str, Vec<f32>); 5] = [
        ("correlated", correlated),
        ("50 different scores", (0..T * most).map(|_| ((next_u32() as f32 / u32::MAX as f32 - 0.4).max(0.0) * 50.0).floor()).collect()),
        ("binary ties", (0..T * most).map(|_| if next_u32() % 5 == 0 { 1.0 } else { 0.0 }).collect()),
        ("all zeros", vec![0.0; T * most]),
        ("sudden shift", (0..T * most).map(|i| if i % most < 8000 { 10.0 + (next_u32() % 100) as f32 } else { (next_u32() as f32 / u32::MAX as f32 - 0.8).max(0.0) }).collect()),
    ];
    let mut prev_host = vec![0u32; KEEP];
    for (what, v) in &cases {
        let scores = gpu.upload(v)?;
        for blocks in [2048usize, 4100, 15000, 50000, 125000] {
            for t in [1usize, 4, 8] {
                let position = (blocks * 4 - 3) as u64;
                let shared = 1024 + 64 + 16;
                list.clear()?;
                // SAFETY: choose.rs's parameters, as in engine.rs
                let old = best(gpu, || unsafe { one.launch(t, (256, 1), shared, &[scores.ptr, most as u64, list.ptr, KEEP as u64, position]) })?;
                let read = || -> Result<Vec<u32>> { Ok(list.read_f32(t * KEEP)?.iter().map(|v| v.to_bits()).collect()) };
                let want = read()?;
                if *what != "all zeros" {
                    ensure!(want.iter().any(|b| *b > 0), "nothing chosen");
                } else {
                    ensure!(want[..KEEP].iter().enumerate().all(|(i, b)| *b == i as u32), "all zeros must pick 0..KEEP");
                }
                print!("{what:<20} {:>8} tokens {t} a pass, us: {:>7.1}", blocks * 4, old * 1e3);
                for parts in [4usize, 8, 16] {
                    if (blocks - 1) / parts <= KEEP {
                        continue;
                    }
                    list.clear()?;
                    // SAFETY: the same
                    let ms = best(gpu, || unsafe {
                        some.launch(t * parts, (256, 1), shared, &[scores.ptr, most as u64, room.ptr, t as u64, KEEP as u64, position, parts as u64])?;
                        last.launch(t, (256, 1), shared, &[room.ptr, list.ptr, 0, t as u64, KEEP as u64, parts as u64])
                    })?;
                    ensure!(read()? == want, "{what} {blocks} blocks, {t} tokens, {parts} parts: some+final differs");
                    print!("  s{parts}:{:>5.1}", ms * 1e3);
                }
                // test exact filter with (a) stale/sudden-change prev, (b) fresh prev (want[0..KEEP]), and (c) null prev
                let parts = match blocks { 0..8192 => 4, 8192..32768 => 4, 32768..98304 => 8, _ => 16 };
                let seed_sh = 1024 + 64 + 8 + 128 + 1024 * 8;
                let fin_sh = 1024 + 64 + 8 + KEEP * 8;
                let stale_prev = gpu.upload(&prev_host)?;
                let fresh_prev = gpu.upload(&want[..KEEP])?;
                for (tag, prev_ptr) in [("null", 0u64), ("stale", stale_prev.ptr), ("fresh", fresh_prev.ptr)] {
                    list.clear()?;
                    // SAFETY: choose_seed + choose_filter + choose_filter_final parameters
                    let fms = best(gpu, || unsafe {
                        seed_k.launch(t, (256, 1), seed_sh, &[scores.ptr, most as u64, prev_ptr, KEEP as u64, bounds.ptr, KEEP as u64, position])?;
                        filter_k.launch(t * parts, (256, 1), 0, &[scores.ptr, most as u64, room.ptr, bounds.ptr, t as u64, KEEP as u64, position, parts as u64, CAP as u64])?;
                        ffinal_k.launch(t, (256, 1), fin_sh, &[scores.ptr, most as u64, room.ptr, bounds.ptr, list.ptr, 0, t as u64, KEEP as u64, position, CAP as u64])
                    })?;
                    ensure!(read()? == want, "{what} {blocks} blocks, {t} tokens, filter({tag}): differs from choose_best");
                    if tag == "fresh" {
                        print!("  flt:{:>5.1}", fms * 1e3);
                    }
                }
                // also force overflow fallback with tiny cap = KEEP
                list.clear()?;
                unsafe {
                    seed_k.launch(t, (256, 1), seed_sh, &[scores.ptr, most as u64, stale_prev.ptr, KEEP as u64, bounds.ptr, KEEP as u64, position])?;
                    filter_k.launch(t * parts, (256, 1), 0, &[scores.ptr, most as u64, room.ptr, bounds.ptr, t as u64, KEEP as u64, position, parts as u64, KEEP as u64])?;
                    ffinal_k.launch(t, (256, 1), fin_sh, &[scores.ptr, most as u64, room.ptr, bounds.ptr, list.ptr, 0, t as u64, KEEP as u64, position, KEEP as u64])?;
                }
                ensure!(read()? == want, "{what} {blocks} blocks, {t} tokens, forced fallback: differs from choose_best");
                println!();
                prev_host.copy_from_slice(&want[..KEEP]);
            }
        }
    }
    println!("all lists the same");
    Ok(())
}

/// Attention of 64 tokens deep in a prompt, with the blocks that the model really picked there (testdata/picks.bin: 5
/// layers, each the position and 64 x 512 numbers of blocks), and random queries, keys and values.
fn attention(gpu: &Gpu, cached: bool) -> Result<()> {
    const T: usize = 64;
    const KEEP: usize = 512;
    const SHARED: usize = (16 + 64) * 264 * 2 + 16 * 72 * 2 + 16 * 4;
    let module = gpu.module(PTX, Some(128))?;
    let data = include_bytes!("../../testdata/picks.bin");
    let mut x = 1u32;
    let mut noise = |n: usize| -> Vec<f32> {
        let mut one = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x as f32 / u32::MAX as f32 };
        (0..n).map(|_| (one() + one() + one() + one() - 2.0) * 1.7).collect()
    };
    let context = 54000;
    let halves = |v: Vec<f32>| v.iter().map(|v| half::f16::from_f32(*v).to_bits()).collect::<Vec<_>>();
    let (k, v) = (gpu.upload(&halves(noise(context * 512)))?, gpu.upload(&halves(noise(context * 512)))?);
    let q = gpu.upload(&noise(T * 16 * 256))?;
    let (part, sums) = (gpu.alloc(T * 16 * 33 * 1024)?, gpu.alloc(T * 16 * 33 * 8)?);
    let mut total = [0f32; 9];
    // GPU blocks for a pair, and what is new
    let names = [
        ("attention_attend", 33), ("lab_solo", 16), ("lab_solo_ahead", 16), ("lab_pair_4", 4), ("lab_pair_8", 8), ("attention_pair", crate::shape::PAIR_SHARES),
        ("lab_pair_16", 16), ("lab_pair_ahead", 16), ("lab_split", 8),
    ];
    let mut union = 0.0;
    for layer in data.chunks_exact(4 + T * KEEP * 2) {
        let position = u32::from_le_bytes([layer[0], layer[1], layer[2], layer[3]]) as usize;
        let picks: Vec<u32> = layer[4..].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect();
        // what choose_pair would leave
        let (mut both, mut counts) = (vec![0u32; T * KEEP], vec![]);
        let (mut alone, mut ones) = (vec![0u32; T * KEEP], vec![]);
        for t in 0..T {
            let finished = ((position + t + 1) / 4) as u32;
            let own = &picks[t * KEEP..][..KEEP];
            let n = own.iter().filter(|b| **b < finished).count();
            own.iter().enumerate().take(n).for_each(|(i, b)| alone[t * KEEP + i] = b | 1 << 30);
            ones.push(n as u32);
        }
        for pair in 0..T / 2 {
            let (a, b) = (&picks[pair * 2 * KEEP..][..KEEP], &picks[(pair * 2 + 1) * KEEP..][..KEEP]);
            let (first, second) = ((position + pair * 2 + 1) / 4, (position + pair * 2 + 2) / 4);
            let mut all: Vec<u32> = a.iter().chain(b).copied().filter(|b| (*b as usize) < first).collect();
            all.sort_unstable();
            all.dedup();
            for (i, block) in all.iter().enumerate() {
                let bit = |l: &[u32], at: u32| (l.binary_search(block).is_ok() as u32) << at;
                both[pair * 2 * KEEP + i] = block | bit(a, 30) | bit(b, 31);
            }
            let open = first == second || b.contains(&(first as u32));
            union += all.len() as f32 / (T / 2 * KEEP * 5) as f32;
            counts.push(all.len() as u32 | (open as u32) << 31);
        }
        // where the first pair's list is cut into even parts, all pairs' lists are cut
        let cut = |parts: usize| -> Vec<u32> {
            let n = (counts[0] & 0x7fff_ffff) as usize;
            let cuts: Vec<u32> = (1..parts).map(|p| both[n * p / parts] & 0x3fff_ffff).collect();
            (0..T / 2)
                .flat_map(|pair| {
                    let n = (counts[pair] & 0x7fff_ffff) as usize;
                    let list = &both[pair * 2 * KEEP..][..n];
                    let mid = cuts.iter().map(|c| list.partition_point(|b| b & 0x3fff_ffff < *c) as u32);
                    std::iter::once(0).chain(mid).chain([n as u32 + 1]).collect::<Vec<_>>()
                })
                .collect()
        };
        let starts = gpu.upload(&cut(8))?;
        // the same work, with everything in a corner that fits the L2 cache
        let corner = |l: &[u32]| if cached { l.iter().map(|e| e & 0xc000_00ff).collect() } else { l.to_vec() };
        let (picks, both, alone) = (corner(&picks), corner(&both), corner(&alone));
        let (single, both, alone) = (gpu.upload(&picks)?, gpu.upload(&both)?, gpu.upload(&alone)?);
        let (counts, ones) = (gpu.upload(&counts)?, gpu.upload(&ones)?);
        for (i, (name, parts)) in names.iter().enumerate() {
            let kernel = module.kernel(name)?;
            kernel.prefer_shared()?;
            let ptr = |b: &Buffer| b.ptr;
            let (args, blocks, shared);
            if i == 0 {
                args = vec![ptr(&q), ptr(&k), ptr(&v), ptr(&part), ptr(&sums), ptr(&single), KEEP as u64, position as u64, 1 << 30, 1, 0];
                (blocks, shared) = (T * 2 * 33, 8 * 1280 + 64 * 264 * 2 + 16 * 72 * 2);
            } else {
                let solo = name.contains("solo");
                let (list, n) = if solo { (&alone, &ones) } else { (&both, &counts) };
                args = vec![ptr(&q), ptr(&k), ptr(&v), ptr(&part), ptr(&sums), ptr(list), ptr(n), KEEP as u64, position as u64, T as u64, 1, ptr(&starts), 1 << 30, 1, 0, 1 << 30];
                (blocks, shared) = (if solo { T } else { T / 2 } * 2 * parts, SHARED);
            }
            // SAFETY: attention.rs's parameters
            total[i] += best(gpu, || unsafe { kernel.launch(blocks, (256, 1), shared, &args) })?;
        }
    }
    println!("attention of 64 tokens at 53K, mean of 5 layers; a pair's blocks: {union:.2} times a token's{}", if cached { ", ALL READS FROM L2" } else { "" });
    for ((name, _), total) in names.iter().zip(total) {
        // 10 such layers
        println!("  {name:<24} {:>7.1} us, {:>5.1} us a token in 10 layers", total * 200.0, total * 200.0 * 10.0 / 64.0);
    }
    Ok(())
}

/// The kernels between the matrices, for 8184 tokens. Beside each: the memory it has to touch, and how fast that goes.
fn small(gpu: &Gpu) -> Result<()> {
    const T: usize = 8184;
    let module = gpu.module(PTX, Some(128))?;
    let f = |n: usize| gpu.zeros(n * T * 4);
    let (r, last, inject, norm, half, x, rows, low) = (f(8192)?, f(2048)?, f(4)?, gpu.zeros(8192 * 4)?, f(4096)?, f(2048)?, f(12288)?, f(384)?);
    let (router, ids, weight, made, place) = (gpu.zeros(257 * 4096)?, f(8)?, f(9)?, f(9 * 2048)?, f(18)?);
    let t = T as u64;
    let p = |b: &Buffer| b.ptr;
    println!("for {T} tokens");
    for (name, blocks, shared, args, bytes) in [
        ("read_streams", T * 4, 32, vec![p(&r), p(&last), p(&inject), p(&norm), p(&half), 1, p(&router), p(&made)], (2 * 8192 + 2048 + 4096) * 4),
        ("read_mixed", T * 8, 0, vec![p(&half), p(&rows), p(&x), p(&made)], (4096 + 4096 + 2048 + 1024) * 4),
        ("read_low", T, 0, vec![p(&low), p(&half), p(&inject), p(&made), 0], (260 + 128) * 4),
        ("exact_read", 33 * T.div_ceil(32), 0, vec![p(&router), p(&x), p(&rows), 257, t], (2048 + 257) * 4),
        ("read_pick", T.div_ceil(8), 0, vec![p(&rows), 384, p(&ids), p(&weight), t], 257 * 4),
        ("read_gate", T * 16, 0, vec![p(&made), p(&half)], 8 * (1024 + 256) * 4),
        ("read_sum", T * 8, 0, vec![p(&made), p(&place), p(&weight), p(&last)], 10 * 2048 * 4),
    ] {
        let kernel = module.kernel(name)?;
        // SAFETY: the parameters of read.rs, dense.rs and experts.rs; what `place` and `ids` name is all 0
        let ms = best(gpu, || unsafe { kernel.launch(blocks, (256, 1), shared, &args) })?;
        println!("  {name:<16} {ms:>7.3} ms {:>7.3} us a token {:>7.0} GB/s", ms * 1e3 / T as f32, (bytes * T) as f32 / ms / 1e6);
    }
    Ok(())
}

/// Moving what a conversation consists of between the GPU and where it is kept.
fn copy(gpu: &Gpu) -> Result<()> {
    const MB: usize = 1 << 20;
    let mut x = 1u32;
    let noise: Vec<u32> = (0..256 * MB / 4)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        })
        .collect();
    let same = |b: &Buffer| -> Result<bool> {
        let v = b.read_f32(b.bytes / 4)?;
        Ok(v.iter().zip(noise.iter().cycle()).all(|(a, b)| a.to_bits() == *b))
    };
    let places = [Place::Ram, Place::Vram];

    println!("256 MB in pieces, GB/s out of the GPU's working memory and back");
    let work = gpu.upload(&noise)?;
    let speed = |ms: f32| 256.0 * MB as f32 / ms / 1e6;
    for place in places {
        let store = gpu.store(place, 256 * MB)?;
        for piece in [MB, 2 * MB, 16 * MB, 256 * MB] {
            let all = |f: &dyn Fn(usize) -> Result<()>| (0..256 * MB).step_by(piece).try_for_each(f);
            let save = best(gpu, || all(&|at| store.save(at, &work, at, piece)))?;
            work.clear()?;
            let load = best(gpu, || all(&|at| store.load(at, &work, at, piece)))?;
            ensure!(same(&work)?, "the copy is wrong");
            println!("  {:<14} {:>4} MB {:>7.1} {:>7.1}", format!("{place:?}"), piece / MB, speed(save), speed(load));
        }
    }
    for piece in [MB, 2 * MB, 16 * MB, 256 * MB] {
        let parts: Vec<Buffer> = (0..256 * MB / piece).map(|i| gpu.upload(&noise[i * piece / 4..][..piece / 4])).collect::<Result<_>>()?;
        let save = best(gpu, || parts.iter().try_for_each(|p| p.read_f32(piece / 4).map(|_| ())))?;
        let load = best(gpu, || parts.iter().zip(noise.chunks_exact(piece / 4)).try_for_each(|(p, v)| p.write(0, v)))?;
        println!("  ordinary RAM   {:>4} MB {:>7.1} {:>7.1}   (out: into new memory each time)", piece / MB, speed(save), speed(load));
    }

    // 30 states and histories, the drafter's keys and values, the n-gram history's last rows, the raw index keys
    let mut sizes = vec![2 * MB; 30];
    sizes.extend([MB / 2; 30]);
    sizes.extend([5 * MB + MB / 4, 5 * MB + MB / 4, 16 * 32768]);
    sizes.extend([4 * 512; 10]);
    let total: usize = sizes.iter().sum();
    println!("a snapshot, {} pieces, {:.1} MB: ms to save, to load", sizes.len(), total as f64 / 1e6);
    let parts: Vec<Buffer> = sizes.iter().map(|n| gpu.upload(&noise[..n / 4])).collect::<Result<_>>()?;
    for place in places {
        let store = gpu.store(place, total)?;
        let each = |f: &dyn Fn(usize, &Buffer) -> Result<()>| {
            let mut at = 0;
            parts.iter().try_for_each(|p| {
                at += p.bytes;
                f(at - p.bytes, p)
            })
        };
        let save = best(gpu, || each(&|at, p| store.save(at, p, 0, p.bytes)))?;
        parts.iter().try_for_each(|p| p.clear())?;
        let load = best(gpu, || each(&|at, p| store.load(at, p, 0, p.bytes)))?;
        for p in &parts {
            ensure!(same(p)?, "the snapshot is wrong");
        }
        println!("  {:<14} {save:>7.2} {load:>7.2}", format!("{place:?}"));
    }
    drop(parts);

    println!("a conversation in chunks of 1024 tokens: ms to save, to load, and for the host to ask for the loading");
    const CHUNK: usize = 10 * (2 * MB + MB / 16);
    // keys, values and index of 10 layers
    let widths: Vec<usize> = [MB, MB, MB / 16].repeat(10);
    for tokens in [16384, 60000, 120000] {
        let chunks = tokens / 1024;
        let live: Vec<Buffer> = widths.iter().map(|w| gpu.alloc(w * chunks)).collect::<Result<_>>()?;
        for b in &live {
            (0..b.bytes).step_by(256 * MB).try_for_each(|at| b.write(at, &noise[..(b.bytes - at).min(256 * MB) / 4]))?;
        }
        for place in places {
            let stores: Vec<Store> = (0..chunks).map(|_| gpu.store(place, CHUNK)).collect::<Result<_>>()?;
            let each = |save: bool| {
                stores.iter().enumerate().try_for_each(|(c, store)| {
                    let mut at = 0;
                    live.iter().zip(&widths).try_for_each(|(b, w)| {
                        at += w;
                        if save { store.save(at - w, b, c * w, *w) } else { store.load(at - w, b, c * w, *w) }
                    })
                })
            };
            let save = best(gpu, || each(true))?;
            live.iter().try_for_each(|b| b.clear())?;
            let load = best(gpu, || each(false))?;
            let start = Instant::now();
            each(false)?;
            let asked = start.elapsed().as_secs_f64() * 1e3;
            gpu.sync()?;
            for b in &live {
                ensure!(same(b)?, "the conversation is wrong");
            }
            println!("  {tokens:>6} tokens, {:<5} {save:>7.1} {load:>7.1} {asked:>7.1}", format!("{place:?}"));
        }
    }

    println!("making and freeing 2 GB of stores: ms");
    for place in places {
        for piece in [CHUNK, 256 * MB, 1024 * MB] {
            let start = Instant::now();
            let stores: Vec<Store> = (0..2048 * MB / piece).map(|_| gpu.store(place, piece)).collect::<Result<_>>()?;
            let made = start.elapsed().as_secs_f64() * 1e3;
            let n = stores.len();
            let start = Instant::now();
            drop(stores);
            let freed = start.elapsed().as_secs_f64() * 1e3;
            println!("  {:<5} {n:>3} of {:>4} MB {made:>8.1} {freed:>7.1}", format!("{place:?}"), piece / MB);
        }
    }
    Ok(())
}
