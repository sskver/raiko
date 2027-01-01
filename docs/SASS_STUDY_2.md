# Volta (`sm_70`) SASS Study 2: DSpine 2 Drafter & Index Search (`choose`)

Read-only microarchitectural and launch-level study at commit `6a82353` (branch `two`), using the same method as `docs/SASS_STUDY.md` and Jia et al., *"Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking"* (arXiv:1804.06826). No kernel or engine code was modified. Inter-block barriers (`grid_barrier`, `last_block`) and `membar` are left alone.

---

## Method & Measured Baseline

- **Compilation & Disassembly:** `kernels/lib.rs` compiled via `cargo build --release` (`--target=nvptx64-nvidia-cuda -Ctarget-cpu=sm_70 -Copt-level=3 -Ccodegen-units=1 -Cpanic=abort -Cllvm-args=-unroll-threshold=100000`), assembled with CUDA 12.9 `ptxas -arch=sm_70 --maxrregcount=128 -v` (matching `Spine::new` in `src/engine/spine.rs:172` and `large` in `src/engine/mod.rs:331`), and disassembled with `nvdisasm -c -hex` (12.9.88). Control words decoded from `word1[61:41]` (`reuse[4]`, `wait[6]`, `read_barrier[3]`, `write_barrier[3]`, `yield[1]`, `stall[4]`).
- **Hardware measurements (Tesla V100-PCIE-32GB on `yelena`, 80 SMs, 1,380 MHz, 805–880 GB/s HBM2, all runs locked via `~/raiko-bench/gpu.lock`):**
  - `raiko passes -d` (`model/n8-ours`, `--mixers-file model/mixers_q6.safetensors`, `-d drafters/dspine2/model.safetensors`, `@prompt.txt`): **2.907 ms** unwatched (**3.366 ms** watched, 233 launches/copies; `least = 0.0`, all 7 drafts); **2.639 ms** unwatched (`least = 0.99`, early stop).
  - `raiko analyze -d -t 4` (`@prompt.txt` & `@n60.txt`): 4-token pass **10.18–10.23 ms** watched (378 launches), drafter **3.30–3.36 ms** watched (224 kernel launches + copies).
  - `raiko stamps -d -t 4` (`@prompt.txt`): phase timestamps for `spine_look`, `recurrent_4`, `mix_4`, `route_4`.
  - `raiko lab -k choose` (8K–992K tokens) and standalone CUDA driver microbenchmark of the exact `6a82353` cubin (`choose_score`, `choose_score_read`, `choose_best`, `choose_some`, `choose_final`, and drafter 5-layer sequential vs. batched) at **60K (15,000 blocks)**, **200K (50,000 blocks)**, and **500K (125,000 blocks)** tokens.
  - Token-to-token index-block overlap measured on real recorded `picks-long.bin` (56K, 120K), `picks-250k-first.bin` (120K, 245K), and `picks-250k-last.bin` (245K) traces on `yelena`.
- **Measured vs. Estimated:** Every timing, block/core/busy/late count, SASS `.text` size, register/spill count, barrier/branch/op count, and trace overlap percentage is **Measured**. Per-optimization gains in ms per round are **Estimated** (converted at 1,380 MHz / measured phase spans, accounting for overlap and noting 16K–60K vs. 200K–500K scaling).

---

## Part 1: The DSpine 2 Drafter (`kernels/dspine.rs`, `src/engine/spine.rs`)

### 1.1 Measured Per-Launch Profile (`raiko passes -d` & `raiko analyze -d`)

Event instrumentation in `raiko passes`/`analyze` adds ~1.95 µs/launch (~0.46 ms across 233 launches/copies; unwatched total is **2.907 ms** at 7 rows). Note that `raiko analyze -d` resumes from a cache snapshot (`notes.scored == false`), so it includes 5× `choose_score` (0.047 ms); in steady-state decode rounds (`raiko passes -d`), `notes.scored == true` and the drafter skips `choose_score`.

| Kernel / Copy (**Measured**) | Launches | `passes` ms (read / over) | µs/launch | `analyze` blocks / cores | `busy` | `late` ms | `.text` KiB | Regs (spill/stack) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `coarse_2048_7` (head 640 blk) | 1 | **0.431** (0.325 / 0.105) | 430.5 | 640 / 80 | 96% | 0.014 | **12.50** | 113 (0) |
| `coarse_2048_7` (qkv/ff/tail 480 blk) | 11 | **0.328** (0.151 / 0.177) | 29.8 | 480 / 80 | 89% | 0.050 | **12.50** | 113 (0) |
| `spine_look` (`spine_look_8`) | 5 | **0.227** (0 / 0.227) | 45.4 *(28.2 stamps)* | **64 / 64** | 71–75% | 0.017 | **55.12** *(55.00)* | **128** (**20 B spill**; `look_8`: **168 B stack**) |
| `dense_2048_7` (dyn/adapt0/ask) | 21 | **0.206** (0.027 / 0.179) | 9.8 | **32 / 32** | **28–30%** | **0.202** | **12.50** | 126 (0) |
| `coarse_6144_7` (mlp.down) | 5 | **0.168** (0.040 / 0.128) | 33.5 | **128 / 80** | 82–84% | 0.021 | **21.00** | **128** (0) |
| `coarse_4096_7` (qsa/rec out) | 8 | **0.168** (0.043 / 0.125) | 21.0 | **128 / 80** | 75–78% | 0.028 | **14.00** | **128** (0) |
| `coarse_2048_10` (rec.input) | 3 | **0.142** (0.048 / 0.094) | 47.3 | 480 / 80 | 87% | 0.014 | **17.00** | 126 (0) |
| `coarse_after_2048` (tail[1]) | 7 | **0.125** (0.075 / 0.050) | 17.8 *(6.8 early-exit)* | 480 / 80 | 70–78% | 0.020 | 4.38 | 64 (0) |
| `spine_guess` | 2 | **0.088** (0 / 0.088) | 44.0 | **6 / 6** | **7%** | **0.076** | 11.12 | **128** (0) |
| `spine_next` | 10 | **0.087** (0 / 0.087) | 8.7 | **7 / 7** | **6–7%** | **0.108** | 5.88 | 40 (0) |
| `coarse_after_4096` (tail[2]) | 7 | **0.085** (0.038 / 0.047) | 12.1 *(5.3 early-exit)* | 128 / 80 | 55–66% | 0.019 | 4.38 | 68 (0) |
| `choose_best` / `some+final` (5L) | 5 | **0.081** *(16K)*; **0.214/0.332/0.418** *(60/200/500K)* | 16.2 *(16K)* | **1 / 1** *(16K)* | **1%** | 0.050 | **36.12** *(39.62)* | 64 *(80)* |
| `spine_draw` | 7 | **0.079** (0 / 0.079) | 11.3 *(4.9 early-exit)* | **1 / 1** | **1%** | 0.052 | 7.12 | 48 (0) |
| `spine_gather` | 5 | **0.073** (0 / 0.073) | 14.5 | 112 / 80 | 67–74% | 0.018 | 10.88 | 72 (0) |
| `recurrent_7` | 3 | **0.072** (0 / 0.072) | 23.9 | **64 / 64** | 61–62% | 0.013 | **34.00** | **128** (0) |
| `dense_512_7` (adapt1/write) | 7 | **0.070** (0.009 / 0.061) | 10.0 | 128 / 80 | 50–56% | 0.020 | 8.00 | 80 (0) |
| `spine_score` | 7 | **0.068** (0 / 0.068) | 9.7 *(4.6 early-exit)* | **32 / 32** | **23–34%** | 0.043 | 5.00 | **128** (0) |
| `spine_norm_q` | 9 | **0.063** (0 / 0.063) | 7.0 | **7 / 7** | **5–6%** | 0.080 | 4.00 | 34 (0) |
| `spine_gate_q` | 12 | **0.059** (0 / 0.059) | 4.9 | 12–168 / 41 | 24–30% | 0.040 | 2.62 | 20 (0) |
| `spine_round` | 13 | **0.056** (0 / 0.056) | 4.5 | 14–56 / 40 | 9–17% | 0.042 | 0.75 | 16 (0) |
| `coarse_2048_6` (core_head) | 2 | **0.054** (0.021 / 0.032) | 26.8 | 480 / 80 | 78–79% | 0.009 | 12.12 | 106 (0) |
| `spine_conv` | 10 | **0.048** (0 / 0.048) | 4.8 | 56 / 56 | 14–25% | 0.028 | 1.12 | 22 (0) |
| `spine_norm` | 9 | **0.047** (0 / 0.047) | 5.2 | **1 / 1** | **1%** | 0.015 *(0.032 gap)* | 3.88 | 40 (0) |
| `spine_embed` | 7 | **0.047** (0 / 0.047) | 6.7 *(4.6 early-exit)* | **1 / 1** | **1%** | 0.022 | 4.88 | 40 (0) |
| `coarse_2048_1` (layer.inject) | 5 | **0.044** (0.013 / 0.031) | 8.8 | 128 / 80 | 39–62% | 0.022 | 4.25 | 64 (0) |
| `spine_mingle` | 7 | **0.036** (0 / 0.036) | 5.1 *(3.9 early-exit)* | **16 / 16** | **5–13%** | 0.015 | 1.00 | 16 (0) |
| `spine_turn` | 5 | **0.035** (0 / 0.035) | 6.9 | 126 / 80 | 39–57% | 0.013 | 4.12 | 37 (0) |
| `spine_slots` | 1 | **0.031** (0 / 0.031) | 30.9 | 48 / 48 | 48–56% | 0.004 | **32.62** | 126 (0) |
| `spine_sift` | 1 | **0.024** (0 / 0.024) | 23.6 | **7 / 7** | **7–9%** | 0.016 | **19.12** | 79 (0) |
| CPU copies / uploads / syncs (`raw` 8 KB, `rope` 1 KB, `out` 12 B, 3× `copy 8 KB`, `read 1 KB`, CPU gaps) | 15 | **0.095** *(watched)* | — | — | — | — | — | — |
| Remaining small (`dense_2048_6`, `dense_512_6`, `top`, `spine_past`, `coarse_{4096,10240,12288}_1`, `spine_tell`, `spine_seen`, `spine_write`, `spine_add`, `spine_dense_1`, `spine_context`, `spine_gate`) | 22 | **0.233** | — | — | — | — | — | — |

### 1.2 SASS Findings: Most Expensive Drafter Kernels

#### A. `spine_look` & `spine_look_8` (`kernels/dspine.rs:365-451`) — 5 launches, **0.227 ms**

`raiko stamps -d` (**Measured**, 64 blocks on 64 cores, middle / last block in µs):
- `start` 0.5 → `queries` 3.5 (**+3.0 µs**) → `keys here` 8.3 (**+4.8 µs**) → `scores` 12.2 (**+3.9 µs**) → `weights` 14.8 (**+2.6 µs**) → `values here` 18.0 (**+3.2 µs**) → `end` 26.6 / **28.2 µs** (**+8.6 µs**).
- In `raiko passes -d` (interleaved with other kernels), `spine_look` jumps from **28.2 µs → 45.4 µs (+17.2 µs/launch = +0.086 ms)** — direct evidence of **cold I-cache + cold L2** from its massive **55.12 KiB** code footprint (4.6× the 12 KiB L0 I-cache and 43% of the 128 KiB L1 I-cache!).

| Place (SASS PC / Rust) | Cause (Volta microarchitecture) | Est. gain (ms/round) | Rust fix? |
|---|---|---:|---|
| Whole kernel (`0x0000–0xdc40`, `kernels/dspine.rs:365-449`) | **55.12 KiB `.text` (3,528 insns, 1,024 static `HMMA`s):** `-unroll-threshold=100000` unrolled `while d < 16` (QK^T = 12.0 KiB), `while c < 4` (PV = 11.9 KiB), and both 8× `fetch` loops (20.1 + 8.8 KiB). Thrashing L0 I-cache continuously + 43% L1 I-cache cold miss every layer (+17.2 µs cold vs. warm `stamps`). | **0.045–0.075** | **Yes:** Keep `times(HD / 16)` in QK^T and `times(CELLS / 16)` in PV; hoist `cell()` out of `fetch` (pulls `.text` from 55 KiB to **< 10 KiB**). |
| `0x1170–0x3c10`, `0x8b40–0x9ba0` (`kernels/dspine.rs:351-383, 408`) | **16× `BSSY / @BRA / MUFU.RCP / BSYNC` + register spills:** `cell()` calls `home()` (`% ring` via `MUFU.RCP`) and `load_u32(list)` 8× in `fetch(keys)`, 16× in softmax, and 8× in `fetch(values)`. `spine_look` spills **20 B** (`5 STL`/`5 LDL.LU` at `0x1300..0x95a0`); `spine_look_8` allocates a **168 B stack frame** (`21 STL.64`/`5 LDL` at `0x0b90..0x6ba0` + 12 KiB out-of-line cold `MUFU.RCP` tail at `0xa870–0xd8c0`) and suffers 6 `LEA.HI.X` bank conflicts. | **0.025–0.040** | **Yes:** Each block covers only `64 / POOL = 16` index blocks. Have 16 threads compute `cell_base[0..16]` and `live[0..16]` **once** into 64 B of SMEM (or hoist `home()` once), eliminating all 16 `BSSY/MUFU.RCP` diamonds and all local spills. |
| `0x8070–0x9f90` (`kernels/dspine.rs:425`) | **`fetch(values)` issued after softmax (`+3.2 µs` exposed):** `values` DRAM loads (`LDG.128`) do not depend on softmax, yet `fetch(values)` starts at `stamp(5)` after softmax completes (`+2.6 µs`). | **0.012–0.016** | **Yes:** Issue `cells::load_early` for `values` right after `BAR.SYNC #2` (`0x8070`) before softmax, and `put4` into `cells` after softmax (overlapping ~375 cyc DRAM latency with softmax's 16 `MUFU.EX2`s). |
| `0x0000–0x11f0`, `0xd340–0xdb40` (`kernels/dspine.rs:385-388, 439-443`) | **Dummy `load_sums` prologue `BAR.SYNC` + 64 scalar `STS`:** Prologue writes `scores` + `BAR.SYNC` + `load_sums` just to discover WMMA lane coordinates (`mine[0..8]`), then epilogue executes 64 `LEA` + 64 scalar 4-byte `STS` (`+8.6 µs` PV+epilogue). Also `W5`/`wt(5)` `HMMA` serialization (`0xa620`) and `93,184 B` SMEM (4 non-aliased buffers: `queries`, `cells`, `scores`, `weights`) caps at 1 blk/SM on 64/80 cores (`scores` + `weights` = 25 KiB can alias dead `queries` = 33 KiB, cutting SMEM to 66 KiB; for `rows = 4` / 32 queries with `CELLS = 32`, SMEM drops to 33 KiB → 2 blks/SM). | **0.015–0.025** | **Yes:** Parameterize `store_sums` with stride `HD`/`CELLS` (eliminates prologue `BAR.SYNC`, 8 `mine` regs, and replaces 64 scalar `STS` with 32 `STS.64`), add `readonly`/`pure` to WMMA loads, and alias `scores`/`weights` over dead `queries`. |

#### B. `coarse_2048_7`, `coarse_6144_7`, `coarse_4096_7`, `coarse_2048_10`, `dense_2048_7` (`kernels/dense.rs`) — 49 launches, **1.437 ms** (reading 0.634 ms, **over 0.803 ms**)

| Place (SASS PC / Rust) | Cause (Volta microarchitecture) | Est. gain (ms/round) | Rust fix? |
|---|---|---:|---|
| `coarse_2048_7` `0x0490–0x06f0`, `coarse_4096_7` `0x15e0–0x2280`, `coarse_6144_7` `0x1cf0–0x4820`, `coarse_2048_10` `0x18d0`, `dense_2048_7` `0x10b0` (`kernels/dense.rs:146-185`) | **SMEM-offset `LOP3` register bloat sinks weight `LDG`s & explodes code > 12 KiB:** LLVM turns `x + k*width + c*512 + lane*16` into `OR` (`LOP3`), pinning **28 / 56 / 84 GPRs** permanently instead of folding into `LDS.U.128 [Rbase + imm]`. This pushes `coarse_4096_7`, `coarse_6144_7`, `coarse_2048_10`, and `dense_2048_7` to **126–128 regs**, causing `ptxas` to **sink 5/6 weight `LDG.128`s and 9/12 scale `LDG.U16`s in `coarse_6144_7`** (and 2/4 `LDG.128`s in `coarse_4096_7` & `coarse_2048_10`) into the compute loop — exposing serial DRAM round-trips — while unrolling bloats `.text` to **21.00 / 17.00 / 14.00 / 12.50 KiB** (> 12 KiB L0 I-cache) and forces **11 serialized `LDG.128 → wt(2) → STS.128`** prologue iterations in `coarse_6144_7` (`0x0160–0x02f0`). | **0.090–0.145** | **Yes:** Wrap `hidden(x + lane * 16)` (matching `NOTES.md`) so `ptxas` folds `+ k*width + c*512` into `LDS` immediates, freeing 28–84 regs; roll `while p < times(PAIRS)` with 2-stage weight prefetch in `coarse_{4096,6144}_7` (cuts `.text` from 21→~5 KiB); pipeline prologue `LDG→STS`. *(Works for `--features flash`, parameterized by `CHUNKS`.)* |
| `dense_2048_7` (21 launches, **32/80 cores**, `28%` busy, `0.202 ms` late) & `coarse_{4096,6144}_7` (**128/80 blocks**) (`src/engine/spine.rs:267`) | **Grid-to-SM mismatch (80 SMs):** All 21 `dense_2048_7` launches have `rows = 512` (`R=2`, 16 rows/blk → **32 blocks**, leaving **48 of 80 SMs idle** for 0.202 ms, only 0.027 ms reading!). Meanwhile `coarse_{4096,6144}_7` (`rows = 2048`) launch **128 blocks** with `R=1`: 48 SMs run 2 blocks (4 row-iters) while 32 SMs run 1 block (2 row-iters) — 33% tail imbalance; `coarse_2048_7` (`480` blks) at `113` regs = 2 blk/SM = 3 waves with uneven work per wave. | **0.055–0.090** | **Yes:** Add `R=1` (`64` blocks → 80% SMs) or split-K (`128`/`160` blocks) for `rows <= 512` in `dense_2048_*`; launch `160` (or `256`) balanced blocks for `coarse_{4096,6144}_7` once register pressure drops (`<= 64` regs unlocks 3–4 blk/SM where SMEM allows). |

#### C. `spine_guess`, `spine_draw`, `spine_score`, `spine_gather`, `spine_slots`, `spine_sift`, `recurrent_7`, and `whole_block` Kernels

| Kernel & Place | Measured ms (blocks/cores) | Cause (Volta microarchitecture) | Est. gain (ms/round) | Rust fix? |
|---|---:|---|---:|---|
| **`spine_guess`** (`kernels/dspine.rs:140-191`, `0x0400–0x0860`) | **0.088** (2×, 6/6 cores, 7% busy) | **80 `BAR.SYNC`s + 2× 32-deep serial `FMNMX` chains:** `PICKS=16` iterations each run a 32-step serial `FMNMX` (`0x07a0..`), `whole_block` (2 barriers + 8-branch runtime `threads()/32` loop), a *second* 32-step serial `FMNMX` for tie-breaking `id`, a *second* `whole_block`, and a 5th `BAR.SYNC`. Only 6/80 SMs active. | **0.045–0.060** | **Yes:** Track `(most, id)` together in a 5-level binary tree (depth 5 vs. 32), fold block reduction to 1 warp + 1 `BAR.SYNC` per pick (16 barriers vs. 80), and prefetch `embed` loads across `n = 0..16`. |
| **`recurrent_7`** (`kernels/recurrent.rs:300,328`, `0x2280–0x68f0`) | **0.072** (3×, 64/64 cores) *(+ model pass `recurrent_4/7`!)* | **34.00 KiB `.text`, 14 `BRA.DIV` + 77 `CALL $__cuda_sm70_shflsync_bfly`:** `if hidden(warp) < 6` and `if hidden(warp) >= FIRST` hide warp-uniformity from `ptxas`, turning every `SHFL` into a slow divergent stub call (identical to `route_4` in Study 1!). Also affects main model `recurrent_4` (`26.75 KiB`, 8 `BRA.DIV`, 30×/pass = 0.51 ms!). | **0.015–0.025** *(drafter)* + **0.040–0.070** *(model 4-tok pass!)* | **Yes:** Remove `hidden()` around uniform `warp < 6` and `warp >= FIRST` checks (no `barrier()` inside either `if`; verify with `barriers.rs` + `--features flash` where `FIRST` depends on `N`). |
| **`whole_block` in `spine_next` / `spine_norm_q` / `spine_norm` / `spine_turn` / `spine_write` / `spine_embed`** (`kernels/dspine.rs:14-27`) | **0.352** combined (42 launches, 1–7 cores) | **Runtime `threads()/32` reduction bloat + redundant 1st `BAR.SYNC`:** `while i < threads() / 32` emits an 8-branch 64-bit unrolled reduction loop (+2.3 KiB, `FADD st=11`, `ISETP.EX st=12`) in every caller, plus an unnecessary entry `BAR.SYNC` before `LDG`s (`spine_norm_q` `0x0060`) when SMEM has not been written yet. | **0.020–0.035** | **Yes:** Pass `const WARPS: usize` to `whole_block`, use 5-shuffle warp-0 reduction for `WARPS == 32` (replacing 31 serial `LDS+FADD`), and drop the first `barrier()` on first SMEM use. |
| **`spine_draw`** (`kernels/dspine.rs:824-882`, `0x04d0–0x1bf0`) | **0.079** (7×, 1/1 core, 1% busy) | **All 8 warps saturate SFU on 1-warp work:** After `BAR.SYNC #2` (`0x04d0`), all 256 threads execute 20 `MUFU.EX2` + 20 `top_p` + 20 `draw` serial loop iterations, even though only threads `0..19` store anything. | **0.025–0.035** | **Yes:** Early-exit `if warp > 0 { return; }` after `BAR.SYNC #2`; have lanes `0..19` compute `exp(...)` in parallel (1 `MUFU.EX2` vs. 20) and `lanes_below` prefix sum for `all`/`top_p` (5 `SHFL`s vs. 40 serial steps). |
| **`spine_score`** (`kernels/dspine.rs:766-795`, `0x03f0–0x0da0`) | **0.068** (7×, 32/32 cores, 128 regs) | **64× `I2F.S8 (st=8)` XU saturation + 8× redundant global `x+more` loads:** Every warp re-reads `x` and `more` from global memory and unpacks int8 weights to f32 via 64 XU-bound `I2F.S8` ops. | **0.020–0.035** | **Yes:** Load/add `x + more` once per block into 8 KiB SMEM (exact f32, cuts `FADD`/loads 8×); or quantize `x + more` to int8 and use `dp4a` like `judge` (needs `raiko walk` check for rounding). |
| **`spine_gather`** (`kernels/dspine.rs:467-513`, `0x1520–0x22e0`) | **0.073** (5×, 112/80 cores, 10.88 KiB) | **64-bit `shares` loop unrolled into 29 `MUFU.EX2` + `st=12` stalls:** `shares as usize` emits 8×/4×/2×/1× epilogues (`ISETP.EX st=12`, `FSETP.GT st=12 → @P MUFU.EX2`). | **0.012–0.020** | **Yes:** Use `u32` counter + `times(shares as usize)` (shrinks code 10.9 → ~3 KiB) and branchless `if all > 0.0` masking. |
| **`spine_slots`** (`kernels/dspine.rs:101-112`, `0x0110–0x8100`) | **0.031** (1×, 48/48 cores, **32.62 KiB**, 126 regs) | **512× fully unrolled loop (2.7× L0 I-cache):** Zero loops; 512× `LDG.U16` (2 B/lane = half cache line) + 512× `LDG.E` of uniform `low`. Always runs all 6 rows even when `rows = 4` or `5`. | **0.012–0.018** | **Yes:** Roll with `times(512)` (unroll by 4–8, shrinks 32.6 → ~1.5 KiB), cache `low[0..512]` in 2 KiB SMEM, vectorize `up` loads (`u32` pairs), and launch `(rows - 1) * 8` blocks. |
| **`spine_sift`** (`kernels/dspine.rs:519-578`) | **0.024** (1×, 7/7 cores, **19.12 KiB**, 79 regs, 13 bank conflicts) | **1.6× L0 I-cache + 36 barriers:** 18 binary-search rounds × `whole_block` (each emitting the 8-branch runtime loop) + 32 unrolled `STG`s with 13 `LEA.HI.X` bank conflicts. | **0.006–0.010** | **Yes:** `const WARPS = 8` in `whole_block`, roll `2 * EACH` emission loop, and use `vote.ballot + popc` for `own` count. |

### 1.3 Beyond Single Kernels: Redundant Work, Merges, Copies & Whole-Round Risks

1. **Drafter `best_blocks` Pigeonhole Theorem (`src/engine/spine.rs:341-348`, `src/engine/mod.rs:885-900`) — HUGE at long contexts:**
   - Every normal decode round (`notes.scored == true`), `Spine::look` calls `e.best_blocks(i, before, FAR=384, ...)` 5 times sequentially, scanning all `before = (len - 512) / 4 = len / 4 - 128` blocks via `choose_best` (16K: **0.081 ms**) or `choose_some + choose_final` (**0.214 ms** at 60K, **0.332 ms** at 200K, **0.418 ms** at 500K!).
   - **Exact mathematical theorem (verified on all 5 real `picks*.bin` traces):** The model's `choose_best` ALREADY computed the exact top-512 set $M$ of $[0, \text{len}/4)$ for the exact same last-kept token and exact same scores. Since $[\text{before}, \text{len}/4)$ contains **exactly 128** blocks (`512 / POOL = 128`), at most 128 blocks of $M$ can fall in $[\text{before}, \text{len}/4)$ (measured in real traces: **37.2–85.7** blocks!). Therefore $|M \cap [0, \text{before})| \ge 512 - 128 = 384 = \text{FAR}$, and because $M$ is the exact top-512 under `(score DESC, block_id ASC)`, the top 384 blocks of $M \cap [0, \text{before})$ are **bit-for-bit identical (including ties)** to scanning all `before` blocks!
   - Saving `(block_id, score)` for the model's 512 picks on the 5 `READS` layers takes only `5 × 16 × 512 × 8 = 320 KB` (vs. 40+ MB for `notes.scores`!) and lets `Spine::look` select 384 of $\le 512$ in **one 5-block launch (~6–8 µs, O(1) independent of context length)**! *(Guard with `e.keep >= FAR + NEAR / POOL` so `raiko test`'s `e.keep = 3` falls back cleanly.)*
   - **Expected gain (Estimated):** **~0.070 ms** (16K), **~0.205 ms** (60K), **~0.325 ms** (200K), **~0.410 ms** (500K). *(Even without Pigeonhole, batching the 5 layers into 1 launch was **measured** to save **0.158 / 0.251 / 0.319 ms** at 60K / 200K / 500K.)*

2. **Layer 2 `recurrent` (`goes_on == false`) is 50% all-zeros + no-op state update (`src/model/dspine.rs:23`, `src/engine/spine.rs:236-256, 530-544`):**
   - `RECURRENT[2] = Some((0, false))` pads `kv` (`6,144 × 2,048` = 3.15 MB in 4-bit = **50% of `r.input`**), `conv_kv`, and `gates` (`64 × 2,048`) with **zeros**, then launches full 12,288-row `coarse_2048_10` (47.3 µs), `spine_past` on 3×8192, and `recurrent_7` (23.9 µs) which multiplies `s` by `keep = 1.0`, adds `delta = 0`, and writes useless logs for 7 rows even though `s` never changes!
   - Replacing Layer 2's `r.input` with `6,144` rows (`q` + `z` only) + a read-only `s @ q` kernel (or sharing `load_state(STATES[0])` between Layers 2 & 3!) saves **~0.035–0.050 ms/round**.

3. **Zero-padded narrow matrices (`src/engine/spine.rs:197, 211`):**
   - `adapt[0]` (`256 → 512` rows, 5×) and `adapt[1]` (`256 → 512` cols, 5×) waste **50%** of their compute/reads on zeros; `bridge.read` (`768 → 1024`, 2×) and `bridge.read_up` (`384 → 512`, 2×) waste **25%**. Using `dense_256_7` (already in `kernels/dense.rs`'s pattern for `1..4`) for `adapt[1]` and exact row counts for `adapt[0]`/`bridge.read` saves **~0.045–0.065 ms/round**.

4. **Safe launch merges & copy/round-invariant eliminations (0.095 ms copies/CPU + tiny 1-block launches):**
   - **Round-invariant `Spine::send` (`src/engine/spine.rs:283-299`):** Every round recomputes `speeds = 1e7^(-2i/64)` and 224 `f64` `sin_cos()` values + 3 synchronous `cuMemcpyHtoD_v2` calls (`raw` 8 KB = 22.4 µs, `rope` 1 KB = 7.2 µs, `out` 12 B = 6.8 µs, + 32 µs CPU gaps = **~0.068 ms** watched). `Engine::rope` **already holds the exact `rope` table in VRAM** (`e.rope.ptr + place * NROT * 4` → 0 CPU math, 0 upload!). `out[0..3]` can be written by `spine_seen` via scalar args (0 upload!). `raw` (8 KB) can use a single pinned async `Store::load` or GPU lookup from `self.embed` (if Q8 anchor rounding passes `raiko walk`).
   - **3× `copy 8 KB` (`0.014 ms`):** `h[0] = raw` (in `start`) + 2× `y3[0] = raw` (in `bridge`) can be folded into `spine_add` / `spine_guess`.
   - **9× 1-block `spine_norm` (`0.047 ms`, 1/80 cores, 0.032 ms launch gaps):** Batch `aux_fusion.norms.{0..4}` into 1 launch of 5 blocks (using `spine_norm`'s existing `step` arg!) and `mtp_slot0` + `slot_init` norms into 1–2 launches → saves 7 launches (**~0.030 ms**).
   - **Bridge merges:** Concat `ask[1]` (`pfx_k`, 32 blks) + `ask[2]` (`pfx_v`, 32 blks) — identical input `t` — into 1 launch of 64 blocks (saves 2 launches + halves `t` loads + 2× SM utilization); fuse `spine_write` (7 blks) + `spine_norm_q` (7 blks) on the same `h` buffer (saves 2 launches + 1 round-trip of `h`); batch the 2 independent `spine_norm_q` (`y3`, `h`) into 14 blocks (saves 2 launches).
   - **5× `layer.inject` (`coarse_2048_1`, 0.044 ms, 39% busy):** Batch into 1 launch of 160 blocks (saves 4 launches + balances 80 SMs).
   - **Unused rows when `self.rows < 7` (`4` or `5`):** `spine_turn` (`src/engine/spine.rs:511`, always `7 × 18 = 126` blocks) and `spine_slots` (`6 × 8 = 48` blocks) still compute discarded rows 4..6! Launching `rows * 18` and `(rows - 1) * 8` saves ~0.015 ms on 4/5-row rounds.

5. **Whole-round caveat — why fewer launches once slowed the round (`LAB.md`, commit `5e40a94`):**
   - Merging the 42 tail launches into 1 persistent 64-block `spine_tail` kernel with grid barriers (`5e40a94`) **regressed** drafts `3.01 → 3.05 ms` because `coarse_after_2048` needs 480 blocks (6 blks/SM) to hide DRAM latency, whereas a grid-barrier kernel is capped at ≤ 80 blocks (1 blk/SM), adds cross-SM barriers per step, and exceeds the 12 KiB L0 I-cache.
   - Overlapping `choose` on a 2nd CUDA stream (`e0e8733` / `LAB.md`) **regressed** passes `11.82 → 12.69 ms` (+0.87 ms) due to stream-event sync bubbles and L2/SM contention.
   - Changing drafter launch counts/SMEM/L2 footprint can also perturb L2 residency and CPU launch-ahead into the subsequent `e.forward()`. Therefore: **avoid persistent grid-barrier merges or extra CUDA streams, keep merges strictly to under-occupied (`<= 32`-block) or identical-input launches, and always validate on whole-round `raiko work` / `raiko rows`!**

---

## Part 2: The Index Search (`kernels/choose.rs`)

### 2.1 Measured Timings at 60K, 200K, and 500K Tokens

Measured on `yelena` (V100, `6a82353` cubin, median of 25 runs; `choose_best`/`some`/`final` cross-checked against `raiko lab -k choose` at 65K/212K/504K):

| Context (blocks) | `T` | `choose_score` (µs/L) | `choose_score_read` TC (µs/L) | `choose_best` 1-blk (µs/L) | `choose_some` (µs/L) | `choose_final` (µs/L) | `some+final` (µs/L) | Model 10L total (ms/pass) | Drafter 5L seq / batched (µs/rd) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **60K** (15,000; `parts=4`) | 1 | 30.7 | 34.8 | 97.3 | 42.0 | 29.7 | 58.4 | 0.891 | **214.0** / 56.3 *(+105.5 if unscored)* |
| **60K** (15,000; `parts=4`) | 4 | **33.8** | 34.8 | 97.3 | 42.1 | **28.7** | 58.4 | **0.922** *(~0.77 w/ beside)* | — |
| **60K** (15,000; `parts=4`) | 8 | **40.9** | **33.8** | 96.3 | 43.0 | **29.7** | 57.3 | **0.982** | — |
| **200K** (50,000; `parts=8`) | 1 | 49.2 | 53.2 | 276.5 | 58.4 | 38.9 | 82.9 | 1.321 | **331.8** / 80.9 *(+171.0 if unscored)* |
| **200K** (50,000; `parts=8`) | 4 | **57.3** | **54.3** | 279.6 | 58.4 | **39.9** | 83.9 | **1.412** *(~1.27 w/ beside)* | — |
| **200K** (50,000; `parts=8`) | 8 | **78.8** | **55.3** | 280.5 | 58.3 | **38.9** | 85.0 | **1.638** | — |
| **500K** (125,000; `parts=16`) | 1 | 84.0 | 91.1 | 660.5 | 63.5 | 60.4 | 107.5 | 1.915 | **417.8** / 99.3 *(+355.3 if unscored)* |
| **500K** (125,000; `parts=16`) | 4 | **104.4** | **92.2** | 662.5 | 64.5 | **59.4** | 107.5 | **2.119** *(~2.01 w/ beside)* | — |
| **500K** (125,000; `parts=16`) | 8 | **162.8** | **94.2** | 662.5 | **93.2** | **60.4** | 138.2 | **3.011** | — |

*(Note: In a short model pass, `choose_some` runs inside `choose_six`/`choose_dense` alongside 480-block `six_2048` (~28 µs/layer on attention's 10,240 rows). At 60K/200K/500K, `choose_some` takes 42 / 58 / 65–93 µs — already 1.5×–3.3× longer than `six_2048`, so only ~28 µs of `choose_some` is hidden, while `choose_final` (29 / 40 / 60 µs × 10 = **0.29 / 0.40 / 0.60 ms/pass**) is 100% unhidden!)*

### 2.2 SASS Findings: `choose_best` / `choose_some` / `choose_final` & `choose_score`

#### A. `choose_best` (36.12 KiB), `choose_some` (39.62 KiB), `choose_final` (36.62 KiB), `choose_six_4` (49.38 KiB)

| Place (SASS PC / Rust) | Cause (Volta microarchitecture) | Est. gain (ms/round: 60K / 200K / 500K, `T=4`) | Rust fix? |
|---|---|---:|---|
| `choose_best` `0x41a0–0x9020` (`kernels/choose.rs:234-262`) | **Emission loop catastrophe — `ptxas` sank `LDG`s `v[2..7]` past `BAR.SYNC`s + 16 barriers/chunk + float `lanes_below` on booleans:** `lanes_below(if is_better {1.0} else {0.0})` emits **528 `FADD` + 252 `FSEL` + 100 `SHFL`**, unrolled 8× (**19.6 KiB** just for emission!) with **2 `BAR.SYNC`s per element = 16 barriers per 2,048 blocks**, causing `ptxas` to sink 6 of 8 `LDG`s (`0x4bd0..0x8580`) right before `BAR.SYNC`s (destroying `AHEAD=8` MLP!). | **0.14 / 0.24 / 0.36** *(standalone, without LB pruning)* | **Yes:** Replace `lanes_below` on 1-bit booleans with `vote.ballot.sync.b32` + `popc` (`%lanemask_lt`: 4 insns vs. ~140, 0 `SHFL`/`FADD`/`FSEL`); accumulate all 8 items per thread before **1** block `BAR.SYNC` (16× fewer barriers!). *(Flash-safe.)* |
| Whole `best()` (`0x0000–0x9030`, `kernels/choose.rs:175-263`) | **36–40 KiB code (3× L0 I-cache; 49–54 KiB in `choose_six`/`choose_dense`) + 32 `BSSY/ATOMS.ADD/BSYNC` + 64-bit `usize` index math + scalar `LDG.32`:** `while shift > 0` unrolled 4× (`36 BAR.SYNC`s); every `count_if` emits divergent `BSSY / @!P BRA / ATOMS.ADD / BSYNC` (`0x3640–0x3bc0`, even in Pass 1 where 100% of full-chunk lanes match, and Passes 2–4 where 99.6% are false!); `usize` adds 11 insns/load (`0x01b0–0x0400`) and scalar `LDG` misses 4× coalescing of `LDG.128`. | **0.10 / 0.16 / 0.24** *(standalone, compounds with above)* | **Yes:** Roll `while shift > 0` with `times(4)` (36→**~4.5 KiB** < 12 KiB L0 I-cache, shrinks `choose_six_4` 49→15 KiB!); use `u32` indices + `load4` (`LDG.128`); in Pass 1 use unconditional `red.shared.add` on full chunks; in Passes 2–4 guard with `ballot(same) != 0`. *(Flash-safe.)* |

#### B. `choose_score` (`kernels/choose.rs:15-78`) — 14.38 KiB, 106 regs

| Place (SASS PC / Rust) | Cause (Volta microarchitecture) | Est. gain (ms/round: 60K / 200K / 500K) | Rust fix? |
|---|---|---:|---|
| `src/engine/mod.rs:1049`, `kernels/choose.rs:15-78` | **`parts` capped at `80` (1 blk/SM!) + FP32 compute-bound at `T=4..8` + 7/8 dead warps at `T=1`:** For `T <= 8`, `grid = 1 × 80 = 80` blocks (**1 blk/SM** = 0.25 warps/SMSP at `T=1`, 1 warp/SMSP at `T=4`!), even though `choose_score`'s 32.5 KiB SMEM and 106 regs fit **2 blks/SM** (`parts = 160`). At 500K (`pooled` = 32 MB → 39.8 µs HBM floor), `choose_score` takes **84 / 104 / 163 µs** (`T=1/4/8`, 2.1×–4.1× HBM floor!), while Tensor Core `choose_score_read` (`10.38 KiB`, 160 blks) was **measured** at **92.2 / 94.2 µs** (`T=4/8`, saving **0.12 / 0.69 ms/pass** at 500K!). Also `LDG.64` (`load2`) does 2× loads vs. `LDG.128` (`load4`), and `14.38 KiB` exceeds the 12 KiB L0 I-cache. | **0.04–0.08** (60K) / **0.10–0.24** (200K) / **0.25–0.75** (500K) | **Yes:** Raise `parts` cap `80 → 160` (`2 blks/SM`), use `load4` (`LDG.128`), roll `d` by 2 to fit `< 12 KiB` (exact f32); for `T=1`, split blocks across all 8 warps with 0 barriers; for `T >= 4`, use a compact Tensor Core `HMMA` scorer (like `choose_score_read`, if f16 rounding matches `raiko test`). *(Flash-safe: `IXH=4, IXD=128` unchanged.)* |

### 2.3 Verdict on the Lower-Bound Early-Pruning Idea (Exactness, Ties & Real Data)

**Question:** *"The best 512 blocks hardly change between tokens. Can the last list give a lower bound that rules most blocks out early, with exactly the same result, also for ties?"*

#### 1. Real Token-to-Token Overlap (**Measured** on `picks-long.bin`, `picks-250k-first.bin`, `picks-250k-last.bin`)

| Trace (context, blocks) | 1-tok overlap (mean / p10 across 5 layers) | 4-tok overlap (mean) | 8-tok overlap (mean) | Union of last 2 toks | Union of last 4 toks | Model picks in last 128 blks |
|---|---:|---:|---:|---:|---:|---:|
| `picks-long` (56K, 14,000) | 39.5–47.2% (p10: 16.6–25.2%) | 32.3–39.3% | 29.9–37.3% | 52.8–61.1% | 65.1–72.2% | 40.7–56.2 |
| `picks-long` (120K, 30,000) | 57.8–65.5% (p10: 34.4–50.0%) | 41.3–47.6% | 35.1–42.2% | 67.2–71.2% | 75.2–79.0% | 42.9–51.4 |
| `picks-250k-first` (120K, 30,000) | 55.4–61.8% (p10: 39.3–42.6%) | 34.4–52.4% | 28.3–46.7% | 63.2–72.7% | 68.7–80.7% | 52.7–68.6 |
| `picks-250k-first` (245K, 61,250) | 43.3–61.2% (p10: 12.9–45.3%) | 33.2–44.9% | 28.7–38.8% | 54.4–67.9% | 65.6–74.5% | 46.3–85.7 |
| `picks-250k-last` (245K, 61,250) | 35.5–42.7% (p10: **6.8–11.9%**) | 25.4–32.2% | 22.8–28.6% | 46.2–53.2% | 55.8–63.5% | 37.2–52.9 |

#### 2. Findings & Exactness Proof (Including Ties)

- **Why naive `min_{b in prev_512} S[b]` is fragile:** Real 1-token overlap is only **36–65%** (and **25–52%** across a 4-token speculative pass!). Thus 180–330 blocks from `prev_512` fall out of the new top-512; if even *one* evicted block drops to score `0.0` (common under ReLU), `min_{b in prev_512} S[b] = 0.0` rules out almost nothing.
- **Robust 1,024-block seed makes the lower bound tight:** Form a seed set $P \subseteq [0, B)$ of $M = 1,024$ **distinct** block indices — e.g., `prev_512` $\cup$ the `128` most recent blocks (which always contain 37–86 top-512 hits) $\cup$ up to `384` non-overlapping blocks from `prev_2` (or strided). Evaluate $S[b]$ on $P$ (only 1,024 floats = 4 KB, ~2 µs) and find the **512th best** element $(lb, b_{\text{cut}})$ of $P$ under the exact tie-breaking total order `(score DESC, block_id ASC)`. Up to 512 seed blocks can drop to zero without degrading $lb$, keeping $lb$ tightly near the true 512th score and ruling out **~95–99%** of all blocks at 60K–500K.
- **100% Exactness Proof (including ties, even at `0.0`):** Because $P$ contains 512 distinct blocks in $[0, B)$ that all satisfy $(S[p], -p) \ge (lb, -b_{\text{cut}})$, any block $b \in [0, B)$ with
  $$S[b] < lb \quad \text{or} \quad (S[b] == lb \;\land\; b > b_{\text{cut}})$$
  is **strictly worse** than at least 512 distinct blocks in $[0, B)$ under the exact `(score DESC, block_id ASC)` order, and therefore can **never** belong to the exact top-512 — even when thousands of blocks tie at `lb` (including `0.0`). Keeping all blocks with $(S[b], -b) \ge (lb, -b_{\text{cut}})$ is guaranteed to be a superset of the exact top-512. If the survivor count ever exceeds the compact buffer capacity (e.g., on a sudden topic shift), fall back to the exact radix path — zero possibility of error.
- **Where it helps (and where it does NOT):**
  - **Does NOT prune `pooled` HBM reads in `choose_score`:** Because `pooled` keys are RMS-normed and RoPE-rotated (`kernels/attention.rs:88`), Cauchy-Schwarz (`||q_h|| ||k_b||`) and delta-query triangle bounds (`S_{t-1}[b] + ||q_t - q_{t-1}|| ||k_b||`) are too loose to skip loading `k_b`, and `ReLU(q_h · k_b) >= 0` is monotonically increasing across heads so partial head sums cannot prune early.
  - **DOES crush `choose_best` / `choose_some` + `choose_final`:** Instead of reading `scores` 5× across `choose_some` (42 / 58 / 65–93 µs/L) + `choose_final` (29 / 40 / 60 µs/L), **either**:
    1. **Best (fused into `choose_score`):** Score the 1,024-block seed first (~4 µs), then inside `choose_score` emit **only** survivors `(S[b], -b) >= (lb, -b_cut)` via warp-aggregated `ballot + atomicAdd` into a compact L2-resident buffer (skipping 95–99% of global `scores` writes and **deleting `choose_some` completely**!), followed by one fast rolled `choose_final` over the ~1,000–3,000 survivors (~8–12 µs/L, **independent of context length**!). *(Combined with the Pigeonhole Theorem, the drafter no longer needs `notes.scores`!)*
    2. **Drop-in (after `choose_score`):** Keep `choose_score` unchanged and replace `choose_some` with a 1-pass `LDG.128` threshold filter (~2–6 µs/L) + rolled `choose_final` on survivors (~8–12 µs/L).
  - **Expected gain for `choose_some + choose_final` (Estimated, 10 attention layers, `T=4`, accounting for `choose_beside` hiding ~28 µs of `choose_some`):**
    - **60K:** ~43 → ~10–14 µs/L (**0.29–0.33 ms/round**)
    - **200K:** ~70 → ~12–16 µs/L (**0.54–0.58 ms/round**)
    - **500K:** ~97–125 → ~15–20 µs/L (**0.80–1.05 ms/round**)

---

## Ranked Summary by Expected Gain (ms per Round)

Ranked by midpoint **estimated** gain in **ms per 4-token round** (`1` drafter call + `1` 4-token model pass; ~13–14 ms at 16K–60K, growing to ~16–18 ms at 500K). For context-dependent index-search items, gains are shown at **60K / 200K / 500K** tokens (ranked using **60K** as the baseline round, with 500K noted in bold where it dominates). Inter-block barriers and `membar` are excluded. Items marked **Flash-safe** preserve parameterization in `kernels/shape.rs` so `cargo check --features flash` passes.

| Rank | Place (Kernel / File) | Cause | Est. gain (ms/round) | Rust fix? |
|---:|---|---|---:|---|
| 1 | **`choose_some` + `choose_final` (+ fused `choose_score` filter)** (`kernels/choose.rs`, `src/engine/mod.rs`) | **5-pass radix scan over all `B` scores + 36–40 KiB code + 16 barriers/chunk + sunk `LDG`s + float `lanes_below`:** Replace with 1,024-block seed exact `(lb, b_cut)` filter (ruling out 95–99% of blocks, exact for ties) + rolled `vote.ballot`/`popc` `choose_final` (`~4.5 KiB`). | **60K: 0.29–0.33** *(200K: 0.54–0.58; **500K: 0.80–1.05**)* | **Yes** *(Flash-safe)* |
| 2 | **Drafter `best_blocks`** (`src/engine/spine.rs:341`, `src/engine/mod.rs:885`) | **5 sequential `choose` scans over all `before` blocks:** By the Pigeonhole Theorem (`before = len/4 - 128`), the drafter's exact top-384 is 100% contained in the model's already-selected top-512. Filter 512 saved `(id, score)` pairs on 5 blocks (~6 µs, O(1)) instead of scanning 15K–125K blocks. | **60K: 0.20–0.21** *(16K: 0.07; 200K: 0.32; **500K: 0.41**)* | **Yes** *(Flash-safe)* |
| 3 | **`choose_score`** (`kernels/choose.rs:15-78`, `src/engine/mod.rs:1049`) | **1 blk/SM (`parts=80`), 14.38 KiB code, `LDG.64`, FP32 compute-bound at `T=4..8`, 7/8 dead warps at `T=1`:** Raise `parts` to `160` (2 blks/SM), `load4`, roll `< 12 KiB`; or Tensor Core `HMMA` scorer for `T >= 4` (measured `-0.69 ms` at 500K `T=8`). | **60K: 0.04–0.08** *(200K: 0.10–0.24; **500K: 0.25–0.75**)* | **Yes** *(Flash-safe)* |
| 4 | **`coarse_{2048,4096,6144}_7`, `coarse_2048_10`, `dense_2048_7`** (`kernels/dense.rs:124-185`) | **SMEM-offset `LOP3` bloat pins 28–84 regs → `ptxas` sinks 5/6 `LDG.128`s in `coarse_6144_7` & 2/4 in `coarse_4096_7` + 14–21 KiB code + serialized prologue `LDG→STS`:** `hidden()` on SMEM base frees 28–84 regs, un-sinks all weights, rolls `PAIRS` loop `< 12 KiB`, pipelines prologue. | **0.090–0.145** | **Yes** *(Flash-safe)* |
| 5 | **`spine_look` / `spine_look_8`** (`kernels/dspine.rs:351-451`) | **55.12 KiB `.text` (4.6× L0 I-cache, +17.2 µs cold penalty), 16× `BSSY/MUFU.RCP`, 20 B spills (`look_8`: 168 B stack), late `fetch(values)` (+3.2 µs), dummy prologue `BAR.SYNC` + 64 scalar `STS`:** Roll `d`/`c` loops `< 10 KiB`, precompute 16 `cell()` bases once, overlap `values` loads with softmax, use `store_sums`. | **0.095–0.155** | **Yes** *(non-flash)* |
| 6 | **`dense_2048_7` (21×) & `coarse_{4096,6144}_7` (13×) grids** (`src/engine/spine.rs:267`, `kernels/dense.rs`) | **Grid-to-80-SM mismatch:** 21 `dense_2048_7` launches run on **32/80 cores** (28% busy, 0.202 ms late); 13 `coarse_{4096,6144}_7` launches use **128 blocks** (48 SMs do 2× the work of 32 SMs). Add `R=1` (64 blk) / split-K for narrow matrices and 160-block balanced grids. | **0.055–0.090** | **Yes** *(Flash-safe)* |
| 7 | **`recurrent_7` & `recurrent_4`** (`kernels/recurrent.rs:300,328`) | **34.0 / 26.8 KiB `.text`, 14 / 8 `BRA.DIV` + 77 `CALL shflsync_bfly`:** `hidden(warp)` before `SHFL` inside uniform `warp < 6` and `warp >= FIRST` branches. *(Helps both drafter 3× and model pass 30×!)* | **0.055–0.095** *(0.015–0.025 drafter + 0.040–0.070 model)* | **Yes** *(Flash-safe)* |
| 8 | **`adapt[0..1]` & `bridge.read/read_up` zero padding** (`src/engine/spine.rs:197,211`) | **50% wasted zero rows/cols on `adapt` (10×) & 25% on `bridge.read` (4×):** Use `dense_256_7` for `adapt[1]` and exact row counts (`256`, `768`). | **0.045–0.065** | **Yes** *(non-flash)* |
| 9 | **`spine_guess`** (`kernels/dspine.rs:140-191`) | **80 `BAR.SYNC`s + 2× 32-deep serial `FMNMX` chains on 6/80 cores (0.088 ms):** Single-pass depth-5 binary tree for `(most, id)`, 1 `BAR.SYNC`/pick (16 vs. 80), prefetch `embed`. | **0.045–0.060** | **Yes** *(non-flash)* |
| 10 | **Layer 2 `recurrent` (`goes_on == false`)** (`src/engine/spine.rs:236-256, 530-544`) | **50% zero rows in `r.input` (3.15 MB zeros) + no-op state update on `STATES[0]`:** Split into 6,144-row `q+z` matvec + read-only `s @ q` (or share `load_state` with Layer 3). | **0.035–0.050** | **Yes** *(non-flash)* |
| 11 | **`Spine::send` copies & round-invariant work** (`src/engine/spine.rs:283-299`) | **Recomputed `rope` (224 `sin_cos` + 1 KB upload), 12 B `out` upload, 8 KB `raw` sync upload, 3× 8 KB DtoD copies (~0.095 ms watched):** Reuse `Engine::rope` directly in VRAM, pass `anchor` scalar to `spine_seen`, fold 3× `raw` DtoD copies into `spine_add`/`spine_guess`, async-load `raw` (or GPU embed lookup). | **0.035–0.055** | **Yes** *(non-flash)* |
| 12 | **Safe tiny-launch merges (`spine_norm`, `ask_kv`, `write+norm_q`, `inject`)** (`src/engine/spine.rs`, `kernels/dspine.rs`) | **20+ under-occupied (1–32 blk) launches with 0.03–0.05 ms pure gaps:** Batch 5+4 `spine_norm` (saves 7 launches), concat `ask[1]+ask[2]` (saves 2 launches, 32→64 cores), fuse `spine_write+spine_norm_q` (saves 2 launches + `h` round-trip), batch `y3`/`h` `spine_norm_q` (2 launches), batch 5× `layer.inject` (4 launches). *(Verify whole round!)* | **0.035–0.055** | **Yes** *(non-flash)* |
| 13 | **`spine_draw`** (`kernels/dspine.rs:824-882`) | **All 8 warps run 20 serial `MUFU.EX2` + 40 serial `top_p`/`draw` steps on 1 SM:** Early-exit warps `1..7` after `BAR.SYNC #2`; parallelize 20 `exp` across lanes `0..19` + `lanes_below` prefix sum. | **0.025–0.035** | **Yes** *(non-flash)* |
| 14 | **`spine_score`** (`kernels/dspine.rs:766-795`) | **64× `I2F.S8 (st=8)` XU saturation + 8× redundant global `x+more` loads (128 regs, 32/80 cores):** Stage `x+more` once in 8 KiB SMEM (exact f32) or use `dp4a` like `judge`. | **0.020–0.035** | **Yes** *(non-flash)* |
| 15 | **`whole_block` runtime loop in 6 drafter kernels** (`kernels/dspine.rs:14-27`) | **8-branch 64-bit runtime `threads()/32` reduction (+2.3 KiB) + needless entry `BAR.SYNC`:** Specialize `const WARPS`, warp-0 shuffle for 32 warps, drop entry barrier on first SMEM use. | **0.020–0.035** | **Yes** *(non-flash)* |
| 16 | **`spine_gather` & `spine_slots` & `spine_sift` & unused `rows < 7`** (`kernels/dspine.rs`, `src/engine/spine.rs:511`) | **`spine_gather`** 64-bit `shares` 29-`MUFU` unroll (10.9 KiB); **`spine_slots`** 512× unroll (32.6 KiB, 126 regs); **`spine_sift`** 19.1 KiB + 13 bank conflicts; **`spine_turn`/`spine_slots`** computing discarded rows when `rows = 4` or `5`. | **0.035–0.055** | **Yes** *(non-flash)* |

### Net Expected Round Totals (Estimated, accounting for overlap)

- **DSpine 2 drafter** (measured baseline **2.91 ms** unwatched at 16K, **~3.04 / 3.16 / 3.25 ms** at 60K / 200K / 500K):
  - Core drafter kernels + launches + copies (#4–#16, excluding model `recurrent`): **~0.42–0.65 ms net** saved (bringing 7-row drafts from **2.91 ms → ~2.25–2.50 ms**).
  - Drafter `best_blocks` Pigeonhole Theorem (#2): **+0.07 ms (16K) / +0.20 ms (60K) / +0.32 ms (200K) / +0.41 ms (500K)**.
- **Index search in model pass** (`choose_score` + `choose_some`/`choose_final`, #1 + #3) + model `recurrent` (#7):
  - **60K:** **~0.37–0.48 ms net** saved per 4-token round.
  - **200K:** **~0.68–0.89 ms net** saved per 4-token round.
  - **500K:** **~1.09–1.85 ms net** saved per 4-token round (largest single win at long context!).
- **Combined whole-round net savings (Estimated, all Rust-fixable, `--features flash` preserved, inter-block barriers & `membar` untouched):**
  - **At 60K tokens:** **~0.95–1.30 ms** per ~14 ms round (**~7–9%**).
  - **At 200K tokens:** **~1.35–1.80 ms** per ~15 ms round (**~9–12%**).
  - **At 500K tokens:** **~1.90–2.85 ms** per ~17 ms round (**~11–17%**).
