# Volta (`sm_70`) SASS Study: `mix_4`, `route_4`, `attention_attend_8`

Read-only microarchitectural study of the three short-pass (4-token) kernels at commit `39ae30e` (`origin/master`), using Jia et al., *"Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking"* (arXiv:1804.06826).

---

## Method & Measured Baseline

- **Compilation:** `kernels/lib.rs` compiled to PTX with the exact `rustc` flags from `build.rs` (`--target=nvptx64-nvidia-cuda -Ctarget-cpu=sm_70 -Copt-level=3 -Ccodegen-units=1 -Cpanic=abort -Cllvm-args=-unroll-threshold=100000`), then assembled with CUDA 12.9 `ptxas -arch=sm_70 -v` (`ptxas 13.5` dropped `sm_70`) using the engine's exact `--maxrregcount` values from `src/engine/mod.rs` (`64` for `mix_4`, `128` for `route_4` and `attention_attend_8`).
- **Disassembly:** `nvdisasm -c -hex` (12.9.88). Each 128-bit Volta instruction embeds a 21-bit control section in `word1[61:41]` (`reuse[4]`, `wait[6]`, `read_barrier[3]`, `write_barrier[3]`, `yield[1]`, `stall[4]`; arXiv:1804.06826 §2.1).
- **Volta reference parameters (arXiv:1804.06826):**
  - Fixed latencies (Table 4.1): 4 cyc (`IADD3`, `SHF`, `LOP3`, `SEL`, `MOV`, `FADD`, `FFMA`, `FMUL`, `ISETP`, `FSET`, `FSETP`, `FSEL`, `LEA`, `PRMT`), 5 cyc (`IMAD`, `FMNMX`, `DSET`, `DSETP`), 6 cyc (`HADD2`, `HMUL2`, `HFMA2`), 8 cyc (`DADD`, `DMUL`, `DFMA`), 10 cyc (`POPC`), 14 cyc (`FLO`, `BREV`, `MUFU`). Observed `ptxas` cross-pipe latencies: 8 cyc (`FADD`/`FMNMX` → `SHFL`, `IMAD`/`LEA`/`IADD3` → `LDG`/`STG`), 12 cyc (`ISETP`/`FSETP` → `BRA`/predicated ALU), 8 cyc/warp XU/SFU issue throughput (`I2F`, `F2I`, `F2F`, `MUFU`).
  - Memory latencies (Table 3.1): 19 cyc SMEM (no-conflict), 28 cyc L1, ~193 cyc L2, ~375 cyc DRAM (TLB hit).
  - Register file (§1, §3.5): 2 banks × 64-bit wide (`bank = R % 2`); a 3-source 32-bit instruction conflicts when all 3 distinct source GPRs hit the same bank and none is served from the 4-slot reuse cache.
  - Instruction cache (§3.3, Fig. 3.3–3.4): 12 KiB L0 I-cache private to each of the 4 SMSPs per SM (3-way, 16 sets, 256 B line); 128 KiB L1 I-cache per SM.
  - Scheduler (§2.2): 4 SMSPs per SM, `scheduler_id = warp_id % 4`.

### Measured Summary

| Metric (**Measured**) | `mix_4` (`kernels/mix.rs`) | `route_4` (`kernels/experts.rs`) | `attention_attend_8` (`kernels/attention.rs`) |
|---|---|---|---|
| `--maxrregcount` / regs used / spills | 64 / **64** / 0 B | 128 / **104** / 0 B | 128 / **109** / 0 B |
| `.text` size (vs **12 KiB** L0 I-cache) | **25.00 KiB** (1,600 insns; compute path **19.19 KiB**) | **18.50 KiB** (1,184 insns; last-block path **12.31 KiB** + **2.48 KiB** stubs) | **22.75 KiB** (1,456 insns; main path **22.44 KiB**, 0 loops) |
| 4-token launch geometry (80 SMs) | 80 blocks (64 compute + 16 prefetch) × 1,024 thr (8 warps/SMSP) | 97 blocks (33 router + 64 shared) × 256 thr (1–2 blk/SM; `pick`: 1 warp/SMSP) | 264 blocks × 256 thr, 45.25 KiB SMEM (2 blk/SM = 160 slots → **2 waves**) |
| Launches per 4-token pass | **81** (40 layers × 2 + head) | **40** (40 layers) | **10** (10 attention layers) |
| Register bank conflicts (`R%2`) | **5 unmitigated** (+4 reuse-mitigated) | **0** | **0** (non-HMMA); 192/256 `HMMA` hit `.reuse` on STEP1–3 |
| Insns with `stall > Table 4.1` (static) | 116 insns (+466 excess static cyc) | 66 insns (+209 excess static cyc) | 92 insns (+347 excess static cyc) |
| Measured 4-tok pass time (`LAB.md`) | **1.77–1.81 ms** (~21.6–22.3 us/launch; `stamps` 21.6 us) | **0.68 ms** (`analyze`; `stamps` 15.2 us: 10.2 router + **4.7 `pick`** + 0.3 plan) | **0.331 ms** (33.1 us/launch tensor-core `attend`; f16 baseline) |

### Measured vs. Estimated

- **Measured:** PTX/SASS instruction counts, `.text` byte sizes, register/spill/barrier counts, decoded control fields (`stall`, `yield`, `W`/`R`/`wt`, `reuse`), register bank conflicts, GPU SM clock (`1,380 MHz` via `nvidia-smi` on `yelena` and `LAB.md`), and historical `raiko passes`/`stamps`/`analyze` timings in `LAB.md`.
- **Estimated:** Dynamic cycles lost per launch (accounting for 4 SMSPs/SM, active warps/SMSP latency hiding, Table 3.1/4.1 latencies, and Fig. 3.3–3.4 L0-vs-L1 I-cache miss penalties) and expected gain in ms per 4-token pass (`cycles_per_launch × launches / 1,380,000`).

---

## 1. `mix_4` (`kernels/mix.rs`) — 81 launches/pass

Conversion: **1,000 cycles/launch = 0.0587 ms / 4-token pass** (`1 us/launch = 0.081 ms/pass`).

| Place (SASS PC / Rust) | Est. cycles lost / launch | Cause (Volta microarchitecture) | Rust source fix? |
|---|---:|---|---|
| `0x1840–0x2c90` (`kernels/mix.rs:91-157`) | **600–1,100** | **Loads issued too late & barrier aliasing:** Under `--maxrregcount=64`, `ptxas` sank `dw[0..1]` (2 MB) past `BAR.SYNC #1` to `0x1fc0–0x1ff0` (44 insns before `BAR.SYNC #2`), `ds` to `0x2540`, `us` to `0x2820`, `uw[0..1]` (2 MB) into token 3 of `down` at `0x2c80–0x2c90`, and `parts[1].1` to `0x1a90` (waited 44 insns later). Meanwhile warp 0's cold DRAM `extra` load (`0x1850`) blocks `BAR.SYNC #1` (`0x1a50`, ~375+ cyc DRAM) before `dw`/`uw` are in flight. Also `new` (`0x1e30`) and `dw` (`0x1fc0`) alias `W2`, so `FFMA` at `0x25e0` (`wt(2)`) blocks on `dw`. *(In `raiko stamps`, `stamp_after(2, dw[0][0])` artificially pinned `dw` before `BAR.SYNC #1`, masking this.)* | **Yes (partial):** Move `extra` load/store past `BAR.SYNC #1` (not used until `0x33b0`); defer `norm` loads past `meet #1` to free 4 regs; pin `dw` issue before `BAR.SYNC #1`. Keeping both `dw` and `uw` live simultaneously will still contend with the 64-reg cap. |
| `0x5900–0x5fa0` (`kernels/mix.rs:367-379`) | **750–950** | **Dead warps saturating SFU/XU & SMEM:** Only warps `0..3` are `live` (`warp < 4`, 1 warp/SMSP), yet all 32 warps (8 warps/SMSP) execute Phase 10: 5 `LDS`, 4 `sigmoid` (`4 MUFU.EX2 + 4 MUFU.RCP` + non-FTZ guards), 5 `SHFL`, 1 `MUFU.RCP`, 1 `F2I`, then discard everything at `@!P3 STG`. That puts 80 XU/SFU ops/SMSP × 8 cyc/op = **640 cyc** of pure SFU saturation on the critical path (`stamps`: 0.9–1.0 us = ~1,300 cyc). | **Yes:** Early-exit `if warp >= T { return; }` right after the final `barrier()` at `0x58f0` (no barriers follow; `warp` is uniform so no `BRA.DIV`). Cuts Phase 10 SFU/SMEM/issue load by 8×. |
| `0x12f0–0x63f0` (whole kernel) | **400–800** | **Code > 12 KiB L0 I-cache:** Total **25.00 KiB**; main compute path **19.19 KiB** (1.6× L0). Bloated by 2× 8-way unrolled `grid_barrier` spin loops (1.28 KiB), 17 non-FTZ MUFU wrappers (1.71 KiB), 2 cold `BRA.DIV` `shflsync` stubs (1.08 KiB from `hidden(warp)` before `SHFL` at `0x34e0`, `0x4240`), and fully unrolled `down`/`up`/`fetch`. `LAB.md` `raiko replay` **measured** ~1.0 us (~1,380 cyc) cold-code penalty across layers; within-launch L0 misses add ~400–800 cyc. | **Yes (partial):** `.ftz` on MUFU ops, `times()` to stop spin-loop unrolling, remove `hidden()` where uniform before `SHFL`, or roll `down`/`up` loops. |
| `0x1950–0x5ef0` (`kernels/volta.rs:193-195`) | **300–500** | **Stalls > latency from non-FTZ `MUFU` wrappers:** `ex2.approx.f32`, `rcp.approx.f32`, `rsqrt.approx.f32` lack `.ftz`, causing `ptxas` to emit 6 `ex2` guards (`FSETP -126` `st=12` + `@!P FMUL 0.5` `st=6` + square) and 11 `rcp`/`rsqrt` denormal/overflow guards (`2× FSETP` + `2× FSEL` + pre/post `FMUL`, `PLOP3 st=12`). Hits especially hard in single-warp Phase 6 (`0x4150–0x4390`, ~67 exposed cyc) and Phase 2/10. | **Yes:** Switch `ex2`/`rcp`/`rsqrt` in `kernels/volta.rs` to `.ftz` variants (verify bit/rounding impact with `raiko test`). |
| `0x4480–0x47b0` (`kernels/mix.rs:297-307`) | **300–420** | **Serial `low` + `inject` on warp 0 (blocks 0..3):** In `!aligned` (`T <= 4`), `inject` checks `hidden(t) < 4`, which is inside **warp 0** — the same warp that just ran `low` (16 L2 `LDG.STRONG.GPU` + `silu` + `quantize_fine`). Blocks 0..3 serialize a second 16-load L2 burst (~193 cyc + sum) on warp 0 while warps 1..31 sit idle, holding `meet #2` for all 64 blocks (`stamps`: middle 15.7 us vs last 17.1 us). | **Yes:** Run `inject` on `warp == 1` (as the `aligned` path at `kernels/mix.rs:321` already does) or on idle blocks `32..35`. |
| `0x3ca0–0x4010` (`kernels/mix.rs:254-301`) | **220–260** | **Needless serialization across `BAR.SYNC #5`:** Threads 0..15 issue 4 L2 loads of `sums` (`0x3ca0`, ~193 cyc) + `rsqrt` → `BAR.SYNC #5` (`0x3e10`), and only *after* `BAR.SYNC #5` does warp 0 issue its 16 L2 loads of `a.parts` (`0x3ed0`, ~193 cyc), even though `a.parts` addresses do not depend on `rs`. | **Yes:** Issue the 16 `read_shared_l2(a.parts)` loads (and per-stream sums) *before* `BAR.SYNC #5` (or compute `rs` on warp 1 in parallel), overlapping both L2 round-trips. |
| `0x2db0–0x2f00`, `0x55b0`, `0x1ac0–0x5dd0` | **180–320** | **Stalls > latency on clustered `I2F` & `SHFL`:** In `down` (`0x2db0–0x2f00`), all 8 `I2F`s are bunched after `IDP`s (because `ds` and `s` were sunk), hitting Volta's 8-cycle/warp XU issue throughput (`I2F st=8`, `FMUL st=7`, `HADD2 st=7` → 512 XU cyc/SMSP). Plus 24× `FMNMX(st=8)/FADD(st=8) → SHFL` cross-pipe stalls (+3/+4 cyc over Table 4.1) in `quantize_fine` (done separately for 2 tokens instead of fused like `lane_sums`). | **Yes (partial):** Interleave `dot16 as f32` across tokens so `I2F` overlaps with `IDP`; fuse the 2-token `lane_max` in Phase 2 (`quantize_fine`) to cut 10 `SHFL`s to 6. |
| `0x3650–0x3b40`, `0x4830–0x4d20` (`kernels/volta.rs:276-302`) | **120–220** | **Grid barrier overhead (2× `meet`):** `hidden(thread()) == 0` hides single-lane execution so `ptxas` wraps `ATOMG` in a 15-insn warp-aggregation sequence (`FLO st=8`, `POPC`, `SHFL`, `IMAD st=11`). Spin loop has `ISETP st=12 → BREAK` per poll and redundant post-wait `CCTL.IVALL` (L1 flush even though all cross-block reads use `ld.global.cg`). | **Yes (partial):** Remove `hidden()` inside `grid_barrier`, keep the spin loop rolled, and check whether post-wait `membar.gl` can be lighter for `cg` loads. |
| `0x22c0–0x2780` (`kernels/mix.rs:192-199`) | **40–80** | **Redundant `sq` reduction across all 32 warps:** In `!aligned`, all 1,024 threads in all 64 blocks run 4× `LDS.U.128` + 16 serial `FADD`s, then 1,020/1,024 threads discard the sum. | **Yes:** Guard with `if hidden(warp) == 0 && group == 0` (matching the `aligned` branch at `kernels/mix.rs:200`). |
| `0x28f0`, `0x2910`, `0x2930`, `0x2b30`, `0x2c60` | **30–50** | **Register bank conflicts (5 unmitigated):** `IDP.4A.S8.S8` reading 3 distinct GPRs from the same 64-bit bank (`B0: R8,R24,R30`; `B1: R9,R13,R25`; `B1: R13,R15,R21`; `B1: R25,R33,R35`; `B0: R10,R12,R24`) under tight 64-reg allocation (+1 cyc/warp × 8 warps/SMSP). | **No:** `ptxas` owns physical register assignment (relieving pressure below 64 regs helps only indirectly). |

---

## 2. `route_4` (`kernels/experts.rs`) — 40 launches/pass

Conversion: **1,000 cycles/launch = 0.0290 ms / 4-token pass** (`1 us/launch = 0.040 ms/pass`).

- **Critical path (`LAB.md` `stamps`, 15.2 us):** Router `bf16_rows` (0 → 10.2 us) → `last_block` → `pick` (10.2 → 14.9 us, **4.7 us = ~6,486 cyc on 4 warps = 1 warp/SMSP, zero warp-level latency hiding**) → `plan` (14.9 → 15.2 us). The 64 shared-expert blocks finish by ≤ 9.4 us, currently hidden behind `pick`.
- **Register bank conflicts:** **0** measured across all 1,184 instructions (`ptxas` colored all 3-source `FFMA`/`IDP` conflict-free within 104/128 regs).

| Place (SASS PC / Rust) | Est. cycles lost / launch | Cause (Volta microarchitecture) | Rust source fix? |
|---|---:|---|---|
| `0x19f0–0x29a0`, `0x4010–0x49a0` (`kernels/experts.rs:213, 300`) | **1,450–1,650** | **Divergent branches, `BRA.DIV`, and excess stalls in `pick`:** Short-circuiting `v > top \|\| v == top && i < id` compiles to 40 divergent `BSSY / PLOP3(st=7–9) / @P BRA(st=5) / FSETP / ISETP(st=7) / BSYNC(st=5)` diamonds (5 per pick × 8 picks; ~48.4 static cyc/step vs ~16–18 branchless). Combined with `hidden(warp)` in `if token < T`, `ptxas` also emits **10× `BRA.DIV` (`st=5–7`)** + 2.48 KiB of `$__cuda_sm70_shflsync_bfly` stubs + a **30-cyc `YIELD/VOTE/LOP3(st=12)/BRA.U` backedge convergence loop** (`.L_x_46`, 7× = 210 cyc). 100% exposed on 1 warp/SMSP. | **Yes:** Write tie-break branchlessly (`(v > top) \| ((v == top) & (i < id))`, or `asm!` `setp`), and remove `hidden(warp)` around `pick` (no `barrier()` inside `pick`, and `warp < T` is warp-uniform, eliminating `BRA.DIV` and `.L_x_46`). |
| `0x17e0–0x19e0`, `0x2060–0x2250` (`kernels/experts.rs:205-209`) | **240–300** | **Linear 8-step `max` chain in `pick`:** Finding the lane's max across `v[0..8]` is serialized (`FSETP → FSEL`, depth 8 = ~64–76 cyc × 8 picks on 1 warp/SMSP) instead of a depth-3 tree. | **Yes:** Reduce `v[0..8]` in a 3-level binary tree `(0,1),(2,3),(4,5),(6,7) → (01,23),(45,67) → final` (exact same tie-break order with `<`). |
| `0x2a60–0x2a70` (`kernels/experts.rs:307`) | **180–200** | **Load issued too late:** `read_shared_l2(logits.add(EXPERTS))` (`LDG.E.STRONG.GPU`, bypasses L1 → ~193 cyc L2 hit) is issued at `0x2a60` *after* all 8 picks finish, with **0 instructions** before `FMUL [wt(2)]` at `0x2a70`, exposing the full L2 latency on 1 warp/SMSP. | **Yes:** Hoist `read_shared_l2(logits.add(EXPERTS))` before `pick()` (next to `v[0..8]` loads at `0x1730`), hiding 100% of its L2 latency behind `pick`. |
| `0x1f10`, `0x2760`, `0x29b0–0x2b50` (`kernels/volta.rs:193-194`) | **170–210** | **Stalls > latency from non-FTZ `MUFU` wrappers:** 8× `ex2` (`FSETP -126 st=12`, `@!P FMUL 0.5 st=6`, square) in `pick` + 2× `rcp` + 1× `ex2` in softmax/shared gate, all exposed on 1 warp/SMSP. | **Yes:** Use `ex2.approx.ftz.f32` and `rcp.approx.ftz.f32` in `kernels/volta.rs`. |
| `0x0a50–0x11e0` (`kernels/dense.rs:430-448`) | **160–280** | **Router `bf16_rows` loop stalls (4 iters):** 64-bit `k: usize` loop counter adds `ISETP + ISETP.EX + IADD3(st=10) → BRA` (+6 excess cyc) and 30 cyc of 64-bit index math per iter; 8× `IMAD.MOV` register copies (`0x1110–0x1190`, 16 cyc/iter) for `x = next`; 2× `FADD(st=8) → SHFL` & 2× `FSEL(st=6) → SHFL`. (Partially hidden by 2 warps/SMSP on 1-block SMs.) | **Yes:** Use `u32` loop counter (32-bit `ISETP`), unroll token loop by 2 to double-buffer `x`/`next` without 8 register copies. |
| `0x0000–0x3130` + `0x4010–0x49a0` | **120–250** | **Code > 12 KiB L0 I-cache:** Total **18.50 KiB**; last-block path is **12.31 KiB** (just over 12 KiB L0) plus **2.48 KiB** of `BRA.DIV` stubs (shared-expert path is 3.70 KiB, fits L0). | **Yes:** Fixing `pick` (branchless + no `BRA.DIV` + `.ftz`) removes ~3.5 KiB, pulling the entire last-block path under 12 KiB (~9.5 KiB). |
| `0x1470–0x14f0`, `0x0200–0x0660` (`kernels/volta.rs:479`) | **40–80** | **Needless barrier/L1 flush & `W4` aliasing:** `last_block` runs `MEMBAR.SC.GPU + CCTL.IVALL` *twice* (flushing L1 in all 33 blocks before AND after `ATOMG.INC`, even though `read_shared_l2` uses `ld.global.cg` bypassing L1). Also 6 of 8 `bf16` row loads (`0x0300–0x0550`) share `W4`. | **Yes (partial):** Move second `membar.gl` inside `old == of - 1` (or drop redundant L1 flush for `cg` loads). |
| `0x3840–0x4000` (`kernels/experts.rs:247-276`) | **0** *(~350–500 hidden)* | **Shared-expert Q8 loop (not on critical path today):** Non-prefetched `xq`/`xs` loads (`0x3860–0x3930` → `wt(2)/wt(3)` 13–34 cyc later), 3× `IMAD(st=8) → LDG`, `R0`/`R1` read-barrier address stalls (`0x38d0–0x3920`), non-FTZ `sigmoid`. Finishes ≤ 9.4 us vs 15.2 us `pick`, so **0 ms gain until `pick` is cut below ~9.5 us**. | **Yes** (prefetch next token's `xq`/`xs`, `.ftz` `sigmoid`), low priority until `pick` is fixed. |

---

## 3. `attention_attend_8` (`kernels/attention.rs`) — 10 launches/pass (2 waves/launch)

Conversion: **1,000 cycles/block across 2 waves (2,000 cyc/launch) = 0.0145 ms / 4-token pass**.

- **Register bank conflicts:** **0** measured on all non-HMMA instructions (`109/128` regs); 192 of 256 `HMMA` instructions hit `.reuse` (`ru=3`) on `Ra`/`Rb` pairs.

| Place (SASS PC / Rust) | Est. cycles lost / launch *(2 waves)* | Cause (Volta microarchitecture) | Rust source fix? |
|---|---:|---|---|
| `0x0000–0x59b0` (`kernels/attention.rs:135-212`) | **1,200–2,400** *(600–1,200/wave)* | **Code > 12 KiB L0 I-cache (zero loops):** `-unroll-threshold=100000` unrolled every loop, producing **22.75 KiB** (**22.44 KiB** straight-line main path = **1.87×** L0 I-cache). Two concurrent blocks/SM at different phases thrash L0 continuously, plus wave 2 starts cold in L0. **3.8 KiB (~240 insns)** is 8 duplicated copies of loop-invariant `home(finished, own, ring, base)` (23-insn software `% ring` with `I2F/MUFU.RCP/F2I/2× ISETP st=12` repeated 8×). | **Yes:** Hoist `let newest = home(finished, own, ring, base) * POOL;` out of `while i < LOADS` (immediately cuts **~3.36 KiB** and 7× `MUFU.RCP`/14× `ISETP st=12`); roll `LOADS` (or `d`/`c` loops with `times()`) to drop under 12 KiB. |
| `0x05a0..0x22f0` (`kernels/attention.rs:135-147`) | **780–1,100** *(390–550/wave)* | **Loads issued too late (8× serialized `list` pointer-chasing):** For each `i = 0..7`, `LDG.CONSTANT list[cell/POOL]` (`W2`) is followed **0 instructions later (2 static cyc)** by `IMAD.WIDE [wt(2)]`, stalling the warp for L1/L2 (~193 cyc first miss + 7× ~28 cyc hits, or 2× 193 + 6× 28 across two 32B L1 lines) before issuing `K`/`V` or the *next* `list` load. Also all 32 lanes of a warp share the same `row = i*8 + warp` and load the identical `list` word. | **Yes:** Pre-load all 8 `list` entries (or have 16 threads load the share's 16 `list` entries once into 64 B of SMEM, or load `cells[0..8]` first) *before* issuing `cells::load(k/v)` so all `list` loads overlap in one round-trip and all `K`/`V` loads launch together. |
| `0x3290–0x3e60`, `0x4d50–0x5900` (`kernels/tensor.rs:19-41`, `kernels/attention.rs:172-210`) | **400–800** *(200–400/wave)* | **Needless HMMA `W5`/`R5` barrier serialization:** Every 4-step `HMMA.884` set writes `W5` and the next set waits on `wt(5)`. Worse, `ptxas` assigns HMMA read barrier `R5` to the *same* barrier 5, so unrelated `IADD3`/`LDS` instructions (`0x32d0`, `0x3510`, `0x35d0`, `0x4f80`, `0x4fb0`, `0x50b0`) stall on `wt(5)` waiting for HMMA writeback. In PV, `s[0]` and `s[1]` are not interleaved because `wmma.load`/`wmma.mma` omit `readonly`/`nomem` in `kernels/tensor.rs`. | **Yes (partial):** Hoist both `load_values(b)` and `load_values(b+32)` before `multiply_values`, and add `readonly`/`pure` where valid so LLVM/ptxas can schedule `LDS` and interleave `s[0]`/`s[1]` across `k`-steps. (Physical `W5`/`R5` assignment stays in `ptxas`.) |
| `0x4050–0x4060` → `0x4870–0x49d0` (`kernels/attention.rs:145`) | **300–500** *(150–250/wave)* | **Load issued too late (`values[7]` sunk past 2 `BAR.SYNC`s):** While `values[0..6]` load at the top (`0x0870–0x21b0`), `ptxas` sank `values[7]` (`LDG.64` + `LDG.U16` at `0x4050–0x4060`) *past* `BAR.SYNC #1`, QK^T, `BAR.SYNC #2`, and `BAR.SYNC #3` into softmax — only ~200 static cycles before `0x4870 [wt(2)]` / `0x49d0 [wt(3)]`, exposing ~150–250 cyc of cold DRAM latency before PV. | **Yes (partial):** Reducing register pressure in Phase 1 (hoisting `home()`, pre-loading `list`, loading `Q` before `K`/`V` or staging `values` cleanly) stops `ptxas` from rematerializing/sinking `values[7]`. |
| `0x0020–0x0390` (`kernels/attention.rs:109-111`) | **160–220** *(80–110/wave)* | **Stalls > latency in prologue div/mod:** `block() / tokens` and `block() % tokens` emit a 25-insn runtime unsigned division (`I2F/MUFU.RCP/F2I/6× IMAD/2× ISETP st=12`) in every block. | **Yes:** Launch with a 3D grid `(SHARES, NKV, t)` (`cuLaunchKernel` already supports `gridDim.{x,y,z}` in `src/engine/gpu.rs:647`) and read `ctaid.{x,y,z}` directly. |
| `0x3f10–0x3fa0` (`kernels/attention.rs:186-190`) | **100–160** *(50–80/wave)* | **4-way SMEM bank conflict + short `LDS → FADD`:** `score()` reads `results + (lane/8)*1280 + head*80 + (lane%8)*8`. Since `1280 B = 320 words ≡ 0 (mod 32 banks)`, lanes `l, l+8, l+16, l+24` hit the same bank (+10–13 cyc/LDS per arXiv:1804.06826 Fig. 3.9). Also `LDS` at `0x3f20`/`0x3f40` wait at `0x3f50`/`0x3f90` after only 9 static cyc (< 19 cyc SMEM latency). *(Note: `BAR.SYNC #2` at `0x3e80` before `store_sums` is **not** needless — it protects the `queries`/`results` alias needed to stay ≤ 48 KiB for 2 blocks/SM.)* | **Yes:** Pad per-warp `results` stride from `1280` to `1296` B (`+16` B = 4 banks; `+128` B total SMEM, still 46.5 KiB < 48 KiB). |
| `0x4070–0x4210`, `0x5980–0x5990` (`kernels/attention.rs:191-216`) | **120–180** *(60–90/wave)* | **Stalls > latency & late `LDS → STG`:** Non-FTZ `ex2` adds `FSETP -126`, `PLOP3`s, `FMUL st=11`, `FMUL 0.5`, square; 5× `FMNMX/FADD(st=8) → SHFL`; and at epilogue `0x5980 LDS.128 → 0x5990 STG.128 [wt(0)]` has 0 insns gap (4 vs 19 cyc SMEM latency). | **Yes:** `.ftz` on `ex2`, and overlap epilogue `LDS` with the second `store_sums` or address math. |

---

## Ranked Summary by Expected Gain (ms per 4-Token Pass)

Ranked descending by midpoint **estimated** gain at 1,380 MHz (`mix_4`: 81 launches, `route_4`: 40 launches, `attention_attend_8`: 10 launches × 2 waves). Items within the same kernel partially overlap, so per-kernel net gains are slightly lower than raw sums.

| Rank | Kernel | Issue | Est. cyc saved / launch | Est. gain (ms / 4-tok pass) | Rust fix? |
|---:|---|---|---:|---:|---|
| 1 | **`mix_4`** | Late weight loads sunk past `BAR1`/`BAR2` (`dw`, `ds`, `us`, `uw`) + cold `extra` before `BAR1` | 600–1,100 | **0.035–0.065 ms** | Yes (partial) |
| 2 | **`mix_4`** | Early-exit dead warps `4..31` before Phase 10 (cuts 8× SFU/XU saturation) | 750–950 | **0.044–0.056 ms** | **Yes** |
| 3 | **`route_4`** | Branchless `pick` tie-break + remove `hidden(warp)` (eliminates 40× `BSSY`/`BSYNC`, 10× `BRA.DIV`, 7× `YIELD/VOTE`) | 1,450–1,650 | **0.042–0.048 ms** | **Yes** |
| 4 | **`mix_4`** | Shrink code from 25.0 KiB (19.2 KiB main) toward 12 KiB L0 I-cache | 400–800 | **0.023–0.047 ms** | Yes (partial) |
| 5 | **`mix_4`** | `.ftz` on `ex2`/`rcp`/`rsqrt` (removes 17 subnormal wrappers, ~107 insns) | 300–500 | **0.018–0.029 ms** | **Yes** |
| 6 | **`mix_4`** | Move `inject` off warp 0 in Phase 6 (`warp == 1` or blocks `32..35`) | 300–420 | **0.018–0.025 ms** | **Yes** |
| 7 | **`mix_4`** | Interleave `I2F` across `IDP`s (`down`/`up`) & fuse 2-token `lane_max` | 180–320 | **0.011–0.019 ms** | Yes (partial) |
| 8 | **`mix_4`** | Overlap `a.parts` L2 loads before `BAR.SYNC #5` (`sums` L2 load) | 220–260 | **0.013–0.015 ms** | **Yes** |
| 9 | **`attention_attend_8`** | Hoist `home()` (cuts 3.4 KiB) + roll loops to fit 22.4 KiB inside 12 KiB L0 I-cache | 1,200–2,400 | **0.009–0.017 ms** | **Yes** |
| 10 | **`mix_4`** | Trim 2× `grid_barrier` overhead (warp-agg atomic, 8× unrolled spin, `CCTL.IVALL`) | 120–220 | **0.007–0.013 ms** | Yes (partial) |
| 11 | **`route_4`** | Binary tree `max` over `v[0..8]` in `pick` (depth 3 vs 8 on 1 warp/SMSP) | 240–300 | **0.007–0.009 ms** | **Yes** |
| 12 | **`attention_attend_8`** | Pre-load `list` entries to eliminate 8× serialized `LDG → wt(2)` pointer-chasing | 780–1,100 | **0.006–0.008 ms** | **Yes** |
| 13 | **`route_4`** | `bf16_rows`: 32-bit `k` + 2× unroll to drop 8× `IMAD.MOV` copies & `st=10` branch | 160–280 | **0.005–0.008 ms** | **Yes** |
| 14 | **`route_4`** | Hoist `logits[EXPERTS]` L2 load (`0x2a60`) ahead of `pick()` | 180–200 | **0.005–0.006 ms** | **Yes** |
| 15 | **`route_4`** | `.ftz` on `ex2`/`rcp` in `pick` + softmax/shared gate | 170–210 | **0.005–0.006 ms** | **Yes** |
| 16 | **`route_4`** | L0 I-cache gain from shrinking last-block path below 12 KiB (bonus from #3 & #15) | 120–250 | **0.003–0.007 ms** | **Yes** |
| 17 | **`attention_attend_8`** | Interleave PV `s[0]`/`s[1]` & add `readonly`/`pure` to `wmma` asm to ease `W5`/`R5` stalls | 400–800 | **0.003–0.006 ms** | Yes (partial) |
| 18 | **`mix_4`** | Guard Phase 3 `sq` reduction to `warp == 0 && group == 0` | 40–80 | **0.002–0.005 ms** | **Yes** |
| 19 | **`attention_attend_8`** | Keep `values[7]` loaded in Phase 1 instead of sunk past `BAR.SYNC #3` (`0x4050`) | 300–500 | **0.002–0.004 ms** | Yes (partial) |
| 20 | **`mix_4`** | 5 unmitigated `IDP` register bank conflicts (`0x28f0–0x2c60`) | 30–50 | **0.002–0.003 ms** | No (`ptxas`) |
| 21 | **`route_4`** | Avoid redundant `MEMBAR`/`CCTL.IVALL` in `last_block` | 40–80 | **0.001–0.002 ms** | Yes (partial) |
| 22 | **`attention_attend_8`** | 3D grid `(SHARES, NKV, t)` to eliminate prologue runtime `div`/`mod` | 160–220 | **0.001–0.002 ms** | **Yes** |
| 23 | **`attention_attend_8`** | `.ftz` on `ex2` + overlap epilogue `LDS → STG` (`0x5980`) | 120–180 | **0.001–0.001 ms** | **Yes** |
| 24 | **`attention_attend_8`** | Pad `results` stride `1280 → 1296` B to remove 4-way SMEM bank conflict | 100–160 | **0.001–0.001 ms** | **Yes** |
| 25 | **`route_4`** | Shared-expert Q8 loop (`0x3840–0x4000`, currently hidden behind `pick`) | 0 *(hidden)* | **0.000 ms** | Yes (after `pick`) |

### Per-Kernel Rust-Fixable Totals (Estimated, 4-Token Pass)

- **`mix_4`** (81 launches, measured baseline ~1.77–1.81 ms): **~0.14–0.22 ms net** (0.17–0.27 ms raw sum).
- **`route_4`** (40 launches, measured baseline ~0.68 ms): **~0.06–0.08 ms net** (0.07–0.09 ms raw sum; cuts `pick` by ~35–40%).
- **`attention_attend_8`** (10 launches, measured baseline ~0.33 ms): **~0.02–0.04 ms net** (bounded by 10 launches/pass).
- **Combined across all three kernels:** **~0.22–0.34 ms** per 4-token pass (~2–3% of a ~10.5 ms pass).
