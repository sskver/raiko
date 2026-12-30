# Lab book

Experiments on the V100 (PCIe, 32 GB, "yelena"), what came out and what we made of it. Run them again with
`raiko lab -k limits|tile|attention|small`; they need no model and take seconds. T/s: 10^12 products a second. "us a
token": all layers of a long reading pass, 8184 tokens at once.

## What the card can do (`-k limits`)

| | measured | from the papers |
|---|---|---|
| tensor cores, all in registers | 40-47 T/s | 41 (cuBLAS), 56 in theory |
| tensor cores fed from shared memory, 8 loads for 12 products | 38.5 T/s | |
| the same, 3 loads for 2 products | 26 T/s | |
| int8 dot products | 26-28 T/s | 28 |
| f32 | 6.5-7 T/s | 7 |
| shared memory | 11,000-14,000 GB/s | 12,970 |
| L2 | 2,300-3,200 GB/s | 2,155 |
| memory | 880 GB/s | 805 |

- Reuse is everything for the tensor cores: each matrix loaded should be used for several products.
- **The TLB does not matter for throughput, reading 4 KB at a time.** Hopping over all 24 GB, each 4 KB on another page:
  still 880 GB/s. The latency the paper measured hides behind the other reads. Smaller pieces (a block of keys is 2 KB)
  were not tried.
- 16, 8 or 4 bytes a lane make no difference to shared memory. (A first test said 16 is half as fast. It did an extra
  addition for each load, and measured that.)
- Results must look needed, or the assembler deletes the work: the first run did 40,960 T/s.

## The matrix kernel, kernels/tile.rs (`-k tile`)

4 warps unpack weights, 8 warps multiply. Alone, unpacking would do 47 T/s and multiplying 28: multiplying is the limit.

| dense 2048 -> 12288 | 1536 tokens | 8184 tokens |
|---|---|---|
| as it was: a warp has 6 pieces of tokens x 2 of rows, a test for each | 22.0 T/s | 22.8 |
| 6 x 2, no tests in full tiles | 25.1 | 25.8 |
| 3 x 4 (7 loads for 12 products, not 8), tests | 23.7 | 24.6 |
| **3 x 4, no tests: used for Q8 and f16** | **26.6** | **28.6** |

- Experts with few tokens get slower without the tests (48 tokens: 12.0 -> 9.8 T/s, a second loop in the code cache), so
  they keep the old form.
- Stores of 4, 8 or 16 bytes by the unpacking warps: the same.
- Small matrices (256 wide) only reach 17 T/s: 4 rounds are too few for starting and ending.

## Attention, kernels/attention.rs (`-k attention`)

64 tokens at 53K, with the blocks the model really picked (testdata/picks.bin), random numbers otherwise. Two tokens
together want 1.40-1.45 times the blocks of one; 4 want 2.06, 8 want 2.9, 16 want 4.1, 64 about 7.

| | us a token in 10 layers |
|---|---|
| on f32 units (before; from the profile, with `gather`) | 156 |
| tensor cores, one token, 64 cells a block (A) | 47 |
| one token, a block walks several chunks (without/with fetching ahead, C) | 51 / 51-52 |
| pairs, 64 cells a block, no walking | no better than A: half results cost as much memory as keys and values |
| pairs, walking, but registers spill (684 / 152 bytes) | 168 / 80 (from the profile) |
| pairs, walking, fetching ahead (D) | 38.6 |
| pairs, walking, not fetching ahead (B), 4 / 8 / 16 blocks a pair | 38.0 / 36.6 / 37.3 |
| **the same with 12 blocks: used** | **35.3** |
| all pairs cut at the same places of the prompt, so that they share loads in L2 | 44-49 |
| everything already in L2 (not possible, a bound) | 30 |

- The idea of pairs came from skver and another Claude: 8 heads of 2 tokens fill the 16 rows of the hardware's matrices.
- **Spills are poison.** Look at them first (`ptxas -v`), always.
- Fetching the next cells early does nothing: waiting for memory is not the problem, or little of it.
- Even with all reads from L2 it is only a fifth faster. It does about 7 T/s, a sixth of what the tensor cores can. The
  loop is 713 instructions a warp, 256 of them products, with 6 barriers. A guess, not measured: the barriers are what it
  waits for. Unsolved.
- The lab only times these kernels. Whether they are right, `raiko pairs MODEL IDS` tells: pairs against single tokens.

## The kernels between (`-k small`)

All run at 700-800 GB/s, about what memory gives, but one: `exact_read` (f32 products with bf16 weights) at 27 GB/s. It did
the router, the n-gram matrix and the index: 37 us a token. **On the tensor cores with f16 weights: 4.**

## Kernel size

A scheduler keeps 12 KB of code. Loops over things in memory should stay loops (`times`): route_8 went from 120 KB to 25,
gate_up_4_8 from 54 to 7. Writing got 2% faster, no more.

## All together

Reading, with the drafter, tok/s. All three prompts have a fact hidden in them, and it is found.

| tokens | Strata | raiko, single tokens, before the lab | raiko now | |
|---|---|---|---|---|
| 16K | 3,112 | 3,626 | **4,568** | +47% over Strata |
| 60K | 3,286 | 3,525 | **4,314** | +31% |
| 120K | 3,155 | 3,400 | **3,980** | +26% |

Checks of this version: pairs against single tokens over 16,085 tokens, middle 9.5e-5, worst 3.3e-4. Taking tokens back is
exact to the last bit. Against the CPU (173 tokens, 8 blocks kept) the same as before the lab. Writing: 190 tok/s.

Where 60K tokens go now, us a token: attention 38, experts' gate/up 32, recurrent in 26, recurrent state 22, experts' down
17, choosing blocks 12.5, mixer out 11, streams 11, mix down 10, mix up 9, gates 7, the rest 37.

A bug to remember: with 12 blocks a pair in the kernel but 16 in read.rs, tokens 0-31 of every 64 were wrong, 7,632 of
16,085. **The hidden facts were still found, and the check against the CPU was fine** (its prompt is too short to choose
blocks). Only `raiko pairs` saw it, and its middle error looked harmless. Now kernels/both.rs holds the number for both
sides, and `raiko pairs` fails if any token is off by more than 1%.

## Ideas not tried

1. Choosing blocks (12.5 us): the two tokens of a pair are chosen one after the other, each reading its scores 5 times.
2. Attention with fewer barriers, or two chunks in flight in shared memory.
3. Experts with few tokens (12 T/s, against 21 with many): several experts in a GPU block, or longer passes.
4. The recurrent state (22 us) on tensor cores.
