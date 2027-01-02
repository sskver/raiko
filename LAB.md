# Lab book

Experiments on the V100 (PCIe, 32 GB, "yelena"), what came out and what we made of it. Run them again with
`raiko lab -k limits|tile|attention|small|copy`; they need no model and take seconds. T/s: 10^12 products a second. "us a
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

## Keys and values out of RAM (`-k ram`)

Can a kernel fetch the blocks that attention picked from pinned RAM by itself, without the CPU? One block of threads for 4 KB of keys and 4 KB
of values, 16 bytes a lane, all loads started before the first store. Random blocks, every one compared; us, the middle of 24 launches:

| blocks | 5 | 20 | 60 | 150 | 300 | 1,000 | 7,000 |
|---|---|---|---|---|---|---|---|
| us | 10.2 | 21.5 | 50.2 | 116 | 224 | 734 | 5,126 |
| GB/s | 4.0 | 7.6 | 9.8 | 10.6 | 11.0 | 11.2 | 11.2 |

So about 6 us and 0.73 us a block, as fast as a plain copy (11.4 to 11.7). Out of 1 GB the same as out of 8. yelena has iommu=pt.

How many blocks would be missing? Recorded in real sessions, passes of 4 tokens, the slot given up by clock. ms a pass for all 10 layers at
11.4 GB/s, from the first 5 and the last 5 attention layers; the 6 us a layer come on top (0.06 ms):

| slots a layer | GB | after 120,000 tokens | after 245,000 |
|---|---|---|---|
| 4,096 | 0.34 | 1.17 | 1.84 |
| 8,192 | 0.67 | 0.57 | 1.12 |
| 16,384 | 1.34 | 0.19 | 0.65 |
| 24,576 | 2.01 | 0.05 | 0.44 |

**Writing with it** (src/engine/far.rs, kernels/slots.rs, off unless `Engine::use_ram` is called). Block b is at b while it is one of the first `slots`,
later in a ring for the newest. Finished blocks are copied to RAM 64 at a time. After choosing, `slots_find` looks the blocks up, takes note of
those that are missing and gives up slots by clock, `phoenix_fetch` copies them, and attention gets places for numbers, in the same order.

`raiko far`: 1,594 passes of 1 to 4 tokens with wrong drafts taken back, 2,048 slots, a ring of 224: the 20 best logits of all tokens and all drafts are the
same to the last bit as with everything on the card. The drafter never had to fetch anything (228 rounds): its 384 blocks are among the
model's 512. Finding takes 15 to 24 us a launch, alone (`-k slots`).

Broken on purpose, to test the test: undone drafts forgotten in the ring (not seen at first, for no short pass came after a long one taken back),
contents of another block, a wrong slot, a block never copied (all seen by `raiko far`), a slot given up while in use (`-k slots`).

**Reading with it** uses the same slots: before a group of tokens is attended to, `slots_find_pairs` and `phoenix_fetch` bring what its pairs have listed. A
group is never larger than slots / 512 tokens, so it cannot want more than there is room for. `raiko far -t SLOTS,RING`: 59K tokens with 9,500 and
with 4,000 slots, then 60 tokens written with drafts: all bits as with everything on the card.

Small groups are slow by themselves. 59,138 tokens, all on the card, s: 256 at once 11.39, 112: 11.65, 64: 11.90, 18: 14.12, 6: 20.18. So the 21.1 s
with 4,000 slots (groups of 6) are not the fetching, whose 19 GB take 1.7 s.

For contexts much longer than the slots it fetches in circles. Simulated from the recordings, a pass of 7,680 tokens in groups of 256, room for 44% of the
blocks: each wanted block 1.9 times after 120,000 tokens and 1.8 times after 245,000 (0.72 s a pass that computes for 1.6). With room for 19% (groups of 64) 4
times. Another order of the groups saves a fifth at best. So long reads should copy whole layers ahead, and short ones use the slots.

How many slots fit? The most memory that nvidia-smi saw, MiB of 32,768:

| context | alone | with DSpine 2 |
|---|---|---|
| 4,096 | 25,976 | 27,206 |
| 131,072 | | 29,836 |
| 262,144 | 31,298 | does not fit |

So 26.5 GiB stay whatever the context is, and besides keys and values a token takes 1.2 KB. Worked out for the drafter and 0.5 GB kept free:
62,000 slots a layer at 262,144 tokens (95% of all blocks), 58,000 at 524,288 (45%) and 50,000 at 1,048,576 (19%).

A pass of 7,680 tokens wants 82% of the old blocks after 120,000 tokens and 91% after 245,000: there everything is copied anyway.

**Whole layers copied ahead** (2026-12-31). A long read wants nearly every old block in every layer, so the slots fetch in circles. Instead, for passes of 4,096
tokens and more that start behind the slots, the room of all layers' slots becomes stages for whole layers, and a second queue copies the next layers from RAM
while one is computed. The newest blocks stay in the rings. Afterwards the slots start empty. 59,079 tokens, 4,000 slots a layer and a ring of 2,300, one run each:

| | s |
|---|---|
| all on the card | 11.47 |
| whole layers | 13.20 |
| through the slots | 22.25 |

All results are those without RAM to the last bit, 60 tokens written with drafts after it too. 4,096 is a guess, not measured yet.

skver bet that the layers would work the first time they ran on the V100, and won. The prize was the name of a kernel: `slots_fetch` is `phoenix_fetch` now, for it
brings back what the card had given up.

## Moving a conversation (`-k copy`)

Is it worth keeping conversations that are not in use in VRAM, and not in RAM? Every copy is compared with the original.

| | pinned RAM, out / in | VRAM | ordinary RAM, out / in |
|---|---|---|---|
| pieces of 1 MB (a chunk's keys in a layer) | 12.7 / 11.4 GB/s | 222 | 3.6 / 5.0 |
| 2 MB (a recurrent state) | 13.0 / 11.6 | 285 | 4.1 / 6.2 |
| 256 MB | 13.1 / 11.7 | 409 | 1.7 / 8.5 (out includes making the memory) |

| save / load, ms | RAM | VRAM | reading it again |
|---|---|---|---|
| a snapshot, 73 pieces, 90 MB | 7.0 / 7.8 | 0.4 / 0.4 | |
| 16K tokens | 27 / 31 | 1.9 / 2.0 | 3,600 |
| 60K | 100 / 111 | 6.9 / 7.1 | 13,900 |
| 120K | 201 / 224 | 14 / 15 | 30,200 |

- **RAM is enough.** VRAM makes a switch to 60K tokens 0.1 s faster, where the cache itself saves 14 s. For that it takes
  1.3 GB. The 3 GB that are free hold 142K tokens in all, or that much more context.
- Snapshots alone in VRAM: about 7 ms less for each save or load, half a writing pass, for 90 MB each (4,300 tokens).
- Pinning takes 370 ms a GB and freeing 140, in pieces of 20 MB as in slabs of 1 GB: 7.6 and 2.8 ms a chunk of 1024
  tokens. It does not wait for a busy GPU. Use freed chunks again rather than giving them back. VRAM: 0.1 ms a chunk.
- Copies go in order with the kernels, and those wait: 1.7 ms a chunk, 0.7% of reading, nothing of writing. On a stream of
  their own (tried, not kept) 105 MB of copies cost kernels 0.3-0.9 ms instead of 8. Not worth the bookkeeping.
- The host waits too when it asks for thousands of copies at once (46 of the 111 ms for 60K): the driver's queue is full.

With the real model, `raiko run --cache 8` and `--cache 2.2 --cache-in vram`, two conversations in turn, drafter on:

| ms until the first token | no cache | RAM | VRAM |
|---|---|---|---|
| 16K, new | 3,529 | 3,706 | 3,527 |
| 60K, new | 13,944 | 14,680 | 14,102 |
| 16K, coming back | 3,529 | 42-49 | 16 |
| 60K, coming back | 13,944 | 127 | 22 |

- New prompts are 5% slower with RAM. Pinning new memory should be most of that; a server could pin it when it starts.
- `raiko cache` leaves conversations and comes back in many orders, and wants every logit and draft the same to the last
  bit. Five parts of a snapshot were left out on purpose, one at a time, and each time it noticed. The fifth (updates that
  the recurrent states still wait for after an answer) only since it also goes on after an answer.

### What others do (read December 2026)

Nothing of this is built. All numbers are the papers', for other models than Qwen4.

- **Snapshots as int8** ("Run Exact, Rest Compressed", arXiv 2612.07603): the running state stays f32, only saved ones are
  int8, with a scale for each value channel. As good as f32 on agent traces (Qwen3.5-9B). With a scale for each key channel
  instead, the same next action fell from 80% to 46%. Ours would go from about 80 MB to 30.
- **The running state must stay exact** (arXiv 2611.38968): kept as int8, GSM8K falls from 60% to 34.5%.
- **Keys and values at 4 bits** cost at most 0.03 nats on Qwen3.5 (same paper). TurboQuant and UltraQuant (arXiv
  2606.20474) turn them with a Hadamard matrix first, and UltraQuant leaves out TurboQuant's second step (QJL).
- SealKV (arXiv 2612.02036) codes blocks of tokens once they are full: says it loses nothing at 3 bits. More work to build.
- Tail-Replay (arXiv 2608.30310): no snapshots, read the last 5-10% again. Not exact, and 60K would take a second.

## Waiting for the processor

Time stamps on both sides at every step. ms, and how long of it the GPU had nothing to do:

| | before | now |
|---|---|---|
| writing, a pass of 13-18 ms | 1.2 idle | 0.45 |
| of that: finding the best tokens in what `top` leaves | 0.55 | 0.08 |
| n-gram rows, from a large table | 0.13-0.26 | 0, made while layer 0 runs |
| copying logits back into new memory | 0.25 | 0.1, into pinned memory that stays |
| drafter's code books | 0.12 | 0.07 |
| copying the conversation's tokens, at 120K | 0.08 | 0 |
| reading, 8184 tokens, about 2000 ms | 70 idle at most | 30 |

Writing 190.3 -> 200.9 tok/s, reading 60K 4,301 -> 4,380, the text the same. What is left of a pass is the GPU's own work:
11-16 ms the model, 2 the drafter. Launching takes 0.7 ms a pass, all of it while the GPU is busy.

## Three cheap ones, and one that was nothing

60K tokens, the text the same to the last token each time. The ideas came from skver's other Claude and this list.

- **Attention takes 256 tokens at once, not 64**: 4,329 -> 4,553 tok/s. With 64 there were 32 GPU blocks to choose index
  blocks with, for 80 cores. Choosing went from 12.5 to 4.9 us, attention from 38 to 35, for 40 MB. (128: 4,477.)
- **The last layer only finishes the last token** (4,477 -> 4,631): the others leave their keys and values there, and
  nobody reads their results. All together 4,706-4,738.
- **Leaving out values that cannot matter: nothing to leave out.** Weights are f16, so a chunk of 64 cells whose weights
  are all below 2^-25 of the largest could skip its values, exactly. Of 1,163,804 chunks past 40K tokens none could, not
  even with a limit of 0.4%. In every chunk one of the 16 rows cares. (With an impossible limit the counter said 100%.)
- The card runs at its limit of 250 W while it reads, so clocks move. Less work may also mean higher clocks.

## Two that were not worth it, and what tiles are filled with

- **The recurrent state on all 80 cores**: 64 GPU blocks of 16 warps, so 16 cores have nothing to do. A warp needs no
  other, so they can be dealt out evenly. Slower: 21.7 us a token as it is, 22.5 in 128 blocks of 8 warps, 23.3 in 80 of 13. Cores
  are not what it waits for. Perhaps it is that a head's warps, together on a core, find the same keys in L1. Not measured.
- **Passes of 16,376 tokens**: 4,726 -> 4,827 tok/s at 60K, the text the same. Experts' gate/up 30.6 -> 28.1 us, down 19.2 ->
  17.8. But the buffers for them would take about 2.4 GB (worked out, not measured), or 110K tokens of context.
- Tokens an expert gets in a pass of 8184 (60K prompt): 14 / 155 / 636 at 10 / 50 / 90%, 5,014 at most; 241 of 256
  experts are used. Tiles of 192 tokens are 70% full. 128: 79% but a third more tiles; 256: 63% and a sixth fewer.
- Rows that only fill up tiles: the hyper-connection's down matrix has 260 and computes 384, the router 257 and 384, beta
  and alpha 64 and 128. Down is the one that costs: a third of its 10 us.

## Blocks for 80 cores

- **The hyper-connection's down matrix computes 256 rows, not 384**: its 4 inject rows are now done where the streams are
  normed, in f32. That alone changed nothing: 10.1 us before and after. A pass of 8184 tokens is 43 tiles, times 2 tiles of
  rows are 86 GPU blocks, and 80 cores take two rounds for them, as for the 129 before.
- **Passes of 7677 tokens, 40 tiles, exactly 80 blocks**: down 10.1 -> 5.5 us, reading 60K 4,766 -> 4,888 tok/s, the text the same.
- **The up matrix leaves f16**: up 9.1 -> 7.7 us, gates 6.8 -> 5.1. With the first point 4,706 -> 4,766. Against the CPU no worse: the
  likeliest next token is the same for 96 of 101, before 94.
- The recurrent state, twice nothing: two tokens a step, so that half as much waits for each other (21.7 -> 21.2 us), and
  the decay collected for 4 tokens, a quarter of the products less (21.4). What helped is the next part.

NInfer Volta (github.com/azg-dev/ninfer-volta, Apache 2.0) runs this model on this card, and says 5,332 tok/s at 16K and
5,078 at 60K, with its memory at 1053 MHz, not 877, and weights in NVFP4. Its recurrent state takes 1.45 ms for 4096
tokens, half of ours: 64 tokens at a time on the tensor cores. Nothing of it was measured here.

## Short prompts (kernels/few.rs, `raiko lab -k few`)

Answers of tools have 100 to 500 tokens, and a long pass took some 140 ms however few it had. Two reasons:

- **Narrow matrices were 2 to 6 GPU blocks for 80 cores.** The hyper-connections' down matrix (8192 -> 256) took 46 of 158 ms with 128 tokens. Blocks for 16
  tokens in place of 192: 0.50 -> 0.32 ms a launch.
- **tile.rs loads inputs for 192 tokens**, also where an expert has 4, and only a third of its warps unpack weights.

few.rs takes 16 or 32 tokens a block, loads only inputs that are there, and more warps unpack, in groups that take turns. Same bits in all 168 comparisons.

| ms a launch | tile.rs | few.rs |
|---|---|---|
| mix down, 128 / 512 tokens | 0.50 / 0.51 | **0.11 / 0.12** |
| experts' gate and up, 8 tokens each | 1.70 | **0.92** |
| experts' down, 8 tokens each | 0.83 | **0.40** |
| mixer out, 128 tokens | 0.28 | **0.11** |

| tokens read | 48 | 64 | 80 | 104 | 128 | 256 | 512 | 1,024 | 4,096 |
|---|---|---|---|---|---|---|---|---|---|
| before, ms | 60 | 79 | 100 | 140 | 153 | 165 | 210 | 287 | 773 |
| now | **54** | **59** | **63** | **72** | **77** | **101** | **147** | **240** | **759** |

A long pass is worth it from 48 tokens on, before from 104. Prompts in between are cut into other passes than before, so their last bits differ.

**Blocks of 64 rows** in place of 128, for narrow matrices that have fewer blocks than there are cores. Same bits. It helps less than the
idle cores promise: a block walks all 8,192 columns of the down matrix, however few rows it has. With more than 80 blocks it is slower.

| after a tool call (`raiko first`), ms until the first token | 100 tokens | 200 | 300 |
|---|---|---|---|
| 128 rows | 93.8 | 123.1 | 139.3 |
| 64 rows | **92.4** | **121.3** | **138.2** |

**No pass of its own for the last 5 tokens.** It was for a snapshot before the answer, in case a client leaves out the thoughts. Claude Code
went on behind the answer in 130 of 132 recorded turns, the other 2 knew nothing at all. With fewer than 1,024 new tokens it is left out.

**Half of the columns a block** for the down matrix, up to 320 tokens: a block walks 4,096 columns, and `read_low` adds the two sums. Not the
same bits. KL to the original with everything read in passes of 256, 9 texts, 5,805 tokens: 0.0250 before, 0.0251 after; agent and code
0.0118 and 0.0118, Hungarian 0.0666 and 0.0685. Sure tokens that differ: 20 and 27 of 4,807, 6 of the 7 more in one Hungarian text.
Whether to halve depends on the size of the whole pass. At first it did on the tokens left, and at the end of every long prompt only the
last one is: `raiko test` noticed that the last bits then depended on whether somebody looked at the layers.

| ms until the first token | 60 tokens | 100 | 200 | 300 |
|---|---|---|---|---|
| 64 rows | 78.3 | 92.4 | 121.3 | 138.2 |
| and no pass of its own | 64.1 | 79.1 | 105.9 | 123.6 |
| and half of the columns | **59.3** | **74.7** | **101.6** | **119.4** |

## Long contexts: the search, int8, a million tokens

**The search through the index was slow, not RAM** (`raiko lab -k choose`). At 504K tokens it took some 28 ms of a pass of 5 tokens.

- `choose_score` loads a key once for all 4 heads, with the next ones on their way: up to 20 times faster. `choose_best` has 8 scores of a thread on
  their way at once: 2 times. Together 28 -> 5.6 ms.
- **`choose_best` ran on one core for each token.** Now up to 16 GPU blocks each find the best 512 of their share, and one finds the best of those. That is exact:
  what is not among the best of its share is not among the best of all, and of equal ones the first wins in both steps. us a layer, 5 tokens a pass:

| tokens before | 65K | 212K | 504K | 992K |
|---|---|---|---|---|
| one block a token | 64 | 209 | 490 | 954 |
| 4 / 8 / 16 / 16 blocks | **34** | **57** | **73** | **102** |

**Keys and values in int8** (`--kv int8`, kernels/cells.rs): a scale for the 256 values of a head, 528 bytes a token in place of 1,024. First only the rounding
was built, to see what it costs. KL from the original model, the same texts as in "Against the original model":

| | tokens | f16 | int8 |
|---|---|---|---|
| 5 agent steps, 27 to 59K before | 1,978 | 0.0073 | **0.0072** |
| code and documents | 4,000 | 0.0309 | **0.0305** |
| 2 Hungarian answers | 901 | 0.0653 | **0.0614** |
| all: loss | 6,879 | 0.5754 | 0.5756 |

- The kernels then gave the same logits as that build to the last bit, for all 6,879 tokens.
- DSpine 2 keeps as many drafts: 3.65 tokens a round, 3.66 with f16.
- It costs some 0.1 ms a pass to unpack, 1%. So `serve` takes f16 if all of the context fits on the card with it.
- The first tokens of a text have a few very large values, which make the scale coarse for the others: a layer is off by up to 12% there. If the CPU rounds the
  same way it is 5.5%, with f16 2.9%.

**The same story of up to 600 tokens after a made-up text**, tok/s (from times with one digit, and the int8 texts are other ones):

| tokens before | f16, old search | new kernels | many cores | int8 | on the card, f16 / int8 |
|---|---|---|---|---|---|
| 214K | 104 | 128 | 143 | | all |
| 504K | 67 | 96 | 128 | **158** | 218K / 432K |
| 990K | 40 | 63 | 109 | **114** | 186K / 371K |

Reading 990,543 tokens takes 421 s with f16 and 359 s with int8. Three words hidden at 2%, 50% and 96% are found, and a fourth that is not there is not made up.

## The drafter: is there more in it?

- **It chooses among 98,304 common tokens and the 320 last ones**, not all 248,320: 292.6 -> **299.2 tok/s**, each of ten texts faster. In agent
  steps 0.66% of the tokens are not among them; the model's own head stays whole.
- **Why drafts are wrong** (`WHY=1 raiko walk`, 42,196 drafts in 15 agent steps): kept at depth 1 to 7, if those before were: .86 .78 .71 .65 .60
  .55 .51. 34% of all that is lost is where the model is over 90% sure. With IQ4_XS as the model the numbers are the same, 66.6% kept in both.

- **Another temperature for DSpine 2** than the model's 1, 19 texts, 54,712 drafts: 0.6 -2.2%, 0.8 -0.8%, 0.9 -0.2%, 1.1 -0.2%, 1.25 -1.1%. It is calibrated.
- **Where was the right token** when a round ended at a wrong draft? In the agent steps second or third in 39 to 45%, fourth to 20th in 32 to 37%, not listed in 12 to 13%.
  If training could save a third of the seconds and thirds, writing would gain 4 to 5%.

**Ruled out**, worked out from those recorded drafts with the times measured here (no copies, expected values, 15 agent steps):

| idea | result | what the test does not cover |
|---|---|---|
| training it for our quantized model | IQ4_XS and our 8/4-bit mix: 66.6% kept in both | the model in bf16, which does not fit the card |
| the copy's word where it is better than the drafter's | 0.0% in each of 15 texts. After 5 to 7 equal tokens the drafter is right in 82%, the copy in 62% | both mixed with weights. The better of both at every place, which nobody can know, would be +5% tokens |
| a second look once the first 3 drafts are known | +0.5% if it takes 0.8 ms and is as good as if the model had seen them | |
| another cutoff for two conversations | 0.25 is at the top: 0.2 -0.5%, 0.3 +0.1%, 0.5 -3.6% | |
| when a long copy gets a pass of its own | no rule is more than 0.1% away | long copies, which are rare in these texts |
| another temperature | see above, 0.9 to 1.1 cost 0.2% | one for each kind of text |
| a tree of drafts | each branch needs a recurrent state of 60 MiB and some 1.5 ms (estimate) | |
| words outside the smaller head | 1.3% of the places where it is surely wrong | other languages |

**Still open**, with what it would be worth for one conversation:

- A better drafter: closing 5% of every gap +1.3%, 10% +2.6%, 20% **+5.4%**, 30% +8.5%. First try: only its last part, on recorded states.
- A cheaper drafting step: if it took no time at all, +21%. So each 0.1 ms is some 0.8%, as much as in the pass.
- For two conversations: the last part, which chooses one token after the other, still runs for one and then for the other.

## The recurrent state, 64 tokens at a time (kernels/chunks.rs)

Token after token, each needs the state that the one before leaves. Written out for 64 tokens, the state before them is all
they need, and the rest is products of matrices, for the tensor cores. The idea is from NInfer Volta.

| us a token at 60K | |
|---|---|
| token after token, f32 | 21.7 |
| in chunks: triangles for both value heads one after the other 7.4, state 8.0 (spills 120 bytes) | 15.4 |
| triangles for both at once, they need the same products: 5.7 | 13.7 |
| **no spills** (`hidden`, or the compiler keeps every address in a register): 7.6 | **13.3** |

- Values are small enough for f16 as they are: the largest in any state after 60K tokens is 4.4, in v 4.5.
- Against f64 over 8,200 tokens: 2e-4 off in the middle, 7e-4 at worst, and no more at the end than at the start. Token after
  token it was 4e-6. f16 inputs cost that much everywhere else too, and against the CPU nothing changes: 94 tokens of 3,003
  off by more than 50%, 15 by more than 100%. Noise of 0.1% makes it 90 and 13.
- Passes may now have any length: the three rows of history that the next pass needs are copied aside. 7680 tokens a pass.
- Short prompts did not gain: 35 tokens 106 ms (114 before), 86 tokens 143 ms, 200 tokens 169 ms, 1012 tokens 316 ms.

## Drafts copied from the context

What followed the last time the text went the same way (src/engine/copy.rs) is tried if it promises more than the drafter keeps of
late. How far a match can be trusted is learned from the text. Temperature 0, tok/s, the text the same:

| | drafter only | with copies | copied tokens kept |
|---|---|---|---|
| rename things in a file, all of it as the answer | 340 | **407** | 1,347 of 1,372 |
| add comments to a file | 334 | **381** | 569 of 574 |
| explain a file and quote it | 203 | 208 | 203 of 322 |
| the six chat prompts | 201 | 201 | |

A pass of 8 tokens takes 19 ms, so 420 is the most there is. Longer passes would be next.

### Copies on real work

The prompts above were made up, and flattered copies. 15 steps from real sessions of an agent (27,000 to 59,000 tokens before them), 7 in
which it edits a file and 8 others, up to 500 tokens each. `raiko walk` on what was written there at temperature 1; at the same
places, tokens kept of 7:

| equal tokens before | edit: copy | edit: DSpine 2 | other: copy | other: DSpine 2 |
|---|---|---|---|---|
| 3 to 5 | 1.65 | 3.87 | 1.40 | 3.63 |
| 6 to 11 | 3.71 | 5.18 | 2.55 | 4.90 |
| 12 to 19 | 5.04 | 6.32 | 3.28 | 5.06 |
| 20 to 31 | 4.31 | 6.13 | 2.16 | 4.99 |

**The drafter keeps more, however long the match.** Rules worked out on the same texts, tok/s for edit / other, the second pair if all
wrong extensions that may happen do:

| | | |
|---|---|---|
| drafter only | 247.9 / 240.9 | |
| a copy instead from 6, 12, 20 equal tokens | 238 / 223, 244 / 237, 245 / 240 | |
| 8 copied tokens after the drafter's 7, from 8 equal tokens (its 7 count) | 250.7 / 240.3 | 248.4 / 238.4 |
| from 12 | 249.5 / 240.9 | 248.3 / 239.8 |
| from 12, and no drafter after a wide pass that was all right | 247.4 / 240.4 | 246.3 / 239.5 |

So: copies come after the drafter's 7 if 12 tokens are equal, and the drafter is left out only after two wide passes in a row were all
right, until one is not. That happens where a whole file is written again. The learned rates are gone. Measured, temperature 0, the
same texts token for token:

| tok/s | before | no copies | now |
|---|---|---|---|
| real, edits a file | 281.0 | 282.4 | **286.6** |
| real, others | 263.2 | **270.4** | 269.3 |
| whole file again (2 made up prompts) | 657, 516 | | 654, 514 |
| all 13 made up prompts | 289.3 | | 290.7 |

The 7 edits had 40 longer passes, which kept 197 copied tokens (4.9 each); the 8 others 22 and 78 (3.5 each). 5 passes went without the
drafter. One run each: differences below a percent say little.

### Where the time of real work goes (`raiko work MODEL IDS:IDS -d DRAFTER`)

The benchmark from here on: the same 15 steps, each written after three times at temperature 0, medians; the three texts must be the
same. Whose words the 15 steps are: the drafts above were scored on what raiko wrote, never on logged answers. The text before them is
the model's own in 2 of 15 and another model's in 12 (older than the first file of this one), and one is not known. DSpine 2 keeps
more than a copy in each of the three groups.

| tokens in the pass | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| of 1,244 rounds, % | 0.1 | 6.9 | 22.1 | 16.5 | 11.1 | 7.2 | 5.9 | 24.5 | 5.6 |
| of the time, % | 0.1 | 5.3 | 18.3 | 14.6 | 10.7 | 7.3 | 6.3 | **27.4** | 9.9 |

A round takes 15.73 ms: 3.33 for drafts, 12.33 for the pass, and 0.07 (0.4%) when the GPU does neither. The CPU has launched a whole
pass after 1.6 ms and then waits. 280.7 tok/s, the slowest and the fastest runs 280.2 and 280.9.

`raiko passes` weighs its times with these shares: "a pass of real work", one number for a change to a kernel.

**tok/s only compares versions that write the same texts.** After the change to the rows of `route` and `exact` (below) some sums are
rounded differently and the texts go other ways: 5,749 tokens instead of 5,491, 4.28 a round instead of 4.41, and 276.1 tok/s instead of
280.7, though passes of every size are faster. With the shares above and the times measured in each benchmark a round went from 15.69 to
15.57 ms (0.8%); on the same tokens (`raiko passes`) a pass gained 1.7%.

### What a token more costs: counted, and measured

Limits, `raiko lab -k limits`: a core does 1.00 swap between lanes a clock (a warp's), and two int8 products of 4 a lane. L1 cache and
shared memory give some 128 bytes a clock with 8 or 16 bytes a lane; L1 with 4 bytes a lane 60% of that, with 2 bytes 23%.

- **dense and coarse now add up all sums of a warp together** (`lane_sums`, 16 swaps for 16 sums, not 80; the same additions in the same
  order, so the same bits). Counted, 0.14 ms at 8 tokens for dense_2048 alone; measured 0.03, and 0.3 at 16. The swaps hid behind
  other waits.
- Twice the rows for each input read from shared memory: nothing. What grows is the products: 25 million for a token, 0.93 of 1.5 us.
- **mix: one warp did the inject row for all tokens** while 31 waited; now a warp a token. And the squares of all tokens are added up
  together. 1.77 -> 1.70 ms at 4 tokens, 2.01 -> 1.82 at 5, and nothing at 8 (2.10 -> 2.14). A pass of real work, new, old, new: 11.86,
  11.99, 11.87 ms.
- **No block starts late.** `raiko stamps` said so at 8 tokens because the clocks of the cores were set by the card's timer, and that
  was some us off (why is not known; the clock itself does not move, see below). They are now set by the grid barrier, from which all
  go on together: all blocks start within 0.4 us.

mix at 8 tokens, us, the middle block: first weight 8.4, inputs rounded 10.5, down done 16.3, met 18.0, low done 20.3, met 21.8, up done
25.7, end 26.7. For down 5.8 were measured and 3.8 counted (products 1.5, shared memory 1.9, swaps 0.4), before the inject row's change.

### The clock of the card

5.5 minutes of writing, 90,000 tokens, asked every 100 ms: **1380 MHz all the time**, the most there is, and nothing that limits it. 184 W
of 250. The core goes from 63 to 72 C in 3 minutes and stays there; the memory from 70 to 83 C, and 85 is the most it may have. Reading
long prompts is what takes 250 W. So cycles / 1380 (`raiko stamps` and counting; all other times are the GPU's events or the CPU's
clock) are right.

### Counted, not built

- **Tensor cores for 8 tokens in dense_2048.** The products of a launch take 7.5 us as int8 and 4.7 on the tensor cores. Making the
  weights f16 takes 2.7 us, and passing them through shared memory some 7. Better from about 28 tokens on.
- **Narrow loads.** All kernels searched for loads of 1, 2 and 4 bytes. In the large ones they are scales next to 16 byte loads, from
  memory: some 1 us of a dense_2048 launch's 46, while memory is the limit. No other case like spine_look.

### Fetching ahead

While a kernel computes, the memory could already bring the next one's weights to the L2 cache. A pass of real work, ms, all in one go:

| nobody | the blocks after `dense_4096`'s | after `down`'s | both | the 16 cores that `mix` leaves free | all three |
|---|---|---|---|---|---|
| 11.98 | 11.98 | 12.02 | 12.11 | **11.82** | 12.02 |

Kept: `mix` has 16 blocks more. They wait until its own weights are there (the grid barrier's counter tells) and then fetch up to 4 MB: the start of
`dense_2048`, all of `route`'s, or the start of the head. Not with one or two tokens, where `mix` is done before them.

**It first looked like 4%.** `dense` goes on by the number of blocks of the launch, so with 128 more of them 768 of 2,048 rows were left out,
in the lab test too. The suite said so; the timing had been believed before it.

**Since then `raiko passes` checks first.** All logits of 16 tokens in passes of 1 to 8 and 16, and of a token after them, must be the same to the last
bit for all sizes, and the same as in testdata/passes.txt. Otherwise it prints no times. Tried with that bug built in again: refused, the sizes 2 to
8 made other logits. A change that is meant to alter rounding needs a new line there, put in by hand once `raiko test` has passed.

Baseline of 2026-12-30: 286 to 290 tok/s in `raiko work` (three runs of nearly the same code; single runs differ by 1%), KL to the original 0.007
agents, 0.031 code and documents, 0.066 Hungarian.

### The head finds its candidates in 4 bits

The drafter has the head in 4 bits on the card. Now the model's passes use it too, if at most 20 tokens are wanted: the 256 best of the 4-bit
head, then their logits from the int8 rows, the same to the last bit as `dense` makes them. Simulated with the original model's last hidden
states of 9,881 tokens (code, documents, agents, Hungarian): all 20 best of the int8 head were among the 256, every time. The CPU gets 2 KB a
row, not 80. `logits` and more than 20 tokens still use the whole head.

**The safe version.** The first one trusted the 256. Now there are 512, and the pass asks the whole head too if the k-th best int8 logit is less than 2.5
above the most that any left out token has in 4 bits. The error of the 4 bits near the top, 11,481 tokens: 0.16 as standard deviation, 1.94 at
most in 88.9 million logits (code and documents; Hungarian 1.47, 27 to 59K of context 1.35).

| | whole head, of all tokens | without the odd test prompt | k = 1 |
|---|---|---|---|
| 256, margin 2.5 | 3.1% | 0.4 to 1.8% | never |
| 512, margin 2.5 | 1.1% | 0.1 to 0.9% | never |

`raiko heads` compares both on the GPU: 25,001 tokens (the last 1,600 of the 15 agent steps, Hungarian), none with other best 20, logits
included. There 21% of the passes asked the whole head, for tools and people wrote most of that text; where raiko writes, 3%.

Is it worth it? Taking turns in one go, 8 of the steps, tok/s: with 299.1, 298.4, 296.7, without 293.3, 293.8. So 1.5%.

Both together: `raiko test` with the same errors as before, 10 texts at temperature 0 and at 1 the same as before token for token. `raiko
work`, 5,749 tokens: a round 15.04 -> 14.76 ms, 284.2 -> **289.6 tok/s**.

### Ties

The first draft after a long prompt was sometimes as sure as before but for the last bits, with and without RAM. `spine_guess` takes 16 of 8,192 tokens,
and of two with the same logit whichever thread was first came first, so that a sum was added up in another order. The tokens were the
same; above temperature 0 the odds decide too, so a seed could in rare cases have written another text. Before the fix 6 of 8 runs differed from the
first, after it none of 9.

The rule everywhere: of equal ones the lowest number. Experts, blocks and the 4-bit head had it. The 20 best tokens had not where the last of them had the
same logit as the third of a lane, which top.rs leaves out. The drafter's last draw goes by the candidate's place, always the same one.
`raiko lab -k ties` makes ties up, 20 launches of each kernel, and finds both mistakes when they are put back. `raiko test` does the same run ten times.

### Against the original model

The 106 GB of bf16 in transformers' own layers, f32, one layer at a time; block selection written again in pieces and equal to the original
code to 8e-7. raiko reads the prompt in long passes and the rest in short ones (`raiko logits`). KL from the original to raiko, natural
logarithm:

| | tokens | loss, original | raiko | same best token | KL, mean / middle |
|---|---|---|---|---|---|
| 5 agent steps, 27 to 59K before | 1,978 | 0.354 | 0.353 +- 0.002 | 97.2% | 0.007 / 0.0001 |
| 5 pieces of code and documents | 4,000 | 0.693 | 0.702 +- 0.005 | 96.3% | 0.031 / 0.0005 |
| 2 Hungarian answers | 901 | 0.553 | 0.474 | 91.9% | 0.066 / 0.008 |

raiko wrote the agents' last tokens and the Hungarian ones itself, so its loss there is flattered; KL is not. Where the original is sure (a whole
unit ahead) it is the same token in 1,619 of 1,619 places of the agents' texts.

**Whose fault is the rest?** `raiko truth` works the GGUF out exactly, on the CPU. The worst text: original 0.220, the file 0.269, raiko 0.277, KL 0.067 for the
file and 0.072 for raiko. testdata/prompt.txt: KL 0.257 and 0.268. It is the file. (The original with its sums in other pieces is off from
itself by 0.0005.)

**No drift.** Two answers of 16,000 tokens, the last 790: after 15,000 tokens in short passes KL 0.015 and 0.008, after reading the same in long
ones 0.016 and 0.008. States, their log and snapshots are f32.

### 90 questions

The same as Strata had (multiple choice, AIME, code; temperature 0; the same file). Strata ends thoughts at 12,000 tokens with a sentence;
raiko does not, so 18 answers ran to 16,384 tokens without one. With the same cut:

| | right | choice | AIME | code | tokens |
|---|---|---|---|---|---|
| Strata | 65 | | | | 421,518 |
| raiko | **65** | 29 of 36 | 27 of 30 | 9 of 24 | 427,702 |

5 only Strata has, 5 only raiko. Without the cut 60.

### The n-gram table

The model looks up 16 rows of a table for every token. It is the second part of the GGUF and stays in RAM. The same weights on the card with
another table, KL to the original as above:

| | Q4, 11.5 GB | Q8_0, 21.8 GB |
|---|---|---|
| 5 agent steps | 0.0073 | 0.0071 |
| 5 pieces of code and documents | 0.0309 | **0.0141** |
| 2 Hungarian answers | 0.0653 | 0.0559 |
| all 12 | 0.0286 | **0.0176** |

It costs nothing once it is in RAM: 15 agent steps 290.4 tok/s with Q8_0 and 288.9 with Q4, which is noise; reading 60K tokens 5,201 tok/s. The
first long prompt after a cold start is read at 3,108, as the rows come from the SSD. ISTA-DASLab advises against Q4 for their files too.
The original is in BF16, 41 GB; not tried.

### The whole model in 3 bits

ISTA-DASLab's Q3_K (GSQ-RCO), 15.1 GB on the card instead of 24.5. Its formats were unpacked into the kernels' 6 bits, so this says something
about answers, not about speed. The same 90 questions, thoughts cut at 12,000 tokens, both with the Q4 table:

| | right | choice | AIME | code | tokens |
|---|---|---|---|---|---|
| ours, 4 to 6 bits | **65** | 29 of 36 | 27 of 30 | 9 of 24 | 427,702 |
| Q3_K | 61 | 29 | 25 | 7 | 415,833 |

8 only ours has, 4 only Q3_K: that can be luck. KL to the original on the agent steps is 0.030, ours 0.007, and that is not. 24 answers thought for
more than 12,000 tokens, 19 of ours, but only one of each repeats itself word for word. A penalty for repeating would not help. DSpine 2 drafts
for it as well as for ours. With kernels of its own a pass could be up to 1 ms shorter (calculated). Not built.

### The mixers' matrices in 6 bits (`--mixers 6`)

The first and last matrix of every mixer are Q8_0 in the file, 1.36 GB that each short pass reads. Made smaller from those 8 bits, a scale for 32
values. KL to the original with the Q8_0 n-gram table, and the time of a pass:

| | agent steps | code, documents | Hungarian | a pass |
|---|---|---|---|---|
| 8 bits | 0.0071 | 0.0141 | 0.056 | 11.80 ms |
| **6 bits** | **0.0088** | **0.0173** | 0.082 | **11.45 ms** |
| 5 bits recurrent, 6 attention | 0.0097 | 0.0221 | 0.086 | |
| 5 bits | 0.0149 | 0.0247 | 0.088 | |
| 4 bits, plain rounding | 0.0347 | 0.0562 | 0.178 | |

Where the original is sure, 6 bits choose the same token in 1,619 of 1,619 places of the agent steps, as 8 do.

**Agent steps: 302 and 312 tok/s in two runs, 290 to 294 with 8 bits.** Beware: other weights write other texts, and some are easier to draft. With
the times of a pass alone it would be 299. The three rows below it were fast for the same reason, or not faster at all.

- The scale is the best of 4 by squared error. Of 48 it was no better (0.0090 and 0.0173), and loading took 105 s, not 32.
- Long passes read with 8 bits at first, so both were on the card. They read the 6 bits now, see below.
- Made from the original bf16 weights instead of the 8 bits: see below.

### Long passes read the 6 bits too

`tile_six` and `few_six_*` take the planes that short passes use, so the 8 bits are no longer on the card. A block loads two halves of 512
values at once and unpacks one after the other.

| | 6 bits for writing only | 6 bits for all |
|---|---|---|
| 59,140 tokens | 5,214 tok/s | 5,185 tok/s |
| 128 tokens | 79-85 ms | 80-87 ms |
| KL, agent steps | 0.0088 | 0.0095 |
| KL, code, documents | 0.0173 | 0.0193 |

Tokens for which keys and values have room beside the drafter, with a context of 1M asked for, and 9K more in the ring:

| | f16 | int8 |
|---|---|---|
| before | 134K | 268K |
| 6 bits for all | 201K | 397K |
| and the drafter's embeddings in RAM (`--embed-in ram`) | 226K | 449K |

With 786K asked for it is 429K in int8. The embeddings in RAM: a kernel gets a row of 2 KB for each draft, 0.01 ms a draft in all, and writing
367 -> 363 tok/s.

A bug to remember: the first version stood still in every long prompt, at 100% and 54 W. `few_six_*` had an `if` around the loads for tokens
that are not there. With a count that 8 does not divide, a warp takes both ways, LLVM had copied `bar.arrive` into both, and all wait forever.
The lab had only tried multiples of 8, and the last layer of a long pass has a single token. It tries 1, 8, 21, 28, 53, 60 and 200 now.

### 6 bits from bf16, weighted by activations (`--mixers-file`)

Made offline from the bf16 weights (`mixers.py`) with per-column activation RMS recorded on separate agent (4 × 4096 tokens) and code (15,347
tokens) prompts at 8 bits. Channel RMS agrees closely between the two (cosine 0.991 at `mixer_in`, 0.965 at `mixer_out`), and weighting by
both together stays within 0.2–0.3% MSE of domain-specific weights, so one 1.04 GB safetensors file serves both. Recurrent value heads are
reordered by `spine_head` to match GGUF order before weighting `ssm_out` and before packing `ssm-in`'s `v` and `z` rows.

Relative weighted RMSE (`sqrt(MSE / signal)`) and % MSE reduction vs current Q8 -> Q6, evaluated on the combined agent+code RMS:

| | Q8 floor | Q6 from Q8 (now) | Q6 bf16, 4-step | Q6 bf16, 32-step | **Q6 bf16, weighted** | Q5 bf16, weighted |
|---|---|---|---|---|---|---|
| ssm-in | 0.00594 | 0.02382 | 0.02274 (-8.9%) | 0.02226 (-12.7%) | **0.02140 (-19.3%)** | 0.04397 (-10.2%) |
| ssm-out | 0.00605 | 0.02404 | 0.02302 (-8.3%) | 0.02253 (-12.2%) | **0.02087 (-24.6%)** | 0.04312 (-15.3%) |
| attn-in | 0.00645 | 0.02592 | 0.02471 (-9.1%) | 0.02425 (-12.5%) | **0.02344 (-18.2%)** | 0.04790 (-8.8%) |
| attn-out | 0.00594 | 0.02372 | 0.02266 (-8.7%) | 0.02217 (-12.7%) | **0.02061 (-24.5%)** | 0.04264 (-14.6%) |
| **all 4** | **0.00602** | **0.02411** | **0.02302 (-8.8%)** | **0.02254 (-12.6%)** | **0.02150 (-20.4%)** | **0.04421 (-11.1%)** |

KL to the original model (with 6-bit long passes too):

| | agent steps | code, documents | all 12 |
|---|---|---|---|
| 8 bits (floor) | 0.0071 | 0.0141 | 0.0176 |
| 6 bits from Q8 | 0.0095 | 0.0193 | 0.0246 |
| **6 bits from bf16, weighted** | **0.0087** | **0.0186** | **0.0220** |

5 bits weighted cuts Q5 MSE by 11.1%, but still has 4.2× the weighted MSE of 6 bits weighted (0.0442 vs 0.0215 RRMSE): dropped.

### IQ4_XS

unsloth's UD-IQ4_XS has the experts' gate and up in IQ4_XS and down in Q4_K: 20.5 GB, not the 25.1 of UD-Q4_K_XL. A code of 4 bits stands for
one of 16 values from -127 to 113. `prmt` takes four such codes at once and finds a byte for each, but only among 8, and a code of 8 more gives the sign
of the byte 8 times. If bits 2 and 3 of each code change places when the file is loaded, the two values that share a place have the same sign.
Then two `prmt` and an exclusive or give all 16 exactly (kernels/experts.rs, `LEVELS`). No table in memory.

`raiko bench MODEL -k experts`, all three launches for the 40 layers, ms:

| tokens | UD-Q4_K_XL | UD-IQ4_XS |
|---|---|---|
| 1 | 1.82 | 1.80 |
| 3 | 3.30 | 3.16 |
| 4 | 3.71 | 3.48 |
| 8 | 5.22 | 4.76 |

Long passes take the same way to f16: 59,140 tokens at 5,191 tok/s, 5,183 with Q4_K_XL.

| both with the Q8_0 n-gram table and `--mixers-file` | UD-Q4_K_XL | UD-IQ4_XS |
|---|---|---|
| tokens on the GPU with `-c 786432`, int8, drafter and images | 402,432 | **708,608** |
| the same with `-c 1048576` | 371,712 | **677,888** |
| KL to the original, agent steps | **0.0087** | 0.0121 |
| code, documents | **0.0186** | 0.0322 |
| Hungarian | **0.0666** | 0.1156 |
| sure tokens that differ, of 1,619 / 3,398 / 698 | 0 / 10 / 10 | 0 / 32 / 33 |
| 90 questions, thoughts cut at 12,000 tokens | 65 | 65 |
| of them choice / AIME / code | 30 / 26 / 9 | 29 / 25 / 11 |

6 questions only the one has right, 6 only the other.

### Five ideas that were right and did not help

Built for the kernels above, all with the same bits, ms of a pass one on top of the other. Before: 11.82.

| | |
|---|---|
| mix in blocks of 512 threads, with one meeting of all blocks, not two | 11.97. Faster for 1 or 2 tokens only |
| the recurrent kernel's idle cores fetch the next matrix ahead | 12.00 |
| gate_up's blocks take the next job when they are done | 12.03 |
| a second CUDA stream for choosing blocks, beside the first matrix | 12.69 |
| a draft's last 7 steps in one launch, not 42 | drafts 3.05 ms, before 3.01 |

A quick head in 2 bits needs the whole head for 79% of the tokens if the best 20 must be right, and heads of 512 or 768 dimensions (SVD) nearly
always.

### More drafts, or fewer?

- Drafting again after 7 good drafts (DLoop, arXiv 2610.07659) needs a drafter trained for it. If the second 7 were as good as with all inputs, it would
  still bring 0.3% at most: 14% of the rounds of edits and 9% of the others keep all 7, and it costs 12.4 ms.
- The limit of 0.3 with today's times: 0.25 gives +0.7% for agents and -0.9% for Hungarian, 0.2 about the same and -2.4%.

### The kernels of a draft

265 launches, 3.04 ms, of which reading matrices 0.92. (Watched, each launch takes some 1.9 us more; "the CPU, before a copy" is only
that.)

- **spine_look, 50 us five times.** Half of it was the end: each lane wrote 64 single values to places far apart. Now they meet in shared
  memory and are written 16 bytes at a time: 41 us.
- **spine_draw** looked for the 20 best of 256 one after the other. Now each candidate counts how many are better: 16 -> 12 us. What did
  not work for the experts works here, for there is only one row.
- A draft 3.04 -> 2.97 ms.
- **The float matrices in 4 bits.** Five that take one row were still bf16, 0.16 ms. Four of them (103 MB) are 4 bits now, their inputs
  int8: a draft 2.97 -> 2.90 ms. `raiko walk` on 19 texts, tokens a round before and after: edits 3.584, 3.577; others 3.400, 3.407;
  Hungarian 2.101, 2.103. With the same times for both, tok/s -0.2%, +0.2%, +0.1%.
- `raiko work`, all of today's kernels: the same 5,749 tokens, a round 15.49 -> 15.16 ms (drafts 3.33 -> 3.14, pass 12.11 -> 11.94), 276.1 -> **282.1
  tok/s** (runs 281.5 to 283.3).
- **Score fewer tokens?** The head takes 0.43 ms. Simulated on the walks: a token outside the list cannot be drafted, the model can still
  write it. The list: what Qwen4 wrote and read in the logs, then what is common in code, then the lowest numbers. tok/s (tokens a
  round):

| list | 7 edits | 8 other steps | 4 Hungarian answers |
|---|---|---|---|
| all 248K | 247.0 (3.58) | 238.0 (3.40) | 177.0 (2.10) |
| 64K | 250.0 (3.55) | 237.0 (3.32) | 177.4 (2.05) |
| 100K | 249.8 (3.56) | 239.2 (3.36) | 180.1 (2.09) |
| 131K | 248.9 (3.56) | 238.3 (3.36) | 179.6 (2.09) |

  Words from a Hungarian dictionary in the list change nothing. But two of the 15 steps come from the logs that the list was made of.
  With a list of 100K from public source code only: 249.3, 238.1, 179.2, so 0.9%, nothing, 1.2%. Not built.

## Three drafters

All are DFlash 2 with the same files and settings, so they load as they are. tok/s, copies on:

| | RadixArk (until now) | DBlaze-FT | **incoai** |
|---|---|---|---|
| four agent prompts with tools, six times, temperature 1 | 175 | 202 | **209** |
| the same once, temperature 0 | 190 | 210 | **217** |
| six chat prompts, temperature 1 | 187 | 192 | **200** |
| the same, temperature 0 | 198 | 200 | 199 |
| editing files, temperature 0 | 288 | 287 | 287 |

The cutoff (`-s`, how likely all drafts so far must be) hardly matters: 0.2, 0.27, 0.35, 0.45 give 201, 202, 200, 195 tok/s in
chat at temperature 1. It stays 0.35.

Prompts of fewer than 56 tokens are now read in short passes: 35 tokens 85 ms, not 117. At 60 the long pass is ahead, 132 ms
against 139, at 200 it is 169 against 437.

**Two more DFlash 2 drafters** (dari and universal, 31 December) are 14 to 16% slower than DSpine 2 on agent steps. In 39 to 45% of the places
where DSpine 2 is wrong, the right token is its second or third: more training could give some 4 to 5%.

**DSpine2, before porting it** (tencent/Qwen4-35B-A3B-DSpine2-b8 of Dec 25, their MLX code on the 5080). Our model wrote texts at
temperature 1 (top-p 0.95, top-k 20). At every fifth token both drafters gave their odds for the 7 tokens that then came, and
the product of min(1, theirs / the model's) up to each depth is the chance that so many are kept: the same places, no dice.
DSpine2 read raiko's own states, with all that int8 and Q4 do to them.

| tokens a pass with all 7 drafts | places, texts | incoai | DSpine2 | | 90% of resampled texts |
|---|---|---|---|---|---|
| agent prompts with tools | 402, 12 | 4.02 | **5.23** | +30% | +19 .. +44 |
| after 16K tokens | 189, 4 | 4.45 | **5.37** | +21% | +16 .. +26 |
| after 60K tokens | 60, 2 | 4.21 | **5.64** | +34% | two texts only |
| editing files | 150, 3 | 5.74 | **7.13** | +24% | +9 .. +50 |
| chat, thinking | 240, 6 | 3.36 | **3.49** | +4% | +2 .. +6 |
| chat, not thinking | 240, 6 | 3.64 | **3.99** | +10% | +4 .. +15 |
| chat after 5K tokens of chat, thinking | 200, 5 | 3.43 | 3.42 | 0% | -4 .. +3 |
| the same, not thinking | 200, 5 | 3.45 | **3.81** | +10% | +6 .. +14 |

The first run of this had DSpine2 lose chat by 8% and win agents by only 19%. The recurrent states were handed over in the order
of a GGUF, where the value heads that share a key head are 16 apart; the authors have them next to each other. Nothing failed, it
only drafted worse.

A pass of 8 with drafting is about 17 ms, so on agent prompts DSpine2 may take 5 ms longer to draft than incoai before nothing is
left of the gain, in thinking chat 0.6 ms. Editing gains less than it looks, as copied drafts already do much of that.

**The port, first step** (src/model/dspine.rs, `raiko spine`): all of it in plain Rust on the CPU, against the authors' MLX code in f32 on
three saved places (692, 2,433 and 16,122 tokens). All 21 drafts are the same, and none of the 53 steps in between is off by more
than 7e-6. With the heads in the wrong order one step is off by 100%, and the seven drafts are still the same: look at the steps.
MLX multiplies in TF32 on the 5080 unless MLX_ENABLE_TF32=0, which looks like an error of 1e-4.

**Second step** (kernels/dspine.rs, src/engine/spine.rs): the same on the V100 in 16 plain kernels, f32 throughout, the matrices in bf16 as they
came. The same 21 drafts, no step before the scores off by more than 2e-5; the scores by 3e-4, as they come from the model's own int8
head and not from a bf16 copy. Not fast yet: every matrix reads twice the bytes it has to, and the last part goes to the CPU for
each token. The order of the heads is in one place, `spine_head` in kernels/shape.rs.

**Third step**, live: the engine files what the drafter wants to know in rings of 32 rows by the token's position (the head's input, 7
mixer inputs, 5 index queries), so rows of rejected tokens are written over and the pass a token came with does not matter.
`raiko live` goes through a text with 1 to 16 tokens a pass of which 1 to 16 are right, from the first token, past 2,048 tokens and
once from a snapshot, and compares all inputs and the 7 drafts with a run without wrong tokens: 50 places, the same to the last bit.
It notices blocks that rejected tokens finished, a forgotten log, and the row after the last one kept.

| temperature 1, always 7 drafts, no copies | incoai | DSpine2 | |
|---|---|---|---|
| agent prompts, tokens a pass (some 1,200 tokens, other texts) | 3.46 | **4.37** | +26% |
| chat | 3.30 | 3.37 | +2% |
| agent prompts, tok/s | 217 | 106 | a draft takes some 26 ms |

**Fourth step**, fast: 29.5 -> 3.7 ms a draft. The matrices are int8, attention goes through the tensor cores, the last part draws its
tokens on the GPU instead of asking the CPU 7 times (that alone was 21 ms), and the model's own index scores choose the tokens.
The budget was 2.5 ms and the goal 2.8: not reached. The largest left: the head 0.77 (at the memory's limit), other matrices with
7 inputs about 1.0, the last part about 0.5, attention 0.32. 265 launches and copies.

What int8 costs in acceptance, tokens a pass in fixed texts at temperature 1, always 7 drafts (`raiko worth`; first line: Tencent's
code in f32, 393 / 240 / 150 / 187 places; the others stop at slightly different ones):

| | agent | chat | edit | 16K |
|---|---|---|---|---|
| f32, last part chooses among 1,024 tokens | 5.230 | 3.486 | 7.131 | 5.393 |
| f32, among 256 | 5.228 | 3.493 | 7.121 | 5.392 |
| f32, among 32 | 5.197 | 3.445 | 7.122 | 5.379 |
| raiko, int8, among 256 | 5.222 | 3.506 | 7.139 | 5.416 |

Real writing, temperature 1, no copies, 300 tokens for each of 8 agent and 6 chat prompts, one run each (texts differ, so some
percent mean nothing):

| tok/s | incoai, -s 0.35 | DSpine2 0.35 | 0.2 | 0.1 |
|---|---|---|---|---|
| agent | 239 | 255 | **259** | 250 |
| chat | **257** | 222 | 211 | 194 |

So agents gain some 7 to 8% and chat loses some 14%: there it keeps hardly more drafts and each round costs 1.5 ms more. incoai stays.
30.2 GB of the card with DSpine2 alone.

**Fifth step**, exact comparisons instead of runs. `raiko walk` makes both drafters draft at every token of 25 texts (5,016 tokens)
and times rounds of each size; `walk.py` adds up from the end of a text what a rule for the number of drafts is worth. It gives
4.53 / 3.52 tokens a round (agent, always 7 drafts) where writing gave 4.37 / 3.46: a sample at every fifth token gave 5.22, too
much, because real rounds start right after a draft that was wrong.

| tok/s, temperature 1, worked out | agent | chat | edit | 16K |
|---|---|---|---|---|
| incoai, own odds, 0.35 (as it is used) | 248 | 222 | 308 | 242 |
| incoai, table, 0.3 | 253 | 225 | 313 | 245 |
| DSpine2 int8, own odds, 0.35 | 273 | 205 | 353 | 266 |
| DSpine2 4 bits, table, 0.3 | 287 | 216 | 370 | 276 |
| the same with the saving of ended drafts, estimated | 290 | 219 | 371 | 277 |

- **4 bits** for the drafter's large matrices, and for a copy of the head that finds the 256 candidates (the model's own rows judge
  them): 3.67 -> 3.17 ms a draft, tokens a round 4.53 -> 4.54, 3.05 -> 3.03, 6.00 -> 5.96, 4.67 -> 4.65. A mask leaves a signed byte
  that is the value times 16, so nothing has to be unpacked. The small convolution matrices gain nothing and stay int8.
- **A table** of how often a draft is really kept, by depth and by how sure the drafter is, in place of its own odds: +1 to 2%.
  Between 0.2 and 0.4 the limit hardly matters.
- **The last part ends itself** below that limit: 3.17 ms with all 7 drafts, 2.91 with next to none.
- **CUDA graphs: no.** 100 small launches of one kernel take 1.2 us each in a graph and 2.0 one by one, but a real pass or draft
  gains 0 to 0.8% with 30 to 500 launches a graph: 7.17 -> 7.11 ms, 3.71 -> 3.71, 25.49 -> 25.41. Copies as nodes of the graph
  were in. Taken out again.

Real writing: at temperature 0 all 10 prompts give the text that raiko writes without drafts, with either drafter. 4 agent prompts
246 (incoai) and 280 tok/s (DSpine2), 6 chat prompts 249 and 235. At temperature 1 DSpine2 writes 273 and 234. Peak 30.2 GB.

**Is something wrong with chat?** DSpine2 gains 30% on agent prompts and next to nothing in chat. All checks so far gave Tencent's
code the inputs that raiko made, so a wrong input would not have shown. Two tests, both with Tencent's code in f32:

- *Each input broken on purpose* (agent / chat, tokens a pass): hidden of 5 tokens before -19 / -7%, the 5 mixer inputs -10 / -17%,
  the last three inputs -10 / -16%, those three reversed -2 / -8%, states of 5 tokens before -2 / -3%, transposed -12 / -15%,
  heads mixed up -8 / -12%, no states -4 / -6% (Tencent's report: 4.5% in chat), values shuffled -24 / -29%. Each one counts, and
  nothing is better than what raiko gives.
- *The original weights* (bf16, computed in f32, the layers of Hugging Face's transformers) over the same tokens, 14 texts.
  The inputs mostly differ by 8 to 27% in chat (one by 38%), by up to 50% in one agent text; it starts at 1% with the first tokens and is
  largest at single tokens, as the 4 bits of our model would do. Drafts from either (tokens a pass, places at every fifth token):

| | raiko's inputs | the original's | the original's, judged by its odds |
|---|---|---|---|
| chat, thinking | 3.485 | 3.450 | 3.480 |
| chat, no thinking | 3.877 | 3.877 | 3.959 |
| agent | 5.956 | 5.887 | 6.037 |

So the inputs are right, and 4 bits cost at most some 2%. The texts are raiko's, not the original's. Benchmarks at temperature 0, all
7 drafts, the first 400 to 500 tokens of each answer: GSM8K 5.48 (10 prompts), MT-Bench (40) 3.26 thinking and 3.04 not. Tencent reports
5.76 (math) and 3.96 (chat), counted at fixed places; writing gives some 10% less.

**Fewer rows** (`raiko rows`): no row looks at a later one, so with 4 or 5 in place of 7 the first drafts are the same to the last bit (1,440
rounds). A round of drafts takes 2.81 ms with 7, 2.54 with 5, 2.37 with 4. Where few drafts are worth trying, raiko prepares fewer: `rows` and `learn` in write.rs. Writing at temperature 0, the
same text, two runs each in turns: six chat prompts +0.3 to +2.9%, most where drafts fit worst; four agent steps -0.8 to +0.8%, which is noise; all
274.5 -> 277.6 tok/s.

The first rule began each answer with 5 rows, and two short agent steps lost 14 and 4%: nothing can be copied after fewer than 7 drafts, which
`walk.py` does not know. Now an answer begins with 7, goes back to 7 when all were right, and has 7 wherever the text repeats itself.

**Only DSpine2.** incoai's DFlash2 is out of raiko (the last commit with it: 507d952), and with it the copies of its inputs: 30.2 ->
29.9 GB at the peak, 10 of 10 texts the same. What is to beat stays: 253 / 225 / 313 / 245 tok/s for agent / chat / edit / 16K, with
a table, from `raiko walk`.

**Each input broken on purpose** is a check of its own now (`raiko spoil`, in `raiko test`), on the GPU's drafter with the 6 chat
texts of testdata/chat.txt, 402 places: old hidden -4%, old taps -20%, old last inputs -17%, those reversed -9%, the two states
swapped -15%, the keys of another layer -29%, its values -58%. Less than 1% is an error.

**Judging drafts as a block** (Sun et al.) and not one after the other keeps about 1% more tokens a pass at temperature 1: 3.145 ->
3.179 on agent prompts, 2.830 -> 2.857 in chat, the same drafts judged both ways 300 times each. At temperature 0 it is the
same thing.

## What a writing pass is made of (`raiko passes MODEL IDS`)

ms a pass at 5K tokens. Memory: the bytes a kernel has to read (and write) at 880 GB/s, worked out. 1, 2, 4 and 8 tokens use
8, 11.7, 22.4 and 37.5 different experts in a layer.

| | launches | 1 token | memory | 8 tokens | memory | over it at 8 |
|---|---|---|---|---|---|---|
| route: router, shared expert's first half, picks | 40 | 0.92 | 0.15 | 2.49 | 0.15 | **2.3** |
| mix: hyper-connections | 81 | 1.43 | 0.41 | 2.63 | 0.41 | **2.2** |
| experts' down | 40 | 0.70 | 0.30 | 3.49 | 1.37 | **2.1** |
| recurrent | 30 | 0.56 | 0.14 | 1.53 | 0.14 | 1.4 |
| experts' gate and up | 40 | 0.84 | 0.47 | 3.28 | 2.18 | 1.1 |
| attention | 10 | 0.44 | 0.05 | 1.42 | 0.38 | 1.0 |
| matrices of 2048 inputs, the head too | 41 | 2.11 | 1.75 | 2.76 | 1.75 | 1.0 |
| matrices of 4096 inputs | 40 | 0.81 | 0.41 | 1.13 | 0.41 | 0.7 |
| the rest | 53 | 0.55 | | 0.83 | | |
| all, watched | 375 | 8.34 | 3.7 | 19.5 | 6.8 | |
| the pass as it is | | 7.67 | | 18.9 | | |

### Again on 30 December, at 3 and 4 tokens

Most rounds in chat have few drafts. ms a pass at 5K tokens, by what is over the reading at 4 tokens; `raiko passes` prints it. 8, 21.6
and 27 different experts in a layer. Uploads and the rest are left out: 0.1 ms.

| | launches | 1 token | reading | over | 3 tokens | reading | over | 4 tokens | reading | over |
|---|---|---|---|---|---|---|---|---|---|---|
| mix | 81 | 1.39 | 0.42 | 0.97 | 1.70 | 0.44 | 1.27 | 1.77 | 0.44 | **1.33** |
| route | 40 | 0.65 | 0.15 | 0.50 | 0.76 | 0.15 | 0.61 | 0.82 | 0.15 | **0.67** |
| attention: attend | 10 | 0.44 | 0.05 | 0.39 | 0.81 | 0.14 | 0.67 | 0.85 | 0.19 | **0.66** |
| experts' down | 40 | 0.66 | 0.35 | 0.31 | 1.42 | 0.86 | 0.56 | 1.64 | 1.06 | 0.59 |
| experts' gate and up | 40 | 0.85 | 0.48 | 0.37 | 1.84 | 1.31 | 0.53 | 2.21 | 1.63 | 0.58 |
| matrices of 4096 inputs | 40 | 0.81 | 0.41 | 0.40 | 0.91 | 0.41 | 0.50 | 0.94 | 0.41 | 0.53 |
| matrices of 2048 inputs | 40 | 1.45 | 1.14 | 0.31 | 1.58 | 1.14 | 0.44 | 1.66 | 1.14 | 0.52 |
| recurrent | 30 | 0.38 | 0.09 | 0.30 | 0.47 | 0.09 | 0.38 | 0.50 | 0.09 | 0.41 |
| choosing blocks | 20 | 0.24 | 0.00 | 0.23 | 0.26 | 0.00 | 0.25 | 0.26 | 0.00 | 0.25 |
| the head | 1 | 0.65 | 0.61 | 0.04 | 0.69 | 0.61 | 0.08 | 0.71 | 0.61 | 0.10 |
| all, watched | 381 | 7.86 | 3.77 | 4.09 | 10.85 | 5.21 | 5.63 | 11.83 | 5.79 | 6.04 |
| the pass as it is | | 7.19 | | | 10.13 | | | 11.16 | | |

### Is it slow because all is cold? (`raiko replay MODEL IDS -t 1,3,4`)

The launches of a real pass with their arguments, done again: as in the pass, each kernel's in a row through all layers (its code is
warm, the weights are not), and one of them 40 times. us a launch at 3 tokens, before attention was changed:

| | launches | in the pass | in a row | the same | machine code, KB |
|---|---|---|---|---|---|
| mix | 81 | 21.0 | 20.0 | 17.4 | 21.1 |
| dense, 2048 inputs | 40 | 39.2 | 38.1 | 39.9 | 7.0 |
| recurrent | 30 | 15.6 | 16.4 | 13.3 | 25.2 |
| dense, 4096 inputs | 40 | 22.7 | 19.5 | 19.4 | 7.0 |
| route | 40 | 19.2 | 17.2 | 14.8 | 16.8 |
| experts' gate and up, 4 / 5 bits | 24 / 16 | 40.5 / 47.3 | 38.8 / 45.6 | 40.4 / 44.8 | 9.0 / 10.0 |
| experts' down, 5 / 6 bits | 16 / 24 | 32.5 / 33.6 | 32.8 / 33.8 | 32.9 / 34.1 | 5.8 / 5.9 |
| attention: attend | 10 | 79.6 | 83.0 | 82.5 | 29.8 |
| choosing blocks, two kernels | 20 | 12.8 | 10.8 | 10.8 | 28.3 |
| all, ms, without the events | | 9.82 | 9.44 | 9.21 | 190 |

1 token: 7.05, 6.81, 6.30 ms (166 KB of code). 4 tokens: 10.73, 10.23, 10.10 (199 KB). So cold code costs 0.2 to 0.5 ms of a pass
and cold weights 0.1 to 0.5: nearly all is the kernels' own.

### Attention with a clock at each step

A block of the old `attend` at 3 tokens, middle, us: 32 cells fetched 17.0, scores and softmax 3.0, values summed 1.1, the next 32
cells 14.5, 2.7, 1.0; 41 in all. Three quarters of it is waiting for cells, 2 bytes a thread at a time, twice in a row. And 198
blocks of 42 KB are more than the 160 that fit: 38 of them started 38 us late (at 4 tokens 104 blocks, at 8 368).

The kernel for long passes fetches all 64 cells of a share at once, 16 bytes a thread, and multiplies on the tensor cores. For the
same inputs, us a launch:

| tokens | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| `attend` | 43.7 | 55.6 | 88.1 | 93.1 | 144.5 |
| on the tensor cores | 13.5 | 21.7 | 28.2 | 33.1 | 45.0 |

Now short passes use it too, all of them, so a token's result still does not depend on the pass it came with. ms a pass for 1, 2, 3, 4,
8, 16 tokens: 7.19, 8.48, 10.13, 11.16, 15.46, 25.51 -> 6.83, 8.12, 9.55, 10.46, 14.47, 23.97. Its error given exact inputs is the old
one's; against the CPU 170 / 21 of 3,003 tokens are off by more than 0.5 / 1 (175 / 36 before). Worked out from the fixed texts,
DSpine2 with the table at 0.3, without the saving of ended drafts: agent 287.5 -> 297.7 tok/s, chat 216.4 -> 222.1, edit 369.7 ->
389.4, 16K 275.7 -> 291.0. Real writing at temperature 0: agents 280 -> 290, chat 235 -> 241, the text the same with and without drafts.

The check of long passes against short ones failed after this, for it looked at two tokens, and some 6% of all are far off by a
rounding that chooses another expert. Now it takes the middle one of 41: 0.147, with a limit of 0.2. With all positions of long
passes one too high it is 0.246.

### The clock at each step (`raiko stamps MODEL IDS -t 1,4`)

A third build of the kernels in which `stamp(i)` writes a block's clock. The clocks of the cores are put next to each other with the
card's timer, to about a microsecond. For all blocks of all launches of a pass, us from the first block's start on: the middle block /
the last one.

| mix | 1 token | 4 tokens | | route | 1 token | 4 tokens | | recurrent | 1 token | 4 tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| start | 1.0 / 3.4 | 0.6 / 1.2 | | start | 0.8 / 2.4 | 0.4 / 0.7 | | start | 0.4 / 1.5 | 0.5 / 0.8 |
| first weight | 6.7 / 9.4 | 8.1 / 9.2 | | first weight | 4.2 / 6.0 | 4.3 / 5.4 | | state | 4.0 / 5.2 | 5.5 / 6.2 |
| last weight, inputs | 6.8 / 9.5 | 8.2 / 9.3 | | last weight | 4.2 / 6.1 | 4.3 / 5.6 | | convolution | 7.4 / 8.7 | 10.1 / 11.0 |
| rounded | 7.5 / 10.1 | 9.3 / 10.4 | | rows done | 5.0 / 6.8 | 7.1 / 9.4 | | factors | 7.9 / 9.2 | 10.8 / 11.7 |
| down done | 8.5 / 11.2 | 12.2 / 13.4 | | last block: all in | 6.7 | 10.2 | | tokens done | 8.7 / 10.1 | 13.6 / 14.5 |
| all blocks met | 9.8 / 12.2 | 13.9 / 14.6 | | experts picked | 11.4 | 14.9 | | both halves met | 10.3 / 11.4 | 15.4 / 15.8 |
| low done | 10.6 / 13.3 | 15.7 / 17.1 | | end | 11.7 | 15.2 | | end | 11.0 / 12.2 | 16.2 / 16.5 |
| all blocks met | 12.1 / 14.5 | 17.6 / 18.2 | | | | | | | | |
| low here | 12.6 / 15.1 | 18.2 / 19.0 | | | | | | | | |
| up done | 13.1 / 15.6 | 19.8 / 20.7 | | | | | | | | |
| end | 13.9 / 16.4 | 20.8 / 21.6 | | | | | | | | |

No launch has more blocks than fit, and a block's loads come back together.

- **What mix loads, alone** (`raiko lab -k load`): 4.19 MB in 8.2 us, 4.9 if the L2 has them. Of those 2 are for launching, and 880
  GB/s would take 4.8. Each block's weights next to each other: 8.2. Warps that start at other places: 8.3. 80 blocks: 8.2. With the
  scales 8.5. So there is some 1.4 us to gain at most, and no order of the weights gains it.
- **mix loads the streams only where they are used**: with one token 31 of 32 warps loaded them for nothing. 3 tokens 1.70 -> 1.67 ms a
  pass, and fewer spilled registers. The pass: 6.81, 8.11, 9.54, 10.49, 14.43, 23.89 -> 6.82, 8.09, 9.42, 10.44, 14.26, 23.73 ms.
- **Picking the experts takes 4.7 us** in the last block, while all others are done. Done twice in a row there, the second time takes
  4.5: it is not code that is not in the cache yet, but one step waiting for the one before. Three other ways, route's ms at 1, 3 and
  8 tokens where it takes 0.63, 0.75, 1.04: sorting each lane's 8 and merging lists two by two, 0.85 at 1; counting for each value how
  many are larger, first in its warp and then among the 64 left, 0.59, 0.94, 1.24. Fewer steps that wait but more to do, and the old way
  picks for up to 8 tokens at once. All taken back.
- **Each warp read all of the input.** The rows of the router and of `exact` (bf16, the input as floats) were a warp each, so 8 warps
  read the same 8 KB, 64 KB for each token out of the L1 cache. Asking for the inputs early gained nothing: it was not the wait.
  Now each thread has 8 inputs for all 8 rows and the warps' sums meet in shared memory. ms at 1, 3 and 8 tokens: route 0.63, 0.75, 1.04
  -> 0.61, 0.70, 0.92; exact 0.15, 0.19, 0.32 -> 0.15, 0.16, 0.21. A pass of real work 12.23 -> 12.03 ms.
- **recurrent asked for the convolution's inputs only after the state was there.** All asked for at the start: the end 0.3 to 1.2 us
  earlier with stamps, but nothing in the pass (0.38 / 0.46 / 0.50 ms before and after). Taken back.

### Two agents at once (`raiko serve --turn`)

48K tokens each, 400 written, both asked at the same time. Seconds until the first and the second are done: one after the other 2.7 and 5.3,
in turns of 0.5 s 6.2 and 6.8, in turns of 2 s 2.7 and 5.4. Two seconds cost next to nothing, short turns a lot. Passes for both at once
would give 1.3 times as much at best (calculated). Not built.

### Going from one kernel to another costs nothing (`raiko lab -k switch`)

100 launches in a row, two or three kernels in turn against the mean of each alone, with shares of the L1 for shared memory from 1 to
48 KB, the same or different: -0.10 to +0.09 us a launch, for launches of 2 to 50 us (once +0.87 of 47). So neither the order of the
kernels nor their shared memory explains why real launches gained nothing from CUDA graphs.

### route and down, evened out

us a launch in `raiko bench MODEL -k experts`, for 1 and 8 tokens:

| route | 1 | 8 | |
|---|---|---|---|
| launching and counting blocks | 3 | 3 | |
| the router alone | 5 | 13 | |
| the shared expert's gate and up alone | 10 | **50** | on 16 blocks: 64 of the 80 cores had nothing of it |
| top 8 and the plan alone | 8 | 11 | |
| all of it | 21 | 64 | |
| shared expert on 64 blocks, weights loaded once for all tokens, gate_up rounds its h, the plan from a bitmap | 13 | **22** | |

| down, Q5 / Q6 | 1 | 8 | |
|---|---|---|---|
| 128 blocks of 16 rows | 17 | 81 / 80 | at 8 tokens the inputs take 50 KB, two blocks do not fit a core: two rounds (7 tokens: 51) |
| 79 blocks of 26 rows | 16 | 51 / 51 | |
| the next expert's weights on their way during this one | 15 | 50 / 49 | |
| a job's picks loaded at once | 15 | **46 / 47** | |

A pass: 7.67 -> 7.31 ms for 1 token, 18.88 -> 16.14 for 8. The same text to the last token.
Writing: chat 199 -> 215 tok/s at temperature 0, 200 -> 210 at 1; agent prompts 209 -> 230; editing 287 -> 322.

### The hyper-connections

`mix` cut short after each part, us until there. Every version loads all that the whole one does: without that, the last part got
the blame for up's weights.

| until | 1 token | 8 tokens |
|---|---|---|
| everything loaded | 9.2 | 9.1 |
| inputs rounded | 9.9 | 12.7 |
| down's products | 9.8 | 19.5 |
| all blocks met | 10.8 | 21.2 |
| sums and silu, met again | 12.9 | 25.6 |
| low vectors copied | 14.0 | 25.1 |
| up's products | 15.0 | 31.4 |
| streams and output | 15.9 | 30.2 |

A warp fetched its inputs from shared memory once for each of its two rows. ms a pass in `raiko passes`, for 1, 2, 4, 8 tokens:

| | mix | the pass |
|---|---|---|
| before | 1.42, 1.66, 2.01, 2.63 | 7.28, 8.75, 11.34, 16.11 |
| inputs once for both rows, the inject row out of the registers | 1.43, 1.55, 1.93, 2.45 | 7.32, 8.43, 11.18, 15.87 |
| streams written after the first meeting: 5 registers less | 1.40, 1.55, 1.83, 2.26 | 7.27, 8.40, 11.04, 15.67 |

Writing: chat 215 -> 222 tok/s at temperature 0, 210 -> 217 at 1, agent prompts 230 -> 237. The same text.

### The recurrent kernel for writing

It had a block of 1024 threads for each of the 32 heads: 32 of 80 cores. Now two blocks of 512 for a head. All that needs no
state comes first and for all tokens at once (convolution, norms, gates), and the loop shuffles once a token, as the one for
long passes did. The halves of a head meet once, for the norm of the output; only then is the log for taking tokens back
overwritten, as the other half may still be reading it.

| us a launch, 1 / 8 tokens | recurrent | ms a pass, 1 / 2 / 4 / 8 tokens |
|---|---|---|
| before | 18.6 / 50.9 | 7.27 / 8.40 / 11.04 / 15.67 |
| now | **12.8 / 22.5** | 7.11 / 8.20 / 10.65 / **14.86** |

Writing: chat 222 -> 236 tok/s at temperature 0, 217 -> 232 at 1, agent prompts 237 -> 242, editing 331 -> 345.

It rounds differently, so texts part after 3 to 107 tokens. Is it as good? Given the same input, every layer is exactly as far
off the CPU as before. And the old kernel with one gate changed by a ten millionth parts from itself after 0 to 187 tokens. Over
3,003 tokens against the CPU, both kernels as they are and nudged twice:

| | off by more than 50% | by more than 100% | middle error of the first quarter |
|---|---|---|---|
| old | 164, 139, 180 | 27, 23, 29 | 0.174, 0.176, 0.177 |
| new | 175, 176, 178 | 36, 28, 31 | 0.180, 0.173, 0.172 |

### Is anything hidden?

Six chat prompts at temperature 1, wall time of a round (12.0 ms, 1,295 rounds):

| | ms |
|---|---|
| the model: launching 1.0, then waiting 8.9 | 9.9 |
| the drafter: launching 0.3, waiting 1.8, picking on the CPU 0.06 | 2.2 |
| top 20, odds, judging, undo, copies | 0.09 |
| the drafter learns the kept tokens | 0.04 |

They add up to 2% more than the round, as short prompts are read with the same code. Nothing is missing. The clock was at 1380 MHz
in 83 of 84 samples, 173 W on average, 206 at most, and no reason for throttling: the 250 W limit is only met when reading.

The drafter's 74 launches, 2.3 ms: the head for 7 rows 0.77 (640 blocks), attention 0.38 (272), the MLPs' down 0.34 (256) and gate
and up 0.24 (480). 35 launches take under 8 us, 0.2 ms together. The model has few so small.

`draft_norm` looked slow there, 100 us on 8 blocks. It was the copy before it: 64 KB, of which 56 are the mask's embedding, always
the same. Now only the first row is sent, the table of positions is not worked out anew for each draft, and the two kernels with
one block a row have 1024 threads. All of that is worth 0.3%: 235.8 -> 236.6 tok/s in chat.

### Which cores wait? (`raiko analyze MODEL IDS -t 4 -d DRAFTER`)

Every kernel gets a stopwatch when it is loaded: each block notes its core, its start and its end. The launches of a real pass are done again
with the same arguments. 4 tokens, ms of all launches of a kernel, those with the most to win:

| | launches | time | reading | cores | busy | waiting for the last |
|---|---|---|---|---|---|---|
| mix | 81 | 1.81 | 0.48 | 80 | | |
| route | 40 | 0.68 | 0.16 | 80 | 41% | 0.38 |
| dense_4096 | 40 | 0.95 | 0.44 | 80 | 78% | 0.15 |
| choose_best | 10 | 0.22 | 0.00 | 4 | 5% | 0.24 |
| a draft's small steps, 13 kernels | | 0.85 | | 1 to 56 | 1 to 25% | |

Do not trust it for `mix`: done again it takes half as long again as in the pass. "Busy" differs between runs, the time does not.

What came of it, all with the same bits:

- `route` picks the experts as soon as the router's 33 blocks are done, not all 97: 8 tokens 0.84 -> 0.75 ms, 4 tokens nothing.
- 24 launches and copies fewer in a draft: 3.06 -> 2.99 ms. But the pass after it took 0.07 ms more, in two of two comparisons. Alone it takes
  the same. Not explained.
- Index blocks are chosen beside the first matrix, in one launch: 36 and 23 us one after the other, 46 together. We had hoped for 36. With the
  launch it needs more, 0.04 ms a pass.
- dense_4096 in 79 blocks of 416 threads: 0.02 to 0.03 ms less at 3 and 8 tokens, nothing at 4. Left as it was.

**Agent steps: 290 to 293 tok/s before and after.** The same program differs by 3 from run to run, so gains this small only show per kernel. The
idle cores are real, but most of these steps are too short to be worth a launch.

### Passes of 16

Only 1 to 8 or exactly 16. The matrices, the experts, the router and attention take all 16 at once, the hyper-connections and the
recurrent layers run twice over 8. The second half of a recurrent layer reads what the first half has logged and does not store
the state, or the first 8 tokens could not be taken back. The convolution's ring has 32 rows now, as 16 new ones would write over
the 3 that taking back needs. `down` has 144 input vectors: with their sums in 16 bits they take 93 KB of the 96.

| ms a pass, after 4,984 tokens | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| | 7.2 | 8.6 | 11.2 | 15.4 | **25.6** |

- The same to the last bit as passes of 8 over 600 tokens, also when 1 to 16 of them are kept and the rest taken back.
- Copied drafts ask for 16 if that promises 1.65 times as many tokens: rewriting a file 526 -> **600** tok/s, adding comments
  473 -> **516**, explaining a file 236 -> 234. The same text.
- Prompts are read in short passes up to 103 tokens (55 before): 60 tokens in 95 ms (123 in a long pass), 86 in 126 (143), 100 in
  146 (149), 120 in 172 (161).
- For the output matrix 80 blocks (2.20 ms a pass) are better than 160 (2.48): two of them do not fit a core.

**All sizes from 1 to 16, and nothing runs twice any more** (2027-01-01). neon wrote `mix` and `recurrent` for 9 to 16 tokens in one
launch: two groups of up to 8 tokens in the same blocks. `raiko two`, ms a pass with 6-bit mixers:

| tokens | 10 | 12 | 14 | 16 | tok/s at 16, if all are kept |
|---|---|---|---|---|---|
| before | 17.3 | 19.1 | 20.9 | 22.0 | 727.27 (when you see it) |
| `mix` in one launch | 15.8 | 17.8 | 19.4 | 20.9 | 766 |
| `recurrent` too | **15.4** | **17.2** | **18.7** | **20.6** | 777 |

- The same logits to the last bit, and the same states after taking back 0 to 16 tokens.
- Ordinary text gains nothing (277.5 -> 278.1 tok/s), its passes are shorter. It is for copied drafts and two conversations in a pass.

### Two conversations on the card (`raiko hot`)

With two agents every turn of 2 s began with a copy from RAM, and ended with a snapshot of 25 to 35 ms. Now the slots of each layer are cut
in two when a second conversation joins (src/engine/beside.rs): the first keeps the front where it is, the second gets the back, and its
states and index lie in between. One alone loses nothing. Two whole sets of buffers would have cost it 85,000 tokens of room.

| | before | now |
|---|---|---|
| until the first logits of a turn, 28K tokens before | 46 ms | **7 to 10** (the pass itself takes some 7) |
| two requests at once in `serve`, 1,404 and 1,500 tokens | 10.56 s | **10.35** |
| room for each of two, UD-Q4_K_XL / UD-IQ4_XS | | 188,416 / 332,800 tokens |

- 92 turns in mixed order, with drafts taken back, a third conversation, and some that outgrow their part: each the same to the last bit as alone.
- Whoever outgrows its part gets the whole card, and turns are then as they were before.
- Shorter turns cost more than the switch: 0.5 s +1.3%, 0.2 s +2.5% until both are done, and the first one is done 1 to 3 s later. So 2 s stay.
- It crashed when a long prompt of odd length came after two short conversations. Long passes read tokens in pairs, and the last one's
  partner has a cell that nobody wrote: it counts 0 times, but 0 times what is no number is no number. Where the other conversation's
  states had been there are zeros now. `raiko hot` had only even lengths and saw nothing; the race did.
- neon read the code and found six more bugs that no test had seen. The worst was older: a long pass gave up slots before it looked at its
  tokens. If it then refused them (a broken image), a conversation longer than the slots went on with 3.2 million wrong values and no
  error. And a request that was cancelled before its first pass left a snapshot of nothing, which fits every prompt. `raiko hot` now
  cancels, fails and refuses between turns, and was seen to fail with each of these two bugs put back.
- `Engine::reset` forgot only one of the two at first. `raiko test` saw it, the server never would have.

### Two answers in one pass (`raiko pair`)

Matrices, hyper-connections, experts and the head only know rows, so a pass can have tokens of both conversations on the card
(src/engine/pair.rs): first those of one, then the other's. Attention, recurrent states, the search and the n-grams run for each.

| tokens of both | 2 | 5 | 8 | 12 | 16 |
|---|---|---|---|---|---|
| two passes, ms | 12.90 | 16.28 | 18.96 | 25.09 | 26.27 |
| one for both | **8.81** | **12.01** | **14.49** | **19.74** | **23.15** |

- 56 passes of 14 shapes, drafts taken back in between: all logits and drafts are the same to the last bit as alone.
- Writing (src/engine/duet.rs), 20 answers, all the same text: by turns 288.7 tok/s, at once 333.4. Thoughts and chats 1.19 to 1.23x. Two that
  copy gain nothing, for a copy fills a pass by itself: then each has its own.
- In `serve`, two requests at once, s until both are done: lots of thoughts 13.5 -> **11.5**, two documents 10.2 -> 9.3, mixed 12.1 -> 11.2, where
  the first one is done after 7.5 and not 12.1. At first each still had its turn of 2 s before they were put together: 12.4 for the thoughts.
- Not yet: images, one drafting step for both.
- With the second study of the kernels (docs/SASS_STUDY_2.md) and block lists for each conversation, the same 20 answers: by turns 297.2 tok/s,
  at once **351.5**. In `serve`, before the last three kernels: thoughts **11.0** s, documents 8.6, mixed 10.7.
- Bugs that a review found after that, all fixed, and `raiko pair` with one text has the cases: the writer looked for each of the two again, and
  where one begins with all of the other and is just over twice as long it took the wrong one, a wrong answer without an error. After an image
  both failed, for its places were still there. At the end of the half card both were moved for each token.
- **One drafting step for both** (`Spine::draft_both`): their rows side by side, and what looks at the row before knows where the second one
  begins. A step of 7 rows takes 2.22 ms for one and 3.90 for both, all drafts as if alone to the last bit. The 20 answers: 351.5 -> 362.3 tok/s,
  and with the smaller head below **372.2**.
- Agents start with the same 7,360 tokens, so a short conversation was taken for an older state of the other one. One whose answer was stopped
  is now only gone on with by its own prompt.

### The second study of the machine code (docs/SASS_STUDY_2.md)

The drafter takes its blocks from the lists the model has just made, the search drops what cannot be among the best before it sorts, and most of
the drafter's small kernels got shorter. All logits are the same to the last bit.

| text | before | after |
|---|---|---|
| ten texts, tok/s | 284.2 | **294.4** |
| short ones | | +2.8 to 3.1% |
| 27K to 44K tokens | | +5.0 to 6.5% |

## Images

The image part is 27 layers, 1152 wide, that look at patches of 16x16 pixels. Each 32x32 pixels end as a token. It is a file of its own
(`--mmproj`), its weights are in RAM and go to the GPU a layer at a time, so it costs 0.27 GB there.

| image | tokens | ms |
|---|---|---|
| 640x400 | 240 | 109 |
| 900x600 | 532 | 161 |
| 1280x800 | 1000 | 275 |
| 3000x2000, made smaller | 1980 | 552 |

Some 90 ms of each are the weights on their way.

- Against the authors' code in floats (`raiko image`, `raiko eye`): the CPU's layers are off by 0.002% at most, the GPU's by 0.1 to 0.6%.
- Whole prompts with images against the original model (`raiko pictures`): the positions are exact, KL 0.03 to 0.14 in long passes. The same
  kind of prompt without images has 0.05 to 0.12.
- `raiko serve` is asked about 9 prompts: it finds the failed test in a screenshot, a row in a list of 10 pixel letters, and the button in
  the screenshot of a tool. The drafter goes on after an image as after text, 2.9 to 4.5 tokens a pass.

An image's tokens have numbers made of its file's hash, so the cache tells images apart without knowing what an image is. One is only
looked at when a pass reads it: in the next request of the conversation it costs nothing.

## Against other engines

[truetok](https://github.com/chenwainuo/truetok) asks some 200 tasks through the API and has results of a dozen engines on an RTX 3090, which reads
its memory about as fast as the V100. raiko ran with UD-Q4_K_XL, DSpine 2 and effort high, behind a small translator from OpenAI's API (1 run, 31
December 2026). The others have UD-IQ4_XS, which is smaller. Median tok/s, temperature 0:

| | agent | code | reasoning | everyday | reading | 1 / 4 / 8 at once | right, of 197 |
|---|---|---|---|---|---|---|---|
| seppia 0.6.4 | 370 | **585** | **530** | **308** | **7,660** | 258 / 269 / - | 143 |
| **raiko, V100** | **387** | 473 | 376 | 241 | 4,540 | 181 / 211 / 247 | 164 |
| Strata 0.2.30 | 362 | 368 | 323 | 239 | 3,178 | 194 / 208 / - | 156 |
| llama.cpp | 120 | 122 | 121 | 121 | 3,715 | 114 / 246 / - | 157 |

The original model in BF16 has 151 right, so a few more or less say nothing. raiko had 157 at first: the model often writes `True` for a tool's yes, and raiko
handed that on as a text. With several requests at once raiko only takes turns; the best engines there have twice the tok/s of one.

## Thoughts that go round in circles

626 recorded answers to hard questions (2.9 million tokens) have 10 that end in a loop, until something stops them. What is repeated is long: 95, 614, 825,
1121, 1195, 1551, 2178, 2541 and twice 3295 tokens. Nothing else in the first 360 answers, where it was looked for, repeats 128 tokens or more twice in a row. So `--loops`
ends thoughts after three copies of up to 512 tokens (and 128 tokens at least), or two of up to 4096. It finds the 10 and nothing else.

## How far off is far off?

Of 3,003 tokens 14 are off by more than 100% from the CPU's, 83 by more than 50%. A bug? The CPU with noise of 0.1% in every
layer's results (`raiko truth --noise 0.001`) is off from itself just as often: 13 and 90, at many of the same tokens. Some
places in a text are that touchy: a slightly different number, another expert, another answer.

## Kernel size

A scheduler keeps 12 KB of code. Loops over things in memory should stay loops (`times`): route_8 went from 120 KB to 25,
gate_up_4_8 from 54 to 7. Writing got 2% faster, no more.

## All together

Reading, with the drafter, tok/s. All three prompts have a fact hidden in them, and it is found.

| tokens | Strata | raiko, before the lab | first night | now | |
|---|---|---|---|---|---|
| 16K | 3,112 | 3,626 | 4,568 | **5,148** | +65% over Strata |
| 60K | 3,286 | 3,525 | 4,314 | **5,160** | +57% |
| 120K | 3,155 | 3,400 | 3,980 | **4,900** | +55% |

Writing: 202 tok/s at temperature 0, up to 407 where it copies.

Checks of this version: pairs against single tokens over 16,085 tokens, middle 9.5e-5, worst 3.3e-4. Taking tokens back is
exact to the last bit. Against the CPU (173 tokens, 8 blocks kept) the same as before the lab. Writing: 190 tok/s.

Where 60K tokens go now, us a token, 212 in all: attention 31.6, experts' gate/up 30.6, recurrent in 26.2, recurrent state
21.8, experts' down 19.2, mixer out 10.9, mix down 10.1, streams 10.0, mix up 9.1, gates 6.8, attention in 6.5, sorting
picks and the shared expert 6.2, sum 4.5, choosing blocks 4.3, recurrent prepare 3.4, scoring blocks 3.1, n-gram 2.7,
recurrent out 1.7, route 1.6, attention prepare 1.3, embedding 0.4, head 0.3.

A bug to remember: with 12 blocks a pair in the kernel but 16 in read.rs, tokens 0-31 of every 64 were wrong, 7,632 of
16,085. **The hidden facts were still found, and the check against the CPU was fine** (its prompt is too short to choose
blocks). Only `raiko pairs` saw it, and its middle error looked harmless. Now kernels/both.rs holds the number for both
sides, and `raiko pairs` fails if any token is off by more than 1%.

## Ideas not tried

1. Attention with fewer barriers, or two chunks in flight in shared memory.
2. Experts with few tokens (12 T/s, against 21 with many): several experts in a GPU block, or longer passes.
3. Attention: sort what a pair looks at into only the first's, both's and only the second's, and skip half the products in the
   first and last part. NInfer Volta does so for groups of 4.
