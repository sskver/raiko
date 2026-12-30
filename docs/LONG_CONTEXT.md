PLAN: LONG CONTEXT UP TO 500K+. After the quality test, stage by stage.
Reference: engine/src/kernels/cuda/kv_stream.cu in the Strata fork.

STAGE 0, measure
- VRAM per context token: KV, picking keys, drafter. Longest context today.
- From real sessions: distinct blocks per layer per pass, and the miss rate
  for a VRAM cache of 5K, 8K, 16K and 32K blocks per layer.
- Pinned RAM to GPU speed, copied by a kernel in aligned 128-byte pieces.
  If it's well under 12 GB/s, check the IOMMU: Strata's notes have a
  system going from 7.7-9.2 to 12.3 GB/s with iommu=pt.

STAGE 1, int8 KV, everything still in VRAM
- One scale per 64 values, as in Strata. Compare loss and KL with FP16 KV,
  also at 60K+. Same format for every pass size.
- Block numbers 32-bit everywhere. 16 bits end at 262,144 tokens.
- Attention finds blocks through a table, even while all are in VRAM.

STAGE 2, RAM behind it, for writing
- All finished blocks live in pinned RAM. VRAM keeps the picking keys, the
  newest blocks and a hot cache as big as fits.
- Per layer: pick -> look up on the GPU -> copy misses with a kernel ->
  attention. No CPU in between.
- Evict the longest unused. Never evict a block this pass needs. The cache
  must hold all blocks of a 16-token pass.
- Copy a block to RAM only once its 4 tokens are accepted for good, so
  undoing drafts never touches RAM.
- Test: same output bit for bit with a tiny cache, a huge one and none.

STAGE 3, reading prompts
- Load the next attention layer's blocks while the recurrent layers before
  it run. Without overlap, a 7,680-token pass at 250K would wait ~0.2 s for
  int8 KV, on top of ~1.5 s.

PICKING KEYS at 500K: 0.64 GB in FP32, ~0.7 ms per pass just to scan. In
FP16 half of both, but test that the picks stay the same.

SHARED WITH THE API AGENT: use one block layout for RAM and the session
file, so saving a session is just writing that memory to the SSD.

ADD TO THE LONG CONTEXT PLAN: one or more sessions, up to 500K each.

- Keep everything that belongs to a session in one struct: tokens,
  recurrent state, picking keys, newest blocks, block table, drafter state.
- One hot cache for all sessions. Each slot stores session + block, and
  the longest unused goes first, whoever owns it. A session alone can use
  the whole cache.
- Guarantee each active session a minimum: the blocks of one 16-token pass.
- Reading a prompt must not fill the hot cache, or it throws out the other
  session's blocks. Use a separate small buffer for prompt loads.
- Taking turns, no batching yet:
    both writing: switch every few rounds
    one reading: after each prompt pass (~1.5 s), let the other write for
    about as long
  Only switch between passes. The splits stay the same, so each session's
  output stays bit-identical to running alone. Test exactly that.
- An idle session can move its picking keys to RAM (~0.3 GB, ~30 ms to
  bring back) and later to the SSD.
- Number of sessions and max context are settings. At startup, work out
  what fits and print it. Refuse a setting that can't fit, don't crash.
