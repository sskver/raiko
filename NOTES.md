# Notes

What bit us, so that it does not again. The numbers behind each are in LAB.md.

## Before calling a kernel done

- **Count the GPU blocks. The V100 has 80 cores.** Fewer blocks than that, and the rest idle; a few more than 80 that do not
  fit two to a core, and everything takes two rounds. It got us three times:
  - the top 8 of long passes, on too few cores
  - the shared expert, on 16 of 80: 50 of `route`'s 64 us
  - the experts' `down`: 128 blocks of 50 KB each, two rounds: 81 us, not 51
- **Shared memory: 48 KB a block at most, if two are to fit a core.** A jump between 7 and 8 tokens is the sign.
- **No spills.** `ptxas -v` tells. `hidden()` keeps the compiler from holding every address in a register.
- **Load a thing once.** Weights once for all tokens, inputs once for all rows a warp has, a job's picks all together.
- **Keep the order of sums**, or a token's result depends on what else is in the pass, and taking drafts back breaks.

## Before believing a number

- Time the parts apart before choosing what to fix. Our guesses, and the other Claude's, were often wrong.
- A kernel cut short loses the loads that nothing uses any more. Make it use them, or the next part gets the blame.
- `raiko bench` varies by about 6% from run to run. `raiko passes` agrees within 1%: let that decide.
- Break a check on purpose once. One that never fails proves nothing.
- `raiko test` after every change, and the text must stay the same to the last token.
