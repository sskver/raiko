# Notes

What bit us, so that it does not again. The numbers behind each are in LAB.md.

## Before calling a kernel done

- **Count the GPU blocks. The V100 has 80 cores.** Fewer blocks than that, and the rest idle; a few more than 80 that do not
  fit two to a core, and everything takes two rounds. It got us four times:
  - the top 8 of long passes, on too few cores
  - the shared expert, on 16 of 80: 50 of `route`'s 64 us
  - the recurrent kernel for writing: one block a head, 32 heads. 51 us, 23 since
  - the experts' `down`: 128 blocks of 50 KB each, two rounds: 81 us, not 51
- **Shared memory: 48 KB a block at most, if two are to fit a core.** A jump between 7 and 8 tokens is the sign.
- **No spills.** `ptxas -v` tells. `hidden()` keeps the compiler from holding every address in a register.
- **Load a thing once.** Weights once for all tokens, inputs once for all rows a warp has, a job's picks all together.
- **No `if` around barriers either.** When threads of a warp take both ways (e.g. a task whose `count` is not a multiple of 8), LLVM can copy `bar.sync` or `bar.arrive` into both branches and the block hangs; `barriers.rs` looks for that in every build, which fails then.
- **Keep the order of sums**, or a token's result depends on what else is in the pass, and taking drafts back breaks.

## Before believing a number

- Time the parts apart before choosing what to fix. Our guesses, and the other Claude's, were often wrong.
- A kernel cut short loses the loads that nothing uses any more. Make it use them, or the next part gets the blame.
- `raiko passes` charges a copy to the kernel after it. Look at what comes before a kernel that seems slow.
- Two layouts can differ in the order of heads alone. Nothing crashes, results are only a little worse. Compare every step with
  the original, not just what comes out at the end.
- Compare on the same tokens. Eight tokens further on, other experts are picked, and a pass takes 4% longer.
- Look that the build worked: a failed one leaves the old program, which then compares as exactly equal.
- `raiko bench` varies by about 6% from run to run. `raiko passes` agrees within 1%: let that decide.
- Break a check on purpose once. One that never fails proves nothing.
- `raiko test` after every change. If the order of sums is the same, the text must be too, to the last token.
- If the rounding did change, the text will. Then nudge the old kernel by a ten millionth and see if it moves as much. One
  count of far-off tokens says little: the same kernel gives 23 to 29.

## Around the repository

- A worker session of Claude Code in its protected mode leaves empty `.env`, `package.json` and the like behind, all in
  `.git/info/exclude`. Its `.git/commondir` keeps Nix from finding the repository: remove that one.
- A lab test with one small kernel said that CUDA graphs save 40% of each launch. In real passes they saved nothing: time an idea in
  the real thing before building on it.
- Judge drafts at every token, from the end of the text backwards (`raiko walk`). Every fifth token flatters, for real rounds
  start where the last draft was wrong.
- A test that feeds a copy of the program with the program's own inputs cannot find wrong inputs. Break each on purpose
  (`raiko spoil`): what costs nothing is a bug. Or ask somebody else's code for them.
- Kernels are loaded under names put together from parts ("exact" + "_" + tokens). A text search does not find who uses them.
- After a failed build the old binary is still there, and tests of it pass. Look for "Finished" and the file's time.
- Before writing a faster kernel, try those that raiko has for other sizes: the one for long passes was three times as fast.
- A limit in a check needs a deliberate small bug to prove that it is tight enough.
- A condition on the thread's number in a helper needs `hidden` too, or the block hangs (`stamp` did).
- The first run of new kernels includes some 30 s of the driver's compiler. A short time limit looks like a hang.
- A kernel that seems faster than its reads allow, or reads less than before, is wrong until the tests say otherwise: `exact` without
  its loop over the rest of the rows left half of the n-gram's out, and passes "gained" 10%.
- Blocks added to a launch change `blocks()`, and with it every loop that goes on by it.
- Nothing about speed is told to anybody before `raiko test` has passed. (4% became 1.4%.)
- Comparing answers with another engine: the same limit for thoughts first.
