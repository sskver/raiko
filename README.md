<p align="center"><img src="logo.svg" alt="raiko" width="560"></p>

an inference engine in rust for one model on one card: Qwen4-35B-A3B on a Tesla V100 with 32 GB. the GPU kernels are rust too, and it
serves anthropic's API, so claude code can use it.

one model and one card means that every kernel is written for exactly these sizes. nothing else will run.

## features

- 4 to 8 bit weights from a GGUF, all of them on the card. the experts may be Q4_K, Q5_K, Q6_K or IQ4_XS
- images, in messages and in what tools answer
- drafts from DSpine 2, and copies of earlier text, that do not change what the model would write
- up to a million tokens of context: old keys and values live in RAM, and the GPU fetches what attention wants by itself
- conversations stay in RAM: coming back to one, or changing an old message, only reads what is new
- anthropic's messages API with streaming, thinking and tools. tool calls arrive while they are written
- the tokenizer and the prompt format are checked against the model's own code

on real steps of an agent, 28K to 56K tokens in, it writes some 300 tokens a second, and it reads a prompt of 60K tokens at some 5,100. a
short answer of a tool, 128 tokens, is read in 77 ms. a context can have up to a million tokens:

| tokens before | keys and values | writes a story, tokens a second | |
|---|---|---|---|
| 4K | f16 | some 165 | a story is harder to draft than code |
| 214K | f16 | 143 | all of it on the GPU |
| 504K | int8 | 158 | 432K of them on the GPU |
| 990K | int8 | 114 | 371K of them on the GPU. read in 6 minutes, and a new question then takes 4 seconds |

[LAB.md](LAB.md) has all measurements, and what did not work.

## build

```bash
nix develop --command cargo build --release
```

there is no need for the CUDA toolkit: rustc makes the PTX, and the driver does the rest. on nixos the driver is found with
`LD_LIBRARY_PATH=/run/opengl-driver/lib`.

## serve

```bash
raiko serve model.gguf -d DSpine2/model.safetensors
```

the second file of a split GGUF is the n-gram table. it stays in RAM, so a better one costs no speed: take the one in Q8_0 (22 GB) and not in Q4.
name it like the second part of your model, or link to it under that name. it brings the 4 to 6 bit file 38% closer to the original model
([measured](LAB.md#the-n-gram-table)).

unsloth's UD-IQ4_XS is 4.6 GB smaller than UD-Q4_K_XL and as fast. 709K tokens stay on the GPU with it, and not 402K (`-c 786432`, with
images). it is a little further from the original model, most of all in languages other than english ([measured](LAB.md#iq4_xs)).

the drafter is [tencent/Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8). without `-d` it works too, only slower.

| option | | default |
|---|---|---|
| `-c` | tokens there is room for, prompt and answer together, up to 1048576 | what fits into half of `--cache`, at least 131072 |
| `--kv-vram` | GB of the GPU for keys and values. If the context needs more, the old ones are in RAM | all, or as much as is free |
| `--kv` | keys and values in `f16`, or in `int8`, which takes half the memory and rounds a little. `auto` takes f16 if all of the context fits on the GPU with it, otherwise int8 | auto |
| `--mixers` | bits of the matrices around attention and the recurrent layers. `6` is faster and leaves 0.3 GB more of the GPU, `8` is what the file has | 6 |
| `--mixers-file` | pre-packed 6-bit mixer planes from bf16 (safetensors, made with `mixers.py`), closer to the original model and faster to load than re-quantizing Q8_0 | |
| `--embed-in` | where the drafter's table of embeddings is, 540 MB. `ram` costs 1% of writing speed. `auto` does so only if all of the context fits on the GPU then | auto |
| `--mmproj` | the image part, a GGUF of its own (take the one in BF16): the model sees images then. 0.27 GB of the GPU, 0.9 GB of RAM | |
| `--image-tokens` | larger images are made smaller, to so many tokens. one is 32x32 pixels, 1280x800 are 1000 | 2048 |
| `--cache` | GB of RAM for conversations | 8 |
| `--host`, `--port` | where it listens | 127.0.0.1, 8090 |
| `--key-file` | a file with the API key. needed if others than this machine can reach it | |
| `--effort` | how much the model thinks if a request does not say, or says `medium`, which the model does not have: `low`, `high` or `xhigh` | high |
| `--turn` | seconds: with several requests at once, each is written for so long, then the next. 0 writes each to its end | 0 |
| `--parallel` | how many take turns, others wait | 4 |
| `--thoughts` | ends the model's thoughts after so many tokens, or after three quarters of `max_tokens`, so that an answer follows. 0 never does. A request's `budget_tokens` counts if it is less | 28000 |
| `--loops` | ends the model's thoughts when they repeat themselves (`yes` or `no`) | yes |
| `--stats yes` | passes, drafts and the cache, for each answer | |
| `--mock yes` | a pretend model, to try the server without a GPU | |

then, for claude code:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8090 ANTHROPIC_AUTH_TOKEN=key CLAUDE_CODE_MAX_CONTEXT_TOKENS=131000 claude --model raiko
```

or anything else that speaks the API:

```bash
curl -N http://127.0.0.1:8090/v1/messages -d '{"max_tokens": 200, "stream": true, "messages": [{"role": "user", "content": "hi"}]}'
```

good to know:

- one answer is written at a time, and others wait for it unless `--turn` is set. changing between long conversations takes some 0.2 s, so
  turns should be a few seconds long
- images (PNG, JPEG, WebP, the first picture of a GIF) need `--mmproj`. they have to be in the request, raiko fetches nothing. one that
  cannot be read, or all of them without `--mmproj`, are left out with a note in the prompt that says so
- the model thinks at effort `low`, `high` or `xhigh`. `medium`, or none at all, becomes what `--effort` says, `max` becomes `xhigh`

`raiko` alone lists the other commands: checks against a slow reference on the CPU, benchmarks, and experiments. `raiko analyze` shows for each
kernel of a pass how long it takes, how many of the 80 cores have work, and how long they wait for the last one.

## thanks

to the projects whose ideas are in here, all named in [NOTICE](NOTICE).

## license

MIT
