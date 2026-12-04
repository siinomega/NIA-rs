# NIA-rs

**A GGUF inference engine written mostly from scratch, in Rust, with a CUDA backend.**

[logo]: [https://github.com/adam-p/markdown-here/raw/master/src/common/images/icon48.png ](https://raw.githubusercontent.com/siinomega/NIA-rs/refs/heads/main/images/cover.jpg?token=GHSAT0AAAAAAERDUJFXCD5MOMMCTNRAJAFW2YTHJOQ)

NIA-rs loads a GGUF model, runs it on an NVIDIA GPU and chats with it from your terminal. The GGUF parser, the sampler, the chat templates and the CUDA kernels are written in-house; the goal is to understand every step between a `.gguf` file and the next token, while staying close to [llama.cpp](https://github.com/ggml-org/llama.cpp) in speed.

On an RTX 5070, NIA-rs generates text at **about 90 % of llama.cpp's speed** (median over 5 models).

![NIA-rs reaches 90% of llama.cpp's generation speed](docs/charts/02_percent_of_llamacpp.png)

> **Status:** personal project, under active development. It works on the models listed below; it is not yet a drop-in replacement for llama.cpp. See [Limitations](#limitations).

---

## Features

- **GGUF parser** with metadata and tensor inspection commands (`--info`, `--keys`, `--list-tensors`, `--tensor`…).
- **Transformer decoder** driven by the model's own metadata: GQA, RoPE (Llama and Qwen variants), RMSNorm, SwiGLU.
- **CUDA backend** (via [`cudarc`](https://github.com/coreylowman/cudarc), cuBLAS and NVRTC): kernels are compiled at runtime, weights stay **quantized in VRAM** and are dequantized on the fly.
- **Weight formats on GPU:** F16, Q8_0, Q4_K and Q6_K (so Q4_K_M files work).
- **One CUDA Graph per token:** the ≈ 260 kernel launches of a decode step are replayed with a single `cuGraphLaunch`. The position is read from GPU memory, so the graph is captured once and reused.
- **Multi-turn chat with a persistent KV cache:** only new tokens are processed at each turn. Chat templates for Llama 3, Qwen2.5 and Qwen3 (the `<think>` block of Qwen3 is removed from the history).
- **Sampling:** temperature, top-k, top-p, min-p, repetition penalty and seed.
- **Few dependencies, by design.**

### Tested models

| Family | Model | Formats |
|---|---|---|
| Llama 3 | Llama 3.2 1B Instruct | F16, Q8_0, Q4_K_M |
| Qwen2.5 | Qwen2.5 0.5B Instruct | Q8_0 |
| Qwen3 | Qwen3 4B | Q8_0 |

---

## Performance

Generation speed against llama.cpp, same GPU, same prompt, greedy decoding. Higher is better.

![Generation speed: NIA-rs vs llama.cpp](docs/charts/01_generation_speed.png)

| Model | NIA-rs (tok/s) | llama.cpp (tok/s) | NIA-rs / llama.cpp |
|---|---:|---:|---:|
| Llama 3.2 1B · Q8_0 | 311.2 | 343.5 | 91 % |
| Qwen2.5 0.5B · Q8_0 | 435.3 | 532.3 | 82 % |
| Llama 3.2 1B · F16 | 184.4 | 205.5 | 90 % |
| Llama 3.2 1B · Q4_K_M | 407.9 | 474.9 | 86 % |
| Qwen3 4B · Q8_0 | 99.7 | 106.6 | 94 % |
| **Median** | | | **90 %** |

Token generation is limited by memory bandwidth: each token requires reading all the weights once. Dividing the GPU's bandwidth by the bytes read per token gives a hardware ceiling that is the same for every engine. NIA-rs reaches **63 %** of it (median), llama.cpp **70 %**.

![Share of the hardware ceiling reached](docs/charts/03_hardware_ceiling.png)

NIA-rs on Llama 3.2 1B Q8_0 went from 69 to 311 tok/s in 16 days (coalesced GEMV kernels, native K-quants, then CUDA Graph).

![Evolution of NIA-rs on Llama 3.2 1B Q8_0](docs/charts/04_evolution_llama32_1b_q8.png)

### Prompt processing is the weak spot

NIA-rs still feeds the prompt **token by token**, while llama.cpp processes it in a single matrix pass. Prefill is **12 to 26 times slower**, which only matters for long prompts: a 2,000-token document takes roughly 4 to 20 s before the first word, against less than 0.2 s for llama.cpp. A batched prefill (GEMM) is the next big item on the [roadmap](#roadmap).

![Prompt processing: NIA-rs vs llama.cpp](docs/charts/05_prefill.png)

<details>
<summary>Benchmark method</summary>

- **Hardware:** NVIDIA RTX 5070 (12 GB), 647 GB/s measured memory bandwidth, GPU idle before the runs.
- **NIA-rs:** release build, prompt `Explain in three sentences why the sky is blue.` passed through the chat template, `--ctx 512`, greedy decoding, exactly 128 generated tokens, median of 6 runs per model.
- **llama.cpp:** build 10814, `llama-bench -ngl 99 -p 21,40 -n 128 -r 5`, re-measured right after NIA-rs. Each engine is compared to its own measurement of the day.
- **Correctness check:** on the 5 models, the text generated with the CUDA Graph is identical, character for character, to the text generated without it.
- **Date:** October 31, 2026. Numbers will move as the code does; the script that draws the charts is in `docs/charts/`.

</details>

---

## Getting started

### Requirements

- An NVIDIA GPU and a recent driver, with the CUDA Toolkit installed (NIA-rs compiles its kernels at runtime with NVRTC and uses cuBLAS).
- [Rust](https://rustup.rs/) (stable).
- A model in GGUF format (for example from [Hugging Face](https://huggingface.co/models?library=gguf)).

Developed and tested on Windows with an RTX 5070.

### Build

```bash
git clone https://github.com/<your-user>/NIA-rs
cd NIA-rs
cargo build --release
```

The binary is `target/release/nia-rs` (`nia-rs.exe` on Windows).

### Run

```bash
# Chat with a model
nia-rs -m Llama-3.2-1B-Instruct-Q8_0.gguf

# Chat with custom sampling
nia-rs -m model.gguf --temp 0.7 --top-k 40

# Inspect a model without running it
nia-rs -m model.gguf --info
nia-rs -m model.gguf --list-tensors
```

---

## Usage

```
nia-rs --model <FILE>
nia-rs --model <FILE> [OPTIONS]
```

With only `--model`, NIA-rs starts an interactive chat. The inspection options read the GGUF file and print what they find.

### Model

| Option | Description |
|---|---|
| `-m, --model <FILE>` | Path to the GGUF model. Required. |
| `--ctx <CONTEXT>` | Context size in tokens (default: `4096`). It is the maximum length of the conversation kept in the KV cache; a larger value uses more VRAM and cannot exceed the model's own limit. When the context is full, a new conversation is started. |

### Inspection

| Option | Description |
|---|---|
| `-i, --info` | Display model information (architecture, dimensions, context length…). |
| `-k, --keys` | Display the metadata keys. |
| `-d, --data` | Display the metadata values. |
| `-l, --list-tensors` | List all tensors (name, dimensions, type, size). |
| `-t, --tensor <TENSOR>` | Load and display a specific tensor. Only the first 50 values are shown by default. |
| `--full` | Display the complete tensor / metadata data instead of a truncated view. |

### Generation

These settings combine: `--temp` controls how random the output is, and the three filters narrow the list of candidate tokens before one is drawn.

| Option | Default | Description |
|---|---:|---|
| `--temp <VALUE>` | `0.8` | Sampling temperature. Lower values make the output more focused and deterministic, higher values more varied. |
| `--top-k <VALUE>` | `40` | Keep only the K most likely tokens. |
| `-p, --top-p <VALUE>` | `0.95` | Nucleus sampling: keep the smallest set of tokens whose cumulative probability reaches P. |
| `--min-p <VALUE>` | `0.05` | Drop tokens whose probability is below this fraction of the most likely token's probability. |
| `--repetition-penalty <VALUE>` | `1.0` | Penalize tokens that were already generated. `1.0` disables it; `1.1` to `1.2` is typical. |
| `--seed <VALUE>` | random | Seed of the random generator, for reproducible output. |

> Qwen3's documentation recommends sampling rather than greedy decoding, for example `--temp 0.6 --top-k 20 --top-p 0.95`. Greedy decoding tends to make its reasoning loop.

### General

| Option | Description |
|---|---|
| `-h, --help` | Display the help message. |
| `-V, --version` | Display the version. |

### Examples

```bash
nia-rs -m model.gguf
nia-rs -m model.gguf --list-tensors
nia-rs -m model.gguf --tensor <TENSOR>
nia-rs -m model.gguf --info
nia-rs -m model.gguf --temp 0.7 --top-k 40
nia-rs -m model.gguf --temp 0.8 --top-p 0.95 --min-p 0.05
```

---

## How it works

```
GGUF file ──► parser ──► ModelConfig (read from metadata)
                              │
              weights uploaded as-is (Q8_0 / Q4_K / Q6_K / F16) to VRAM
                              │
prompt ──► tokenizer ──► embedding ──► [ decode step = 1 CUDA Graph ] ──► logits ──► sampler ──► token
                                         RMSNorm · Q/K/V · RoPE · GQA attention · SwiGLU FFN
                                         (KV cache in VRAM, position read on the GPU)
```

- **Nothing is hard-coded for one model.** Dimensions, head counts, RoPE parameters and norm epsilon come from the GGUF metadata, prefixed by the architecture name.
- **Kernels are compiled at runtime** with NVRTC, one module per kernel family (GEMV, RMSNorm, RoPE, attention…).
- **Memory-bound decoding:** matrix-vector kernels read the quantized weights directly and dequantize in registers, so a Q8_0 model reads about a quarter of the bytes of the same model in f32.
- **Fewer launches:** the whole decode step of a token is captured once, at the second token, and then replayed. Run-to-run variance dropped from ±8 % to ±1 %.

---

## Limitations

- **Prefill is sequential** (see [above](#prompt-processing-is-the-weak-spot)).
- **Context shift is missing:** when the context is full, the conversation restarts from zero.
- **The model must fit in VRAM.** There is no CPU/GPU layer offload yet.
- **Limited coverage:** Llama 3.x and Qwen2.5 / Qwen3 are tested; other architectures and weight formats (Q5_K, Q4_0 on GPU, IQ quants…) are not supported yet.
- **NVIDIA only.**

---

## Roadmap

Ordered by expected impact on the benchmarks above:

- [ ] **Batched prefill** (GEMM over the whole prompt), which also speeds up rewriting the history after a Qwen3 `<think>` block.
- [ ] Move the remaining per-token work into the graph: argmax on the GPU, final RMSNorm and `lm_head`, embedding lookup on the GPU, persistent per-layer buffers.
- [ ] Faster F16 and Q4_K GEMV kernels (the largest remaining gaps to llama.cpp).
- [ ] Context shift.
- [ ] More weight formats (Q5_K, Q4_0, IQ4_XS) and more architectures.
- [ ] Layer offload for models larger than the VRAM.
- [ ] Own BPE implementation, for even fewer dependencies.

---

## Reports

The engineering reports behind these numbers (profiling, kernel diagnosis, benchmark protocol) are in [`docs/`](docs/).

## Acknowledgements

[llama.cpp](https://github.com/ggml-org/llama.cpp) and the GGUF format by Georgi Gerganov and contributors: the reference NIA-rs is measured against.

## License

_To be defined._
