# Lumina-Engine

> 🌐 [中文](README.md) | **English**

> A Windows x86-64 inference / compression / training engine built on llama.cpp b-10991: dedicated CPU kernels for **Bonsai Q1_0**, support for the **PrismML ternary (Q2_0) `prism.hadamard.*` weight rotation**, plus **Vulkan acceleration, automatic device policy, lossless compression, and QLoRA training** for a wider range of models.

![Build](https://img.shields.io/badge/build-45-blue)
![llama.cpp](https://img.shields.io/badge/llama.cpp-b10991-green)
![Platform](https://img.shields.io/badge/platform-Windows%20x86--64-lightgrey)
![License](https://img.shields.io/badge/license-AGPL--3.0-orange)
[![Support on Afdian](https://img.shields.io/badge/Support-Afdian-ff69b4)](https://afdian.com/a/lumi_380)

[Quick start](#quick-start) · [Optimization scope](#optimization-scope) · [Benchmarks](#benchmarks) · [Docs](wiki/Home.en.md) · [Contributors](CONTRIBUTORS.md#english) · [❤ Support](#support-this-project)

**At a glance:**

- **What it is**: an enhanced fork of llama.cpp b-10991. The core is a highly optimized pure-CPU path for `GGML_TYPE_Q1_0` (1.125 bits/weight); the same delivery also includes general inference acceleration, lossless GGUF compression, and QLoRA training for quantized models.
- **Who it is for**: anyone who wants to run 1-bit models cheaply on a regular Windows machine; anyone using Q4_K / Q8_0 models for inference, compression, or fine-tuning; and anyone who needs long-context training on an 8 GB machine.
- **What is different**: it goes beyond "it runs" — Q1_0 prefill is up to **+43%** faster and token generation **+30%** faster; a Q4_K model can be compressed losslessly to **94.28%** of its original size; quantized models can be QLoRA-tuned on pure CPU, and 32K context training fits in 8 GB of RAM.

**Fastest way to run it (model already available):**

```bat
cd /d C:\Lumina-Engine\Lumina-Engine-Bin
Lumina-Engine-cli.exe -m ..\Bonsai-8B.gguf -p "Hello, introduce yourself." -n 128 -t 6
```

> No model yet? Read the prerequisites in [Quick start](#quick-start).

---

## Table of contents

- [Why this exists](#why-this-exists)
- [Features](#features)
- [Optimization scope](#optimization-scope)
- [Quick start](#quick-start)
- [Common workflows](#common-workflows)
- [Agent skills (Build 41)](#agent-skills-build-41)
- [Automatic context compaction (Build 40)](#automatic-context-compaction-build-40)
- [Desktop MCP tools (Build 37+)](#desktop-mcp-tools-build-37)
- [Qwen3.5 tool-call parsing (Build 39)](#qwen35-tool-call-parsing-build-39)
- [Benchmarks](#benchmarks)
- [Automatic device policy (CPU / GPU)](#automatic-device-policy-cpu--gpu)
- [Compatibility](#compatibility)
- [Build from source](#build-from-source)
- [Environment variables](#environment-variables)
- [Architecture and layout](#architecture-and-layout)
- [FAQ](#faq)
- [Changelog](#changelog)
- [Documentation](#documentation)
- [Support this project](#support-this-project)
- [Contributing](#contributing)
- [License and acknowledgements](#license-and-acknowledgements)

---

## Why this exists

Every weight in Bonsai-8B is 1-bit (`Q1_0`: 128 weights share one fp16 scale), so the model is only **1.07 GiB** and looks lightweight. On a CPU, however:

- **Token generation (tg)**: every token requires reading all 1.07 GiB of weights once → **memory-bandwidth bound**. On single-channel DDR4 the theoretical ceiling is only ~15.7 tok/s.
- **Prompt processing (pp)**: weights are reused → **compute-bound**, with almost all the time spent in the `Q1_0 × Q8_0` dot-product kernel.

The upstream generic Q1_0 kernel converts to float every 32 weights and does not exploit the structure of binary weights. Lumina-Engine redesigns this path:

| Optimization                                          | Result (local i5-10400, single-channel 8 GB)                         |
| ----------------------------------------------------- | -------------------------------------------------------------------- |
| per-128 activation quantization + register-tiled GEMM | pp **+28.5% ~ +42.5%**                                               |
| Single-column GEMV (token generation)                 | tg **+12% ~ +14%** (12 threads)                                      |
| Binary lookup table Q1LUT (enabled by default)        | tg **+30%**; pp512 **+26%**, pp2048 **+57%**                         |
| 14 CPU microarchitecture variants                     | one prebuilt package picks the best kernel for almost any x86-64 CPU |

> All numbers are **same-session A/B ratios**. The test machine uses single-channel memory, which caps absolute tg throughput; on dual-channel / higher-bandwidth platforms the gain gets closer to the kernel-level improvement.
> 
> The above focuses on the Q1_0 path. See [Optimization scope](#optimization-scope) for general improvements such as Vulkan, lossless compression, and QLoRA training.

---

## Features

- **1-bit-specific kernels**: per-128 activations (Q8_128), 2×4 register tiling, single-column GEMV, VNNI (`vpdpbusd`), and `vpsignb` — **strictly isolated** to the Q1_0 + AVX2 path, with zero impact on other models.
- **Optimizations beyond Q1_0**: 14 CPU variants, the Vulkan backend and automatic device policy, lossless GGUF compression, QLoRA for quantized models, and long-context training memory optimizations all cover a wider range of models and quantization types.
- **True binary lookup (Q1LUT)**: exploits the symmetry `T[c ^ 0xf] = -T[c]` to build only half the table. tg uses the lookup path by default; pp switches to it automatically when `ne11 >= 8`. Disable everything with `GGML_Q1_LUT=0`.
- **Numerically lossless**: Q1_0 bit operations are exact; 47/47 backend tests pass, perplexity is in the same range as the generic path (difference < 0.2%), and greedy decoding matches.
- **One package, 14 CPUs**: SSE4.2 / Sandy Bridge / Haswell / Skylake-X / Ice Lake / Alder Lake / Zen 4 / Sapphire Rapids… selected automatically via CPUID at runtime.
- **Automatic CPU / GPU decisions**: pure CPU without a GPU; operator offload on integrated GPUs; full-layer offload on discrete GPUs; MoE models automatically avoid the "more offload, slower" trap.
- **Lossless model compression**: the `.gguf.lumina` container separates the `d/dmin/scales` fields of Q4_K / Q6_K from the weight streams and then applies DEFLATE (F32 tensors are compressed separately). For `SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf`, 2.63 GB → 2.48 GB (**94.28%**), with a byte-identical SHA-256 after decompression.
- **Built-in training engine**: `Lumina-Engine-train` performs **QLoRA** directly on Q4_K / Q8_0 / Q1_0 / Q2_0 quantized models, with JSONL datasets, checkpoints, resume, MoE expert adapters, and long-context training on an 8 GB machine (attention recomputation during backward + dataset mmap; ~3.5 GiB at `-c 8192`, ~4.0 GiB at `-c 32768`, which is tight for 8 GB - see `HANDOFF.md` Build 30).
- **One-command delivery**: `build-bin.bat` builds the MSVC + Clang trees and assembles the runtime directory; no manual DLL copying.
- **Agent skills (Build 41/42)**: compatible with the codex / claude / agents skill directories (including the Lumina-specific `~/.Lumina/skills`, which `--skill` now creates empty on first start); load them with `--skill`. The model only sees the `name + description` catalog first and receives the full `SKILL.md` when it calls the `skill` tool. CLI and WebUI both supported.
- **Automatic context compaction (Build 40)**: when 95% of the context window is in use, the older conversation is condensed into a structured summary while the last quarter of the window is kept verbatim; CLI and WebUI both support it, the full history is never deleted, and the CLI can force it with `/compact`.

---

## Optimization scope

Not every change is 1-bit-only: the Q1_0 kernels are strictly isolated, while the remaining optimizations apply to more models and quantization types.

| Optimization                                                           | Scope                                                                                   |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| per-128 activations, tiled GEMM, single-column GEMV, Q1LUT             | **Q1_0 only** (Bonsai family); non-Q1_0 paths are untouched                             |
| Vulkan Q1_0 DP4A GEMV                                                  | **Q1_0 + discrete Vulkan GPU only** (disabled on integrated GPUs by default)            |
| 14 CPU variants, automatic device policy, Vulkan operator offload      | **All models** (dense / MoE; policy selected automatically per model type)              |
| QLoRA training, checkpoints / resume, long-context memory optimization | **Q4_K / Q8_0 / Q1_0**, dense + MoE                                                     |
| `.gguf.lumina` lossless compression                                    | **GGUF files containing Q4_K / Q6_K / F32 tensors** (currently supported by the packer) |
| Console tooling, one-command build, training ETA / thread tuning       | All tools and training jobs                                                             |

### Measured gains on other models

| Scenario                                                 | Result                                                                                                                                            |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Qwen3-0.6B-Q8_0 + Intel iGPU operator offload (`-ngl 0`) | pp512 **~2.4×** (420 vs 207 t/s), tg unchanged                                                                                                    |
| phi-3-mini Q4_K_M + iGPU operator offload                | pp256 **~1.6×** (76 vs 48 t/s)                                                                                                                    |
| Qwen3-0.6B automatic device policy                       | PPL 23.7397 vs 23.7639 pure CPU, **~1.9×** faster                                                                                                 |
| QLoRA on quantized models                                | SmallThinker MoE loss **1.93 → 1.44**; Qwen2.5-0.5B **2.55 → 1.99**                                                                               |
| Long-context training (8 GB machine)                     | `-c 8192`: private memory **~3.5 GiB**, no swapping; `-c 32768`: measured **~4.0 GiB** (~0.9 GiB free physical RAM, slow KV replay on `--resume`) |

> General-optimization data comes from an i5-12500H / Intel Iris Xe (Vulkan) machine; Q1_0 data comes from an i5-10400. None of these capabilities depend on Q1_0, and the Q1_0-specific kernels still only affect the Q1_0 + AVX2 path.

---

## Quick start

### Prerequisites

| Item    | Requirement                                                                                                                                                                                                                                                                                                          |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| OS      | Windows 10 / 11 x86-64                                                                                                                                                                                                                                                                                               |
| CPU     | SSE4.2 required; **AVX2 recommended** (Haswell 2013+ / Zen+). VNNI / AVX-512 is faster                                                                                                                                                                                                                               |
| RAM     | ≥ 8 GB recommended for 8B models; 4 GB is enough for 1.7B                                                                                                                                                                                                                                                            |
| Model   | **Bonsai-8B GGUF (Q1_0)**, ~1.07 GiB. Download it yourself from [PrismML](https://prismml.com); it is not bundled. **Ternary-Bonsai-2-2B (`qwen35` + `Q2_0` + `prism.hadamard.*`) and its mmproj also load directly** (see [PrismML ternary models](#prismml-ternary-q2_0-models)); other Q4_K / Q8_0 GGUF files too |
| Runtime | Inference needs **no Python / Node / CUDA**; the prebuilt package ships every DLL. The compression scripts require Python 3                                                                                                                                                                                          |

### Option 1: use the prebuilt binaries (recommended)

`Lumina-Engine-Bin/` already contains 14 CPU variants, all tools, and the runtime libraries (55 files, including the Vulkan backend). Put the model in the repository root, then:

```bat
cd /d C:\Lumina-Engine\Lumina-Engine-Bin

REM Single-turn inference
Lumina-Engine-cli.exe -m ..\Bonsai-8B.gguf -p "The capital of France is" -n 32 -st -t 6
```

Expected output (since Build 24 the CLI is an HTTP client, so the perf line is
`[ Prompt / Generation ]`):

```text
> The capital of France is
The capital of France is **Paris**

[ Prompt: 15.4 t/s | Generation: 19.9 t/s ]

Exiting...
```

Interactive chat (omit `-p` to enter multi-turn mode):

```bat
Lumina-Engine-cli.exe -m ..\Bonsai-8B.gguf -t 6
```

Start an OpenAI-compatible HTTP server:

```bat
Lumina-Engine-server.exe -m ..\Bonsai-8B.gguf -c 4096 -t 6
```

```bat
curl.exe http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Explain quantum computing in one sentence.\"}]}"
```

> **Thread count defaults to physical cores (Hyper-Threading disabled).** 1-bit GEMV shares L1 and memory bandwidth under SMT and is usually slower. SMT is only enabled when you explicitly pass `-t <logical-core-count>`.

### Option 2: build from source

Requires CMake ≥ 3.14, Ninja, and VS 2022 / 2026 (MSVC); Clang 20 is optional (5 extra variants). See [wiki/Building.en.md](wiki/Building.en.md).

```bat
cd /d C:\Lumina-Engine

REM 1) Configure the multi-variant build tree (first time only)
configure-release.bat

REM 2) Build the MSVC tree
build-release.bat

REM 3) Assemble the runtime directory
bench\assemble_bin.bat
```

> The root `.bat` files hard-code the author's paths (`D:\VS2026`, `D:\llvm`, `C:\Lumina-Engine`, and optionally `D:\VulkanSDK\sdk`). On another machine or in another directory, edit the paths at the top of the scripts or use the CMake commands below directly.

`build-bin.bat` builds and assembles once `build-release` (and optionally `build-clang`) is **already configured**. If `clang` is not on `PATH`, it skips the Clang build and restores the 5 Clang-only variants from `bench\clang_variants_backup\`.

Build for this machine only (fastest, single variant):

```bat
cmake -S llama.cpp-b10991 -B build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON
cmake --build build -j
```

The output is in `build\bin\`.

---

## Common workflows

> The commands below assume the current directory is `Lumina-Engine-Bin\`; step 1 changes to it.

### 1. Benchmark

```bat
cd /d C:\Lumina-Engine\Lumina-Engine-Bin
Lumina-Engine-bench.exe -m ..\Bonsai-8B.gguf -p 512 -n 128 -t 6 -r 3
```

### 2. Perplexity (verify numerical equivalence)

```bat
Lumina-Engine-perplexity.exe -m ..\Bonsai-8B.gguf -f ..\wiki\Background.md -c 512 -t 6 --chunks 4
```

> `-f` accepts any UTF-8 text file; substitute your own corpus.

### 3. A/B against the upstream generic kernel

```bat
set GGML_NO_Q1_TILE=1
Lumina-Engine-bench.exe -m ..\Bonsai-8B.gguf -p 512 -n 128 -t 6
set GGML_NO_Q1_TILE=
```

To compare the lookup path separately:

```bat
set GGML_Q1_LUT=0   && REM Disable Q1LUT (saves ~0.95 GiB of memory)
set GGML_Q1_LUT_PP=0 && REM Disable pp lookup only, keep tg lookup
```

### 4. Lossless model compression (optional; currently Q4_K / Q6_K / F32 tensors)

```bat
REM Back to the repository root (the scripts live in tools\)
cd /d C:\Lumina-Engine

REM Example: a Q4_K_M model (measured at 94.28%)
python tools\lumina_gguf_pack.py SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf
REM -> SmallThinker-...gguf.lumina (original file kept)

python tools\lumina_gguf_unpack.py verify SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf.lumina SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf

Lumina-Engine-Bin\Lumina-Engine-cli.exe -m SmallThinker-4BA0.6B-Instruct.Q4_K_M.gguf.lumina -p "Hello" -n 16 -st -t 6
```

The engine recognizes the `LGGC` magic automatically, so both `.gguf` and `.gguf.lumina` load directly. The first load decompresses to `%TEMP%` and reuses the result. The current packer supports Q4_K / Q6_K / F32 tensors; other quantization types fail with a clear error instead of producing a corrupt container. See [wiki/ModelCompression.en.md](wiki/ModelCompression.en.md).

### 5. QLoRA fine-tuning of quantized models

`Lumina-Engine-train` trains low-rank adapters directly on a quantized base and writes a standard LoRA GGUF (replace `data\...` with your dataset paths):

```bat
cd /d C:\Lumina-Engine\Lumina-Engine-Bin

Lumina-Engine-train.exe -m ..\Bonsai-8B.gguf ^
  --dataset data\train.jsonl --dataset-val data\val.jsonl ^
  -c 8192 -b 2048 -ub 128 --cpu-cores 0 ^
  -lr 5e-5 --epochs 2 -lora-rank 64 -lora-alpha 128 ^
  --save-steps 500 --keep-last 3 ^
  -o out\stage2.lora.gguf
```

```bat
REM Attach the adapter at inference time (no merge required)
Lumina-Engine-cli.exe -m ..\Bonsai-8B.gguf --lora out\stage2.lora.gguf -p "Hello" -n 128 -t 6
```

- JSONL datasets: each line is auto-detected as `{"text": ...}`, `{"messages": [...]}`, or `{"conversations": [...]}`; by default only assistant replies contribute to the loss.
- Supports **dense and MoE** models (including 3D expert adapters and the router).
- Continue from an existing adapter with `--init-lora`; resume with `--resume`; manage checkpoints with `--save-steps` / `--save-every-epochs` / `--keep-last`.
- `--cpu-cores 0` (default) uses **all logical cores**, about **1.3×** faster than physical cores alone, with bit-identical loss.
- Long-context training works on 8 GB: `-c 8192` is comfortable, `-c 32768` needs headroom (attention recomputation during backward + dataset mmap; measured RSS ~4.0 GiB).

A typical three-stage chain is `base → stage1 (continued pretraining) → stage2 (instruction tuning, --init-lora stage1) → stage3 (persona, --init-lora stage2)`. Keep `-lora-rank` / `-lora-alpha` / `-lora-targets` identical across stages; the final adapter already contains the earlier stages.

The full three-stage pipeline is in **[TRAINING_PIPELINE.md](TRAINING_PIPELINE.md)** (Chinese); parameters and implementation details are in **[wiki/Training.en.md](wiki/Training.en.md)**.

---

## PrismML ternary (Q2_0) models

Since Build 33 the engine loads **PrismML Bonsai ternary models** that carry `prism.hadamard.*` metadata,
e.g. `Ternary-Bonsai-2-2B-Q2_0.gguf` (`qwen35` architecture, `Q2_0` ternary quantization, ~2.1 bit/weight)
and its multimodal projector `Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf`.

```bat
cd /d C:\Lumina-Engine\Lumina-Engine-Bin

REM text
Lumina-Engine-cli.exe -m ..\Ternary-Bonsai-2-2B-Q2_0.gguf -p "The capital of France is" -n 32 -t 6

REM multimodal (mmproj)
Lumina-Engine-mtmd-cli.exe -m ..\Ternary-Bonsai-2-2B-Q2_0.gguf ^
    --mmproj ..\Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf ^
    --image ..\test.png -p "Describe this image." -n 64 -t 6
```

Those weights are stored *rotated* (`W' = W · R`, `R` = block-512 normalized Sylvester–Hadamard composed
with explicit ±1 signs), so inference has to rotate each activation back into the weight basis before the
matmul. The engine reads everything from the GGUF metadata:

| Metadata                                     | Purpose                                                                                         |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `prism.hadamard.block_size`                  | rotation block size (512 in this model)                                                         |
| `prism.hadamard.sign_widths` / `sign_values` | one ±1 vector per input width (`2048` / `6144`, 8192 values)                                    |
| `prism.hadamard.weight_names`                | quantized weights whose **input** must be rotated (150 of them)                                 |
| `prism.hadamard.inverse_weight_names`        | weights that go through a lookup (`token_embd.weight`) → **inverse** transform after the lookup |
| `prism.hadamard.tied_output`                 | the head shares the embedding tensor → **forward** transform before the head                    |

The rotation reuses the engine's FWHT fast path (`GGML_HINT_SRC0_IS_HADAMARD`): `O(n log n)` per row on
CPU / Vulkan / CUDA / Metal / SYCL, and a plain (slower) matrix product on backends without the hint.
**Models without this metadata behave exactly as before** — every code path is gated by `prism.enabled`.

Measured here (i5-10400 / 8 GB, pure CPU `-t 6`, `wiki/Background.en.md`, `-c 512 --chunks 2`):

| Configuration                                                                | PPL                |
| ---------------------------------------------------------------------------- | ------------------ |
| This implementation (`hd` + `embd=inv` + `out=fwd`; CPU == `-ngl -1` Vulkan) | **19.11**          |
| Token-by-token (`-b 1 -ub 1`, `-c 256`)                                      | **13.11**          |
| Signs and Hadamard swapped (`LUMINA_PRISM_ORDER=dh`)                         | 1,801,563          |
| Wrong embedding / head direction                                             | 29,055 – 1,236,995 |

Generation side (`-ub 1 / 2 / 4 / 512` give identical results):

```text
The capital of France is          ->  Paris.
... The capital of Italy is       ->  Rome. The capital of Spain ...
Hello (CLI chat)                  ->  Okay, the user just said "Hello". That's a straightforward
                                      greeting. I should respond warmly and invite them to ask ...
mmproj + 768px image              ->  I see two primary shapes. A large red circle in the upper ...
```

The mmproj (`qwen3vl_merger`) turns a 768px image into 256 vision tokens in ~10-12 s.
See `HANDOFF.md` § Build 33 for the full A/B matrix and the two pitfalls hit on the way.

> `Q2_0` is ternary (one fp16 scale per 64 weights); this 2B model really is around PPL ≈ 19.
> Debug switches: `LUMINA_PRISM_DISABLE=1` (no rotation, reproduces the old garbage),
> `LUMINA_PRISM_DEBUG=1`, `LUMINA_PRISM_NO_FWHT=1`, `LUMINA_NO_FUSED_GDN=1`.

---

## Qwen3.5 tool-call parsing (Build 39)

Build 39 relaxes the native Qwen3.5 XML tool-call grammar to what models actually emit:

| Before (required)                                   | Since Build 39 (optional)                                                                                           |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `<tool_call>                                        |                                                                                                                     |
| `                                                   | newline/blank space after `<tool_call>`                                                                             |
| `<function=name>                                    |                                                                                                                     |
| `                                                   | newline/blank space after `>`                                                                                       |
| `<parameter=k>                                      |                                                                                                                     |
| v                                                   |                                                                                                                     |
| </parameter>                                        |                                                                                                                     |
| `                                                   | whitespace around the parameter tags (`<parameter=k>v</parameter>` parses too, and no newline leaks into the value) |
| `</function>                                        |                                                                                                                     |
| `                                                   | newline/blank space after `</function>`                                                                             |
| multiple calls only with `parallel_tool_calls=true` | a burst of `<tool_call>` blocks is always parsed in full (clients run them in order)                                |

A `<tool_call>` inside `<think>` (thinking mode) ends the reasoning there and still yields `tool_calls`.
Verification: `bench/test_tool_parse.py` (server with `--jinja`; thinking on/off, single call, parallel,
`parallel_tool_calls=false`, no-call, no tools, and the built-in MCP `win_list_windows` end to end).

## Agent skills (Build 41)

> **Build 42**: starting with `--skill` now creates an empty `~/.Lumina/skills` when it does not exist (both CLI and server).

Compatible with the codex / claude / agents skill directories. Skills are only loaded when the server is started with `--skill` (off by default); both the CLI and the server (WebUI) support them.

| Item                   | Behaviour                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Scanned directories    | Project level: `<cwd>/.agents/skills`, `.codex/skills`, `.claude/skills`, `.dsh/skills`, `.cursor/skills`, `.github/skills`, `.gemini/skills`, `.opencode/skills`, `.cline/skills`, `.kiro/skills`, `.junie/skills`, `.devin/skills`, `.windsurf/skills`, `.copilot/skills`; user level: `~/.Lumina/skills` (Lumina-specific, highest user priority) plus `~/.agents/skills`, `~/.codex/skills`, `~/.claude/skills`, `~/.cursor/skills` and friends |
| Layout                 | `<name>/SKILL.md` with an optional YAML front matter (`name`, `description`), or a flat `<name>.md`; a project-level skill overrides a user-level one with the same name                                                                                                                                                                                                                                                                            |
| Progressive disclosure | The model only sees each skill's `name` + `description` (inside the `skill` tool definition) until it calls `skill(name=...)`; the complete `SKILL.md` is then returned as the tool result                                                                                                                                                                                                                                                          |
| De-duplication         | Loading the same skill twice in one conversation returns the body once; later calls tell the model to follow the already loaded instructions                                                                                                                                                                                                                                                                                                        |
| Inspect / debug        | CLI: `/skills` lists the loaded skills; WebUI: Settings -> Chat -> Tools shows a localized "Skills" list                                                                                                                                                                                                                                                                                                                                            |
| Endpoints              | `GET /skills` returns the catalog (403 when `--skill` is off); `GET /tools` lists the `skill` tool; `POST /tools` executes it                                                                                                                                                                                                                                                                                                                       |

```bat
REM CLI (spawns its own server with the same params)
Lumina-Engine-cli.exe -m model.gguf --skill

REM server only: the WebUI uses skills through the regular tool pipeline
Lumina-Engine-server.exe -m model.gguf --skill
```

The WebUI uses the standard tool loop (enabled by default), so skills sit next to the MCP and
desktop tools; with `--skill` disabled neither the `skill` tool nor `/skills` exists.

---

## Automatic context compaction (Build 40)

Long conversations no longer hit the context ceiling. After every generation, the CLI and the WebUI read the server `timings`:

| Item              | Behaviour                                                                                                                                                                                                                                                                              |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Trigger           | `prompt_n + cache_n + predicted_n >= 95% × n_ctx`, where `n_ctx` comes from `/props` (the window of one slot)                                                                                                                                                                          |
| Status            | `Compressing context...` while it runs; on completion, the number of tokens saved and how many times this conversation has been compacted                                                                                                                                              |
| Method            | The older messages are summarized by the model itself into a structured summary (goal, constraints, decisions and reasons, file paths, commands, identifiers, tool results, errors, current state, open questions); the last quarter of the window (256-20000 tokens) is kept verbatim |
| Long histories    | Summarization runs as a map-reduce over window-sized chunks; chunk size and `max_tokens` scale with `n_ctx` so the summarization request itself cannot overflow                                                                                                                        |
| Original history  | Never deleted: the CLI keeps chatting normally and the WebUI keeps every message; only what is sent to the model gets shorter (the same design as Pi compaction)                                                                                                                       |
| Manual            | `/compact` in the CLI; the WebUI is fully automatic                                                                                                                                                                                                                                    |
| Overflow fallback | If a request still fails with `exceed_context_size_error` (e.g. right after a huge paste), the CLI compacts and retries it once                                                                                                                                                        |

CLI output:

```
[compressing context...]

Done, compressed 554 tokens
This conversation has been compacted 1 time.
```

The WebUI shows the same two messages as a toast (Chinese UI: 「正在压缩上下文…」 and 「完成，压缩了 N Token / 本对话已压缩 M 次。」).

> Difference from `/clear`: `/clear` wipes the history; compaction only replaces what the model sees, the UI and the stored messages are untouched.

---

## Desktop MCP tools (Build 37)

The engine ships a set of desktop automation tools implemented **natively in C++** and exposed over
**MCP**. There is no Python and no external MCP server process: the dispatch lives in the static
`mcp-win` library and `--win-tools` registers the tools **inside** the server process.

| Entry point             | How to use                                                                                                      |
| ----------------------- | --------------------------------------------------------------------------------------------------------------- |
| Standalone stdio server | `Lumina-Engine-Bin\Lumina-Engine-winmcp.exe` (any MCP client can attach)                                        |
| Embedded in the server  | `Lumina-Engine-server.exe ... --win-tools`; `GET /tools` lists the tools, the model calls them                  |
| MCP over HTTP           | `--win-mcp` (**default off**) exposes `POST /mcp`; only then the WebUI MCP panel shows "Built-in Windows tools" |
| Chat CLI                | `Lumina-Engine-cli.exe ... --mcp` (**default off**) lets the CLI call the tools listed by `GET /tools` itself   |

```bat
cd /d C:\Lumina-Engine\Lumina-Engine-Bin

REM 1) self-check: read-only tools, input disabled
Lumina-Engine-winmcp.exe --selftest
Lumina-Engine-winmcp.exe --list-tools

REM 2) embedded tools (input disabled for a safe first run; no --win-mcp = no MCP endpoint)
Lumina-Engine-server.exe -m ..\Qwen3.5-0.8B-Q4_K_M.gguf ^
  --mmproj ..\mmproj-Qwen3.5-0.8B-f16.gguf --lora ..\out\qwen35_stage5.lora.gguf ^
  --win-tools --no-win-tools-input -c 8192

REM 2b) chat CLI with its own tool loop (default off)
Lumina-Engine-cli.exe -m ..\Qwen3.5-0.8B-Q4_K_M.gguf --mcp -c 8192

REM 3) MCP handshake (needs --win-mcp; same implementation as stdio)
curl -X POST http://127.0.0.1:8080/mcp -H "Content-Type: application/json" ^
  -d "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}"
```

19 tools (Build 44 adds `win_calculate`): `win_calculate`, `win_system_info`, `win_list_windows`, `win_focus_window`, `win_launch_app`, `win_screenshot`,
`win_click`, `win_move`, `win_scroll`, `win_type_text`, `win_press_keys`, `win_clipboard_read`,
`win_clipboard_write`, `win_shell`, `win_read_file`, `win_write_file`, `win_list_dir`,
`win_list_processes`, `win_wait`. `/tools` and MCP `tools/list` use the **same names**, so a client that
reads both still sees each tool once; the standalone `Lumina-Engine-winmcp.exe` uses the names without
the prefix.

**Build 44 calculator**: `win_calculate` in the built-in server / HTTP MCP, or `calculate` on the
standalone winmcp. Arguments are `{"expression": "...", "angle_unit": "rad" | "deg"}` (`angle_unit`
defaults to `rad`). It covers arithmetic with exact fractions, powers and roots, logarithms, trig and
inverse trig in degrees or radians, `simplify` / `expand` / `factor`, single equations and systems
such as `solve(x+y=5, x-y=1, {x,y})`. The tool description carries syntax and examples and tells the
model to call it for math instead of doing mental arithmetic.

**Build 45 precision controls**: the same tool adds two optional arguments. `result_form` is `both`
(default: exact form plus decimal approximation), `exact` (exact form only, keeping radicals, `pi`,
`e`, etc.) or `decimal` (decimal only). `decimal_places` is `-1` (default) or `0`-`15` for a fixed
number of decimal places. For example, `sqrt(8)` is `sqrt(8)` in `exact` mode, `sqrt(8) ≈ 2.828` with
`both` and `decimal_places=3`, and `2.828` in `decimal` mode; `exp(1)` is `e` in `exact` mode.
Both parameters are described in the MCP schema so the model can pick the requested precision.

Safe defaults: power state, system settings, registry, service and account changes, plus writes under
`%WINDIR%`, are **refused** unless `--win-tools-dangerous` is given; `--no-win-tools-input` disables
synthetic mouse/keyboard input, `--win-tools-dry-run` reports without acting, `--win-tools-log PATH`
records every call. An end-to-end test lives in `bench/test_mcp_win.py`.

---

## Benchmarks

> The data below covers the **Q1_0-specific path**. See [Optimization scope](#optimization-scope) for Vulkan, multi-CPU-variant, training, and compression gains.

**Machine**: Intel Core i5-10400 (6 cores / 12 threads) · 8 GB single-channel DDR4-2666 (streaming read ~14–17 GB/s) · Windows 10 19045
**Model**: Bonsai-8B.gguf (Qwen3-8B architecture, all weights Q1_0, 1.07 GiB) · `-r 3`

### Prompt processing (pp, 6 threads)

| Test  | Generic path | Optimized | Gain       |
| ----- | ------------:| ---------:| ----------:|
| pp32  | 13.18        | **18.78** | **+42.5%** |
| pp64  | 13.14        | **18.46** | **+40.5%** |
| pp128 | 13.11        | **17.94** | **+36.8%** |
| pp256 | 12.98        | **17.31** | **+33.4%** |
| pp512 | 12.83        | **16.49** | **+28.5%** |

> Generic path = `GGML_NO_Q1_TILE=1` (still includes `vpsignb` and VNNI).

### Token generation (tg, 12 threads, interleaved A/B)

| Test  | Old   | New (single-column GEMV) | Gain       |
| ----- | -----:| ------------------------:| ----------:|
| tg32  | 11.27 | **12.67**                | **+12.4%** |
| tg64  | 11.22 | **12.83**                | **+14.3%** |
| tg128 | 11.17 | **12.69**                | **+13.6%** |

### Binary lookup Q1LUT (local AVX2, no VNNI, controlled A/B)

| Scenario                 | Packed kernel | Q1LUT             | Gain                                                |
| ------------------------ | -------------:| -----------------:| ---------------------------------------------------:|
| tg (`-p 64 -n 128 -t 6`) | 9.70 / 9.99   | **13.04 / 13.01** | **~+30%** (at the single-channel bandwidth ceiling) |
| pp512                    | ~15.8         | **~19.9**         | **+26%**                                            |
| pp1024                   | 19.68         | **24.82**         | **+26%**                                            |
| pp2048                   | 14.58         | **22.86**         | **+57%**                                            |

Default policy: **tg uses the lookup path; pp uses it when `ne11 >= 8` and the tiled GEMM for `2..7`**. The cost is about 0.7 s to build the table on first use and ~0.95 GiB of extra memory.

### Correctness

| Check                                                  | Result                                                               |
| ------------------------------------------------------ | -------------------------------------------------------------------- |
| `test-backend-ops` Q1_0 MUL_MAT                        | **47 / 47 pass**                                                     |
| Perplexity (Bonsai whitepaper corpus, 4 chunks, c=512) | Q1LUT **5.7049** / tiled path **5.7173** (generic 5.7160)            |
| Greedy decoding                                        | Matches the generic path (only float summation order differs, ~1e-6) |
| Sampling parameters                                    | `--temp / --top-k / --top-p / --seed` work normally                  |

Recommended sampling parameters (same as the model publisher): `temperature 0.5–0.7`, `top-k 20–40`, `top-p 0.85–0.95`, `repetition penalty 1.0`.

Full data, methodology, and reproduction commands: [wiki/Benchmarks.en.md](wiki/Benchmarks.en.md), [wiki/Correctness.en.md](wiki/Correctness.en.md).

---

## Automatic device policy (CPU / GPU)

One prebuilt package decides between CPU and GPU automatically; an explicit `-ngl` always wins.

| Machine / model                   | Automatic policy                                        |
| --------------------------------- | ------------------------------------------------------- |
| No GPU                            | Pure CPU                                                |
| Integrated GPU + dense model      | Layers stay on CPU + Vulkan operator offload (pp ~2.4×) |
| Integrated GPU + **MoE model**    | Pure CPU (operator offload makes MoE ~30% slower)       |
| Discrete GPU                      | Full-layer offload according to VRAM                    |
| **Q1_0 + discrete GPU with DP4A** | Automatic offload with Vulkan Q1_0 GEMV enabled         |

The Vulkan Q1_0 DP4A GEMV measures **3.7× (Bonsai-1.7B) / 7.1× (Bonsai-8B)** tg versus native Vulkan GEMV, and the author verified correct output on a discrete Turing GPU. The kernel produces incorrect end-to-end output on Intel UMA integrated GPUs, so it is **disabled on integrated GPUs by default**. Manual switch: `LUMINA_Q1_VK_GEMV=0/1`.

Training is forced onto pure CPU by default (the Vulkan backend has no backward kernels); `LUMINA_TRAIN_ALLOW_GPU=1` is experimental only.

---

## Compatibility

`Lumina-Engine-Bin/` ships 14 CPU backend DLLs and selects one automatically via CPUID at runtime:

```text
x64  sse42  sandybridge  ivybridge  piledriver  haswell  skylakex
cannonlake  cascadelake  icelake  cooperlake  alderlake  zen4  sapphirerapids
```

- AVX2 CPUs use the register-tiled GEMM / single-column GEMV / Q1LUT.
- CPUs with VNNI additionally use `vpdpbusd`.
- Older CPUs fall back to the generic Q1_0 kernel (still correct).
- 9 common variants are built with MSVC and 5 Clang-only variants with Clang 20; mixing them has been verified.

See [wiki/Compatibility.en.md](wiki/Compatibility.en.md) for details.

---

## Build from source

### Multi-variant (for distribution)

```bat
cmake -S llama.cpp-b10991 -B build-release -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON ^
  -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON ^
  -DGGML_NATIVE=OFF -DGGML_RPC=ON ^
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build build-release -j
```

Since Build 31 the Clang build writes its binaries *directly* into `Lumina-Engine-Bin\` (see `-DCMAKE_RUNTIME_OUTPUT_DIRECTORY` in `configure-clang.bat`), so `bench\assemble_bin.bat` now only overlays the 9 MSVC CPU variants and copies the 5 runtime DLLs; without a Clang build it falls back to the MSVC base plus the backed-up variants.
**Note: the compiler used for `ggml-cpu-*.dll` changes training numerics** (`GGML_BACKEND_DL=ON` makes the runtime pick one variant for the current CPU; MSVC and Clang emit different FP instruction sequences). To reproduce the published training numbers, use the directory assembled by `assemble_bin.bat` — see `HANDOFF.md` § Build 32.3.1.

> If `D:\VulkanSDK\sdk` is detected, the build enables Vulkan automatically; otherwise it falls back to CPU-only.

Build trees, artifact layout, and troubleshooting: [wiki/Building.en.md](wiki/Building.en.md), [wiki/Delivery.en.md](wiki/Delivery.en.md).

---

## Environment variables

| Variable                           | Default | Purpose                                                                                                |
| ---------------------------------- | ------- | ------------------------------------------------------------------------------------------------------ |
| `GGML_NO_Q1_TILE=1`                | off     | Disable tiled / GEMV / lookup paths and fall back to the generic Q1_0 kernel (A/B or troubleshooting)  |
| `GGML_NO_Q1_GEMV=1`                | off     | Disable only the tg single-column GEMV                                                                 |
| `GGML_Q1_GEMV_ROWS=1\|2\|4`        | `1`     | Row-group size for single-column GEMV                                                                  |
| `GGML_Q1_LUT=0`                    | on      | Disable the entire binary lookup path; saves ~0.95 GiB of memory                                       |
| `GGML_Q1_LUT_PP=0`                 | on      | Disable pp lookup only (pp falls back to the 2×4 tiled GEMM)                                           |
| `GGML_Q1_LUT_KB=N`                 | `0`     | Lookup K-block size (0 = whole table, fastest measured; >0 is experimental)                            |
| `GGML_Q1_LUT_DEBUG=1`              | off     | Print lookup-cache allocation / fill information                                                       |
| `LUMINA_Q1_VK_GEMV=0\|1`           | auto    | Vulkan Q1_0 DP4A GEMV: force off / on (default: on for discrete GPUs, off for integrated GPUs)         |
| `LUMINA_Q1_VK_CACHE_MB=N`          | `2048`  | Vulkan Q1_0 weight-repack cache limit (MB, `0` = unlimited)                                            |
| `LUMINA_Q1_VK_INT8=1`              | off     | Experimental int8 prefill path                                                                         |
| `LUMINA_TRAIN_ALLOW_GPU=1`         | off     | Allow training on GPU (experimental, not recommended)                                                  |
| `LUMINA_OP_PROF=1`                 | off     | Print training operator time profile                                                                   |
| `LUMINA_PRISM_DISABLE=1`           | off     | Disable the `prism.hadamard.*` weight rotation (reproduces the pre-Build-33 garbage output; debugging) |
| `LUMINA_PRISM_ORDER=hd\|dh`        | `hd`    | Rotation order: `H(diag(s)·x)` (default, measured correct) / `diag(s)·H(x)`                            |
| `LUMINA_PRISM_EMBD=inv\|fwd\|none` | `inv`   | Transform applied to the token-embedding lookup output                                                 |
| `LUMINA_PRISM_OUT=fwd\|inv\|none`  | `fwd`   | Transform applied before the tied output head                                                          |
| `LUMINA_PRISM_NO_FWHT=1`           | off     | Skip the FWHT fast path and use a real `512x512` matmul (debugging / A-B)                              |
| `LUMINA_PRISM_DEBUG=1`             | off     | Print rotation bookkeeping (rotated weights + shapes, constant refills), needs `-v`                    |
| `LUMINA_NO_FUSED_GDN=1`            | off     | Disable the fused gated delta net (fall back to the chunked / autoregressive graph)                    |

---

## Architecture and layout

```text
Bonsai-8B.gguf / .gguf.lumina
        │
        ▼
┌──────────────────────────────────┐
│ Model load (transparent LGGC)    │
└──────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────┐
│ Backend selection (CPUID/Vulkan) │
└──────────────────────────────────┘
        │
        ├── Q1_0 + AVX2 ──► Q1LUT / 2×4 tiled GEMM / single-column GEMV
        └── other models ─► upstream llama.cpp generic kernels
        │
        ▼
 cli / server / bench / perplexity / train / quantize ...
```

```text
Lumina-Engine/
├─ llama.cpp-b10991/          # Modified source tree
│  ├─ ggml/src/ggml-cpu/q1t.cpp      # Q1_0 tiled GEMM + single-column GEMV + Q1LUT
│  ├─ src/lumina-gguf.cpp            # .gguf.lumina lossless container decoder
│  └─ tools/lumina-train/            # C++ QLoRA training engine
├─ Lumina-Engine-Bin/         # ★ Prebuilt delivery (55 files / 14 variants + ggml-vulkan.dll)
├─ bench/                     # Kernel microbenchmarks + build / assemble scripts
├─ tools/                     # GGUF compression, unpacking, inspection scripts
├─ wiki/                      # Detailed docs in Chinese and English
├─ TRAINING_PIPELINE.md       # Three-stage training pipeline (Chinese)
├─ OPTIMIZATION_LOG.md        # Per-build optimization log and A/B data (Chinese)
├─ HANDOFF.md                 # Development handoff notes (Chinese)
├─ README.md                  # Chinese README
├─ README.en.md               # English README
└─ CONTRIBUTORS.md            # Contributors and upstream acknowledgements
```

---

## FAQ

**Do I need a GPU?**
No. The delivery ships both the CPU backend (14 variants) and the Vulkan backend, and **the same exe selects the right one automatically**: no GPU -> pure CPU; integrated GPU only -> layers stay on the CPU (+ optional operator offload); discrete GPU -> automatic VRAM-based offload. An explicit `-ngl` always overrides the policy. See `HANDOFF.md` section Build 31.4.1.

**Is NVIDIA CUDA supported?**
The prebuilt delivery is **CPU + Vulkan**. For CUDA, build on top of upstream llama.cpp yourself; the Q1_0-specific CPU kernels are x86 paths, and there is also a Vulkan Q1_0 path.

**Do the optimizations change model output?**
No. Weights are byte-identical and Q1_0 bit operations are exact; only the float accumulation order differs, at the 1e-6 level, and perplexity stays in the same range.

**Why do I only get a dozen tokens per second?**
Each token for an 8B model requires reading about 1.07 GiB of weights, so speed is determined by memory bandwidth. Single-channel DDR4 tops out around 15.7 tok/s; dual-channel or faster memory helps the most.

**Will it run on an old CPU?**
Yes. The minimum is SSE4.2, with an automatic fallback to the generic kernel; AVX2 is needed for the full benefit of the tiled GEMM / Q1LUT paths.

**Where do I download the model?**
The repository does not bundle models. Get the Bonsai GGUF (Q1_0) series from [PrismML](https://prismml.com) and place it in the repository root.

**Is Linux supported?**
The source is cross-platform, but the prebuilt delivery and performance testing here focus on Windows x86-64; on Linux, build it yourself with CMake.

**Can I fine-tune a 1-bit model?**
Yes. The quantized base stays frozen and only LoRA adapters are trained (QLoRA), supporting Q1_0 / Q2_0 (ternary) / Q4_K / Q8_0 and MoE (including PrismML `prism.hadamard.*` rotated models, verified in Build 33).

**Are these optimizations 1-bit-only?**
No. The Q1_0-specific kernels only affect 1-bit models; the 14 CPU variants, Vulkan, automatic device policy, lossless compression, and QLoRA training all apply to other models / quantization types. See [Optimization scope](#optimization-scope).

---

## Changelog

| Build  | Highlights                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ------:| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **45** | Calculation precision: `calculate` / `win_calculate` gain `result_form` (`both` exact + approximation, `exact` exact only keeping radicals/pi/e, `decimal` decimal only) and `decimal_places` (-1 default or 0-15 fixed decimal places); `exp(1)` is shown as `e` in exact mode; schema and tool description updated; Build 44 -> 45                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **44** | Native calculator MCP tool: new dependency-free C++ math engine `tools/mcp-win/math-engine.{h,cpp}` adds `calculate` to `winmcp` (`win_calculate` in the built-in server / `/tools`), covering arithmetic/fractions/powers/roots/logs/trig with degrees and radians, `simplify`/`expand`/`factor`, single equations and systems; the tool description carries syntax examples and tells the model to call it first for math; Build 43 -> 44, shipped binaries updated                                                                                                                                                                                                                                                                                  |
| **42** | CLI context speed-up + Q4 prefill speed-up + skill directory bootstrap: (1) `--skill` creates an empty `~/.Lumina/skills` when missing; (2) after every CLI reply a background thread pre-fills the KV cache (`--preencode`, on by default; disable with `--no-preencode`), next-turn prompt reprocessing 118 -> 19 tokens (2726 -> 257 ms); (3) when layers stay on CPU, GPU op-offload is disabled automatically (explicit `--op-offload` still wins): Q4_K_M prompt processing 40 -> 114 t/s (+185%, llama-bench pp128 57.9 -> 111.7 t/s), generation unchanged (~21.3 t/s); (4) `build_rs` skips empty 0-row nodes and `get_rows_f32` copies wide rows across threads; a Q6_K row-prefetch experiment showed no multi-thread gain and was reverted |
| **41** | Agent skills: compatible with the codex / claude / agents skill directories and the Lumina-specific `~/.Lumina/skills`, loaded only with `--skill` (off by default); the model sees only the `name + description` catalog and gets the full `SKILL.md` when it calls the `skill` tool (progressive disclosure), with per-conversation de-duplication; new `/skills` CLI command, a localized Skills list in the WebUI tool settings, and a `GET /skills` endpoint                                                                                                                                                                                                                                                                                      |
| **40** | Automatic context compaction: at 95% of the context window the older conversation is condensed into a structured summary while the last quarter of the window is kept verbatim, in both the CLI and the WebUI; the number of tokens saved and the per-conversation compaction count are shown; `/compact` forces it manually; summarization is a window-sized map-reduce and the original history is never deleted                                                                                                                                                                                                                                                                                                                                     |
| **39** | Qwen3.5 tool-call parsing hardened: whitespace around `</parameter>` / `<function=…>` / `<tool_call>` is optional (compact XML parses, and no newline leaks into the value); a burst of `<tool_call>` blocks is parsed even with `parallel_tool_calls=false`; a call inside `<think>` cuts the reasoning correctly. Build side: the icon `.res` is compiled once and shared by every exe (no more `cmake -E cmake_llvm_rc`)                                                                                                                                                                                                                                                                                                                            |
| 37     | Native C++ desktop MCP tools: 18 Win32/GDI+ tools (screenshot, windows, mouse, keyboard, clipboard, shell, files, processes), no Python and no child process - `Lumina-Engine-winmcp.exe` (stdio), `--win-tools` (registered in-process), `--win-mcp` (MCP endpoint, default off) and `Lumina-Engine-cli --mcp` (CLI tool loop, default off) share one implementation; `/tools` and MCP use the same tool names so nothing is sent twice; dangerous operations are refused by default                                                                                                                                                                                                                                                                  |
| **36** | WebUI i18n: automatic zh/en based on the system language (128 settings strings, sidebar, tabs); `?v=` on the favicon links to bust the cache; sidebar logo enlarged to 1.75rem                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 35     | Branding: every exe embeds the new icon, all WebUI logos/favicons/PWA icons use `logo/9.png` (cut out, watermark removed); page title `Lumina 引擎`, Chinese UI; the WebUI is now built into the server                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| 34     | Trainer renders the whole conversation: chats starting with `system` (system prompt / tool list) or containing `<tool_response>` are now trainable — the template used to drop them with `No user query found in messages`; numerics on older data are bit-identical                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| 33     | Support for the **PrismML `prism.hadamard.*` weight rotation** (Ternary-Bonsai-2-2B-Q2_0 / `qwen35`): every rotated quantized weight gets its activation rotated with a block-512 normalized Sylvester–Hadamard plus explicit ±1 signs, the token-embedding lookup is un-rotated, the tied output head is rotated; reuses the existing FWHT fast path, zero impact on other models; mmproj (`qwen3vl_merger`) works                                                                                                                                                                                                                                                                                                                                    |
| 32     | Removed the misleading `tok/s` field from the training progress line (a cumulative average that also counted fully masked prompt micro-batches and the initial disk reads; it drifted 14→26 within one run); verified Build 30/31/32 train **bit-identically** (same adapter SHA-256)                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| 31     | Faster CPU decoding: software prefetch in the repacked Q4_K GEMV kernel, **+13%** single-token generation on CPU (bit-identical output); added a reproducible kernel-level A/B benchmark (`tests/bench-cpu-kern.cpp`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| 30     | CLI multi-turn fix: empty replies are no longer stored in the chat history (root cause of MoE models answering `None` from the 2nd turn on); exit on stdin EOF instead of spinning; `[End thinking]` is now closed every turn                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 29     | Located the broken `--mask-history` training path (use `--no-mask-history`); loss/accuracy normalisation made explicit                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| 28     | Long-context training feasibility confirmed; clarified the loss reporting (cumulative average)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 27     | Dataset is now streamed to disk while parsing (O(1) load RAM); progress bar gained `tok/s` (removed again in 32)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 26     | Fixed the training gradient accumulators never being cleared (key correctness bug)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 25     | Qwen3.5 (qwen35 hybrid linear attention) QLoRA training support                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| **24** | Unified startup banner across all console tools (ASCII logo + build number + project links)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 23     | Training uses all logical cores by default, ~**1.3×** faster with bit-identical loss                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| 22     | Fixed ETA growing after `--resume`; added `--dataset-stride`, which can halve epoch time                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 21     | Fixed `--resume` restarting from step 1; resumes at the checkpoint's datapoint / microbatch                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| 20     | Long-context training RAM optimization: `-c 32768` runs stably on 8 GB without swapping                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| 19     | Vulkan Q1_0 DP4A GEMV port + automatic backend / model selection                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 12–16  | Vulkan backend, machine-aware device policy, training acc fix, unified banner                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 6–8    | `.gguf.lumina` lossless container (v1 → v2, 94.28%)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |

See [HANDOFF.md](HANDOFF.md) and [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md) (both Chinese) for the full per-build notes.

---

## Documentation

| Document                                                         | Contents                                                             |
| ---------------------------------------------------------------- | -------------------------------------------------------------------- |
| [wiki/Home.en.md](wiki/Home.en.md)                               | Documentation overview and one-page summary                          |
| [wiki/Background.en.md](wiki/Background.en.md)                   | Bonsai / Q1_0 / GGUF background and bottleneck analysis              |
| [wiki/Optimizations.en.md](wiki/Optimizations.en.md)             | Principles and implementation of each optimization (including Q1LUT) |
| [wiki/Building.en.md](wiki/Building.en.md)                       | Single-variant / multi-variant / dual-toolchain builds               |
| [wiki/Delivery.en.md](wiki/Delivery.en.md)                       | Delivery directory, assembly flow, and conventions                   |
| [wiki/Benchmarks.en.md](wiki/Benchmarks.en.md)                   | Full benchmark data and methodology                                  |
| [wiki/Correctness.en.md](wiki/Correctness.en.md)                 | Numerical equivalence and backend tests                              |
| [wiki/Compatibility.en.md](wiki/Compatibility.en.md)             | 14 CPU variants and distribution                                     |
| [wiki/ModelCompression.en.md](wiki/ModelCompression.en.md)       | Compressing models / using compressed models (user guide)            |
| [wiki/LosslessCompression.en.md](wiki/LosslessCompression.en.md) | Lossless container format and principles                             |
| [wiki/Training.en.md](wiki/Training.en.md)                       | QLoRA training engine parameters and implementation                  |
| [wiki/Changes.en.md](wiki/Changes.en.md)                         | Per-file code changes                                                |
| [wiki/Troubleshooting.en.md](wiki/Troubleshooting.en.md)         | Common issues and troubleshooting                                    |

Every page also has a Chinese version (`wiki/*.md`). The Chinese README is [README.md](README.md).

---

## Support this project

Every performance number in Lumina-Engine comes from repeated, interleaved A/B runs on real hardware; every "enabled by default" decision is backed by correctness, perplexity, and compatibility checks. The project is maintained in the author's own time: no ads, and every core feature stays open source. A full 14-variant build and regression takes hours, and adapting to a new CPU / GPU platform often requires dozens of A/B runs.

If it has saved you time, please consider supporting its continued development:

### [❤️ Support Lumina-Engine on Afdian →](https://afdian.com/a/lumi_380)

Your support is prioritized for:

- **Broader hardware coverage**: testing and tuning on AVX-512 / VNNI / AMD / NVIDIA platforms
- **Longer test runs**: not just one pass, but enough repetitions, 32K-context runs, and full-model regressions
- **Faster upstream tracking**: llama.cpp updates, model format changes, and issue reproduction
- **Better documentation**: benchmark data, build scripts, and troubleshooting notes

You can also help without spending money:

- ⭐ Star the repository so more people can find it
- 📊 Share your hardware benchmarks or reproduction results
- 🐛 File high-quality issues / PRs
- 🔔 Follow updates on [Bilibili](https://space.bilibili.com/3546376302496335)

> Sponsorship is entirely optional. Lumina-Engine stays AGPL-3.0 open source either way.

---

## Contributing

Issues and PRs are welcome. The project's core principle is **correctness first, then speed**: every optimization must pass A/B and perplexity checks and must not affect non-Q1_0 paths. See [CONTRIBUTORS.md](CONTRIBUTORS.md#english) for the contributor list and acknowledgements.

```bat
git clone https://github.com/Happy-380/Lumina-Engine.git
cd Lumina-Engine

REM Configure + build + assemble (edit the toolchain and repo paths in the scripts for your machine)
configure-release.bat
build-release.bat
bench\assemble_bin.bat

REM Basic verification
Lumina-Engine-Bin\Lumina-Engine-cli.exe -m Bonsai-8B.gguf -p "The capital of France is" -n 8 -st
Lumina-Engine-Bin\Lumina-Engine-perplexity.exe -m Bonsai-8B.gguf -f wiki\Background.md -c 512 -t 6 --chunks 4
```

`test-backend-ops` requires building with `-DLLAMA_BUILD_TESTS=ON` (the default delivery scripts disable tests).

Please include as much of the following as possible:

- **Same-session A/B** data before and after the change (`GGML_NO_Q1_TILE=1` as the baseline), with CPU, memory, thread count, and model noted.
- Correctness evidence: `test-backend-ops` (Q1_0 MUL_MAT), perplexity, and a fixed-seed greedy output comparison.
- If the change touches build configuration, the MSVC / Clang / CMake versions used.

Kernel microbenchmarks live in `bench/` (for example `bench_lut2.cpp`, `bench_gemv128.cpp`); the build and assembly scripts are there as well.

---

## License and acknowledgements

- Modifications and new code in this repository are released under **GNU AGPL-3.0**; see [LICENSE](LICENSE).
- Upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) is **MIT licensed**; upstream files retain their original copyright and license notices.
- The Q1_0 quantization format and Bonsai models come from [PrismML](https://prismml.com).
- The built-in DEFLATE decoder uses [miniz](https://github.com/richgel999/miniz) (MIT / public domain).
- See [CONTRIBUTORS.md](CONTRIBUTORS.md#english) for the complete contributor list and upstream acknowledgements.

> If you make a modified version available to users over a network, AGPL-3.0 requires you to offer them the corresponding source code.
