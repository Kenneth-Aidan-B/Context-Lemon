# Context-Lemon

[![CI](https://github.com/Kenneth-Aidan-B/Context-Lemon/actions/workflows/ci.yml/badge.svg)](https://github.com/Kenneth-Aidan-B/Context-Lemon/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform: Windows](https://img.shields.io/badge/platform-Windows-0078D4.svg)](#quick-start)
[![AI: local by default](https://img.shields.io/badge/AI-local_by_default-5A45FF.svg)](#privacy-boundary)

**Give Lemonade private memory over your local files.**

Context-Lemon is a lightweight, local-first, folder-aware RAG and memory layer for
[AMD Lemonade](https://lemonade-server.ai/). It continuously indexes local files and
shows file-and-line citations. Inference runs on localhost by default.

> **The citation is the product.** An answer you cannot trace back to the source is
> not useful.

## Built for the AMD x Lemonade Developer Challenge

Context-Lemon turns Lemonade's OpenAI-compatible local inference API into a usable
desktop knowledge workflow. It calls both `/v1/embeddings` and
`/v1/chat/completions`; the application owns the file watching, incremental indexing,
retrieval, prompt grounding, and citations around those calls.

| Challenge dimension | What Context-Lemon demonstrates |
| --- | --- |
| Community impact | Private document Q&A that works without API keys, a cloud vector database, or uploading files |
| Technical depth | Rust/Tauri, int8 embeddings, disk-backed chunk text, crash-safe persistence, cancellation, and model compatibility checks |
| Creativity | A continuously updated memory layer for arbitrary local folders with exact file-and-line citations |
| Open source | MIT-licensed source, reproducible builds, tests, and CI |

The project targets the
[AMD x Lemonade Developer Challenge](https://www.amd.com/en/developer/resources/technical-articles/2026/join-the-lemonade-developer-challenge.html).

## Quick start

### Prerequisites

- Windows 10 or 11
- [Lemonade Server](https://lemonade-server.ai/)

Install and start Lemonade Server, then pull the two models used by Context-Lemon:

```powershell
lemonade pull nomic-embed-text-v1-GGUF
lemonade pull Bonsai-8B-gguf
```

Download the latest Windows executable from
[the latest Context-Lemon release](https://github.com/Kenneth-Aidan-B/Context-Lemon/releases/latest)
and launch it. The current executable is unsigned, so Windows may display a
SmartScreen warning. Lemonade Server and the models are installed separately and are
not bundled with the application.

To run from source instead, see [Build from source](#build-from-source).

Choose **Check saved setup** or run `context-lemon-tui --check` to test the server
and both models with short requests. Apply settings before checking. Localhost
keeps inference on this machine. Remote servers receive indexed text, questions,
file paths and excerpts. Use only a trusted destination and network.

After upgrading from v0.4 or changing the backend, URL or embedding model,
choose **Rebuild all folders** or run `context-lemon-tui --rebuild` with the
desired backend settings. This requires space for a second index. If it fails,
restore the previous settings to use the previous compatible index.

### Try the bundled demo

The first launch registers and indexes the four-file **Project Nightingale** sample
automatically. Ask:

> What port does the Nightingale gateway listen on by default?

Look for port `7913`. Click a [Source N] reference to inspect the excerpt
sent with the question. “Retrieved only” means the answer did not cite that
passage. A valid reference identifies a passage but cannot guarantee that it
supports the claim. From a checkout, try `context-lemon-tui --index ./sample`.

### Terminal UI & CLI (`context-lemon-tui`)

For headless Linux servers, WSL, SSH sessions, or keyboard-driven workflows, download the standalone `context-lemon-tui` binary from [Releases](https://github.com/Kenneth-Aidan-B/Context-Lemon/releases) (available for Linux `x86_64`, Windows `x86_64`, and macOS `arm64`):

```bash
# Launch the interactive terminal UI
./context-lemon-tui

# Or use one-shot CLI flags
./context-lemon-tui --status
./context-lemon-tui --backend ollama --index ./sample
./context-lemon-tui --backend ollama --ask "What port does the Nightingale gateway listen on?"
```

Interactive keybindings: `/` (ask), `a` (add & index folder), `d` (remove folder), `r` (re-index), `b` (cycle backend), `u` (edit URL), `e` (edit embedding model), `m` (cycle chat model), `q` (quit).

### Supported Inference Backends

Context-Lemon works with [AMD Lemonade](https://lemonade-server.ai/) by default and also supports **Ollama**, **vLLM**, and **SGLang** via the GUI backend switcher or the TUI (`[b]` / `--backend`):

| Backend | Default Base URL | Default Embedding Model |
| --- | --- | --- |
| **Lemonade** (default) | `http://localhost:13305/v1` | `nomic-embed-text-v1-GGUF` |
| **Ollama** | `http://localhost:11434/v1` | `nomic-embed-text` |
| **vLLM** | `http://localhost:8000/v1` | `BAAI/bge-small-en-v1.5` |
| **SGLang** | `http://localhost:30000/v1` | `BAAI/bge-small-en-v1.5` |

### Linux & macOS Desktop Installers

Release tags (`v*`) build desktop packages for Linux (`.deb`, `.AppImage`, `.rpm`), Windows (`.msi`, `.exe`), and macOS (`.dmg`) via GitHub Actions.

## Supported files and limits

Context-Lemon currently indexes UTF-8 text files with the following extensions:

`md`, `markdown`, `txt`, `rst`, `json`, `yaml`, `yml`, `toml`, `rs`, `py`, `js`,
`jsx`, `ts`, `tsx`, `go`, `java`, `c`, `h`, `cpp`, `hpp`, `cs`, `rb`, `php`,
`html`, `css`, `scss`, `sh`, `ps1`, `sql`, and `xml`.

### Current limits

- Maximum indexed file size: **5 MiB per file**
- Binary, unreadable, and non-UTF-8 files are skipped
- `.gitignore`, global Git ignore rules, and repository exclude rules are respected
- Common dependency, build, and editor directories are excluded, including `.git`,
  `node_modules`, `target`, `dist`, `build`, `.next`, `vendor`, `__pycache__`,
  `.venv`, `venv`, `.idea`, and `.vscode`
- PDF, DOCX, PPTX, XLSX, image, audio, and video ingestion is not supported
- Startup and watcher scans reuse unchanged files. Explicit rebuilds re-embed every file.
- Changes inside watched folders trigger automatic re-indexing after a short debounce
- Chunking targets approximately 1,400 characters with about 250 characters of
  overlap; long lines and oversized embedding inputs are split automatically

## Architecture

```mermaid
flowchart LR
    subgraph Local["Default setup on localhost"]
        F[Local folders] --> W[Gitignore-aware walker<br/>and file watcher]
        W --> C[Chunking, hashing,<br/>and reconciliation]
        C --> E[Lemonade<br/>/v1/embeddings]
        E --> V[(Int8 vectors<br/>+ disk-backed text)]

        Q[Question] --> QE[Lemonade<br/>/v1/embeddings]
        QE --> R[Cosine top-5 retrieval]
        V --> R
        R --> P[Grounded prompt]
        P --> G[Lemonade<br/>/v1/chat/completions]
        G --> A[Answer + file and<br/>line citations]
    end
```

Both model calls use the configured inference server. The index stays on disk locally.

## Why the engineering matters

- **Incremental.** Re-indexing uses stable FNV-1a content hashes and skips unchanged
  files, including files whose timestamps changed but bytes did not.
- **Reconciling.** Deleted, renamed, newly ignored, oversized, or unreadable files are
  purged so stale content cannot be cited.
- **Crash-safe.** The index is written to a temporary file, synced, and renamed. A
  failed load preserves the old data as `index.bin.corrupt` for diagnosis.
- **Cancellable.** Removing a folder cancels in-flight work, with a second check under
  the store lock so cancelled jobs cannot repopulate purged data.
- **Model-aware.** Queries and incremental writes require a matching backend,
  endpoint and embedding model. A full rebuild replaces the index only after
  every configured folder succeeds.
- **Resilient to dense files.** Oversized embedding inputs are isolated, split at
  UTF-8-safe boundaries, and retried without failing the rest of the batch.
- **Resilient to transient failures.** A dropped local connection is retried with
  backoff rather than aborting an entire folder's indexing run, while HTTP and model
  errors still surface immediately.
- **Batched across files.** Embedding requests are filled from a bounded window of
  chunks spanning many files, so a corpus of small files still produces full-sized
  batches instead of one near-empty request per file.
- **Bounded in model choice.** The picker offers only installed generation models
  estimated to stay under 6 GB while loaded, and the limit is enforced when the choice
  is saved rather than only in the UI, so a stale window cannot select a model that no
  longer fits or is no longer installed.
- **Live.** File events are filtered and debounced for 1.5 seconds before automatic
  re-indexing.
- **Repository-aware.** `.gitignore`, `node_modules`, `.git`, build output, binaries,
  and files larger than 5 MB are excluded.

## Choosing a model

Answers are generated by whichever installed model you pick in the app. The embedding
model is deliberately not selectable: changing it would invalidate every stored vector.

The picker lists only models that Lemonade reports as installed, that can actually hold
a conversation — embedding, transcription and reranking models are filtered out — and
that are estimated to need at most **6 GB** while loaded. They are grouped by whether
they stay under **2 GB**, the tier you can leave running alongside everything else.

That estimate is the checkpoint size Lemonade reports plus a 0.6 GB allowance for KV
cache and compute buffers. The allowance is measured as GPU memory directly — unload
everything, read the card's used bytes as a baseline, load one model, take the delta —
at `ctx_size` 4096:

| Model | Checkpoint | Measured VRAM | Estimate |
| --- | --- | --- | --- |
| `Qwen3-0.6B-GGUF` | 0.36 GB | 0.83 GB | 0.96 GB |
| `Qwen3-1.7B-GGUF` | 0.98 GB | 1.47 GB | 1.58 GB |
| `Bonsai-8B-gguf` | 1.08 GB | 1.66 GB | 1.68 GB |
| `Gemma-4-E2B-it-GGUF` | 3.81 GB | 3.17 GB | 4.41 GB |

Every estimate lands at or above what the model actually takes, which is the safe
direction: it may withhold a model that would have fit, but it never offers one that
will not. `Gemma-4-E2B-it-GGUF` shows the widest gap because its reported 3.81 GB covers
an `mmproj` vision projector that a text chat never loads — the estimate stays
conservative rather than guessing which components a request will touch.

The figure is GPU memory because that is the binding constraint on the reference
machine. On a CPU-only backend the same cost lands in system RAM instead.

A model whose size Lemonade does not report is not offered at all, because a limit that
cannot be checked is not a limit.

### Why Bonsai-8B is the default

`prism-ml/Bonsai-8B-gguf:Q1_0` is an 8B-class model with a 1.08 GB checkpoint, because
it is natively low-bit rather than aggressively quantized after training. It stays
inside the under-2 GB tier while answering like a far larger model than the
`Qwen3-0.6B-GGUF` it replaced as the default in 0.3.0.

The choice was made on grounding behavior, which is what this application sells. On a
multi-hop question over the bundled sample, `Qwen3-0.6B-GGUF` recalled 6 of 7 facts,
dropped the trigger condition from a failover timeline, and conflated the Talon cache's
*keying* with its *eviction* policy. Asked "what encryption algorithm does Talon use" —
a premise the corpus never states — it answered "SHA-256", inventing a security property
out of a hashing detail. `Bonsai-8B-gguf` scored 7 of 7, reproduced the timeline in
full, and correctly refused the loaded question.

Refusing to answer what is not in the corpus is the whole point, so that trade is worth
roughly 2.7x slower generation — 47–51 tok/s against 115–136 tok/s on the same machine
and backend, with time to first token effectively tied. Both models remain selectable,
along with every other installed model under the cap.

## Memory footprint

The design goal is a RAG layer small enough to leave running all day.

| Representation | Per chunk | At 50,000 chunks |
| --- | ---: | ---: |
| Naive f32 vectors plus heap text | ~5 KB | ~265 MB |
| **Context-Lemon** | **917 B** | **~44 MB** |

Embeddings are unit-normalized, rescaled so their largest component maps to ±127, and
stored as int8. This reduces a 768-dimensional vector from 3,072 bytes to 768 bytes.
Chunk text lives in an append-only, generation-numbered disk blob and is read only for
the retrieved top-k results.

The `quantization_preserves_ranking_and_score` test compares int8 retrieval with exact
f32 cosine similarity across 200 vectors. It requires the same top-1 result, the same
top-5 set, and scores within `0.01`.

## Indexing performance

Measured on the reference development machine in a release build, over a synthetic
corpus of small Markdown files — the shape a source repository or a notes folder takes.

| Workload | Result | Time |
| --- | --- | ---: |
| Cold index | 10,000 files → 10,000 chunks | 46.75 s |
| Unchanged rescan | 10,000 files skipped, 0 embeddings regenerated | 3.47 s |
| 1% modified | 100 files re-embedded, 9,900 skipped | 4.09 s |

Cold indexing sustains roughly 214 files/s. Throughput is flat between 5,000 and 10,000
files, so cost scales linearly with corpus size rather than degrading as the index grows.

Where that time goes at 10,000 files:

| Stage | Share of cold-index time |
| --- | ---: |
| Lemonade embedding | ~90% |
| Local persistence (int8 store and periodic flush) | ~6% |
| Filesystem traversal, reads, and content hashing | ~4% |

Approximately 90% of cold-indexing time is spent in Lemonade embedding, while
filesystem, hashing, and persistence together account for approximately 10%.
Application-side work is therefore not the dominant cost: the workload is bounded by
local inference throughput, which is what changes across CPU, GPU, and NPU backends.

These figures are reproducible rather than asserted. The benchmarks ship in the test
suite, marked `#[ignore]` so they never run in CI, and write only to temporary
directories:

```powershell
cd src-tauri
cargo test --release --test bench_scaling --locked -- --ignored --nocapture
cargo test --release --test bench_decompose --locked -- --ignored --nocapture
```

`bench_scaling` covers cold-index scaling at 1,000/5,000/10,000 files and the
incremental cases above; `bench_decompose` separates Lemonade embedding cost from
local persistence cost. Both require a running Lemonade Server. Release builds matter
here: an unoptimized build inflates local persistence cost by roughly 60x and makes it
look like the bottleneck, which it is not.

## Grounding and quality tests

The live quality suite tests behavior rather than merely checking that the model
returned text:

- attribution to the document containing a known fact;
- synthesis across two different documents;
- refusal when the answer is absent from the corpus;
- rejection of plausible but incorrect default values; and
- a known-answer query with non-empty citations.

Run the deterministic unit suite:

```powershell
cd src-tauri
cargo test --lib --locked
```

With Lemonade running, run the live RAG suites. Each suite builds a disposable index
from the bundled sample, so it never reads or modifies the user's application index:

```powershell
cargo test --test rag_smoke --locked -- --nocapture
cargo test --test rag_quality --locked -- --nocapture
```

The live suites skip when Lemonade is unavailable, so CI runs the deterministic
library suite. When Lemonade is reachable, indexing or model failures fail the test.
The Windows CI workflow also type-checks and builds the frontend with `npm run build`.

## Privacy boundary

The index stays local. The inference server receives document text for embedding,
and questions, file paths and passages for chat. The default is
`http://localhost:13305/v1`. A remote HTTP URL sends this data over the network
without transport encryption. Models and Lemonade Server are installed separately and
are not redistributed by this repository.

Local state is stored under:

```text
%APPDATA%\lemonade-context-engine\
  config.json           watched folders + Lemonade URL
  index.bin             metadata + int8 vectors (format v3)
  chunks.<gen>.dat      chunk text, read on demand
  index.bin.corrupt     preserved failed index, if one occurs
```

## Hardware

Context-Lemon contains no device-specific inference code. Lemonade selects its own
CPU, GPU, or NPU backend; the application uses the same local HTTP API in every case.
The default `Bonsai-8B-gguf` model was chosen to stay under 2 GB while loaded, which
keeps it viable on modest hardware rather than only on the card it was developed
against — see [Choosing a model](#choosing-a-model).

Reference development machine:

| Spec | Value |
| --- | --- |
| CPU | Intel Core i7-13620H, 10 cores / 16 threads |
| RAM | 16 GB |
| GPU | NVIDIA GeForce RTX 3050 Laptop, 6 GB VRAM |
| NPU | None |
| Backend chosen by Lemonade | llama.cpp Vulkan, resident on the RTX 3050 |

The 6 GB model cap is not arbitrary: it is the VRAM on this card, and the point at which
a model stops fitting alongside everything else the GPU is doing.

Generation measured over five streamed runs each, after a warm-up request, timing the
first visible token separately from the tokens that follow. These are end-to-end figures
taken through the same HTTP API the application uses, so they include request and
streaming overhead and read lower than a raw inference benchmark on the same card —
which makes them the number that matters here, since it is what the app actually
delivers:

| Model | Time to first token | Generation |
| --- | --- | --- |
| `Bonsai-8B-gguf` (default) | 128–160 ms | 47–51 tok/s |
| `Qwen3-0.6B-GGUF` | 137–153 ms | 115–136 tok/s |

The smaller model generates roughly 2.7x faster; the default trades that for the
grounding behaviour described in [Choosing a model](#choosing-a-model). Lemonade placed
both on the discrete GPU without any hint from this application, which is the
portability argument in practice rather than in principle.

One caveat for anyone reading Lemonade's `system-info` output: its `devices.nvidia_gpu`
entry reports "No NVIDIA discrete GPU found" on this machine even though the card is
present and holding the model. That field tracks CUDA backend availability rather than
physical hardware — these models reach the RTX 3050 through the Vulkan backend, which
`system-info` does not attribute back to the card.

Time to first token is measured with reasoning suppressed, which is how the application
issues the request. Left enabled, `Qwen3-0.6B-GGUF` spends roughly 3 seconds reasoning
before emitting any visible text — the reason the `/no_think` control token is sent to
that family.

These figures describe one development machine with an NVIDIA GPU and no NPU, and are
explicitly not presented as AMD hardware results. Actual performance depends on the
model, the Lemonade backend, and the device.

## Build from source

Source builds require Node.js 20 or newer, the stable Rust toolchain, and
[Tauri's Windows prerequisites](https://v2.tauri.app/start/prerequisites/).

```powershell
git clone https://github.com/Kenneth-Aidan-B/Context-Lemon.git
cd Context-Lemon
npm ci
npm run build
npm run tauri dev
```

Create an optimized production build with:

```powershell
npm run tauri build -- --no-bundle
```

The production executable is written to
`src-tauri/target/release/lemonade-context-engine.exe`; `Context-Lemon` is the
user-facing application and bundle name.

To build only the headless TUI binary on Linux, macOS, or Windows without WebKit/GUI dependencies:

```bash
cd src-tauri
cargo build --release --no-default-features --features tui --bin context-lemon-tui
```

## Release status

Version `0.5.0` adds clickable citations with saved excerpts, staged all-folder
rebuilds, startup reconciliation and inference setup checks. After upgrading,
use **Rebuild all folders** or `context-lemon-tui --rebuild` once.

Version `0.4.0` adds multi-backend inference support (**Ollama**, **vLLM**, and **SGLang** alongside **Lemonade**), a standalone **`context-lemon-tui`** terminal interface and CLI (`ratatui`), and a multi-OS GitHub Actions release workflow for Linux (`.deb`, `.AppImage`, `.rpm`), Windows, macOS, and TUI binaries.

Version `0.3.0` adds an in-app model picker and changes the default answer model from
`Qwen3-0.6B-GGUF` to `Bonsai-8B-gguf`. The picker offers every installed generation
model estimated to stay under 6 GB while loaded, grouped by whether it stays under
2 GB, and the limit is enforced when the choice is saved rather than only in the UI.
Configurations written by earlier versions keep working and adopt the new default. See
[Choosing a model](#choosing-a-model) for the measurements behind both.

Version `0.2.0` adds cross-file embedding batching, live indexing progress in the UI
(files scanned, files remaining, and chunks embedded), retry on transient local
connection failures, and the reproducible indexing benchmarks documented above.

Version `0.1.0` established the tray application, folder registration, first-run sample,
gitignore-aware walking, overlap chunking, int8 disk-backed storage, incremental and
reconciling indexing, live file watching, retrieval, grounded generation, file-and-line
citations, deterministic unit tests, live RAG quality tests, and Windows CI.

The downloadable Windows executable is an unsigned standalone build. Source builds
remain fully reproducible using the commands above.

## License

Context-Lemon is MIT licensed; see [LICENSE](LICENSE). Direct and transitive dependency
licenses are documented in [THIRD_PARTY.md](THIRD_PARTY.md).

The bundled `sample/` corpus is original fiction created for this project. “Project
Nightingale” and “Aeroflux Systems” are not real organizations.
