# vindex

[![CI](https://github.com/srir84/vector-index-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/srir84/vector-index-rust/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/vindex-rs)](https://pypi.org/project/vindex-rs/)
[![crates.io](https://img.shields.io/crates/v/vindex)](https://crates.io/crates/vindex)
[![Release](https://img.shields.io/github/v/release/srir84/vector-index-rust)](https://github.com/srir84/vector-index-rust/releases)
[![Benchmarks](https://img.shields.io/badge/benchmarks-live%20results-blue)](https://srir84.github.io/vector-index-rust/page/results.html)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/srir84/vector-index-rust/blob/main/LICENSE)

**Self-tuning embedded vector search in pure Rust + Python.** Ask for a recall target (`target=0.95`) instead of tuning `ef`, audit live recall against exact ground truth (`audit()`), and stay resilient on messy, duplicate-heavy, or out-of-distribution (OOD/MIPS) data — with no external server.

On one core of an Apple M3 Max across 13 public VIBE datasets (188k–1.45M vectors, 95% recall@10), `vindex` is **1.12×–2.08× faster** than ScaNN, Faiss, Glass, and RoarGraph on 9, level on 2, and slower on 2 GloVe word datasets (where ScaNN leads).

## Install

**Python** (prebuilt `cp310-abi3` wheels for Linux `x86_64`/`aarch64` and macOS Apple Silicon; Python `>= 3.10`):
```sh
pip install vindex-rs     # imports as `import vindex` — install `vindex-rs`, NOT the unrelated `vindex` PyPI package
```

**Rust** (pure Rust crate, no Python dependency; stable Rust `>= 1.89`, or `>= 1.93` on macOS 27):
```sh
cargo add vindex
```

## Quickstart

**Python** (`float32`, plus automatic `float16`/`bfloat16` conversion; returned distances are smaller-is-closer: `1 - cos`, `-dot`, or squared L2):
```python
import numpy as np
import vindex

rng = np.random.default_rng(0)
X = rng.standard_normal((5_000, 64), dtype=np.float32)       # items to index (float32)
Q = rng.standard_normal((50, 64), dtype=np.float32)          # queries

# Day 0: instant build with no IDs or training queries
idx = vindex.Index(64, metric="cos")                         # "cos", "ip", or "l2"
idx.build(X)
ids, dists, checks = idx.search(Q[0], k=10)                  # 1D single query or 2D batch

# Online adaptation: once real queries arrive, add OOD links + calibrate per-query effort
train_q = rng.standard_normal((1_000, 64), dtype=np.float32)
idx.adapt_queries(train_q)
ids, dists, checks = idx.search(Q, k=10, target=0.95)        # per-query budget aiming at 95% recall@10
print(idx.audit())                                           # live recall estimate vs exact search

# Or full build-time self-tuning on a fresh index:
# tuned = vindex.Index(64, metric="cos"); tuned.build(X, train_queries=train_q)

idx.add(5_000, rng.standard_normal(64, dtype=np.float32))    # in-place add / delete / update
idx.save("my_index")                                         # atomic snapshot folder
ssd = vindex.Index.load("my_index", vectors="ssd")           # mmap full float32 vectors (read-only)
```

**Rust** (full runnable example in [`crates/vindex/examples/basic.rs`](https://github.com/srir84/vector-index-rust/blob/main/crates/vindex/examples/basic.rs)):
```rust
use vindex::{Effort, Index, Metric, Numbers, Settings};

let mut idx = Index::new(64, Metric::Cos, Settings::default())?;
idx.build_auto_ids(&items, None)?;                           // Day 0: no IDs or training queries
idx.adapt_queries(&train_q)?;                                // calibrate OOD links + effort table
let out = idx.search(&queries, 10, Effort::Target(0.95))?;   // recall-targeted search
idx.save("my_index")?;
let ssd = Index::load("my_index", Numbers::Ssd)?;            // read-only mmap SSD mode
```

## Why `vindex`?

- **Recall-targeted search + live auditing:** ask for `target=0.95` instead of guessing `ef`. A learned per-query table gives easy queries less work and hard ones more (the 13 archived VIBE runs measured **94.68% to 96.24%** mean recall@10), while `idx.audit()` spot-checks live recall against exact search and relearns if traffic drifts.
- **Built for messy and out-of-distribution workloads:** a Day-0 codec self-check automatically falls back to exact `float32` traversal if extreme column spans break 8-bit quantization; exact duplicates are chained into rings with **0 unreachable nodes**; Möbius build space + query-guided links handle MIPS attention heads (**1.75×–1.95×** RoarGraph) and text-to-image search (**2.08×** Faiss IVF-PQ on LAION).
- **Zero-config Day 0 + in-place lifecycle:** `idx.build(X)` finishes immediately without IDs or training queries; `adapt_queries(Q)` adapts online without rebuilding; `add` / `delete` / `update` mutate in place (`<= 0.90` recall@10 drop after 30% churn across all 13 VIBE datasets); `save()` writes crash-safe atomic snapshots.
- **Portable SIMD, zero server ops:** runtime-dispatched ARM NEON/SDOT/i8mm and x86_64 AVX-512 (F/BW/VNNI) / AVX2+FMA kernels compile on standard stable Rust with no `-C target-cpu=native` lock-in.

## Benchmarks & caveats

![vindex against the fastest other index tried, on 13 public datasets](https://raw.githubusercontent.com/srir84/vector-index-rust/main/diagrams/benchmark.png)
<sub>Single-core QPS at 95% recall@10 on an Apple M3 Max across 13 VIBE datasets (188k–1.45M vectors). Every number and caveat: <a href="https://github.com/srir84/vector-index-rust/blob/main/docs/BENCHMARK.md">docs/BENCHMARK.md</a> and the <a href="https://srir84.github.io/vector-index-rust/page/results.html">live benchmark dashboard</a>.</sub>

- **Single-core M3 Max results:** faster than the fastest rival tried (ScaNN, Faiss HNSW/SQ8/IVF-PQ, Glass, RoarGraph, CoreNN, LoRANN) on **9 of 13** datasets (1.12×–2.08×), level on **2** (GIST1M 1.01×, Yandex 0.93×), and slower on the **2 GloVe** datasets (ScaNN is 1.36×–1.37× faster). On all 16 cores the lead narrows (slower on 5 of 13).
- **Key caveats:** measured with a PGO build on **Apple M3 Max only** (where Glass's ARM kernels are disabled upstream; x86_64 AVX-512/AVX2 kernels were added after that freeze and Linux server numbers are not published yet); `vindex` uses 20k training queries; rivals were tuned by us; GloVe-100 was the only dataset held untouched until the end (vindex placed third).

## Try from source & interactive playground

```sh
git clone https://github.com/srir84/vector-index-rust.git && cd vector-index-rust
cargo test --release -p vindex                               # verify pure Rust core (no downloads)
uv venv .venv && uv pip install --python .venv numpy maturin h5py
tools/build_py.sh                                            # builds wheel into .venv
.venv/bin/python playground/play.py run yi-128-ip            # 0.27 GB download; or `play.py ui` in browser
```

![The playground page: download a dataset, build an index, search it](https://raw.githubusercontent.com/srir84/vector-index-rust/main/playground/playground.gif)

## What it does NOT do (and when to use something else)

- **No metadata/payload store, hybrid BM25, or distributed sharding:** constrained ID-allowlist filtering (`allow=` / `search_filtered()`) is built in, but there are no `WHERE` predicates, payload storage, or multi-node clustering → use **Qdrant** or **pgvector**.
- **CPU-only, up to 1.5M items:** no GPU acceleration, tested up to 1.45M vectors → for GPU or 10M+ scale, use **Faiss**.
- **Self-tuned builds take longer:** `tune="auto"` with `train_queries` takes 1.4×–24× as long as the fastest rival (Day-0 `build(X)` and `tune="off"` skip trials) → for pure static HNSW builds without sample queries, consider **USearch** or **hnswlib**.
- **Memory & read-only SSD mode:** RAM mode takes about `(5·dim + 4·slots)` bytes/item with 8-bit codes (about `4.5·dim + 4·slots` with 4-bit), or 0.92×–2.13× the fastest rival; `Index.load(path, vectors="ssd")` drops the `4·dim` float32 vectors from RAM (at 2–23× lower QPS) and is read-only (refuses `add`, `delete`, `update`, `adapt_queries`, `refresh_query_links`).
- **x86_64 server benchmark parity not yet published:** AVX-512 (F/BW/VNNI) and AVX2+FMA kernels are implemented and CI-tested (AVX2+FMA), but rival comparisons on Linux x86_64 are pending (`tools/bench_x86.py`).

## Where to go next

| If you want | Read |
|---|---|
| full Python & Rust API, settings, self-tuning, verification | [docs/GUIDE.md](https://github.com/srir84/vector-index-rust/blob/main/docs/GUIDE.md), [playground/README.md](https://github.com/srir84/vector-index-rust/blob/main/playground/README.md) |
| codebase orientation, memory layout, and search trace | [ARCHITECTURE.md](https://github.com/srir84/vector-index-rust/blob/main/ARCHITECTURE.md) |
| algorithm glossary and paper citations | [docs/HOW-IT-WORKS.md](https://github.com/srir84/vector-index-rust/blob/main/docs/HOW-IT-WORKS.md), [docs/DESIGN.md](https://github.com/srir84/vector-index-rust/blob/main/docs/DESIGN.md) |
| every benchmark table, ablation, and caveat | [docs/BENCHMARK.md](https://github.com/srir84/vector-index-rust/blob/main/docs/BENCHMARK.md), [live dashboard](https://srir84.github.io/vector-index-rust/page/results.html) |
| security policy and trust boundaries | [SECURITY.md](https://github.com/srir84/vector-index-rust/blob/main/SECURITY.md) |
| release notes and version history | [CHANGELOG.md](https://github.com/srir84/vector-index-rust/blob/main/CHANGELOG.md) |
| 5-part research archive and 1.45M GooAQ demo | [docs/research/README.md](https://github.com/srir84/vector-index-rust/blob/main/docs/research/README.md), [demo/README.md](https://github.com/srir84/vector-index-rust/blob/main/demo/README.md) |

## License
MIT ([LICENSE](https://github.com/srir84/vector-index-rust/blob/main/LICENSE)). Individual public datasets carry their own licenses.
