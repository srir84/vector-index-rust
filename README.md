# vindex

[![CI](https://github.com/srir84/vector-index-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/srir84/vector-index-rust/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/vindex-rs)](https://pypi.org/project/vindex-rs/)
[![crates.io](https://img.shields.io/crates/v/vindex)](https://crates.io/crates/vindex)
[![Release](https://img.shields.io/github/v/release/srir84/vector-index-rust)](https://github.com/srir84/vector-index-rust/releases)
[![Benchmarks](https://img.shields.io/badge/benchmarks-live%20results-blue)](https://srir84.github.io/vector-index-rust/page/results.html)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/srir84/vector-index-rust/blob/main/LICENSE)

**Self-tuning vector search in Rust (ARM NEON/SDOT + x86_64 AVX2/AVX-512/VNNI) + Python — 1.12×–2.08× faster than ScaNN, Faiss, Glass, and RoarGraph on 9/13 public VIBE datasets.**

![vindex against the fastest other index tried, on 13 public datasets](https://raw.githubusercontent.com/srir84/vector-index-rust/main/diagrams/benchmark.png)
<sub>Single-core QPS at 95% recall@10 on an Apple M3 Max across 13 VIBE datasets (188k–1.45M vectors). Full charts & caveats: <a href="https://srir84.github.io/vector-index-rust/page/results.html">live benchmark dashboard</a>.</sub>

AI models turn text, photos and other data into lists of numbers (vectors), where similar things get similar numbers. Finding the vectors closest to a query in a fraction of a millisecond over millions of items, without comparing against every one, is the job of a *vector index*.

vindex is a **self-tuning** vector index. Give it vectors and sample queries, and it picks its own graph degree, pruning slack, 8-bit vs 4-bit code width, rerank depth, and per-query search effort to hit the accuracy target you ask for (at fixed `target=0.95`, the 13 archived VIBE runs measured 94.27% to 96.80% mean recall@10). Don't have queries yet on Day 0? `idx.build(X)` builds immediately with zero training queries, and `idx.adapt_queries(Q)` adapts the index online once real queries arrive.

## Why it's interesting
- **Self-tuning out of the box:** pass sample queries (`train_queries=Q`) and `vindex` benchmarks candidate degree/slack on a sample and 8-bit vs 4-bit codes, rerank depth, and popular-node links on the full index (`tune="auto"` is the default whenever training queries are provided), learns per-query search effort so you ask for `target=0.95` instead of guessing `ef`, and spot-checks its own recall while in use (`idx.audit()`).
- **Zero-config Day 0, adaptable online:** no sample queries yet? `idx.build(X)` skips trial builds and finishes immediately without IDs or training queries; call `idx.adapt_queries(Q)` later to detect OOD queries, add query-guided links, and calibrate recall-targeted search without rebuilding.
- **Fast on Apple Silicon, portable on x86_64 & ARM64:** on one core of an M3 Max, 1.12× to 2.08× faster than the fastest other index tried on 9 of 13 public VIBE datasets, level on 2, slower on 2. Runtime-dispatched ARM NEON/SDOT and x86_64 AVX2+FMA / AVX-512 (F/BW/VNNI) kernels build on standard stable Rust (`>= 1.89`; macOS 27 requires `>= 1.93`) with no `-C target-cpu=native` lock-in.
- **Handles hard OOD & MIPS queries:** on chatbot attention vectors (maximum inner product), Möbius build space + query-guided links + popular-node extra edges make it 1.75× to 1.95× as fast as RoarGraph (Faiss HNSW never reaches 95%). On text-to-image search it is 2.08× (LAION) and 1.38× (ImageNet) as fast as Faiss IVF-PQ, and level with Glass on Yandex (0.93×).
- **Changes in place:** add, delete (with occlusion-aware neighbor repair), and update items without a rebuild. After adding 10%, deleting 10%, and updating 10% (with periodic query-link refresh on OOD datasets; call `refresh_query_links()` after bulk writes or set `qlinks_refresh_every=3000`), no dataset lost more than 0.90 points of recall@10 vs. a fresh build across all 13 datasets ([docs/research/REPORT.md](https://github.com/srir84/vector-index-rust/blob/main/docs/research/REPORT.md)).
- **Checked in the open:** scripts recompute the benchmark tables and dashboard from the raw result files, and the full 5-part history — misses included — is preserved in [docs/research/](https://github.com/srir84/vector-index-rust/tree/main/docs/research).

## How fast is it?

Queries per second on one core of an Apple M3 Max at 95% mean recall@10, on 13 public datasets of 187,843 to 1.45 million items:
- **Faster on 9:** 1.12× to 2.08× the fastest other index tried.
- **Level on 2** (within 10%): GIST1M and Yandex.
- **Slower on 2:** the two GloVe word datasets, where ScaNN is 1.36× and 1.37× as fast.
- **On all 16 cores** the lead is smaller: vindex is slower on 5 of the 13 (Glass is faster on Landmark, GIST1M and Yandex).

The others include Google's ScaNN, Meta's Faiss (HNSW, HNSW-SQ8 and IVF-PQ), and the research indexes Glass, RoarGraph, CoreNN and LoRANN.

**The catches,** in short ([docs/BENCHMARK.md](https://github.com/srir84/vector-index-rust/blob/main/docs/BENCHMARK.md) has them all, with every number):
- **Measured on Apple M3 Max only.** The 13-dataset numbers were measured with a profile-guided build on Apple Silicon (where Glass's ARM kernels are switched off upstream). Runtime-dispatched x86_64 AVX-512 (F/BW/VNNI) and AVX2+FMA kernels were added after that benchmark freeze; x86_64 Linux server numbers have not yet been benchmarked and added here.
- **We set the rivals up.** Most were tuned over a small grid of settings on sample queries, widened where a pick sat at the edge. Glass and RoarGraph ran only on the datasets where they led on 100,000-item samples. Their authors may know better settings.
- **Only one dataset was untouched until the end.** GloVe-100 was kept out until the code was frozen, and vindex came third on it. Eight others were each held back for one round, and test queries measured progress between rounds, though they never picked vindex's settings.

## Install

**Python** (prebuilt `cp310-abi3` wheels for Linux `x86_64`/`aarch64` and macOS Apple Silicon; imports as `import vindex`):
```sh
pip install vindex-rs
```

**Rust** (pure Rust crate, no Python dependency):
```sh
cargo add vindex
```

## Try it from source (with the interactive playground)

**Verify the Rust core (macOS or Linux, stable Rust `>= 1.89`, no data downloads):**
```sh
git clone https://github.com/srir84/vector-index-rust.git
cd vector-index-rust
cargo test --release -p vindex
```

**Build the Python package from source and run the interactive playground** (macOS or Linux; requires stable [rustup](https://rustup.rs) `>= 1.89`, or `>= 1.93` on macOS 27, and [uv](https://docs.astral.sh/uv/)):

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv numpy maturin h5py
tools/build_py.sh                                    # prints "vindex 0.2.0 built and loads"
.venv/bin/python playground/play.py run yi-128-ip    # downloads 0.27 GB, builds, searches, checks every answer
.venv/bin/python playground/play.py ui               # or the same in a browser: http://127.0.0.1:8035/
```

![The playground page: download a dataset, build an index, search it](https://raw.githubusercontent.com/srir84/vector-index-rust/main/playground/playground.gif)

*The playground in a browser. Waits are sped up about 7×; the page's own clock shows the real time.*

## Use it in your code
```python
import numpy as np
import vindex

rng = np.random.default_rng(0)
X = rng.standard_normal((20_000, 64), dtype=np.float32)        # vectors to index
Q = rng.standard_normal((100, 64), dtype=np.float32)           # queries

# Day 0: instant build without IDs or training queries (skips trial tuning)
idx = vindex.Index(64, metric="cos")
idx.build(X)
ids, dists, checks = idx.search(Q[0], k=10)                    # 1D single query or 2D batch

# Online adaptation: once queries arrive, calibrate OOD links + recall-targeted search
train_q = rng.standard_normal((2_000, 64), dtype=np.float32)
idx.adapt_queries(train_q)
ids, dists, checks = idx.search(Q, k=10, target=0.95)          # per-query budget aiming at 95% recall@10

# Or full self-tuning at build time (default tune="auto" when train_queries is given):
# idx.build(X, train_queries=train_q)  # picks r, alpha, SQ8/SQ4, rerank, popular links, and effort table

idx.add(20_000, rng.standard_normal(64, dtype=np.float32))     # incremental add / delete / update
idx.save("my_index")
ssd = vindex.Index.load("my_index", vectors="ssd")             # mmap full vectors from SSD (read-only)
```

[docs/GUIDE.md](https://github.com/srir84/vector-index-rust/blob/main/docs/GUIDE.md) covers the rest: self-tuning details, mutations, SSD mode, threads, `diagnostics()` / `audit()`, every setting, use from Rust (`cargo run --release -p vindex --example basic`), and how to check the results yourself.

## How it works, in plain words

![vindex build and search pipeline](https://raw.githubusercontent.com/srir84/vector-index-rust/main/diagrams/ARCHITECTURE-d1-5b705811.png)

- **A map of neighbours:** each item links to a few similar items (a Vamana graph, as in DiskANN). A search walks the links toward the query.
- **Small copies first:** the walk compares scalar-quantized codes (8 or 4 bits per coordinate) using SIMD kernels, then re-checks the best few with full `float32` vectors.
- **Effort per query:** easy queries stop early and hard ones search longer, using a table learned from sample queries.
- **Shortcuts for unusual queries:** when queries look unlike the items (text searching photos, or chatbot attention heads), it links items that sample queries found together, as RoarGraph does.
- **It tunes itself:** when built with sample queries (`tune="auto"`, the default), it benchmarks candidate degree and slack on a sample and then 8-bit vs 4-bit codes, rerank depth, and popular links on the full index — or skips trials automatically on Day 0 when no sample queries are passed.

**What moved the needle most** (measured ablations at full size, 95% recall@10, [docs/BENCHMARK.md](https://github.com/srir84/vector-index-rust/blob/main/docs/BENCHMARK.md#what-each-piece-adds)):
- **Quantized 4/8-bit walk vs. float32:** 2.6× faster on GooAQ, 2.3× on LAION (`0.38×` and `0.44×` without codes)
- **OOD question links:** **33×** faster on Llama attention vectors (`0.03×` without them)
- **Popular-node extra links:** 2.4× faster on Llama (`0.42×` without them)
- **Learned per-query stopping table:** 1.28× faster on GloVe (`0.78×` with a fixed list size)

None of these parts is new on its own. The work is in combining them cleanly, unbiased online auditing, and portable SIMD execution. [docs/HOW-IT-WORKS.md](https://github.com/srir84/vector-index-rust/blob/main/docs/HOW-IT-WORKS.md) names the published work each part builds on, [docs/BENCHMARK.md](https://github.com/srir84/vector-index-rust/blob/main/docs/BENCHMARK.md#what-each-piece-adds) measures what each adds, and [docs/DESIGN.md](https://github.com/srir84/vector-index-rust/blob/main/docs/DESIGN.md) goes deeper.

**Start reading the Rust core at:**
- [`crates/vindex/src/codes.rs`](https://github.com/srir84/vector-index-rust/blob/main/crates/vindex/src/codes.rs) — 8-bit and 4-bit quantized vector packing with runtime-dispatched ARM NEON/SDOT and x86_64 AVX2+FMA / AVX-512 (F/BW/VNNI) scoring
- [`crates/vindex/src/effort.rs`](https://github.com/srir84/vector-index-rust/blob/main/crates/vindex/src/effort.rs) — learned per-query early-stopping table for recall-targeted search
- [`crates/vindex/src/qlinks.rs`](https://github.com/srir84/vector-index-rust/blob/main/crates/vindex/src/qlinks.rs) — automatic OOD detection and query-guided edges (text → image, attention heads)
- [`crates/vindex/src/search.rs`](https://github.com/srir84/vector-index-rust/blob/main/crates/vindex/src/search.rs) — Vamana graph walk and 4-wide pipelined candidate scoring (`score.rs`)

### Repository layout
```text
crates/vindex/      core Rust index library (no Python dependency, sealed public API)
crates/vindex-py/   thin PyO3 + maturin Python bindings (cp310-abi3, PEP 561 .pyi stubs)
docs/               user guide, benchmarks, design notes, and docs/research/ build archive
playground/         interactive browser UI & single-command dataset runner
demo/               semantic search demo over 1.45M GooAQ answers
page/               published GitHub Pages benchmark dashboard
tests/              Python integration tests (Rust adversarial tests in crates/vindex/tests/)
validate/ tools/    reproducible validation checks & report/chart generators
```

## What it does NOT do (trade-offs & limits)
**A good fit:**
- Single-node embedded vector search up to ~1.5M items from Rust or Python (macOS ARM64, Linux x86_64/ARM64).
- Out-of-distribution queries (text-to-image, attention heads / MIPS) where plain HNSW struggles.
- Workloads that want a recall target (`target=0.95`) and online recall auditing (`audit()`) rather than manual `ef` tuning.

**Not designed for:**
- **Filtered / metadata search:** no predicate filtering (`WHERE year = 2024`), hybrid BM25, or distributed sharding.
- **Unverified x86_64 server benchmark parity:** runtime-dispatched AVX-512 (F/BW/VNNI) and AVX2+FMA kernels are implemented (with AVX2+FMA CI-tested on Linux x86_64), but the 13-dataset rival comparison table was measured on an Apple M3 Max only.
- **Ultra-fast self-tuned builds:** Day-0 `idx.build(X)` without training queries skips trial builds and is fast, and `tune="off"` skips trials even with training queries; full self-tuning (`tune="auto"` with `train_queries`) takes 1.4× to 24× as long as the fastest rival (454× on GIST1M vs LoRANN's 2s build).
- **Tight memory & read-only SSD mode:** in RAM mode, `vindex` uses 0.92× to 2.13× the memory per item of the fastest rival; `Index.load(path, vectors="ssd")` mmaps `numbers.f32` from SSD to cut RAM (at 2–23× lower QPS), but refuses `add`/`delete`/`update` — load with `vectors="ram"` for mutations.
- **Scale beyond ~1.5M vectors or GPU acceleration:** tested up to 1.45M items on CPU only.

## Where to go next
| If you want | Read |
|---|---|
| to install and use it (Python & Rust) | [docs/GUIDE.md](https://github.com/srir84/vector-index-rust/blob/main/docs/GUIDE.md), [playground/README.md](https://github.com/srir84/vector-index-rust/blob/main/playground/README.md) |
| codebase orientation & data layout | [ARCHITECTURE.md](https://github.com/srir84/vector-index-rust/blob/main/ARCHITECTURE.md) |
| how it works in standard ANN terms | [docs/HOW-IT-WORKS.md](https://github.com/srir84/vector-index-rust/blob/main/docs/HOW-IT-WORKS.md), [docs/DESIGN.md](https://github.com/srir84/vector-index-rust/blob/main/docs/DESIGN.md) |
| M3 Max paired search benchmarks | [docs/M3-PERFORMANCE.md](https://github.com/srir84/vector-index-rust/blob/main/docs/M3-PERFORMANCE.md) |
| security policy & trust boundaries | [SECURITY.md](https://github.com/srir84/vector-index-rust/blob/main/SECURITY.md) |
| every benchmark number and caveat | [docs/BENCHMARK.md](https://github.com/srir84/vector-index-rust/blob/main/docs/BENCHMARK.md), and [the results page](https://srir84.github.io/vector-index-rust/page/results.html) |
| release notes & version history | [CHANGELOG.md](https://github.com/srir84/vector-index-rust/blob/main/CHANGELOG.md) |
| the 5-part research archive & write-up | [docs/research/README.md](https://github.com/srir84/vector-index-rust/blob/main/docs/research/README.md), [docs/research/WRITE-UP.md](https://github.com/srir84/vector-index-rust/blob/main/docs/research/WRITE-UP.md), [docs/research/REPORT.md](https://github.com/srir84/vector-index-rust/blob/main/docs/research/REPORT.md) |
| a semantic search demo (1.45M GooAQ answers) | [demo/README.md](https://github.com/srir84/vector-index-rust/blob/main/demo/README.md) |
| the rivals' scripts and raw results | [vector-index-experiments](https://github.com/srir84/vector-index-experiments) |

## License
MIT ([LICENSE](https://github.com/srir84/vector-index-rust/blob/main/LICENSE)). The datasets have their own licences: see each source.
