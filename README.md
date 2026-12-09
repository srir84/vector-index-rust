# vindex

[![CI](https://github.com/srir84/vector-index-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/srir84/vector-index-rust/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/srir84/vector-index-rust)](https://github.com/srir84/vector-index-rust/releases)
[![Benchmarks](https://img.shields.io/badge/benchmarks-live%20results-blue)](https://srir84.github.io/vector-index-rust/page/results.html)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Embedded vector search in pure Rust (ARM NEON/SDOT + x86_64 AVX2/FMA) + Python — Vamana graph + SQ8/SQ4 SIMD traversal, Möbius MIPS build space, query-guided OOD edges, and per-query recall-targeted early stopping.**

![vindex against the fastest other index tried, on 13 public datasets](diagrams/benchmark.png)
<sub>Single-core QPS at 95% recall@10 on an Apple M3 Max across 13 VIBE datasets (188k–1.45M vectors, built with `tune="auto"`). Full charts & caveats: <a href="https://srir84.github.io/vector-index-rust/page/results.html">live benchmark dashboard</a>.</sub>

AI models turn text, photos and other data into lists of numbers (vectors), where similar things get similar numbers. Finding the vectors closest to a query in a fraction of a millisecond over millions of items, without comparing against every one, is the job of a *vector index*.

vindex starts fast out of the box with zero training queries, and adapts once real queries arrive. Give it vectors to index today; when you have sample queries, call `adapt_queries(Q)` so it can detect out-of-distribution workloads, attach query-guided links, and learn a per-query early-stopping table for recall-targeted search (e.g. `target=0.95`, which found 93.6% to 96.2% recall@10 in tests).

## Why it's interesting
- **Fast on Apple Silicon, portable on x86_64 & ARM64:** on one core of an M3 Max (with `tune="auto"`), 1.12× to 2.08× faster than the fastest other index tried on 9 of 13 public VIBE datasets, level on 2, slower on 2. Runtime-dispatched ARM NEON/SDOT and x86_64 AVX2+FMA kernels run on standard stable Rust (`>= 1.88`) with no `-C target-cpu=native` lock-in.
- **Zero-config Day 0, recall-targeted when queries arrive:** `idx.build(X)` works immediately without IDs or training queries. Calling `idx.adapt_queries(Q)` learns per-query search effort so you can ask for `target=0.95` instead of guessing `ef`, and unbiased online spot checks (`idx.audit()`) verify recall while in use.
- **Handles hard OOD & MIPS queries:** on chatbot attention vectors (maximum inner product), Möbius build space + query-guided links + popular-node extra edges make it 1.75× to 1.95× as fast as RoarGraph (Faiss HNSW never reaches 95%). On text-to-image search it is 2.08× (LAION) and 1.38× (ImageNet) as fast as Faiss IVF-PQ, and level with Glass on Yandex (0.93×).
- **Changes in place:** add, delete (with occlusion-aware neighbor repair), and update items without a rebuild. After adding 10%, deleting 10%, and updating 10%, recall stayed within 1 point of a fresh build on all 13 datasets ([docs/research/REPORT.md](docs/research/REPORT.md)).
- **Checked in the open:** scripts recompute the benchmark tables and dashboard from the raw result files, and the full 5-part history — misses included — is preserved in [docs/research/](docs/research/).

## How fast is it?

Queries per second on one core of an Apple M3 Max, finding 95% of each question's true 10 closest items (recall@10), on 13 public datasets of 187,843 to 1.45 million items:
- **Faster on 9:** 1.12× to 2.08× the fastest other index tried.
- **Level on 2** (within 10%): GIST1M and Yandex.
- **Slower on 2:** the two GloVe word datasets, where ScaNN is 1.36× and 1.37× as fast.
- **On all 16 cores** the lead is smaller: vindex is slower on 5 of the 13 (Glass is faster on Landmark, GIST1M and Yandex).

The others include Google's ScaNN, Meta's Faiss (HNSW, HNSW-SQ8 and IVF-PQ), and the research indexes Glass, RoarGraph, CoreNN and LoRANN.

**The catches,** in short ([docs/BENCHMARK.md](docs/BENCHMARK.md) has them all, with every number):
- **Measured on Apple M3 Max only.** The 13-dataset numbers were measured with `tune="auto"` and a profile-guided build on Apple Silicon (where Glass's ARM kernels are switched off upstream). Runtime-dispatched x86_64 AVX2+FMA kernels were added after that benchmark freeze; x86_64 Linux server numbers have not yet been benchmarked and added here.
- **We set the rivals up.** Most were tuned over a small grid of settings on sample queries, widened where a pick sat at the edge. Glass and RoarGraph ran only on the datasets where they led on 100,000-item samples. Their authors may know better settings.
- **Only one dataset was untouched until the end.** GloVe-100 was kept out until the code was frozen, and vindex came third on it. Eight others were each held back for one round, and test queries measured progress between rounds, though they never picked vindex's settings.

## Try it in 5 minutes

**Just want to verify the Rust core (macOS or Linux, stable Rust `>= 1.88`, no data downloads)?**
```sh
git clone https://github.com/srir84/vector-index-rust.git
cd vector-index-rust
cargo test --release -p vindex
```

**Build the Python package and run the interactive playground** (macOS or Linux; requires stable [rustup](https://rustup.rs) `>= 1.88` and [uv](https://docs.astral.sh/uv/)):

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv numpy maturin h5py
tools/build_py.sh                                    # prints "vindex 0.1.0 built and loads"
.venv/bin/python playground/play.py run yi-128-ip    # downloads 0.27 GB, builds, searches, checks every answer
.venv/bin/python playground/play.py ui               # or the same in a browser: http://127.0.0.1:8035/
```

![The playground page: download a dataset, build an index, search it](playground/playground.gif)

*The playground in a browser. Waits are sped up about 7×; the page's own clock shows the real time.*

## Use it in your code
```python
import numpy as np
import vindex

rng = np.random.default_rng(0)
X = rng.standard_normal((20_000, 64), dtype=np.float32)        # vectors to index
Q = rng.standard_normal((100, 64), dtype=np.float32)           # queries

# Day 0: fast deterministic build — no IDs or training queries required
idx = vindex.Index(64, metric="cos")
idx.build(X)
ids, dists, checks = idx.search(Q[0], k=10)                    # 1D single query or 2D batch

# Optional: once you have representative queries, calibrate recall-targeted search + OOD links
train_q = rng.standard_normal((2_000, 64), dtype=np.float32)
idx.adapt_queries(train_q)
ids, dists, checks = idx.search(Q, k=10, target=0.95)          # per-query budget aiming at 95% recall@10

idx.add(20_000, rng.standard_normal(64, dtype=np.float32))     # incremental add / delete / update
idx.save("my_index")
ssd = vindex.Index.load("my_index", vectors="ssd")             # mmap full vectors from SSD (read-only)
```

[docs/GUIDE.md](docs/GUIDE.md) covers the rest: mutations, opt-in `tune="auto"`, SSD mode, threads, `diagnostics()` / `audit()`, every setting, use from Rust (`cargo run --release -p vindex --example basic`), and how to check the results yourself.

## How it works, in plain words

![vindex build and search pipeline](diagrams/ARCHITECTURE-d1-5b705811.png)

- **A map of neighbours:** each item links to a few similar items (a Vamana graph, as in DiskANN). A search walks the links toward the query.
- **Small copies first:** the walk compares scalar-quantized codes (8 or 4 bits per coordinate) using SIMD kernels, then re-checks the best few with full `float32` vectors.
- **Effort per query:** easy queries stop early and hard ones search longer, using a table learned from sample queries.
- **Shortcuts for unusual queries:** when queries look unlike the items (text searching photos, or chatbot attention heads), it links items that sample queries found together, as RoarGraph does.
- **Optional auto-tuning:** pass `tune="auto"` with training queries to benchmark candidate degree, slack, and code widths on a sample and keep the fastest.

**What moved the needle most** (measured ablations at full size, 95% recall@10, [docs/BENCHMARK.md](docs/BENCHMARK.md#what-each-piece-adds)):
- **Quantized 4/8-bit walk vs. float32:** 2.6× faster on GooAQ, 2.3× on LAION (`0.38×` and `0.44×` without codes)
- **OOD question links:** **33×** faster on Llama attention vectors (`0.03×` without them)
- **Popular-node extra links:** 2.4× faster on Llama (`0.42×` without them)
- **Learned per-query stopping table:** 1.28× faster on GloVe (`0.78×` with a fixed list size)

None of these parts is new on its own. The work is in combining them cleanly, unbiased online auditing, and portable SIMD execution. [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) names the published work each part builds on, [docs/BENCHMARK.md](docs/BENCHMARK.md#what-each-piece-adds) measures what each adds, and [docs/DESIGN.md](docs/DESIGN.md) goes deeper.

**Start reading the Rust core at:**
- [`crates/vindex/src/codes.rs`](crates/vindex/src/codes.rs) — 8-bit and 4-bit quantized vector packing with runtime-dispatched ARM NEON/SDOT and x86_64 AVX2+FMA scoring
- [`crates/vindex/src/effort.rs`](crates/vindex/src/effort.rs) — learned per-query early-stopping table for recall-targeted search
- [`crates/vindex/src/qlinks.rs`](crates/vindex/src/qlinks.rs) — automatic OOD detection and query-guided edges (text → image, attention heads)
- [`crates/vindex/src/search.rs`](crates/vindex/src/search.rs) — Vamana graph walk and 4-wide pipelined candidate scoring (`score.rs`)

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
- **Unverified x86_64 server benchmark parity:** runtime-dispatched AVX2+FMA kernels are implemented and CI-tested on Linux x86_64, but the 13-dataset rival comparison table was measured on an Apple M3 Max only.
- **Ultra-fast builds with `tune="auto"`:** default `tune="off"` builds quickly and deterministically; opting into `tune="auto"` takes 1.4× to 24× as long as the fastest rival (454× on GIST1M vs LoRANN's 2s build).
- **Read-write SSD indexes:** `Index.load(path, vectors="ssd")` mmaps `numbers.f32` to cut RAM (at 2–23× lower QPS), but refuses `add`/`delete`/`update` — load with `vectors="ram"` for mutations.
- **Scale beyond ~1.5M vectors or GPU acceleration:** tested up to 1.45M items on CPU only.

## Where to go next
| If you want | Read |
|---|---|
| to install and use it (Python & Rust) | [docs/GUIDE.md](docs/GUIDE.md), [playground/README.md](playground/README.md) |
| codebase orientation & data layout | [ARCHITECTURE.md](ARCHITECTURE.md) |
| how it works in standard ANN terms | [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md), [docs/DESIGN.md](docs/DESIGN.md) |
| every benchmark number and caveat | [docs/BENCHMARK.md](docs/BENCHMARK.md), and [the results page](https://srir84.github.io/vector-index-rust/page/results.html) |
| the 5-part research archive & write-up | [docs/research/README.md](docs/research/README.md), [docs/research/WRITE-UP.md](docs/research/WRITE-UP.md), [docs/research/REPORT.md](docs/research/REPORT.md) |
| a semantic search demo (1.45M GooAQ answers) | [demo/README.md](demo/README.md) |
| the rivals' scripts and raw results | [vector-index-experiments](https://github.com/srir84/vector-index-experiments) |

## License
MIT ([LICENSE](LICENSE)). The datasets have their own licences: see each source.
