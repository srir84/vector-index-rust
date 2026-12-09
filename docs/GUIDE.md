# Using vindex

Install, try, use from Python or Rust, the settings, and how to check the results. Paths in this page are from the repository's top folder.

## Get started

### 1. Install
Works on macOS (Apple Silicon) and Linux (`x86_64` and `aarch64`), with Python 3.10 or newer.

**From PyPI / crates.io (no compiler required for Python):**
```sh
pip install vindex-rs     # imports as `import vindex`
cargo add vindex          # Rust library
```

**From source** (requires stable [rustup](https://rustup.rs) `>= 1.89`; macOS 27 requires `>= 1.93` for Mach-O `LINKEDIT` alignment, and [uv](https://docs.astral.sh/uv/) or `pip`):

```sh
git clone https://github.com/srir84/vector-index-rust.git
cd vector-index-rust
uv venv --python 3.13 .venv                          # or: python3 -m venv .venv
uv pip install --python .venv numpy maturin h5py     # or: .venv/bin/pip install numpy maturin h5py
tools/build_py.sh                                    # builds the package into .venv and checks it loads
```
The last line should print `vindex 0.2.0 built and loads`. `h5py` is only for the playground below.

For 1–7% more speed on your local CPU, `tools/build_py_pgo.sh` builds it guided by a practice run (needs `rustup component add llvm-tools-preview`).

### 2. Try it on a public dataset
The playground downloads a dataset, builds an index on it, searches it, and checks every answer against the true ones:
```sh
.venv/bin/python playground/play.py list                               # 22 datasets: text, photos, code, chatbot
.venv/bin/python playground/play.py run yi-128-ip                     # quickest: 0.27 GB download, a few minutes in all
.venv/bin/python playground/play.py run yahoo-minilm-384-normalized    # 1 GB download, then about 5 minutes to build
.venv/bin/python playground/play.py ui                                 # or the browser page: http://127.0.0.1:8035/ (Ctrl-C stops it)
```
It shows each build step as it runs. Then it shows the memory, the settings the index picked, and, at each target, the share of the true top 10 found and the searches per second. `playground/README.md` has the steps, the datasets, and how to use your own file.

### 3. Use it in your own code
```python
import numpy as np
import vindex

rng = np.random.default_rng(0)
X = rng.standard_normal((20_000, 64), dtype=np.float32)       # items: one row of float32 per vector
Q = rng.standard_normal((100, 64), dtype=np.float32)           # queries

# Day 0: fast deterministic build (no IDs or training queries required)
idx = vindex.Index(64, metric="cos")                           # "cos", "ip", or "l2"
idx.build(X)                                                   # auto-assigns ids 0..len(X)-1

ids1, dists1, checks1 = idx.search(Q[0], k=10)                 # 1D single query -> 1D outputs
found, dists, checks = idx.search(Q, k=10, list_size=100)      # 2D batch with fixed effort

# Once you have sample queries (never your test set), adapt the index online:
train_q = rng.standard_normal((2_000, 64), dtype=np.float32)
report = idx.adapt_queries(train_q)                            # detects OOD, adds query links, learns effort table
found, dists, checks = idx.search(Q, k=10, target=0.95)        # per-query budget aiming at 95% recall@10
found, dists, checks = idx.search(Q, k=10, target=0.95, threads=8)   # spread queries over 8 cores

idx.add(1_000_000, rng.standard_normal(64, dtype=np.float32))  # incremental mutations
idx.delete(0)
idx.update(1, rng.standard_normal(64, dtype=np.float32))
idx.refresh_query_links()                                      # explicit OOD link refresh after many mutations

idx.save("my_index")                                           # a folder
ssd = vindex.Index.load("my_index", vectors="ssd")             # mmap full vectors from SSD (read-only)
print(idx.memory())                                            # resident bytes in RAM, by part
print(idx.stats())
print(idx.diagnostics())                                       # lightweight health hints (cached telemetry only)
```

- **Build:** uses all cores (`threads=N` to limit). `ids` is optional (defaults to `0..len(X)-1`) and `train_queries` (alias: `train_questions`) is optional. While it runs, `idx.build_progress()` from another thread gives the phase, step, done and total.
- **Vectors:** `float32` only (convert with `.astype(np.float32)`; `float64` is refused), every row the same length, no NaN or infinity. Queries must come from the same model as the items, or its paired model (for example CLIP's text and image halves).
- **Metric:** the one the model was made for. `cos` suits most text and image models; `ip` is for models scored by a plain dot product; `l2` is squared Euclidean distance.
- **Answers:** `found` holds ids (`-1` where fewer than `k` live items exist), `dists` their distances (smaller is closer), `checks` the distance evaluations per query. Passing a 1D `(dim,)` query returns `(ids_1d, dists_1d, int_checks)`.
- **Day-0 vs. calibrated search:** if you search without `list_size` or `target` before calibrating with `train_queries` or `adapt_queries()`, `search()` falls back to `list_size=max(100, k)`. Once calibrated, `target=0.95` is the default.
- **Threads:** searches from several Python threads run side by side; a mutation waits until running searches finish.
- **On SSD:** an index loaded with `vectors="ssd"` (alias: `numbers="ssd"`) is read-only — `add`, `delete`, and `update` raise `ValueError`; load with `vectors="ram"` (the default) for mutations.

## It tunes itself to your data
- **At build (`tune="auto"`, the default):** when `train_queries` is provided (with at least 10,000 items and 800 sample queries), `vindex` benchmarks candidate graph degree (`r`), slack (`alpha`), 8-bit vs 4-bit codes, `rerank`, and popular-node extra links on a sample (a fifth of the data, 20,000–100,000 items) and keeps the fastest at 95% recall@10. `idx.tuning()` shows what it tried. Builds take 2.6–7× longer when trial tuning runs; on Day 0 without `train_queries` (`idx.build(X)`) it skips trials automatically, or pass `tune="off"` to skip trials even with `train_queries`.
- **In use:** `vindex` tracks usage stats (including `bin_drift` across query difficulty bins) and runs lagged-rate Bernoulli spot checks (up to `audit_budget`, default 2% of search work). `idx.audit()` checks those against exact ground truth, reporting mean recall, `p10` tail recall, and confidence margins; when a target is missed it automatically relearns the effort table. `idx.diagnostics()` returns lightweight hints from cached telemetry (never scans full vectors or builds trial indexes); `idx.suggest()` additionally runs a trial rebuild when enough spot-checked queries accumulate.
- **A target is aimed at, not promised:** in the playground, Yahoo's target 0.95 found 93.6% of the true top 10. For the benchmark, the index picked each dataset's target on tuning queries, and the test queries then found 94.68% to 96.24%.

```python
print(idx.usage())                  # searches, checks, latency, difficulty bin distribution & bin_drift
print(idx.audit())                  # spot checks so far: mean recall, p10 tail recall, and margin of error
idx.relearn_effort()                # relearn the effort table from spot-checked queries
print(idx.diagnostics())            # instant O(1) hints (drift, mutation churn, missed targets)
for s in idx.suggest():             # diagnostics + optional trial rebuild if >=15% faster
    print(s["what"], s["why"])
real = idx.checked_questions()      # the spot-checked queries, for rebuilding or inspection
```

## Settings
Pass them as keywords, e.g. `vindex.Index(64, "cos", r=48, rerank=100)`. The main ones:

| Setting | Default | What it does |
|---|---|---|
| `r` | 32 | max links per item |
| `l_build` | 200 | build search list size: higher makes a better graph, more slowly |
| `alpha` | 1.2 | Vamana pruning slack |
| `rerank` | 50 | top candidates re-scored with exact `float32` vectors (`tune="auto"` also tries 15 and 25) |
| `learned_effort` | true | learn per-query early-stopping table when `train_queries` or `adapt_queries()` is provided |
| `question_links` | auto | query-guided OOD links: `auto`, `on`, or `off` |
| `build_space` | auto | for `ip`, build graph on Möbius-transformed vectors `x / |x|²`: `auto`, `same`, or `flipped` |
| `seed` | 7 | build order random seed |
| `tune` | auto | self-tune graph degree, slack, code width, rerank, and popular links at build when `train_queries` is given (`auto` or `off`; skipped automatically when `train_queries=None`) |
| `max_bytes_per_item` | 0 | skip tuning choices exceeding this RAM budget per item (`0`: no limit) |
| `question_bits` | 16 | query quantization against codes: `16` (i16), `32` (f32), or `8` (i8; `code_bits=4` requires `question_bits=16` and rejects other values with `ValueError`) |
| `code_bits` | 8 | `8` (SQ8), `4` (SQ4, 2 values/byte), or `0` (exact `float32` walk) |
| `audit_budget` | 0.02 | target fraction of search work spent on unbiased online spot checks (`0`: off) |
| `relearn_every` | 500 | relearn effort table after this many new spot checks if a target is missed (`0`: never) |
| `track_usage` | true | record online usage stats |
| `effort_apart` | true | split training queries into disjoint sets for query links, effort calibration, and tuning timing |
| `renumber` | true | BFS-reorder node slots after build for memory locality |
| `popular_links` | auto | extra edges between popular answer nodes on clustered workloads: `auto`, `on`, or `off` |
| `repair` | occlude | how `delete` repairs inbound neighbors: `occlude`, `append`, or `prune` |
| `n_replace` | 8 | replacement candidates offered to each neighbor on `delete` |
| `qlinks_refresh_every` | 0 | automatic query-link refresh interval (`0`: explicit `refresh_query_links()` only; avoids surprise stalls on `add()`) |

[DESIGN.md](DESIGN.md) explains the algorithmic details behind each component.

## Experimental bucket search (`--features research`)
The IVF-style bucket experiment (`build_buckets()` / `search_buckets()`) and raw validation helpers (`debug_*`) are gated behind Cargo feature `research` and excluded from default Rust and Python builds. To build with them for reproducing historical steps 39–40, pass `--features research` to `cargo` or `maturin`.

## Use from Rust
`crates/vindex/examples/basic.rs` builds, searches, changes, saves and loads:

```sh
cargo run --release -p vindex --example basic
```

## Checking it
```sh
cargo test -p vindex --release           # Rust tests on small random data, including recall@10 against exact search
uv pip install --python .venv pytest    # once, for the Python tests
.venv/bin/python -I -m pytest tests/     # the Python package
REUSE_GRID=1 validate/run_all.sh         # each build step's check, against the experiments' recorded results
validate/run_all.sh 9 10                 # or just some steps
```

- **CI** (`.github/workflows/ci.yml`) runs rustdoc (`-D warnings`), clippy, Rust tests (default and `--all-features`, including adversarial tests in `crates/vindex/tests/adversarial.rs`), examples, and Python `pytest` on macOS (Apple Silicon: NEON + runtime SDOT) and Linux x86_64 (runtime AVX2+FMA) using stable Rust.

- **`validate/run_all.sh`** needs [vector-index-experiments](https://github.com/srir84/vector-index-experiments) cloned next to this repository's folder (or its path in `VINDEX_EXPERIMENTS`), with its prepared data (about 57 GB). Without it, the archived results are in `validate/results/`. Note: historical step 2 requires regenerating `validate/fixtures/glove_v0_map.npz` via `validate/export_prototype_map.py`, and scripts using `debug_*` or `build_buckets` require building with `--features research`. `cargo test` and the playground need nothing else. With the data, `run_all.sh` takes about an hour and a half.
  - `REUSE_GRID=1` reuses steps 18 and 21's saved grids: every choice of links, slack and copy size, built at full size and timed. Without it, they are made again, which takes about an hour more.
- **Steps that time searches** (11, 12, 18 to 21 and 24 to 26) should run on an otherwise idle machine.
- **The held-back tests and full-size runs are not part of it.** Each is meant to run once:
  - part 2: `validate/step22.py rivals`, then `validate/step22.py`;
  - part 3: `validate/step27.py rivals`, then `validate/step27.py`;
  - part 4: steps 28 to 32 (`validate/step29.py`, `validate/step30.py rivals`, then `validate/step30.py`, and so on);
  - part 5: `validate/step42.py ours`, `validate/step42.py changes` and `validate/step42.py rivals`, then `validate/step42.py`. These take about 6 hours.
  - ScaNN runs in Docker, which must be running for the rivals' runs.
- **The reports' numbers are checked too:** `validate/step33.py` (the results page), `validate/step43.py` (`docs/research/REPORT.md` part 5 and `docs/research/WRITE-UP.md`) and `validate/step47_readme.py` (the two tables in `docs/BENCHMARK.md`) check every number against the results files.
- **`docs/research/STEPS.md`** says what each historical step checks and what it found.

## Files
| File | What it holds |
|---|---|
| `README.md` | project overview, Day-0 quickstart, highlights, and trade-offs |
| `ARCHITECTURE.md` | codebase orientation, module map, memory/disk layout, and concurrency model |
| `docs/GUIDE.md`, `docs/HOW-IT-WORKS.md`, `docs/BENCHMARK.md` | this guide, standard ANN terminology, and full benchmark tables + caveats |
| `docs/DESIGN.md` | deep-dive algorithmic design notes |
| `docs/research/` | archived 5-part research history (`WRITE-UP.md`, `REPORT.md`, `SPEC.md`, `STEPS.md`) |
| `playground/` | try it on a public dataset or your own file, from the command line or a browser page |
| `demo/` | ask questions of GooAQ's 1.45 million Google answers on your own machine |
| `crates/vindex` | the core Rust index library (plus `tests/adversarial.rs`) |
| `crates/vindex-py` | the Python package (`cp310-abi3` + PEP 561 `.pyi` stubs) |
| `validate/` | historical validation steps, plus `run_all.sh` |
| `tests/` | Python integration tests |
| `tools/` | `build_py.sh`, `build_py_pgo.sh`, `smoke_test_wheel.py`, `draw_report.py`, `results_page.py`, `record_playground.py` |
