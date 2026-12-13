# Architecture

**In one line:** one pure-Rust library (`crates/vindex`) implements the entire index behind a sealed public API; a thin mixed Python/Rust package (`crates/vindex-py`) wraps it with `cp310-abi3` bindings and PEP 561 `.pyi` type stubs.

![Flowchart](diagrams/ARCHITECTURE-d1-5b705811.png)

<details><summary>Diagram source (mermaid — flowchart)</summary>

```mermaid
flowchart LR
  subgraph build["Build (once) & optional adapt_queries"]
    A["vectors (+ optional training queries)"] --> B["build space<br/>(Möbius x/|x|² for MIPS, dropped after build)"]
    B --> C["Vamana graph<br/>(growing batches)"]
    C --> D{"OOD queries?"}
    D -- yes --> E["query-guided links + popular edges"]
    D -- no --> F
    E --> F["SQ8 / SQ4 codes"]
    F --> G["learned effort table"]
  end
  subgraph search["Search (every query)"]
    Q["query"] --> W["SIMD beam walk on codes<br/>(fixed L or learned effort)"]
    W --> R["exact float32 rerank<br/>(top rerank candidates)"]
    R --> T["top k"]
  end
  F --> W
  N[("float32 vectors<br/>RAM or mmap SSD")] --> R
```

</details>

## Repository structure
```text
vector-index-rust/
  crates/vindex/            core Rust library (no Python dependency)
    src/                    public API + pub(crate) internals
    tests/                  adversarial.rs + persist_gauntlet.rs (black-box & 14-file corruption suites)
    examples/               basic.rs (Day-0 + adapt_queries), kernels.rs
  crates/vindex-py/         PyO3 + maturin Python bindings (cp310-abi3)
    src/lib.rs              native extension module `_vindex`
    python/vindex/          public wrapper `__init__.py`, `__init__.pyi`, `py.typed`
  tests/                    Python integration tests (pytest)
  docs/                     GUIDE.md, HOW-IT-WORKS.md, BENCHMARK.md, DESIGN.md, research/
  playground/ demo/ page/   interactive playground, 1.45M GooAQ demo, benchmark dashboard
  validate/ tools/          historical validation checks, wheel smoke test, chart scripts
```

## Inside `crates/vindex`

### Core modules (`pub(crate)`, re-exported at crate root via `pub use`)
| Module | Responsibility |
|---|---|
| `index` | Public `Index`, `Settings`, `Effort`, `Tune`, `Switch`, `Repair`, `AdaptReport`, `Memory`, `Stats`, `SearchOut`, Day-0 codec fidelity self-check (`check_codec_fidelity`) |
| `metric` | Exact `float32` `Cos`/`Ip`/`L2` distances (`dot_n`, `l2sq_n`) with ARM NEON and runtime-dispatched x86_64 AVX-512F + AVX2+FMA kernels, bit-for-bit identical to `portable::dot`/`portable::l2sq` |
| `codes` | SQ8 / SQ4 scalar quantization, zero-alloc query preparation (`i16`/`i8`/`f32`), and SIMD kernels (ARM NEON + runtime `dotprod`/`i8mm` `SDOT`/`UDOT`/`USDOT`, x86_64 AVX-512F/BW/VNNI + AVX2+FMA) |
| `persist` | Atomic snapshot save/load (`snap-<tag>/` + `CURRENT` rename + exclusive `LOCK`, legacy flat v1/v2 read support, `LoadOptions { max_memory_bytes }`, `Numbers::Ram` or `Numbers::Ssd`) |
| `audit` | Lagged-rate Bernoulli online spot checks (`SpotChecks`), mean + `p10` tail recall and confidence margins (`Estimate`) |
| `usage` | Query counters, check quantiles, hardness bin distribution, and `bin_drift` |
| `suggest` | Cached `Index::diagnostics()` health hints and `Index::suggest()` trial-backed rebuild recommendations |
| `tune` | Build-time self-tuning (`Tune::Auto` default when `train_queries` is supplied): sample trial benchmarking for degree/slack plus full-size code width, rerank, and popular-link trials |
| `progress` | Thread-safe build progress snapshots (`phase`, `step`, `done`, `total`) |

### Internal modules (`pub(crate)`)
| Module | Responsibility |
|---|---|
| `store` | Full `float32` vectors (`Store::Ram` or read-only `Store::Mapped` via `memmap2`) |
| `graph` | Flat fixed-width adjacency array (`slots` per slot), alive bitmap, and optional `Option<ExtraLinks>` for popular nodes |
| `search` | Dual-heap beam search (`heap_walk_with<S, CHECK_ALIVE>`) with FIFO tie-breaking on flat scores, 1-byte generation-tagged `Visited`, rolling prefetch, and exact partial top-k rerank (`finish_rerank`) |
| `score` | 4-wide pipelined candidate evaluation (`CodeScore`, `FullScore`) with software prefetching |
| `prefetch` | Cache-line prefetch hints (`prfm` on aarch64, `_mm_prefetch` on x86_64) |
| `pod` | Sealed zero-copy byte-slice helpers for persistence |
| `prune` | Vamana alpha-pruning (`prune`, `occludes`), with metric-aware signed occlusion checks (including negative `Metric::Ip` distances) |
| `build` | Entry-point selection, exact-duplicate ring chaining, growing parallel batches, out-edge linking, back-edge pruning, and post-build BFS connectivity repair (0 unreachable nodes) |
| `qlinks` | OOD ratio check (scale-free `l2_gap` for `Metric::L2` + distance ratio for `Cos`/`Ip`), RoarGraph-style query-guided edges, and popular-node extra links |
| `effort` | Two-stage learned effort table (`L1 = 10` probe -> 8 difficulty bins -> per-target `L2` lookup, ULP-based `within_tie`) |
| `changes` | Incremental `add`, `delete` (occlusion-aware neighbor repair via `delete_inner`), `update` (retires old slot to `pending_free` and allocates a new slot to prevent phantom inbound edges), slot recycling |
| `layout` | Post-build BFS node reordering (`permute_rows` in-place cycle permutation) for memory locality |
| `rng` | Deterministic SplitMix64 RNG |

### Research-only modules (`--features research`)
| Module | Responsibility |
|---|---|
| `buckets` | Experimental IVF-style bucket scan (excluded from default builds) |
| `debug` | Raw graph/distance validation helpers for historical `validate/` scripts |

## End-to-end trace: search (`Index::search` / `Index::search_here`)
1. `Index::search` / `Index::search_here` -> `Index::search_batch` (`crates/vindex/src/index.rs`) validates query dimensions/finiteness, allocates the `SearchOut` batch arrays, and dispatches sequentially (`search_here`) or across the active Rayon pool (`search`).
2. Each thread reuses a thread-local `Scratch` (`search.rs`: 1-byte `Visited` generation array, dual-heap frontier buffers, `Prepared` quantized query) so the inner graph walk allocates no working buffers in steady state.
3. When quantized codes are active, `codes.prepare(q, &mut s.prep)` (`codes.rs`) computes scaled query weights (`i16` by default) and `f64` offsets/norms; if codes were disabled manually or by `check_codec_fidelity` (ill-conditioned vectors), the walk runs directly with `score::FullScore` on full `float32` vectors.
4. For `Effort::Target(t)`: stage 1 walks to `L1 = 10` (`heap_walk_with`) to measure the 10th-candidate distance `z`, maps `z` to one of 8 difficulty bins via the `Calibrated` snapshot under `RwLock`, and continues the walk to `L2.max(k)`. For `Effort::List(l)`: skips the effort lock and walks directly to `l.max(k)` (clamped by graph capacity).
5. Inside the walk, unvisited neighbors are prefetched (`prefetch::prefetch_bytes`, with rolling lookahead gated on `Score::wide_row()`) and scored 4-wide via `score::CodeScore` -> `codes::distance_n` (ARM NEON/SDOT/i8mm or x86_64 AVX-512F/BW/VNNI / AVX2+FMA) or `score::FullScore` -> `metric::distance_n`.
6. When codes are active, `search::finish_rerank` re-scores the top `rerank.max(k)` candidates with exact `float32` vectors (`store.row` + `metric.distance_n`) and writes the final `k` external IDs and exact distances (skipped when already walking with `FullScore`).
7. If `track_usage` or `audit_budget > 0` is enabled, per-batch counters and lagged-rate Bernoulli spot-check samples merge once under the `monitor` mutex.

## How data sits in memory
- **Graph links:** flat `Vec<u32>` of `capacity * slots` (`slots ≈ 1.3 * r`), plus `deg: Vec<u32>` and `alive: Vec<u8>`.
- **Popular extra links:** `Graph::extra: Option<ExtraLinks>` (none unless clustered query workloads trigger them; flat `at`/`n`/`flat` arrays inside `ExtraLinks`).
- **ID mapping:** `ext: Vec<u64>` (`u64::MAX` sentinel for dead/free slots) plus `slot_of: HashMap<u64, u32>`.
- **Quantized codes:** flat `Vec<u8>` (`dim` bytes/item for SQ8, `dim.div_ceil(32) * 16` bytes/item for SQ4), plus per-dim `low`/`step` and L2 centered `norm2: Vec<f64>`.
- **Full `float32` vectors:** either in RAM (`Store::Ram`) or memory-mapped from `numbers.f32` (`Store::Mapped`, read-only).
- **Möbius build space (`Metric::Ip`):** computed during build and **dropped immediately after build** (`self.flipped = None`), then recomputed lazily only if an IP mutation (`add`/`delete`/`update`) occurs.
- **Memory accounting:** `Index::memory()` reports resident bytes for graph links (including `extra` links), `Store::Ram` vectors + quantized codes, `ext`, `alive`, `slot_of` estimate, `flipped` (if materialized), and `train_q`, plus mapped `numbers.f32` bytes in `full_numbers_on_ssd` when in SSD mode.

## Concurrency & mutation safety
- **Searches** take a shared read lock (`&self` in Rust; `RwLock::read` in Python) and release the Python GIL (`py.detach`) after copying NumPy inputs into owned aligned C-order buffers. Multiple search calls run concurrently with zero contention on the graph/store; online stats merge once per batch under the `monitor` mutex.
- **Mutations** (`add`, `delete`, `update`, `adapt_queries`, `refresh_query_links`) take exclusive write access (`&mut self` in Rust; `RwLock::write` in Python).
- **SSD safety:** `Store::Mapped` refuses `add`/`delete`/`update` with a clean error (`Err` / `ValueError`) rather than panicking.
- **Pitfall when modifying `update()` or `delete()`:** never overwrite a slot in place on `update()` — inbound edges from other nodes would silently point to the new vector with stale pruning geometry. Always retire the old slot via `delete_inner` (`pending_free`) and allocate a fresh slot.

## Files on disk
A saved index is a directory using atomic snapshots (little-endian binary + JSON; legacy flat v1/v2 folders still load):
- `LOCK` + `CURRENT` + `snap-<tag>/`: `save()` takes an exclusive `LOCK`, writes all files into a fresh immutable `snap-<tag>/` directory, fsyncs, and atomically renames `CURRENT.<tag>.tmp -> CURRENT` before pruning old snapshots (existing SSD readers remain isolated on their open descriptors). `load_with_options()` is lock-free, validates `CURRENT` (`^snap-[0-9a-f.]+$`, non-symlink), rejects FIFOs/symlinks (`O_NOFOLLOW | O_NONBLOCK`) and sparse files, and checks peak RAM against `LoadOptions { max_memory_bytes }` before allocating.
- Inside `snap-<tag>/`: `meta.bin`, `links.u32`, `degree.u32`, `alive.u8`, `ids.u64`, `free.u32`, optional `extra_n.u8` + `extra.u32`, optional `codes.u8`, streamed `numbers.f32`, optional `train_q.f32`, `usage.json`, `checked_q.f32`, and optional `tuning.json`.

## Python package surface
See [docs/GUIDE.md](docs/GUIDE.md) for the complete Python API walkthrough and [`crates/vindex-py/python/vindex/__init__.pyi`](crates/vindex-py/python/vindex/__init__.pyi) for the CI-enforced type signature surface.

## Verification layers
- **Rust unit tests** (`cargo test --release -p vindex`): bit-for-bit SIMD parity (`metric`, `codes`), graph/pruning invariants, persistence, mutations, tuning, and (under `--all-features`) research buckets.
- **Rust adversarial & persistence suites** ([`crates/vindex/tests/adversarial.rs`](crates/vindex/tests/adversarial.rs), [`crates/vindex/tests/persist_gauntlet.rs`](crates/vindex/tests/persist_gauntlet.rs)): L2 origin shifts, tiny/huge vector scaling, unbiased audit sampling, large-`k` learned effort, SSD mutation rejection, 14-file corruption gauntlet, `CURRENT` traversal, FIFO/symlink/sparse rejection, read-only `0555`/`0444` loads, and multi-threaded stress.
- **Python integration, contract & wheel smoke tests** ([`tests/test_package.py`](tests/test_package.py), [`tests/test_tools_smoke.py`](tests/test_tools_smoke.py), [`tools/smoke_test_wheel.py`](tools/smoke_test_wheel.py)): 1D/2D search, `.pyi` stub-to-runtime parity, `unsafe_code` allowlist & sealed-module guards, HTTP server security guards, recall@10 >= 0.90 across `cos`/`ip`/`l2`, `cp310-abi3` wheel verification.
