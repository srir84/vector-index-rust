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
    E --> F["learned effort table"]
    F --> G["SQ8 / SQ4 codes"]
  end
  subgraph search["Search (every query)"]
    Q["query"] --> W["SIMD beam walk on codes<br/>(fixed L or learned effort)"]
    W --> R["exact float32 rerank<br/>(top rerank candidates)"]
    R --> T["top k"]
  end
  G --> W
  N[("float32 vectors<br/>RAM or mmap SSD")] --> R
```

</details>

## Repository structure
```text
vector-index-rust/
  crates/vindex/            core Rust library (no Python dependency)
    src/                    public API + pub(crate) internals
    tests/adversarial.rs    black-box adversarial regression suite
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

### Public modules
| Module | Responsibility |
|---|---|
| `index` | Public `Index`, `Settings`, `Effort`, `Tune`, `Switch`, `Repair`, `AdaptReport`, `Memory`, `Stats`, `SearchOut` |
| `metric` | Exact `float32` `Cos`/`Ip`/`L2` distances (`dot_n`, `l2sq_n`) with ARM NEON and runtime-dispatched x86_64 AVX2+FMA kernels, bit-for-bit identical to `portable::dot`/`portable::l2sq` |
| `codes` | SQ8 / SQ4 scalar quantization, query preparation (`i16`/`i8`/`f32`), and SIMD kernels (ARM NEON + runtime `dotprod` SDOT, x86_64 AVX2+FMA) |
| `persist` | Directory save/load (`meta.bin` written last, streamed `numbers.f32`, snapshot validation, `Numbers::Ram` or `Numbers::Mapped`) |
| `audit` | Unbiased lagged-rate Bernoulli online spot checks (`SpotChecks`), mean + `p10` tail recall and confidence margins (`Estimate`) |
| `usage` | Query counters, check quantiles, hit popularity, and query difficulty `bin_drift` |
| `suggest` | O(1) `Index::diagnostics()` health hints and `Index::suggest()` trial-backed rebuild recommendations |
| `tune` | Build-time self-tuning (`Tune::Auto` default when `train_queries` is supplied): sample trial benchmarking for degree, slack, code width, rerank, and popular links |
| `progress` | Thread-safe build progress snapshots (`phase`, `step`, `done`, `total`) |

### Internal modules (`pub(crate)`)
| Module | Responsibility |
|---|---|
| `store` | Full `float32` vectors (`Store::Ram` or read-only `Store::Mapped` via `memmap2`) |
| `graph` | Flat CSR-style fixed-width adjacency array (`r_slots` per slot), alive bitmap, and optional extra edges for popular nodes |
| `search` | Beam search (`walk`, `seed`), `CandidateList`, generation-tagged `Visited`, and exact rerank (`finish_rerank`) |
| `score` | 4-wide pipelined candidate evaluation (`score_codes`, `score_full`) with software prefetching |
| `prefetch` | Cache-line prefetch hints (`prfm` on aarch64, `_mm_prefetch` on x86_64) |
| `prune` | Vamana alpha-pruning (`prune`), with metric-aware occlusion checks (including negative `Metric::Ip` distances) |
| `build` | Entry-point selection, growing parallel batches, out-edge linking, and back-edge pruning |
| `qlinks` | OOD ratio check, RoarGraph-style query-guided edges, and popular-node extra links |
| `effort` | Two-stage learned effort table (`L1 = 10` probe -> 8 difficulty bins -> per-target `L2` lookup, scale-relative tie epsilon) |
| `changes` | Incremental `add`, `delete` (occlusion-aware neighbor repair), `update` (retires old slot to `pending_free` and allocates a new slot to prevent phantom inbound edges), slot recycling |
| `layout` | Post-build BFS node reordering (`permute_rows` in-place cycle permutation) for memory locality |
| `rng` | Deterministic SplitMix64/Xoshiro RNG |

### Research-only modules (`--features research`)
| Module | Responsibility |
|---|---|
| `buckets` | Experimental IVF-style bucket scan (excluded from default builds) |
| `debug` | Raw graph/distance validation helpers for historical `validate/` scripts |

## End-to-end trace: search (`Index::search_into`)
1. `Index::search_into` (`crates/vindex/src/index.rs`) validates query dimensions/finiteness and selects sequential vs. Rayon parallel execution (`threads > 1`).
2. Each thread reuses a thread-local `Scratch` (`search.rs`: `Visited` generation array, `CandidateList`, `Prepared` quantized query) so searches do zero heap allocation in the steady state.
3. `codes.prepare(q, &mut s.prep)` (`codes.rs`) computes scaled query weights (`i16` by default) and constant offsets in `f64` precision.
4. For `Effort::Target(t)`: stage 1 walks to `L1 = 10` (`search::walk`) to measure the 10th-candidate distance `z`, maps `z` to one of 8 difficulty bins via `effort.table_array()`, and continues the walk to `L2.max(k)`. For `Effort::List(l)`: walks directly to `l.max(k)`.
5. Inside `walk`, unvisited neighbors are prefetched (`prefetch::prefetch_bytes`) and scored 4-wide via `score::score_codes` -> `codes::distance_n` (NEON/SDOT or AVX2+FMA).
6. `search::finish_rerank` re-scores the top `rerank.max(k)` candidates with exact `float32` vectors (`store.row` + `metric.distance_n`) and writes the final `k` external IDs and exact distances.
7. If `track_usage` or `audit_budget > 0` is enabled, per-batch counters and lagged-rate Bernoulli spot-check samples merge once under the `online` mutex.

## How data sits in memory
- **Graph links:** flat `Vec<u32>` of `slots * r_slots` (`r_slots ≈ 1.3 * r`), plus `deg: Vec<u32>` and `alive: Vec<u8>`.
- **Popular extra links:** empty unless clustered query workloads trigger them; flat `extra_at`/`extra_n`/`extra` arrays.
- **ID mapping:** `ids: Vec<u64>` (`u64::MAX` sentinel for dead/free slots) plus `id_to_slot: HashMap<u64, u32>`.
- **Quantized codes:** flat `Vec<u8>` (`dim` bytes/item for SQ8, `dim.div_ceil(32) * 16` bytes/item for SQ4), plus per-dim `low`/`step` and L2 centered `norm2`.
- **Full `float32` vectors:** either in RAM (`Store::Ram`) or memory-mapped from `numbers.f32` (`Store::Mapped`, read-only).
- **Möbius build space (`Metric::Ip`):** computed during build and **dropped immediately after build** (`self.flipped.clear(); self.flipped.shrink_to_fit()`), then recomputed lazily only if an IP mutation (`add`/`update`) occurs.
- **Memory accounting:** `Index::memory()` reports true resident heap bytes (including `extra` links, `id_to_slot` table, and resident `flipped` if materialized).

## Concurrency & mutation safety
- **Searches** take a shared read lock (`&self` in Rust; `RwLock::read` in Python) and release the Python GIL (`py.detach`). Multiple search calls run concurrently with zero contention on the graph/store; online stats merge once per batch under a short mutex.
- **Mutations** (`add`, `delete`, `update`, `adapt_queries`, `refresh_query_links`) take exclusive write access (`&mut self` in Rust; `RwLock::write` in Python).
- **SSD safety:** `Store::Mapped` refuses `add`/`delete`/`update` with a clean error (`Err` / `ValueError`) rather than panicking.
- **Pitfall when modifying `update()` or `delete()`:** never overwrite a slot in place on `update()` — inbound edges from other nodes would silently point to the new vector with stale pruning geometry. Always retire the old slot via `delete_slot` (`pending_free`) and allocate a fresh slot.

## Files on disk
A saved index is a directory (little-endian binary + JSON):
- `meta.bin`: versioned header (version 2 appends extensible `key=value` metadata; v1 folders still load). Written **last** so an incomplete save is never treated as valid; `load()` validates all sizes, slot bounds, `start`, and `free.u32` entries before allocating, and re-verifies `meta.bin` against concurrent modification.
- `links.u32`, `degree.u32`, `alive.u8`, `ids.u64`, `free.u32`: graph and ID state.
- `extra_n.u8`, `extra.u32`: popular-node extra links (present only when non-empty).
- `codes.u8`: quantized codes (removed if saving a `code_bits=0` index over an existing folder).
- `numbers.f32`: full `float32` vectors streamed directly to disk in slot order (zero extra full-dataset copy).
- `train_q.f32`: training queries (kept only when query links are enabled; stale file removed otherwise).
- `usage.json`, `checked_q.f32`: online usage stats and spot-check queries.
- `tuning.json`: build-time self-tuning trial log (when `Tune::Auto` ran with training queries).

## Python package surface
```python
import vindex

idx = vindex.Index(dim, metric="cos", **settings)
idx.build(X, ids=None, train_queries=None)
idx.adapt_queries(Q)                                    # online OOD links + learned effort
ids, dists, checks = idx.search(q, k=10)                # 1D or 2D; uses target=0.95 once calibrated
ids, dists, checks = idx.search(Q, k=10, list_size=100) # explicit fixed effort
idx.add(id, x); idx.delete(id); idx.update(id, x)
idx.diagnostics(); idx.audit(); idx.usage(); idx.memory()
idx.save("folder"); ssd = vindex.Index.load("folder", vectors="ssd")
```

## Verification layers
- **Rust unit tests** (`cargo test --release -p vindex`): bit-for-bit SIMD parity (`metric`, `codes`), graph/pruning invariants, persistence, mutations, tuning, and (under `--all-features`) research buckets.
- **Rust black-box adversarial suite** ([`crates/vindex/tests/adversarial.rs`](crates/vindex/tests/adversarial.rs)): L2 origin shifts, tiny/huge vector scaling, unbiased audit sampling, large-`k` learned effort, SSD mutation rejection, corrupted `free.u32`, duplicate/reserved IDs, Day-0 + `adapt_queries`.
- **Python integration & wheel smoke tests** ([`tests/test_package.py`](tests/test_package.py), [`tools/smoke_test_wheel.py`](tools/smoke_test_wheel.py)): 1D/2D search, type stubs & packaging checks, recall@10 >= 0.90 across `cos`/`ip`/`l2`, `cp310-abi3` wheel verification.
