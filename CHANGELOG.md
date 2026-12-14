# Changelog

All notable changes to `vindex` (Rust crate `vindex`, Python package `vindex-rs`) are documented here.

## [0.3.0] - 2026-12-13

### Highlights
- **Parallel batch mutations & compaction:** added `add_batch`, `delete_batch`, `upsert_batch`, and memory-reclaiming `compact()` (returning `CompactReport` with reclaimed slots, capacity shrink, and reachability verification) plus `stats()["tombstone_frac"]` in Python.
- **`k`-aware effort calibration & 99%-recall rerank scaling:** learned effort tables now calibrate across `k ∈ {1, 10, 100}` (`MAX_CALIBRATED_K = 100`, persisted in backward-compatible `effort_k.bin`) with dynamic `effective_rerank` widening that eliminates the 99%-recall rerank ceiling on quantized indexes.
- **Constrained ID-allowlist filtering:** added `Index::search_filtered` / `search_filtered_here` in Rust and `idx.search(..., allow=...)` / `idx.search_filtered(...)` in Python with automatic exact brute-force crossover on small allowlists, `O(log L)` traverse-all / collect-allowed graph walk, automatic underfill rescue, honest `FilterStrategy` / `rescued_queries` reporting, and `audit()`/`usage()` isolation.
- **Production observability, cancellation & memory guard:** derived `serde::Serialize` on all public Rust reports, results, configs, enums, and `Error`; added cooperative lock-free `Progress::cancel()` / `Index::cancel_build()` with clean unbuilt rollback; added phase-by-phase `BuildOptions::max_memory_bytes` / Python `build(..., max_memory_bytes=...)` with fallible allocations.
- **Automatic `float16` / `bfloat16` Python input conversion:** accepts `np.float16` and `bfloat16` (e.g. `ml_dtypes.bfloat16`) vectors at the Python boundary with exact pure-Rust conversion, C-level `PyUntypedArray` anti-spoofing and pre-materialization shape/budget checks, and zero overhead on the aligned C-contiguous `float32` fast path.
- **Front-door API & concurrency polish:** added `checked_queries()` alias alongside `checked_questions()`, exposed `simd_backend()`, moved `save()` onto the shared read lock (serialized by `save_lock` so searches run concurrently with snapshots), and fixed the x86_64 wide-row prefetch threshold.

### Verification & CI Hardening
- Added live Intel SDE AVX-512F/BW/VNNI execution, ASan + TSan sanitizers, MSRV 1.89 verification, exhaustive 65,536-pattern `f16`/`bf16` conversion tests, and real `ml_dtypes` `bfloat16` round-trip tests in CI.
- Upgraded `tools/bench_x86.py` with isolated per-tool peak RSS (`VmHWM`), symmetric single/multi-core sweeps up to 99% recall, 1D p50/p99 latency, and cancellation-bounded exact float64 ground truth.

### Known Limitations
- The 13-dataset rival benchmark table was measured on an Apple M3 Max only; live Linux `x86_64` AVX-512 server rival comparisons via `tools/bench_x86.py` are planned next.
- No metadata/payload store (`WHERE` predicates), hybrid BM25, distributed sharding, or GPU acceleration (constrained ID-allowlist filtering via `allow=` / `search_filtered()` is built in).

## [0.2.0] - 2026-12-13

### Highlights
- **Cross-platform runtime-dispatched SIMD:** added x86_64 AVX-512 (F/BW/VNNI) and AVX2+FMA kernels alongside ARM NEON + runtime `dotprod`/`i8mm` (`SDOT`/`UDOT`/`USDOT`) — builds on standard stable Rust (`>= 1.89`, or `>= 1.93` on macOS 27) with no `-C target-cpu=native` lock-in.
- **Day-0 + online adaptation ergonomics:** `idx.build(X)` works without IDs or training queries (skipping trial builds for instant startup), while `idx.build(X, train_queries=Q)` keeps default self-tuning (`tune="auto"`) and `idx.adapt_queries(Q)` adapts an existing index online without rebuilding the base graph.
- **Messy-data resilience (Day-0 hardened):** added automatic build-time codec fidelity self-check (`FullScore` exact `float32` fallback when extreme column spans collapse 8-bit quantization), exact-duplicate chaining into rings + post-build BFS connectivity repair (**0 unreachable nodes** across all 13 VIBE datasets), FIFO tie-breaking for flat-score queries, and squared-L2 OOD detection parity (`l2_gap`).
- **Crash-safe atomic persistence & memory budget:** `save()` writes immutable `snap-<tag>/` snapshots with exclusive `LOCK` + atomic `CURRENT` rename (keeping legacy flat v1/v2 read support); `load_with_options()` / `Index.load(..., max_memory_bytes=...)` enforces a RAM cap before allocating and rejects symlinks, FIFOs, and sparse files.
- **Hot-path search speedups:** zero steady-state heap allocations in `Codes::prepare()`, pure-`f32` scoring fast path for normal-scale `Cos`/`Ip` (keeping `f64` precision for `L2` and extreme scales), and a zero-Python-call aligned C-contiguous NumPy fast path in `vindex-py` (+12–19% batch QPS and 1.45–1.47× faster 1D single-query latency on 100k VIBE slices).
- **Portable packaging:** `cp310-abi3` Python wheels (`manylinux` x86_64/aarch64 + macOS arm64) and `sdist` as `vindex-rs` (imports as `import vindex`), PEP 561 `.pyi` type stubs, and standalone `vindex` crate on crates.io.

### Correctness & Safety
- **Numeric precision:** centered `f64` L2 `norm2` (preserving recall under large origin shifts), `f64` query quantization scaling & `normalize()`, and 4-ULP tie tolerance (`within_tie()`) for exact recall auditing.
- **Graph & mutation invariants:** shared signed `prune::occludes()` in delete neighbor repair, slot retirement on `update()` to prevent phantom inbound edges, delete-all re-rooting, `k > lmax` handling in learned effort, and clean rejection of mutations in read-only `vectors="ssd"` mode.
- **Online recall audit:** unbiased lagged-rate Bernoulli sampling, `parse_target_label()` for `k != 10`, streaming-write drift tolerance, persisted `generation` + `snapshot_id`, and pre-allocation bounds checking in `persist.rs`.
- **Safe Python FFI:** explicit `np.require(..., requirements=("C", "A"))` fallback for Fortran/strided/unaligned NumPy views and owned copies before releasing the GIL; thread-safe `RwLock` sharing across Python threads.
- **Verification:** added black-box adversarial Rust integration tests (`crates/vindex/tests/adversarial.rs`), a 14-file persistence corruption gauntlet (`crates/vindex/tests/persist_gauntlet.rs`), runnable Rust doctests, and README quickstart execution in pytest.

### API & Packaging
- Sealed internal Rust modules as `pub(crate)` and gated experimental bucket/debug helpers behind `--features research`.
- Added 1D single-query `search(q)` support in Python, cached-only `diagnostics()`, explicit `refresh_query_links()`, and `qlinks_refresh_every=0` default (opt-in periodic refresh).
- Added self-contained Linux x86_64 server benchmark harness (`tools/bench_x86.py`).
- Updated `serde` lockfile from yanked `1.0.229` to `1.0.230`.

### Known Limitations
- The 13-dataset rival benchmark table was measured on an Apple M3 Max only; live Linux `x86_64` AVX-512 server benchmark numbers are pending via `tools/bench_x86.py`.
- No filtered/metadata search, distributed sharding, or GPU acceleration; tested up to 1.45M vectors on CPU.

## [0.1.0] - 2026-11-28

- Initial five-part research and engineering release: Vamana graph + SQ8/SQ4 SIMD traversal on Apple Silicon, Möbius build space for MIPS, query-guided OOD links, popular-node hub edges, self-tuning (`tune="auto"`), per-query learned stopping, online audit, and 13-dataset VIBE benchmark archive (`docs/research/`).
