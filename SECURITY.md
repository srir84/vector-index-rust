# Security Policy & Trust Model

## Trust Boundaries

`vindex` is designed around three explicit security guarantees:

1. **Saved folders at rest are untrusted input (RAM mode).**
   - Loading any arbitrary or corrupted folder with `Index::load_with_options(dir, Numbers::Ram, LoadOptions { max_memory_bytes: Some(...) })` (or Python `Index.load(dir, vectors="ram", max_memory_bytes=...)`) must return `Err` on malformed headers, out-of-range links/free-slots, non-finite vectors, symlinks/FIFOs (`O_NOFOLLOW | O_NONBLOCK`), sparse zero-block files, path traversal in `CURRENT`, or allocations exceeding `max_memory_bytes` — never undefined behavior, a panic, or an unbounded allocation.
   - `save()` writes each snapshot into a fresh immutable `snap-<tag>/` directory under an exclusive `LOCK` file and commits atomically via `CURRENT` rename.

2. **SSD memory-mapped mode (`Numbers::Ssd`) assumes immutable backing files.**
   - `Numbers::Ssd` maps `numbers.f32` directly into the process address space via `mmap` for zero-copy OS-paged reads.
   - Concurrent external modification or truncation of a mapped `numbers.f32` file by another process is **out of scope** and can cause `SIGBUS` or data races. Services loading untrusted tenant folders must either copy them into a service-owned read-only directory or load with `Numbers::Ram` + `max_memory_bytes`.

3. **Public APIs return `Err` / `ValueError` on invalid inputs.**
   - Non-finite (`NaN`/`Inf`) vectors or targets, unbounded `Settings`, `k > 100_000`, `threads == 0 || threads > 1024`, negative or duplicate IDs, and mutations on `Numbers::Ssd` indexes all fail cleanly.
   - `crates/vindex-py` enforces `#![forbid(unsafe_code)]`; `crates/vindex` enforces `#![deny(unsafe_code)]` everywhere except its audited SIMD kernels (`codes`, `metric`, `prefetch`, `buckets`), `store` (`mmap`), and sealed `pod` byte views.

## Local Tooling (`playground/` and `demo/`)

The local playground and demo servers bind strictly to `127.0.0.1`, enforce a strict `Host` header allowlist against DNS rebinding, and require custom request headers (`X-Playground: 1` / `X-Demo: 1`) on compute/mutation endpoints. They are intended for local development and evaluation only, not direct public internet exposure.

## Reporting a Vulnerability

Please open a private security advisory on GitHub (`https://github.com/srir84/vector-index-rust/security/advisories/new`) with reproduction steps and affected commit/version.
