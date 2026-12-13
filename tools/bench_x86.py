#!/usr/bin/env python3
"""Self-contained Linux x86_64 (or ARM64) server benchmark for vindex vs. rivals on public VIBE datasets.

Designed so renting an x86_64 server (e.g. AWS c7i.4xlarge, GCP c3-standard-16, Hetzner CCX43)
takes one setup block and one command:

    # 1. Verify AVX-512 / AVX2 unit + adversarial tests live on the server CPU:
    cargo test --release -p vindex

    # 2. Install the exact published wheel users get (or build locally) plus desired rivals:
    uv venv .venv && uv pip install --python .venv vindex-rs numpy h5py faiss-cpu hnswlib lorann usearch

    # 3. Run the benchmark across 1 and all physical cores (~1-2 hours on 16 cores):
    .venv/bin/python -I tools/bench_x86.py --datasets gooaq,laion,llama,glove,simplewiki --tune both --out bench_x86.json

    # Quick smoke test on a 25k slice (~20 seconds):
    .venv/bin/python -I tools/bench_x86.py --datasets llama --limit 25000 --tune off --out /tmp/smoke.json

Methodology:
  - Official VIBE HDF5 files verified by cryptographic SHA-256 (or multipart MD5 tag for GIST1M).
  - Leak-free train/test split: uses the file's disjoint `learn` queries when present; otherwise holds out
    20,000 seeded rows from `train` (removed from the index) and computes exact float64 top-10 ground truth
    with a cancellation-bounded direct L2 fallback and mandatory 100.0% self-recall gate.
  - Tie-safe recall@10: pure scale-relative float64 tolerance (4 float32 ULPs; unit floor on cosine only).
  - Isolated per-tool subprocesses (default `--isolate`) measure true OS peak RSS (`VmHWM` on Linux /
    `ru_maxrss` on macOS) and prevent cross-tool allocator or cache pollution.
  - Symmetric multi-core sweeps (`--search-threads 1,all`) up to 99% recall@10, 1D p50/p99 latency at
    >=95% recall, build time, and full CPU/physical-core/NUMA/SIMD provenance for every tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

VIBE_BASE = "https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main"

DATASETS: dict[str, dict[str, Any]] = {
    "gooaq": {
        "file": "gooaq-distilroberta-768-normalized.hdf5",
        "url": f"{VIBE_BASE}/gooaq-distilroberta-768-normalized.hdf5",
        "sha256": "96a19109ba8a7e77d681d480f600eaa36b8f0fb453bb98bb3e1915c8cc5f2df9",
        "metric": "cos",
        "ood": False,
        "label": "GooAQ (768d cos)",
    },
    "laion": {
        "file": "laion-clip-512-normalized.hdf5",
        "url": f"{VIBE_BASE}/laion-clip-512-normalized.hdf5",
        "sha256": "a152088cefc13ac9fdfaa1722ae40a67a3a3b6598d764bf01ab162a61a2d1be9",
        "metric": "cos",
        "ood": True,
        "label": "LAION (512d cos OOD)",
    },
    "llama": {
        "file": "llama-128-ip.hdf5",
        "url": f"{VIBE_BASE}/llama-128-ip.hdf5",
        "sha256": "43c6a366d1e7dfd9e331e712708a664f91f8dbda1928c9923ef730d6718a2f52",
        "metric": "ip",
        "ood": True,
        "label": "Llama (128d ip MIPS)",
    },
    "glove": {
        "file": "glove-200-cosine.hdf5",
        "url": f"{VIBE_BASE}/glove-200-cosine.hdf5",
        "sha256": "5c0c316db8dd6c2503ea842ba8dc698d1513aa89a6655cc0d4be35d47645f5e0",
        "metric": "cos",
        "ood": False,
        "label": "GloVe (200d cos hard)",
    },
    "gist": {
        "file": "gist-960-euclidean.hdf5",
        "url": "https://ann-benchmarks.com/gist-960-euclidean.hdf5",
        "etag_md5_8m": "34da1d8a80764582ee4b0c0839b7c32a-459",
        "metric": "l2",
        "ood": False,
        "label": "GIST1M (960d l2)",
    },
    "simplewiki": {
        "file": "simplewiki-openai-3072-normalized.hdf5",
        "url": f"{VIBE_BASE}/simplewiki-openai-3072-normalized.hdf5",
        "sha256": "5b012e832cc6ffd72c248ce5e8ac12d34441c7692a4546e2a5672ebe2d4d4aa3",
        "metric": "cos",
        "ood": False,
        "label": "SimpleWiki (3072d OpenAI cos)",
    },
    "landmark": {
        "file": "landmark-nomic-768-normalized.hdf5",
        "url": f"{VIBE_BASE}/landmark-nomic-768-normalized.hdf5",
        "sha256": "9e870c21f3a33cea1adb9055ce0e7af0988557b5e4e21485a661f40365be286a",
        "metric": "cos",
        "ood": False,
        "label": "Landmark (768d cos)",
    },
    "yandex": {
        "file": "yandex-200-cosine.hdf5",
        "url": f"{VIBE_BASE}/yandex-200-cosine.hdf5",
        "sha256": "6026207dfe23ef0730d227f8269744fbf24c4052989feecffaeb12ce22264af5",
        "metric": "cos",
        "ood": True,
        "label": "Yandex (200d cos OOD)",
    },
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def process_peak_rss_bytes() -> int:
    """Return this process's peak resident set size in bytes (Linux VmHWM or rusage ru_maxrss)."""
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(errors="replace").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    return int(raw) if sys.platform == "darwin" else int(raw) * 1024


def process_current_rss_bytes() -> int:
    """Return this process's current resident set size in bytes when available, else peak RSS."""
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    return process_peak_rss_bytes()


def detect_physical_cores() -> int:
    logical = os.cpu_count() or 1
    physical = logical
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True).strip()
            if out.isdigit() and int(out) > 0:
                physical = int(out)
        except Exception:
            pass
    elif shutil.which("lscpu"):
        try:
            out = subprocess.check_output(["lscpu", "-p=CORE,SOCKET"], text=True)
            cores = {line.strip() for line in out.splitlines() if line and not line.startswith("#")}
            if cores:
                physical = len(cores)
        except Exception:
            pass
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = len(os.sched_getaffinity(0))
            if aff > 0:
                physical = min(physical, aff)
        except OSError:
            pass
    return max(1, physical)


def cpu_info() -> dict[str, Any]:
    logical = os.cpu_count() or 1
    physical = detect_physical_cores()
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "logical_cores": logical,
        "physical_cores": physical,
        "smt_enabled": logical > physical,
        "numa_nodes": None,
        "cpu_affinity_count": None,
        "cpu_model": platform.processor() or "unknown",
        "simd_flags": [],
        "vindex_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("VINDEX_")},
    }
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = sorted(os.sched_getaffinity(0))
            info["cpu_affinity_count"] = len(aff)
        except OSError:
            pass
    node_dir = Path("/sys/devices/system/node")
    if node_dir.is_dir():
        nodes = [p for p in node_dir.iterdir() if p.name.startswith("node") and p.name[4:].isdigit()]
        if nodes:
            info["numa_nodes"] = len(nodes)

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        text = cpuinfo.read_text(errors="replace")
        for line in text.splitlines():
            if line.startswith("model name") and info["cpu_model"] in ("unknown", "", "x86_64"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
            if line.startswith("flags") or line.startswith("Features"):
                raw = set(line.split(":", 1)[1].split())
                wanted = [
                    "avx2",
                    "fma",
                    "avx512f",
                    "avx512bw",
                    "avx512vl",
                    "avx512vnni",
                    "asimd",
                    "asimddp",
                    "i8mm",
                ]
                info["simd_flags"] = [f for f in wanted if f in raw]
                break
    elif sys.platform == "darwin":
        try:
            info["cpu_model"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except Exception:
            pass
    try:
        import vindex

        info["vindex_version"] = getattr(vindex, "__version__", "unknown")
        info["vindex_simd_backend"] = vindex.simd_backend() if hasattr(vindex, "simd_backend") else "unknown"
    except Exception:
        info["vindex_version"] = "not installed"
        info["vindex_simd_backend"] = "unknown"
    return info


def detect_rivals() -> dict[str, str]:
    avail: dict[str, str] = {}
    try:
        import faiss  # type: ignore

        opts = faiss.get_compile_options() if hasattr(faiss, "get_compile_options") else ""
        avail["faiss"] = f"{getattr(faiss, '__version__', 'installed')} ({opts})"
    except ImportError:
        pass
    try:
        import hnswlib  # type: ignore

        avail["hnswlib"] = getattr(hnswlib, "__version__", "installed")
    except ImportError:
        pass
    try:
        import lorann  # type: ignore

        avail["lorann"] = getattr(lorann, "__version__", "installed")
    except ImportError:
        pass
    try:
        import usearch  # type: ignore

        avail["usearch"] = getattr(usearch, "__version__", "installed")
    except ImportError:
        pass
    try:
        import glass  # type: ignore

        if hasattr(glass, "Searcher") and hasattr(glass, "Index"):
            avail["glass"] = getattr(glass, "__version__", "installed")
    except ImportError:
        pass
    return avail


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def multipart_md5_8m(path: Path) -> str:
    digests = []
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            digests.append(hashlib.md5(chunk).digest())
    return f"{hashlib.md5(b''.join(digests)).hexdigest()}-{len(digests)}"


def ensure_hdf5(name: str, data_dir: Path) -> Path:
    spec = DATASETS[name]
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / spec["file"]
    ok = data_dir / f"{name}.verified"
    if path.exists() and ok.exists():
        return path

    if not path.exists():
        log(f"Downloading {name} from {spec['url']} -> {path}")
        tmp = path.with_suffix(".tmp")
        if shutil.which("curl"):
            subprocess.check_call([
                "curl", "-fSL", "--proto", "=https", "--proto-redir", "=https",
                "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", str(tmp), spec["url"],
            ])
        else:
            class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req, fp, code, msg, headers, newurl):
                    if not newurl.lower().startswith("https://"):
                        raise urllib.error.URLError(f"refusing non-HTTPS redirect to {newurl}")
                    return super().redirect_request(req, fp, code, msg, headers, newurl)

            opener = urllib.request.build_opener(_HttpsOnlyRedirect)
            with opener.open(spec["url"], timeout=120) as resp, tmp.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f)
        target = tmp
    else:
        target = path

    log(f"Verifying checksum for {name}...")
    if "sha256" in spec:
        got = sha256_file(target)
        if got != spec["sha256"]:
            if target != path:
                target.unlink(missing_ok=True)
            raise RuntimeError(f"{name} SHA-256 mismatch: got {got}, expected {spec['sha256']}")
    elif "etag_md5_8m" in spec:
        got = multipart_md5_8m(target)
        if got != spec["etag_md5_8m"]:
            if target != path:
                target.unlink(missing_ok=True)
            raise RuntimeError(f"{name} multipart MD5 mismatch: got {got}, expected {spec['etag_md5_8m']}")
    if target != path:
        target.rename(path)
    ok.write_text("ok\n")
    return path


def normalize_rows(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64, copy=False)
    norms = np.linalg.norm(x64, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return np.ascontiguousarray(x64 / norms, dtype=np.float32)


def exact_topk_distances(
    x: np.ndarray, q: np.ndarray, metric: str, k: int = 10, *, x_chunk: int | None = None, q_chunk: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact float64 top-k (ids, distances) for queries `q` against `x` without cancellation drift."""
    n, d = x.shape
    nq = len(q)
    k = min(k, n)
    if k == 0 or nq == 0:
        return np.empty((nq, k), dtype=np.int64), np.empty((nq, k), dtype=np.float64)

    out_i = np.full((nq, k), -1, dtype=np.int64)
    out_d = np.full((nq, k), np.inf, dtype=np.float64)

    mu = np.mean(x, axis=0, dtype=np.float64) if metric == "l2" else None
    eps_l2_coeff = 16.0 * max(d, 1) * float(np.finfo(np.float64).eps)
    # Keep per-chunk float64 item buffers <= ~64 MB even at 3072d.
    chunk_x = x_chunk if x_chunk is not None else max(512, min(8_192, int(8_000_000 // max(d, 1))))

    for qs in range(0, nq, q_chunk):
        qe = min(qs + q_chunk, nq)
        b_nq = qe - qs
        q64 = np.ascontiguousarray(q[qs:qe], dtype=np.float64)
        qc = (q64 - mu) if metric == "l2" else q64
        q_norm2 = np.sum(qc * qc, axis=1) if metric == "l2" else None

        best_d = np.full((b_nq, k), np.inf, dtype=np.float64)
        best_i = np.full((b_nq, k), -1, dtype=np.int64)
        rows = np.arange(b_nq)[:, None]

        for xs in range(0, n, chunk_x):
            xe = min(xs + chunk_x, n)
            xb64 = np.ascontiguousarray(x[xs:xe], dtype=np.float64)
            if metric == "cos":
                d_chunk = 1.0 - (qc @ xb64.T)
            elif metric == "ip":
                d_chunk = -(qc @ xb64.T)
            else:
                xbc = xb64 - mu
                x_norm2 = np.sum(xbc * xbc, axis=1)
                norm_sum = q_norm2[:, None] + x_norm2[None, :]
                d_est = np.maximum(norm_sum - 2.0 * (qc @ xbc.T), 0.0)
                err = eps_l2_coeff * norm_sum
                ck = min(k, xe - xs)
                for qi in range(b_nq):
                    # Upper bound on true k-th distance guarantees zero missed top-k candidates even under
                    # catastrophic cancellation (e.g., giant outliers shifting `mu`).
                    hi = d_est[qi] + err[qi]
                    hi_k = float(np.partition(hi, ck - 1)[ck - 1]) if ck == k else np.inf
                    thresh = min(float(best_d[qi, k - 1]), hi_k)
                    cand = np.flatnonzero((d_est[qi] - err[qi]) <= thresh)
                    if cand.size == 0:
                        continue
                    diff = xb64[cand] - q64[qi]
                    exact_d = np.sum(diff * diff, axis=1)
                    comb_d = np.concatenate([best_d[qi], exact_d])
                    comb_i = np.concatenate([best_i[qi], cand.astype(np.int64) + xs])
                    ord_k = np.argsort(comb_d, kind="stable")[:k]
                    best_d[qi] = comb_d[ord_k]
                    best_i[qi] = comb_i[ord_k]
                continue

            ck = min(k, xe - xs)
            part = np.argpartition(d_chunk, ck - 1, axis=1)[:, :ck]
            pd = d_chunk[rows, part]
            pi = part.astype(np.int64) + xs

            comb_d = np.concatenate([best_d, pd], axis=1)
            comb_i = np.concatenate([best_i, pi], axis=1)
            keep = np.argpartition(comb_d, k - 1, axis=1)[:, :k]
            best_d = comb_d[rows, keep]
            best_i = comb_i[rows, keep]

        order = np.argsort(best_d, axis=1, kind="stable")
        out_i[qs:qe] = best_i[rows, order]
        out_d[qs:qe] = best_d[rows, order]

    return out_i, out_d


def exact_query_item_distances(x: np.ndarray, q: np.ndarray, ids: np.ndarray, metric: str) -> np.ndarray:
    """Compute exact float64 distances for returned `ids` `(nq, k)` against `x` and `q`."""
    nq, k = ids.shape
    out = np.full((nq, k), np.inf, dtype=np.float64)
    valid = (ids >= 0) & (ids < len(x))
    for i in range(nq):
        m = valid[i]
        if not np.any(m):
            continue
        rows = x[ids[i, m]].astype(np.float64)
        qi = q[i].astype(np.float64)
        if metric == "cos":
            out[i, m] = 1.0 - rows @ qi
        elif metric == "ip":
            out[i, m] = -(rows @ qi)
        else:
            diff = rows - qi
            out[i, m] = np.sum(diff * diff, axis=1)
    return out


def recall_at_k(
    x: np.ndarray, q: np.ndarray, got_ids: np.ndarray, truth_dists: np.ndarray, metric: str, k: int = 10
) -> float:
    """Tie-safe recall@k: counts returned items within 4 float32 ULPs (scale-relative) of the exact float64 k-th distance."""
    nq = len(q)
    k_eff = min(k, got_ids.shape[1], truth_dists.shape[1])
    if nq == 0 or k_eff == 0:
        return 1.0
    got_d = exact_query_item_distances(x, q, got_ids[:, :k_eff], metric)
    cut = truth_dists[:, k_eff - 1].astype(np.float64)
    f32_eps = float(np.finfo(np.float32).eps)
    # Cosine distance `1.0 - dot` subtracts from 1.0, so near-zero ties carry float32 unit-scale rounding;
    # L2 and IP use pure relative scale in float64 (no arbitrary floor and no float32 overflow on huge L2).
    scale = np.maximum(np.abs(cut), 1.0) if metric == "cos" else np.abs(cut)
    eps = 4.0 * f32_eps * scale
    hits = 0
    for i in range(nq):
        seen: set[int] = set()
        for j in range(k_eff):
            idx = int(got_ids[i, j])
            if idx >= 0 and idx not in seen and got_d[i, j] <= cut[i] + eps[i]:
                seen.add(idx)
                hits += 1
    return hits / (nq * k_eff)


def pick_pq_m(dim: int, max_m: int = 128) -> int:
    """Choose the largest exact divisor of `dim` <= min(dim // 2, max_m) for Faiss IVFPQFastScan."""
    cap = min(max(1, dim // 2), max_m)
    for m in range(cap, 0, -1):
        if dim % m == 0:
            return m
    return 1


def parse_search_threads(spec: str, threads_all: int) -> list[int]:
    out: list[int] = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        t = threads_all if tok == "all" else int(tok)
        t = max(1, min(t, threads_all))
        if t not in out:
            out.append(t)
    return out or [1]


def load_dataset(
    name: str, data_dir: Path, prepared_dir: Path | None, limit: int | None, max_train_q: int = 20_000
) -> dict[str, Any]:
    spec = DATASETS[name]
    metric = spec["metric"]

    if prepared_dir is not None and (prepared_dir / name / "slice.npy").exists():
        pdir = prepared_dir / name
        x_file = "slice.npy" if (limit is not None and limit <= 100_000) else "items_full.npy"
        x = np.ascontiguousarray(np.load(pdir / x_file), dtype=np.float32)
        q_train = np.ascontiguousarray(np.load(pdir / "q_train.npy"), dtype=np.float32)
        q_test = np.ascontiguousarray(np.load(pdir / "q_test.npy"), dtype=np.float32)
        if limit is not None and len(x) > limit:
            x = np.ascontiguousarray(x[:limit])
        if len(q_train) > max_train_q:
            q_train = np.ascontiguousarray(q_train[:max_train_q])
    else:
        import h5py  # type: ignore

        h5_path = ensure_hdf5(name, data_dir)
        log(f"Loading HDF5 {h5_path}...")
        with h5py.File(h5_path, "r") as f:
            train = np.asarray(f["train"], dtype=np.float32)
            test = np.asarray(f["test"], dtype=np.float32)
            learn = np.asarray(f["learn"], dtype=np.float32) if "learn" in f else None

        if metric == "cos":
            train = train[np.linalg.norm(train, axis=1) > 0]
            test = test[np.linalg.norm(test, axis=1) > 0]
            if learn is not None:
                learn = learn[np.linalg.norm(learn, axis=1) > 0]

        rng = np.random.default_rng(42)
        if len(test) > 1000:
            test = test[rng.choice(len(test), size=1000, replace=False)]

        if learn is not None:
            q_train = learn[rng.choice(len(learn), size=min(max_train_q, len(learn)), replace=False)]
            x = train
        else:
            n_hold = min(max_train_q, max(1000, len(train) // 10))
            perm = rng.permutation(len(train))
            q_train = train[perm[:n_hold]]
            x = train[perm[n_hold:]]

        if limit is not None and len(x) > limit:
            x = x[:limit]
        x = np.ascontiguousarray(x, dtype=np.float32)
        q_train = np.ascontiguousarray(q_train, dtype=np.float32)
        q_test = np.ascontiguousarray(test, dtype=np.float32)

    if metric == "cos":
        x = normalize_rows(x)
        q_train = normalize_rows(q_train)
        q_test = normalize_rows(q_test)

    log(f"{name}: computing exact top-10 ground truth on {len(x):,} x {x.shape[1]} ({metric})...")
    t0 = time.perf_counter()
    truth_ids, truth_dists = exact_topk_distances(x, q_test, metric, k=10)
    self_rec = recall_at_k(x, q_test, truth_ids, truth_dists, metric, k=10)
    if self_rec < 1.0:
        raise RuntimeError(f"{name}: ground-truth oracle self-recall failed ({self_rec:.6f} < 1.0)")
    log(f"{name}: ground truth ready in {time.perf_counter() - t0:.2f}s (oracle self-recall=1.0000)")
    return {
        "name": name,
        "label": spec["label"],
        "metric": metric,
        "ood": spec["ood"],
        "x": x,
        "q_train": q_train,
        "q_test": q_test,
        "truth_ids": truth_ids,
        "truth_dists": truth_dists,
    }


def interpolate_qps_at(points: list[dict[str, Any]], target_recall: float = 0.95) -> float | None:
    """Log-linear interpolation of QPS at `target_recall` along the upper Pareto frontier of (recall, qps)."""
    by_rec = sorted(points, key=lambda p: (-p["recall"], -p["qps"]))
    frontier: list[dict[str, Any]] = []
    best_qps = -1.0
    for p in by_rec:
        if p["qps"] > best_qps:
            frontier.append(p)
            best_qps = p["qps"]
    frontier.reverse()
    below = [p for p in frontier if p["recall"] < target_recall]
    above = [p for p in frontier if p["recall"] >= target_recall]
    if not above:
        return None
    if not below:
        return float(max(p["qps"] for p in above))
    p1 = below[-1]
    p2 = above[0]
    if p2["recall"] <= p1["recall"]:
        return float(p2["qps"])
    frac = (target_recall - p1["recall"]) / (p2["recall"] - p1["recall"])
    log_qps = math.log(max(p1["qps"], 1e-9)) * (1.0 - frac) + math.log(max(p2["qps"], 1e-9)) * frac
    return float(math.exp(log_qps))


def pick_point_at_recall(points: list[dict[str, Any]], target_recall: float = 0.95) -> dict[str, Any] | None:
    """Pick the fastest sweep point reaching at least `target_recall`, or `None` if target was never reached."""
    above = [p for p in points if p["recall"] >= target_recall]
    if not above:
        return None
    return max(above, key=lambda p: p["qps"])


def measure_1d_latency(query_fn, q_test: np.ndarray, max_queries: int = 200) -> dict[str, float]:
    n_1d = min(max_queries, len(q_test))
    if n_1d == 0:
        return {"p50_us": 0.0, "p99_us": 0.0}
    for i in range(min(10, n_1d)):
        query_fn(q_test[i])
    lat_us = []
    for i in range(n_1d):
        ts = time.perf_counter()
        query_fn(q_test[i])
        lat_us.append((time.perf_counter() - ts) * 1e6)
    return {
        "p50_us": round(float(np.percentile(lat_us, 50)), 1),
        "p99_us": round(float(np.percentile(lat_us, 99)), 1),
    }


def summarize_sweeps(
    sweeps_by_threads: dict[str, list[dict[str, Any]]], search_threads: list[int], threads_all: int
) -> dict[str, Any]:
    qps95_by_t: dict[str, float | None] = {}
    qps99_by_t: dict[str, float | None] = {}
    for t in search_threads:
        key = str(t)
        pts = sweeps_by_threads.get(key, [])
        q95 = interpolate_qps_at(pts, 0.95)
        q99 = interpolate_qps_at(pts, 0.99)
        qps95_by_t[key] = round(q95, 1) if q95 is not None else None
        qps99_by_t[key] = round(q99, 1) if q99 is not None else None
    all_key = str(threads_all) if (threads_all > 1 and threads_all in search_threads) else None
    return {
        "qps95_1t": qps95_by_t["1"] if "1" in qps95_by_t else "unmeasured",
        "qps99_1t": qps99_by_t["1"] if "1" in qps99_by_t else "unmeasured",
        "qps95_all": qps95_by_t[all_key] if all_key is not None else "unmeasured",
        "qps99_all": qps99_by_t[all_key] if all_key is not None else "unmeasured",
        "all_core_threads": threads_all if all_key is not None else None,
        "qps95_by_threads": qps95_by_t,
        "qps99_by_threads": qps99_by_t,
    }


def rss_summary(rss_before: int, n_items: int, self_reported_bpi: float | None = None) -> dict[str, Any]:
    """Capture true OS peak RSS (`VmHWM`) and post-build RSS delta cleanly separated from self-reported bytes."""
    peak = process_peak_rss_bytes()
    cur = process_current_rss_bytes()
    delta = max(0, cur - rss_before)
    return {
        "peak_rss_mb": round(peak / (1024 * 1024), 1),
        "index_rss_delta_mb": round(delta / (1024 * 1024), 1),
        "rss_bytes_per_item": round(delta / max(n_items, 1), 1),
        "self_reported_bytes_per_item": round(self_reported_bpi, 1) if self_reported_bpi is not None else None,
    }


def bench_vindex(
    ds: dict[str, Any],
    tune: str,
    reps: int,
    threads_all: int,
    search_threads: list[int],
    with_telemetry: bool = False,
) -> dict[str, Any]:
    import vindex

    x, q_train, q_test, metric = ds["x"], ds["q_train"], ds["q_test"], ds["metric"]
    rss_before = process_current_rss_bytes()

    t0 = time.perf_counter()
    idx = vindex.Index(
        x.shape[1],
        metric=metric,
        tune=tune,
        seed=0,
        track_usage=with_telemetry,
        audit_budget=0.02 if with_telemetry else 0.0,
    )
    tq_arg = q_train if len(q_train) > 0 else None
    idx.build(x, train_queries=tq_arg, threads=threads_all)
    build_s = time.perf_counter() - t0
    rss = rss_summary(rss_before, len(x), idx.memory()["total_bytes"] / max(len(x), 1))
    tr = idx.tuning()
    calibrated = bool(idx.has_learned_effort())

    # 1. Self-calibrated target=0.95 snapshot (when training queries calibrated effort)
    cal_report: dict[str, Any] | None = None
    if calibrated:
        idx.search(q_test[:100], k=10, target=0.95, threads=1)
        times_1t = []
        for _ in range(reps):
            ts = time.perf_counter()
            ids, _, checks = idx.search(q_test, k=10, target=0.95, threads=1)
            times_1t.append(time.perf_counter() - ts)
        cal_qps_1t = len(q_test) / float(np.median(times_1t))
        cal_rec = recall_at_k(x, q_test, ids, ds["truth_dists"], metric, k=10)

        idx.search(q_test[:100], k=10, target=0.95, threads=threads_all)
        times_all = []
        for _ in range(reps):
            ts = time.perf_counter()
            idx.search(q_test, k=10, target=0.95, threads=threads_all)
            times_all.append(time.perf_counter() - ts)
        cal_qps_all = len(q_test) / float(np.median(times_all))
        cal_lat = measure_1d_latency(lambda q1: idx.search(q1, k=10, target=0.95), q_test)
        cal_report = {
            "recall": round(cal_rec, 4),
            "qps_1t": round(cal_qps_1t, 1),
            "qps_all": round(cal_qps_all, 1),
            "checks_mean": round(float(checks.mean()), 1),
            "p50_1d_us": cal_lat["p50_us"],
            "p99_1d_us": cal_lat["p99_us"],
        }

    # 2. Symmetric sweeps across all requested thread counts (fixed `list_size`, plus learned `target` if calibrated)
    sweeps_combined: dict[str, list[dict[str, Any]]] = {}
    sweeps_fixed: dict[str, list[dict[str, Any]]] = {}
    targets = [0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995]
    list_sizes = [12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]

    for t in search_threads:
        pts_fixed: list[dict[str, Any]] = []
        for ls in list_sizes:
            idx.search(q_test[:50], k=10, list_size=ls, threads=t)
            ts_list = []
            for _ in range(reps):
                ts = time.perf_counter()
                s_ids, _, s_chk = idx.search(q_test, k=10, list_size=ls, threads=t)
                ts_list.append(time.perf_counter() - ts)
            rec = recall_at_k(x, q_test, s_ids, ds["truth_dists"], metric, k=10)
            qps = len(q_test) / float(np.median(ts_list))
            pts_fixed.append({"mode": "list_size", "effort": ls, "recall": rec, "qps": qps, "checks": float(s_chk.mean())})
            if rec >= 0.992:
                break

        pts_target: list[dict[str, Any]] = []
        if calibrated:
            for tgt in targets:
                idx.search(q_test[:50], k=10, target=tgt, threads=t)
                ts_list = []
                for _ in range(reps):
                    ts = time.perf_counter()
                    s_ids, _, s_chk = idx.search(q_test, k=10, target=tgt, threads=t)
                    ts_list.append(time.perf_counter() - ts)
                rec = recall_at_k(x, q_test, s_ids, ds["truth_dists"], metric, k=10)
                qps = len(q_test) / float(np.median(ts_list))
                pts_target.append({"mode": "target", "effort": tgt, "recall": rec, "qps": qps, "checks": float(s_chk.mean())})
                if rec >= 0.992:
                    break

        sweeps_fixed[str(t)] = pts_fixed
        sweeps_combined[str(t)] = pts_fixed + pts_target

    # 3. Fair 1D latency using the exact same rule as rivals: fastest 1t point with measured recall >= 0.95
    best95 = pick_point_at_recall(sweeps_combined.get("1", []), 0.95)
    lat_1d: dict[str, Any] | None = None
    if best95 is not None:
        if best95["mode"] == "target":
            tgt_val = float(best95["effort"])
            lat = measure_1d_latency(lambda q1: idx.search(q1, k=10, target=tgt_val), q_test)
            eff_label = f"target={tgt_val}"
        else:
            ls_val = int(best95["effort"])
            lat = measure_1d_latency(lambda q1: idx.search(q1, k=10, list_size=ls_val), q_test)
            eff_label = f"list_size={ls_val}"
        lat_1d = {**lat, "recall": round(best95["recall"], 4), "effort": eff_label}

    summary = summarize_sweeps(sweeps_combined, search_threads, threads_all)
    fixed_q95_1t = interpolate_qps_at(sweeps_fixed["1"], 0.95) if "1" in sweeps_fixed else "unmeasured"
    tool_name = f"vindex:{tune}" if tune in ("auto", "off") else "vindex"
    return {
        "tool": tool_name,
        "tune": tune,
        "calibrated": calibrated,
        "telemetry": with_telemetry,
        "simd_backend": vindex.simd_backend() if hasattr(vindex, "simd_backend") else "unknown",
        "build_s": round(build_s, 2),
        **rss,
        "tuning_report": tr,
        **summary,
        "qps95_fixed_1t": round(fixed_q95_1t, 1) if isinstance(fixed_q95_1t, float) else fixed_q95_1t,
        "latency_1d_us": lat_1d,
        "calibrated_target95": cal_report,
        "sweeps": sweeps_combined,
    }


def bench_faiss(
    ds: dict[str, Any], variant: str, reps: int, threads_all: int, search_threads: list[int]
) -> dict[str, Any]:
    import faiss  # type: ignore

    x, q_test, metric = ds["x"], ds["q_test"], ds["metric"]
    n, d = x.shape
    mt = faiss.METRIC_L2 if metric == "l2" else faiss.METRIC_INNER_PRODUCT
    rss_before = process_current_rss_bytes()
    faiss.omp_set_num_threads(threads_all)

    keep_refs: list[Any] = []
    t0 = time.perf_counter()
    if variant == "faiss_hnsw":
        idx = faiss.IndexHNSWFlat(d, 32, mt)
        idx.hnsw.efConstruction = 200
    elif variant == "faiss_hnsw_sq8":
        base = faiss.IndexHNSWSQ(d, faiss.ScalarQuantizer.QT_8bit, 32, mt)
        base.hnsw.efConstruction = 200
        idx = faiss.IndexRefineFlat(base)
        idx.k_factor = 5.0
        keep_refs.append(base)
    elif variant == "faiss_ivfpq":
        nlist = max(64, min(n // 40, int(round(n / 500))))
        nlist = max(1, min(nlist, n))
        quantizer = faiss.IndexFlat(d, mt)
        m_sub = pick_pq_m(d)
        base = faiss.IndexIVFPQFastScan(quantizer, d, nlist, m_sub, 4, mt)
        idx = faiss.IndexRefineFlat(base)
        keep_refs.extend([quantizer, base])
    else:
        raise ValueError(variant)

    idx.train(x)
    idx.add(x)
    build_s = time.perf_counter() - t0
    # Capture RSS right after build without calling `faiss.serialize_index`, which allocates a full extra copy.
    rss = rss_summary(rss_before, n, None)

    sweeps: dict[str, list[dict[str, Any]]] = {}
    for t in search_threads:
        faiss.omp_set_num_threads(t)
        pts: list[dict[str, Any]] = []
        if variant == "faiss_ivfpq":
            base_idx = faiss.downcast_index(idx.base_index)
            efforts = [(np_, rc) for np_ in (4, 8, 16, 32, 64, 128, 256) for rc in (50, 150, 400)]
            for nprobe, recheck in efforts:
                if nprobe > base_idx.nlist:
                    continue
                base_idx.nprobe = int(nprobe)
                idx.k_factor = max(1.0, recheck / 10.0)
                idx.search(q_test[:50], 10)
                ts_list = []
                for _ in range(reps):
                    ts = time.perf_counter()
                    _, ids = idx.search(q_test, 10)
                    ts_list.append(time.perf_counter() - ts)
                rec = recall_at_k(x, q_test, ids.astype(np.int64), ds["truth_dists"], metric, k=10)
                qps = len(q_test) / float(np.median(ts_list))
                pts.append({"effort": [nprobe, recheck], "recall": rec, "qps": qps})
        elif variant == "faiss_hnsw_sq8":
            base_idx = faiss.downcast_index(idx.base_index)
            for kf in (2.0, 5.0, 10.0):
                idx.k_factor = kf
                for ef in [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]:
                    base_idx.hnsw.efSearch = max(ef, int(10 * kf))
                    idx.search(q_test[:50], 10)
                    ts_list = []
                    for _ in range(reps):
                        ts = time.perf_counter()
                        _, ids = idx.search(q_test, 10)
                        ts_list.append(time.perf_counter() - ts)
                    rec = recall_at_k(x, q_test, ids.astype(np.int64), ds["truth_dists"], metric, k=10)
                    qps = len(q_test) / float(np.median(ts_list))
                    pts.append({"effort": [ef, kf], "recall": rec, "qps": qps})
                    if rec >= 0.992:
                        break
        else:
            for ef in [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]:
                idx.hnsw.efSearch = ef
                idx.search(q_test[:50], 10)
                ts_list = []
                for _ in range(reps):
                    ts = time.perf_counter()
                    _, ids = idx.search(q_test, 10)
                    ts_list.append(time.perf_counter() - ts)
                rec = recall_at_k(x, q_test, ids.astype(np.int64), ds["truth_dists"], metric, k=10)
                qps = len(q_test) / float(np.median(ts_list))
                pts.append({"effort": ef, "recall": rec, "qps": qps})
                if rec >= 0.992:
                    break
        sweeps[str(t)] = pts

    # 1D single-query latency at the fastest 1t effort reaching >= 95% recall
    faiss.omp_set_num_threads(1)
    best95 = pick_point_at_recall(sweeps.get("1", []), 0.95)
    lat_1d: dict[str, Any] | None = None
    if best95 is not None:
        if variant == "faiss_ivfpq":
            base_idx = faiss.downcast_index(idx.base_index)
            base_idx.nprobe = int(best95["effort"][0])
            idx.k_factor = max(1.0, best95["effort"][1] / 10.0)
        elif variant == "faiss_hnsw_sq8":
            base_idx = faiss.downcast_index(idx.base_index)
            idx.k_factor = float(best95["effort"][1])
            base_idx.hnsw.efSearch = max(int(best95["effort"][0]), int(10 * idx.k_factor))
        else:
            idx.hnsw.efSearch = int(best95["effort"])
        lat = measure_1d_latency(lambda q1: idx.search(q1.reshape(1, -1), 10), q_test)
        lat_1d = {**lat, "recall": round(best95["recall"], 4), "effort": best95["effort"]}

    faiss.omp_set_num_threads(threads_all)
    return {
        "tool": variant,
        "build_s": round(build_s, 2),
        **rss,
        **summarize_sweeps(sweeps, search_threads, threads_all),
        "latency_1d_us": lat_1d,
        "sweeps": sweeps,
    }


def bench_hnswlib(
    ds: dict[str, Any], reps: int, threads_all: int, search_threads: list[int]
) -> dict[str, Any]:
    import hnswlib  # type: ignore

    x, q_test, metric = ds["x"], ds["q_test"], ds["metric"]
    n, d = x.shape
    space = "l2" if metric == "l2" else "ip"
    rss_before = process_current_rss_bytes()

    t0 = time.perf_counter()
    idx = hnswlib.Index(space=space, dim=d)
    idx.init_index(max_elements=n, ef_construction=200, M=32, random_seed=0)
    idx.set_num_threads(threads_all)
    idx.add_items(x, np.arange(n))
    build_s = time.perf_counter() - t0
    rss = rss_summary(rss_before, n, None)

    sweeps: dict[str, list[dict[str, Any]]] = {}
    for t in search_threads:
        idx.set_num_threads(t)
        pts: list[dict[str, Any]] = []
        for ef in [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]:
            idx.set_ef(ef)
            idx.knn_query(q_test[:50], k=10)
            ts_list = []
            for _ in range(reps):
                ts = time.perf_counter()
                ids, _ = idx.knn_query(q_test, k=10)
                ts_list.append(time.perf_counter() - ts)
            rec = recall_at_k(x, q_test, ids.astype(np.int64), ds["truth_dists"], metric, k=10)
            qps = len(q_test) / float(np.median(ts_list))
            pts.append({"effort": ef, "recall": rec, "qps": qps})
            if rec >= 0.992:
                break
        sweeps[str(t)] = pts

    idx.set_num_threads(1)
    best95 = pick_point_at_recall(sweeps.get("1", []), 0.95)
    lat_1d: dict[str, Any] | None = None
    if best95 is not None:
        idx.set_ef(int(best95["effort"]))
        lat = measure_1d_latency(lambda q1: idx.knn_query(q1, k=10), q_test)
        lat_1d = {**lat, "recall": round(best95["recall"], 4), "effort": best95["effort"]}

    return {
        "tool": "hnswlib",
        "build_s": round(build_s, 2),
        **rss,
        **summarize_sweeps(sweeps, search_threads, threads_all),
        "latency_1d_us": lat_1d,
        "sweeps": sweeps,
    }


def bench_lorann(
    ds: dict[str, Any], reps: int, threads_all: int, search_threads: list[int]
) -> dict[str, Any]:
    import lorann  # type: ignore

    x, q_train, q_test, metric = ds["x"], ds["q_train"], ds["q_test"], ds["metric"]
    n, d = x.shape
    dist = lorann.L2 if metric == "l2" else lorann.IP
    buckets = max(64, int(round(math.sqrt(n))))
    gdim = None if d < 200 else (128 if d <= 256 else 256)
    tq = q_train if ds["ood"] else None
    rss_before = process_current_rss_bytes()

    t0 = time.perf_counter()
    idx = lorann.LorannIndex(x, buckets, gdim, quantization_bits=8, rank=32, train_size=5, distance=dist, copy=True)
    idx.build(approximate=True, n_threads=threads_all, training_queries=tq)
    build_s = time.perf_counter() - t0
    rss = rss_summary(rss_before, n, None)

    sweeps: dict[str, list[dict[str, Any]]] = {}
    for t in search_threads:
        pts: list[dict[str, Any]] = []
        for cl in [4, 8, 16, 32, 64, 128]:
            if cl > buckets:
                continue
            for rc in [50, 150, 400]:
                idx.search(q_test[:50], 10, cl, rc, n_threads=t)
                ts_list = []
                for _ in range(reps):
                    ts = time.perf_counter()
                    ids = idx.search(q_test, 10, cl, rc, n_threads=t)
                    ts_list.append(time.perf_counter() - ts)
                ids_arr = np.asarray(ids, dtype=np.int64).reshape(len(q_test), 10)
                rec = recall_at_k(x, q_test, ids_arr, ds["truth_dists"], metric, k=10)
                qps = len(q_test) / float(np.median(ts_list))
                pts.append({"effort": [cl, rc], "recall": rec, "qps": qps})
        sweeps[str(t)] = pts

    best95 = pick_point_at_recall(sweeps.get("1", []), 0.95)
    lat_1d: dict[str, Any] | None = None
    if best95 is not None:
        cl, rc = int(best95["effort"][0]), int(best95["effort"][1])
        lat = measure_1d_latency(lambda q1: idx.search(q1, 10, cl, rc, n_threads=1), q_test)
        lat_1d = {**lat, "recall": round(best95["recall"], 4), "effort": best95["effort"]}

    return {
        "tool": "lorann",
        "build_s": round(build_s, 2),
        **rss,
        **summarize_sweeps(sweeps, search_threads, threads_all),
        "latency_1d_us": lat_1d,
        "sweeps": sweeps,
    }


def bench_usearch(
    ds: dict[str, Any], reps: int, threads_all: int, search_threads: list[int]
) -> dict[str, Any]:
    from usearch.index import Index as USearchIndex  # type: ignore

    x, q_test, metric = ds["x"], ds["q_test"], ds["metric"]
    n, d = x.shape
    um = {"cos": "cos", "ip": "ip", "l2": "l2sq"}[metric]
    rss_before = process_current_rss_bytes()

    t0 = time.perf_counter()
    idx = USearchIndex(ndim=d, metric=um, dtype="f32", connectivity=32, expansion_add=200)
    idx.add(np.arange(n, dtype=np.uint64), x, threads=threads_all)
    build_s = time.perf_counter() - t0
    mem_bpi = idx.memory_usage / max(n, 1) if hasattr(idx, "memory_usage") else None
    rss = rss_summary(rss_before, n, mem_bpi)

    sweeps: dict[str, list[dict[str, Any]]] = {}
    for t in search_threads:
        pts: list[dict[str, Any]] = []
        for ef in [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]:
            idx.expansion_search = ef
            idx.search(q_test[:50], 10, threads=t)
            ts_list = []
            for _ in range(reps):
                ts = time.perf_counter()
                matches = idx.search(q_test, 10, threads=t)
                ts_list.append(time.perf_counter() - ts)
            ids = np.asarray(matches.keys, dtype=np.int64).reshape(len(q_test), 10).copy()
            if hasattr(matches, "counts"):
                counts = np.asarray(matches.counts, dtype=np.int64)
                for qi, cnt in enumerate(counts):
                    if cnt < 10:
                        ids[qi, cnt:] = -1
            rec = recall_at_k(x, q_test, ids, ds["truth_dists"], metric, k=10)
            qps = len(q_test) / float(np.median(ts_list))
            pts.append({"effort": ef, "recall": rec, "qps": qps})
            if rec >= 0.992:
                break
        sweeps[str(t)] = pts

    best95 = pick_point_at_recall(sweeps.get("1", []), 0.95)
    lat_1d: dict[str, Any] | None = None
    if best95 is not None:
        idx.expansion_search = int(best95["effort"])
        lat = measure_1d_latency(lambda q1: idx.search(q1, 10, threads=1), q_test)
        lat_1d = {**lat, "recall": round(best95["recall"], 4), "effort": best95["effort"]}

    return {
        "tool": "usearch",
        "build_s": round(build_s, 2),
        **rss,
        **summarize_sweeps(sweeps, search_threads, threads_all),
        "latency_1d_us": lat_1d,
        "sweeps": sweeps,
    }


def bench_glass(
    ds: dict[str, Any], reps: int, threads_all: int, search_threads: list[int]
) -> dict[str, Any]:
    import glass  # type: ignore

    x, q_test, metric = ds["x"], ds["q_test"], ds["metric"]
    n = len(x)
    gm = "L2" if metric == "l2" else "IP"
    rss_before = process_current_rss_bytes()

    if hasattr(glass, "set_num_threads"):
        glass.set_num_threads(threads_all)
    t0 = time.perf_counter()
    graph = glass.Index("HNSW", metric=gm, R=32, L=200).build(x)
    searcher = glass.Searcher(graph, x, gm, "SQ8")
    searcher.optimize(threads_all)
    build_s = time.perf_counter() - t0
    rss = rss_summary(rss_before, n, None)

    sweeps: dict[str, list[dict[str, Any]]] = {}
    for t in search_threads:
        pts: list[dict[str, Any]] = []
        for ef in [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]:
            searcher.set_ef(ef)
            searcher.batch_search(q_test[:50], 10, t)
            ts_list = []
            for _ in range(reps):
                ts = time.perf_counter()
                out = searcher.batch_search(q_test, 10, t)
                ts_list.append(time.perf_counter() - ts)
            ids_raw = out[0] if isinstance(out, tuple) else out
            ids_arr = np.asarray(ids_raw, dtype=np.int64).reshape(len(q_test), 10)
            rec = recall_at_k(x, q_test, ids_arr, ds["truth_dists"], metric, k=10)
            qps = len(q_test) / float(np.median(ts_list))
            pts.append({"effort": ef, "recall": rec, "qps": qps})
            if rec >= 0.992:
                break
        sweeps[str(t)] = pts

    best95 = pick_point_at_recall(sweeps.get("1", []), 0.95)
    lat_1d: dict[str, Any] | None = None
    if best95 is not None:
        searcher.set_ef(int(best95["effort"]))
        lat = measure_1d_latency(lambda q1: searcher.search(q1, 10), q_test)
        lat_1d = {**lat, "recall": round(best95["recall"], 4), "effort": best95["effort"]}

    return {
        "tool": "glass",
        "build_s": round(build_s, 2),
        **rss,
        **summarize_sweeps(sweeps, search_threads, threads_all),
        "latency_1d_us": lat_1d,
        "sweeps": sweeps,
    }


def run_tool_in_process(
    tool_spec: str,
    ds: dict[str, Any],
    reps: int,
    threads_all: int,
    search_threads: list[int],
    with_telemetry: bool,
) -> dict[str, Any]:
    if tool_spec.startswith("vindex:"):
        tune_mode = tool_spec.split(":", 1)[1]
        return bench_vindex(ds, tune_mode, reps, threads_all, search_threads, with_telemetry)
    if tool_spec.startswith("faiss_"):
        return bench_faiss(ds, tool_spec, reps, threads_all, search_threads)
    if tool_spec == "hnswlib":
        return bench_hnswlib(ds, reps, threads_all, search_threads)
    if tool_spec == "lorann":
        return bench_lorann(ds, reps, threads_all, search_threads)
    if tool_spec == "usearch":
        return bench_usearch(ds, reps, threads_all, search_threads)
    if tool_spec == "glass":
        return bench_glass(ds, reps, threads_all, search_threads)
    raise ValueError(f"Unknown tool spec: {tool_spec}")


def run_tool_isolated(
    tool_spec: str,
    work_dir: Path,
    reps: int,
    threads_all: int,
    search_threads: list[int],
    with_telemetry: bool,
    timeout_s: int = 7200,
) -> dict[str, Any]:
    out_file = work_dir / f"res_{tool_spec.replace(':', '_')}.json"
    cmd = [
        sys.executable,
        "-I",
        str(Path(__file__).resolve()),
        "--_worker",
        tool_spec,
        "--_work-dir",
        str(work_dir),
        "--_worker-out",
        str(out_file),
        "--reps",
        str(reps),
        "--threads",
        str(threads_all),
        "--search-threads",
        ",".join(str(t) for t in search_threads),
    ]
    if with_telemetry:
        cmd.append("--with-telemetry")
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads_all)
    env["RAYON_NUM_THREADS"] = str(threads_all)
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"tool": tool_spec, "error": f"worker timed out after {timeout_s}s"}
    if proc.returncode != 0 or not out_file.exists():
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        return {"tool": tool_spec, "error": err[-1500:] or f"exit code {proc.returncode}"}
    return json.loads(out_file.read_text(encoding="utf-8"))


def worker_main(args: argparse.Namespace) -> None:
    wdir = Path(args._work_dir)
    meta = json.loads((wdir / "meta.json").read_text(encoding="utf-8"))
    ds = {
        **meta,
        "x": np.load(wdir / "x.npy"),
        "q_train": np.load(wdir / "q_train.npy"),
        "q_test": np.load(wdir / "q_test.npy"),
        "truth_dists": np.load(wdir / "truth_dists.npy"),
    }
    search_threads = parse_search_threads(args.search_threads, args.threads)
    res = run_tool_in_process(args._worker, ds, args.reps, args.threads, search_threads, args.with_telemetry)
    Path(args._worker_out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


def fmt_qps(v: float | str | None) -> str:
    if v == "unmeasured":
        return "—"
    return "never" if v is None else f"{v:,.0f}"


def print_markdown_summary(report: dict[str, Any]) -> None:
    env = report["environment"]
    print("\n## Benchmark summary\n")
    print(
        f"- **CPU:** {env['cpu_model']} ({env['machine']}, "
        f"{env['physical_cores']} physical / {env['logical_cores']} logical cores, "
        f"SMT={'on' if env['smt_enabled'] else 'off'}, NUMA={env['numa_nodes'] or 'n/a'})"
    )
    print(f"- **SIMD flags:** {', '.join(env['simd_flags']) or 'n/a'} | **vindex backend:** `{env['vindex_simd_backend']}`")
    print(f"- **vindex:** {env['vindex_version']} | **OS:** {env['platform']} | **Isolated RSS:** {report['args']['isolate']}\n")

    for row in report["datasets"]:
        print(f"### {row['label']} ({row['items']:,} × {row['dim']})\n")
        print("| Tool | 1t @ 95% | 1t @ 99% | All-core @ 95% | 1D p50 / p99 (µs, ≥95%) | Build (s) | Peak RSS (MB) |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for r in row["results"]:
            if "error" in r:
                print(f"| `{r['tool']}` | ERROR | — | — | — | — | — |")
                continue
            lat = r.get("latency_1d_us")
            lat_s = f"{lat['p50_us']:.1f} / {lat['p99_us']:.1f}" if lat is not None else "—"
            print(
                f"| `{r['tool']}` | {fmt_qps(r.get('qps95_1t'))} | {fmt_qps(r.get('qps99_1t'))} | "
                f"{fmt_qps(r.get('qps95_all'))} | {lat_s} | {r['build_s']:.1f} | {r.get('peak_rss_mb', 0):.1f} |"
            )
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Honest Linux x86_64 server benchmark for vindex vs. rivals.")
    ap.add_argument(
        "--datasets",
        default="gooaq,laion,llama,glove",
        help="Comma-separated datasets (gooaq,laion,llama,glove,gist,simplewiki,landmark,yandex)",
    )
    ap.add_argument(
        "--rivals",
        default="auto",
        help="Comma-separated rivals (faiss_hnsw,faiss_hnsw_sq8,faiss_ivfpq,hnswlib,lorann,usearch,glass) or 'auto' or 'none'",
    )
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".cache" / "vindex-bench", help="Cache directory for HDF5 files")
    ap.add_argument("--prepared-dir", type=Path, default=None, help="Optional local vector-index-experiments/data/prepared folder")
    ap.add_argument("--limit", type=int, default=None, help="Optional item cap for fast smoke tests (e.g. 50000)")
    ap.add_argument("--tune", choices=["auto", "off", "both"], default="auto", help="vindex build tuning mode (default: auto)")
    ap.add_argument("--with-telemetry", action="store_true", help="Enable vindex track_usage + 2%% audit during timing (default: off for apples-to-apples QPS)")
    ap.add_argument("--reps", type=int, default=3, help="Timed search repetitions per effort point (median reported)")
    ap.add_argument("--threads", type=int, default=detect_physical_cores(), help="Threads for build and 'all' search (default: physical cores)")
    ap.add_argument("--search-threads", default="1,all", help="Comma-separated search thread counts to sweep (e.g. 1,4,8,all)")
    ap.add_argument("--isolate", action=argparse.BooleanOptionalAction, default=True, help="Run each tool in an isolated subprocess for true peak RSS (default: True)")
    ap.add_argument("--worker-timeout", type=int, default=7200, help="Per-tool worker subprocess timeout in seconds (default: 7200)")
    ap.add_argument("--out", type=Path, default=Path("bench_x86_results.json"), help="Output JSON report path")
    # Internal worker flags for `--isolate` subprocess mode
    ap.add_argument("--_worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_work-dir", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_worker-out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._worker is not None:
        worker_main(args)
        return

    env = cpu_info()
    avail = detect_rivals()
    search_threads = parse_search_threads(args.search_threads, args.threads)
    log(
        f"CPU: {env['cpu_model']} ({env['physical_cores']}p/{env['logical_cores']}l cores) | "
        f"SIMD: {env['simd_flags']} | vindex backend: {env['vindex_simd_backend']}"
    )
    log(f"vindex: {env['vindex_version']} | installed rivals: {avail or 'none'} | search_threads={search_threads}")

    if args.rivals == "none":
        rivals: list[str] = []
    elif args.rivals == "auto":
        rivals = []
        if "faiss" in avail:
            rivals.extend(["faiss_hnsw", "faiss_hnsw_sq8", "faiss_ivfpq"])
        if "hnswlib" in avail:
            rivals.append("hnswlib")
        if "lorann" in avail:
            rivals.append("lorann")
        if "usearch" in avail:
            rivals.append("usearch")
        if "glass" in avail:
            rivals.append("glass")
    else:
        rivals = [r.strip() for r in args.rivals.split(",") if r.strip()]

    vindex_modes = ["off", "auto"] if args.tune == "both" else [args.tune]
    tool_specs = [f"vindex:{m}" for m in vindex_modes] + rivals

    ds_names = [n.strip() for n in args.datasets.split(",") if n.strip()]
    for n in ds_names:
        if n not in DATASETS:
            raise SystemExit(f"Unknown dataset '{n}'. Choose from: {', '.join(DATASETS)}")

    report: dict[str, Any] = {
        "environment": env,
        "installed_rivals": avail,
        "tools_run": tool_specs,
        "rivals_run": rivals,
        "search_threads": search_threads,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if not k.startswith("_")},
        "datasets": [],
    }

    def flush_report() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    had_error = False
    for name in ds_names:
        ds = load_dataset(name, args.data_dir, args.prepared_dir, args.limit)
        ds_entry: dict[str, Any] = {
            "name": name,
            "label": ds["label"],
            "metric": ds["metric"],
            "items": len(ds["x"]),
            "dim": int(ds["x"].shape[1]),
            "results": [],
        }
        report["datasets"].append(ds_entry)

        if args.isolate:
            work_base = args.data_dir / "_work"
            work_base.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=f"vindex-bench-{name}-", dir=work_base) as td:
                wdir = Path(td)
                meta = {k: ds[k] for k in ("name", "label", "metric", "ood")}
                (wdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                np.save(wdir / "x.npy", ds["x"])
                np.save(wdir / "q_train.npy", ds["q_train"])
                np.save(wdir / "q_test.npy", ds["q_test"])
                np.save(wdir / "truth_dists.npy", ds["truth_dists"])
                # Drop large parent arrays before spawning workers to avoid doubling host RAM.
                del ds
                for spec in tool_specs:
                    log(f"[{name}] running {spec} (isolated subprocess)...")
                    res = run_tool_isolated(
                        spec, wdir, args.reps, args.threads, search_threads, args.with_telemetry, args.worker_timeout
                    )
                    if "error" in res:
                        had_error = True
                        tail = (res["error"].splitlines() or ["unknown error"])[-1]
                        log(f"[{name}] {spec} FAILED: {tail}")
                    else:
                        log(
                            f"[{name}] {spec}: 1t@95={fmt_qps(res.get('qps95_1t'))}, "
                            f"1t@99={fmt_qps(res.get('qps99_1t'))}, all@95={fmt_qps(res.get('qps95_all'))}, "
                            f"build={res['build_s']}s, peak_rss={res['peak_rss_mb']}MB"
                        )
                    ds_entry["results"].append(res)
                    flush_report()
        else:
            for spec in tool_specs:
                log(f"[{name}] running {spec} (in-process)...")
                res = run_tool_in_process(spec, ds, args.reps, args.threads, search_threads, args.with_telemetry)
                log(
                    f"[{name}] {spec}: 1t@95={fmt_qps(res.get('qps95_1t'))}, "
                    f"1t@99={fmt_qps(res.get('qps99_1t'))}, all@95={fmt_qps(res.get('qps95_all'))}, "
                    f"build={res['build_s']}s"
                )
                ds_entry["results"].append(res)
                flush_report()

    print_markdown_summary(report)
    log(f"Saved full results to {args.out}")
    if had_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
