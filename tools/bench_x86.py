#!/usr/bin/env python3
"""Self-contained Linux x86_64 (or ARM64) server benchmark for vindex vs. rivals on public VIBE datasets.

Designed so renting an x86_64 server (e.g. AWS c7i.4xlarge, GCP c3-standard-16, Hetzner CCX43)
takes one setup block and one command:

    # 1. Verify AVX-512 / AVX2 unit + adversarial tests live on the server CPU:
    cargo test --release -p vindex

    # 2. Build vindex (portable wheel / dev install) and install desired rivals:
    uv venv .venv && uv pip install --python .venv numpy h5py maturin faiss-cpu hnswlib lorann
    tools/build_py.sh

    # 3. Run the 4-dataset benchmark (~1-2 hours on 16 cores):
    .venv/bin/python -I tools/bench_x86.py --datasets gooaq,laion,llama,glove --out bench_x86.json

    # Quick smoke test on a 25k slice (~20 seconds):
    .venv/bin/python -I tools/bench_x86.py --datasets llama --limit 25000 --tune off --out /tmp/smoke.json

Methodology (matches docs/BENCHMARK.md):
  - Official VIBE HDF5 files verified by SHA-256 (or multipart MD5 tag for GIST1M).
  - Leak-free train/test split: uses the file's disjoint `learn` queries when present (LAION, Llama);
    otherwise holds out 20,000 seeded rows from `train` (removed from the index) and computes exact
    top-10 ground truth against the remaining corpus via float32/float64 BLAS.
  - Tie-safe recall@10: a returned item counts if its exact distance is within 4 float32 ULPs of the
    10th true neighbor distance.
  - 1-core QPS at exact 95% recall@10: sweeps search effort with 1 thread, takes median time across
    `--reps` runs after a warm-up pass, and linearly interpolates QPS vs. recall at 0.950.
  - Also records build time, all-core QPS, vindex self-calibrated `target=0.95` recall & 1D latency,
    full CPU/SIMD provenance, and a copy-pasteable Markdown summary table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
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
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "logical_cores": os.cpu_count() or 1,
        "cpu_model": platform.processor() or "unknown",
        "simd_flags": [],
    }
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
    except Exception:
        info["vindex_version"] = "not installed"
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
    # Also ensure distinct valid IDs per row (no duplicate credit)
    hits = 0
    for i in range(nq):
        seen: set[int] = set()
        for j in range(k_eff):
            idx = int(got_ids[i, j])
            if idx >= 0 and idx not in seen and got_d[i, j] <= cut[i] + eps[i]:
                seen.add(idx)
                hits += 1
    return hits / (nq * k_eff)


def load_dataset(
    name: str, data_dir: Path, prepared_dir: Path | None, limit: int | None, max_train_q: int = 20_000
) -> dict[str, Any]:
    spec = DATASETS[name]
    metric = spec["metric"]

    # Fast local reuse if ../vector-index-experiments/data/prepared/<name> was explicitly passed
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
            # Disjoint hold-out of training queries so zero indexed items leak into q_train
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
    # Build upper Pareto frontier: drop any point dominated by another with >= recall and >= qps.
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
        # Even the fastest tested effort already exceeds target_recall -> floor estimate
        return float(max(p["qps"] for p in above))
    p1 = below[-1]
    p2 = above[0]
    if p2["recall"] <= p1["recall"]:
        return float(p2["qps"])
    frac = (target_recall - p1["recall"]) / (p2["recall"] - p1["recall"])
    log_qps = math.log(max(p1["qps"], 1e-9)) * (1.0 - frac) + math.log(max(p2["qps"], 1e-9)) * frac
    return float(math.exp(log_qps))


def bench_vindex(ds: dict[str, Any], tune: str, reps: int, threads_all: int) -> dict[str, Any]:
    import vindex

    x, q_train, q_test, metric = ds["x"], ds["q_train"], ds["q_test"], ds["metric"]
    t0 = time.perf_counter()
    idx = vindex.Index(x.shape[1], metric=metric, tune=tune, seed=0)
    idx.build(x, train_queries=q_train, threads=threads_all)
    build_s = time.perf_counter() - t0
    mem = idx.memory()
    tr = idx.tuning()

    # 1. Self-calibrated target=0.95 check
    idx.search(q_test[:100], k=10, target=0.95, threads=1)
    times = []
    for _ in range(reps):
        ts = time.perf_counter()
        ids, _, checks = idx.search(q_test, k=10, target=0.95, threads=1)
        times.append(time.perf_counter() - ts)
    cal_qps_1t = len(q_test) / float(np.median(times))
    cal_rec = recall_at_k(x, q_test, ids, ds["truth_dists"], metric, k=10)

    # All-core QPS at target=0.95
    idx.search(q_test[:100], k=10, target=0.95, threads=threads_all)
    times_all = []
    for _ in range(reps):
        ts = time.perf_counter()
        idx.search(q_test, k=10, target=0.95, threads=threads_all)
        times_all.append(time.perf_counter() - ts)
    cal_qps_all = len(q_test) / float(np.median(times_all))

    # 1D single-query latency (200 queries)
    lat_us = []
    n_1d = min(200, len(q_test))
    for i in range(n_1d):
        ts = time.perf_counter()
        idx.search(q_test[i], k=10, target=0.95)
        lat_us.append((time.perf_counter() - ts) * 1e6)

    # 2. Effort sweep (list_size) for exact interpolated 95% QPS
    sweep: list[dict[str, Any]] = []
    for ls in [12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]:
        idx.search(q_test[:50], k=10, list_size=ls, threads=1)
        ts_list = []
        for _ in range(reps):
            ts = time.perf_counter()
            s_ids, _, s_chk = idx.search(q_test, k=10, list_size=ls, threads=1)
            ts_list.append(time.perf_counter() - ts)
        rec = recall_at_k(x, q_test, s_ids, ds["truth_dists"], metric, k=10)
        qps = len(q_test) / float(np.median(ts_list))
        sweep.append({"effort": ls, "recall": rec, "qps": qps, "checks": float(s_chk.mean())})
        if rec >= 0.965:
            break

    qps95 = interpolate_qps_at(sweep, 0.95)
    # Use the faster of calibrated or interpolated if calibrated >= 0.95? No: report BOTH honestly!
    return {
        "tool": "vindex",
        "tune": tune,
        "build_s": round(build_s, 2),
        "bytes_per_item": round(mem["total_bytes"] / max(len(x), 1), 1),
        "tuning_report": tr,
        "qps95_1t": round(qps95, 1) if qps95 else None,
        "calibrated_target95": {
            "recall": round(cal_rec, 4),
            "qps_1t": round(cal_qps_1t, 1),
            "qps_all": round(cal_qps_all, 1),
            "checks_mean": round(float(checks.mean()), 1),
            "p50_1d_us": round(float(np.percentile(lat_us, 50)), 1),
            "p99_1d_us": round(float(np.percentile(lat_us, 99)), 1),
        },
        "sweep": sweep,
    }


def bench_faiss(ds: dict[str, Any], variant: str, reps: int, threads_all: int) -> dict[str, Any]:
    import faiss  # type: ignore

    x, q_test, metric = ds["x"], ds["q_test"], ds["metric"]
    n, d = x.shape
    mt = faiss.METRIC_L2 if metric == "l2" else faiss.METRIC_INNER_PRODUCT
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
        idx.k_factor = 2.0
        keep_refs.append(base)
    elif variant == "faiss_ivfpq":
        nlist = max(64, int(round(n / 500)))
        quantizer = faiss.IndexFlat(d, mt)
        m_sub = max(1, d // 2)
        base = faiss.IndexIVFPQFastScan(quantizer, d, nlist, m_sub, 4, mt)
        idx = faiss.IndexRefineFlat(base)
        keep_refs.extend([quantizer, base])
    else:
        raise ValueError(variant)

    idx.train(x)
    idx.add(x)
    build_s = time.perf_counter() - t0
    mem_bpi = faiss.serialize_index(idx).nbytes / max(n, 1)

    faiss.omp_set_num_threads(1)
    sweep: list[dict[str, Any]] = []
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
            sweep.append({"effort": [nprobe, recheck], "recall": rec, "qps": qps})
    else:
        base_idx = faiss.downcast_index(idx.base_index) if isinstance(idx, faiss.IndexRefine) else idx
        for ef in [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]:
            base_idx.hnsw.efSearch = max(ef, 20 if variant == "faiss_hnsw_sq8" else 10)
            idx.search(q_test[:50], 10)
            ts_list = []
            for _ in range(reps):
                ts = time.perf_counter()
                _, ids = idx.search(q_test, 10)
                ts_list.append(time.perf_counter() - ts)
            rec = recall_at_k(x, q_test, ids.astype(np.int64), ds["truth_dists"], metric, k=10)
            qps = len(q_test) / float(np.median(ts_list))
            sweep.append({"effort": ef, "recall": rec, "qps": qps})
            if rec >= 0.965:
                break

    faiss.omp_set_num_threads(threads_all)
    qps95 = interpolate_qps_at(sweep, 0.95)
    return {
        "tool": variant,
        "build_s": round(build_s, 2),
        "bytes_per_item": round(mem_bpi, 1),
        "qps95_1t": round(qps95, 1) if qps95 else None,
        "sweep": sweep,
    }


def bench_hnswlib(ds: dict[str, Any], reps: int, threads_all: int) -> dict[str, Any]:
    import hnswlib  # type: ignore

    x, q_test, metric = ds["x"], ds["q_test"], ds["metric"]
    n, d = x.shape
    space = "l2" if metric == "l2" else "ip"
    t0 = time.perf_counter()
    idx = hnswlib.Index(space=space, dim=d)
    idx.init_index(max_elements=n, ef_construction=200, M=32, random_seed=0)
    idx.set_num_threads(threads_all)
    idx.add_items(x, np.arange(n))
    build_s = time.perf_counter() - t0

    idx.set_num_threads(1)
    sweep: list[dict[str, Any]] = []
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
        sweep.append({"effort": ef, "recall": rec, "qps": qps})
        if rec >= 0.965:
            break

    qps95 = interpolate_qps_at(sweep, 0.95)
    return {
        "tool": "hnswlib",
        "build_s": round(build_s, 2),
        "bytes_per_item": None,
        "qps95_1t": round(qps95, 1) if qps95 else None,
        "sweep": sweep,
    }


def bench_lorann(ds: dict[str, Any], reps: int, threads_all: int) -> dict[str, Any]:
    import lorann  # type: ignore

    x, q_train, q_test, metric = ds["x"], ds["q_train"], ds["q_test"], ds["metric"]
    n, d = x.shape
    dist = lorann.L2 if metric == "l2" else lorann.IP
    buckets = max(64, int(round(math.sqrt(n))))
    gdim = None if d < 200 else (128 if d <= 256 else 256)
    tq = q_train if ds["ood"] else None

    t0 = time.perf_counter()
    idx = lorann.LorannIndex(x, buckets, gdim, quantization_bits=8, rank=32, train_size=5, distance=dist, copy=True)
    idx.build(approximate=True, n_threads=threads_all, training_queries=tq)
    build_s = time.perf_counter() - t0

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "index.lorann")
        idx.save(p)
        mem_bpi = sum(f.stat().st_size for f in Path(td).rglob("*") if f.is_file()) / max(n, 1)

    sweep: list[dict[str, Any]] = []
    for cl in [4, 8, 16, 32, 64, 128]:
        if cl > buckets:
            continue
        for rc in [50, 150, 400]:
            idx.search(q_test[:50], 10, cl, rc, n_threads=1)
            ts_list = []
            for _ in range(reps):
                ts = time.perf_counter()
                ids = idx.search(q_test, 10, cl, rc, n_threads=1)
                ts_list.append(time.perf_counter() - ts)
            ids_arr = np.asarray(ids, dtype=np.int64).reshape(len(q_test), 10)
            rec = recall_at_k(x, q_test, ids_arr, ds["truth_dists"], metric, k=10)
            qps = len(q_test) / float(np.median(ts_list))
            sweep.append({"effort": [cl, rc], "recall": rec, "qps": qps})

    qps95 = interpolate_qps_at(sweep, 0.95)
    return {
        "tool": "lorann",
        "build_s": round(build_s, 2),
        "bytes_per_item": round(mem_bpi, 1),
        "qps95_1t": round(qps95, 1) if qps95 else None,
        "sweep": sweep,
    }


def fmt_qps(v: float | None) -> str:
    return "never 95%" if v is None else f"{v:,.0f}"


def print_markdown_summary(report: dict[str, Any]) -> None:
    env = report["environment"]
    print("\n## Benchmark summary (1 core @ 95% recall@10)\n")
    print(f"- **CPU:** {env['cpu_model']} ({env['machine']}, {env['logical_cores']} logical cores)")
    print(f"- **SIMD flags:** {', '.join(env['simd_flags']) or 'n/a'}")
    print(f"- **vindex:** {env['vindex_version']} | **OS:** {env['platform']}\n")

    tools = ["vindex"] + report["rivals_run"]
    header = "| Dataset | Items | " + " | ".join(tools) + " | vindex cal@0.95 (rec / QPS / 1D p50) |"
    sep = "|---|---:|" + "---:|" * len(tools) + "---|"
    print(header)
    print(sep)
    for row in report["datasets"]:
        by_tool = {r["tool"]: r for r in row["results"]}
        cells = [fmt_qps(by_tool[t]["qps95_1t"]) if t in by_tool else "—" for t in tools]
        cal = by_tool["vindex"]["calibrated_target95"]
        cal_s = f"{cal['recall']:.3f} / {cal['qps_1t']:,.0f} / {cal['p50_1d_us']:.1f} µs"
        print(f"| {row['label']} | {row['items']:,} | " + " | ".join(cells) + f" | {cal_s} |")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Honest Linux x86_64 server benchmark for vindex vs. rivals.")
    ap.add_argument("--datasets", default="gooaq,laion,llama,glove", help="Comma-separated datasets (gooaq,laion,llama,glove,gist)")
    ap.add_argument("--rivals", default="auto", help="Comma-separated rivals (faiss_hnsw,faiss_hnsw_sq8,faiss_ivfpq,hnswlib,lorann) or 'auto' or 'none'")
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".cache" / "vindex-bench", help="Cache directory for HDF5 files")
    ap.add_argument("--prepared-dir", type=Path, default=None, help="Optional local vector-index-experiments/data/prepared folder")
    ap.add_argument("--limit", type=int, default=None, help="Optional item cap for fast smoke tests (e.g. 50000)")
    ap.add_argument("--tune", choices=["auto", "off"], default="auto", help="vindex build tuning mode (default: auto)")
    ap.add_argument("--reps", type=int, default=3, help="Timed search repetitions per effort point (median reported)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1, help="Threads for build and all-core search")
    ap.add_argument("--out", type=Path, default=Path("bench_x86_results.json"), help="Output JSON report path")
    args = ap.parse_args()

    env = cpu_info()
    avail = detect_rivals()
    log(f"CPU: {env['cpu_model']} ({env['machine']}, {env['logical_cores']} cores) | SIMD: {env['simd_flags']}")
    log(f"vindex: {env['vindex_version']} | installed rivals: {avail or 'none'}")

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
    else:
        rivals = [r.strip() for r in args.rivals.split(",") if r.strip()]

    ds_names = [n.strip() for n in args.datasets.split(",") if n.strip()]
    for n in ds_names:
        if n not in DATASETS:
            raise SystemExit(f"Unknown dataset '{n}'. Choose from: {', '.join(DATASETS)}")

    report: dict[str, Any] = {
        "environment": env,
        "installed_rivals": avail,
        "rivals_run": rivals,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "datasets": [],
    }

    for name in ds_names:
        ds = load_dataset(name, args.data_dir, args.prepared_dir, args.limit)
        results: list[dict[str, Any]] = []

        log(f"[{name}] running vindex (tune={args.tune})...")
        vr = bench_vindex(ds, args.tune, args.reps, args.threads)
        log(f"[{name}] vindex: qps95_1t={fmt_qps(vr['qps95_1t'])}, cal_rec={vr['calibrated_target95']['recall']:.4f}, build={vr['build_s']}s")
        results.append(vr)

        for rname in rivals:
            log(f"[{name}] running {rname}...")
            if rname.startswith("faiss_"):
                rr = bench_faiss(ds, rname, args.reps, args.threads)
            elif rname == "hnswlib":
                rr = bench_hnswlib(ds, args.reps, args.threads)
            elif rname == "lorann":
                rr = bench_lorann(ds, args.reps, args.threads)
            else:
                raise SystemExit(f"Unknown rival '{rname}'")
            log(f"[{name}] {rname}: qps95_1t={fmt_qps(rr['qps95_1t'])}, build={rr['build_s']}s")
            results.append(rr)

        report["datasets"].append({
            "name": name,
            "label": ds["label"],
            "metric": ds["metric"],
            "items": len(ds["x"]),
            "dim": int(ds["x"].shape[1]),
            "results": results,
        })
        # Save incrementally after every dataset so partial runs are never lost
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")

    print_markdown_summary(report)
    log(f"Saved full results to {args.out}")


if __name__ == "__main__":
    main()
