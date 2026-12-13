"""Behavioral & self-consistency tests for tools/bench_x86.py."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_bench():
    spec = importlib.util.spec_from_file_location("vindex_bench_x86", ROOT / "tools" / "bench_x86.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _brute_f64_l2_topk(x: np.ndarray, q: np.ndarray, k: int = 10):
    x64 = x.astype(np.float64)
    q64 = q.astype(np.float64)
    d2 = np.sum((q64[:, None, :] - x64[None, :, :]) ** 2, axis=2)
    order = np.argsort(d2, axis=1, kind="stable")[:, :k]
    rows = np.arange(len(q))[:, None]
    return order.astype(np.int64), d2[rows, order]


@pytest.mark.parametrize("shift,sigma", [(1.0, 0.05), (1000.0, 0.05), (0.0, 1.0)])
def test_l2_oracle_is_self_consistent_and_matches_exact_f64(shift, sigma):
    """Regression test for L2 cancellation bug where f64 norms + f32 GEMM disagreed with f64 diffs."""
    bench = _load_bench()
    rng = np.random.default_rng(7)
    x = np.ascontiguousarray(rng.normal(shift, sigma, (256, 960)), dtype=np.float32)
    q = np.ascontiguousarray(rng.normal(shift, sigma, (32, 960)), dtype=np.float32)

    truth_ids, truth_dists = bench.exact_topk_distances(x, q, "l2", k=10, x_chunk=64, q_chunk=12)
    ref_ids, ref_dists = _brute_f64_l2_topk(x, q, k=10)

    assert bench.recall_at_k(x, q, truth_ids, truth_dists, "l2", k=10) == 1.0
    assert bench.recall_at_k(x, q, ref_ids, truth_dists, "l2", k=10) == 1.0
    np.testing.assert_allclose(truth_dists, ref_dists, rtol=1e-12, atol=1e-12)


def test_l2_oracle_survives_extreme_outlier_cancellation():
    """Giant outliers shifting the mean must not cause centered GEMM to drop true top-k neighbors."""
    bench = _load_bench()
    x = np.array([[float(i)] for i in range(110)] + [[float(2**45)]] * 110, dtype=np.float32)
    q = np.zeros((1, 1), dtype=np.float32)

    truth_ids, truth_dists = bench.exact_topk_distances(x, q, "l2", k=10, x_chunk=50)
    assert truth_ids[0].tolist() == list(range(10))
    assert truth_dists[0, 9] == pytest.approx(81.0, rel=0.0, abs=0.0)
    assert bench.recall_at_k(x, q, truth_ids, truth_dists, "l2", k=10) == 1.0


def test_recall_at_k_scale_relative_eps_and_huge_l2_no_overflow():
    """Tiny IP scales must not inflate recall via an absolute floor; huge L2 (>f32::MAX) must not overflow."""
    bench = _load_bench()

    # Tiny IP scale: returning the 10 worst IDs must score 0.0, never 1.0.
    x_ip = np.array([[float(i)] for i in range(20)], dtype=np.float32)
    q_ip = np.array([[1e-9]], dtype=np.float32)
    truth_ids, truth_dists = bench.exact_topk_distances(x_ip, q_ip, "ip", k=10)
    worst_ids = np.array([list(range(10))], dtype=np.int64)
    assert bench.recall_at_k(x_ip, q_ip, truth_ids, truth_dists, "ip", k=10) == 1.0
    assert bench.recall_at_k(x_ip, q_ip, worst_ids, truth_dists, "ip", k=10) == 0.0

    # Huge L2 distances (> f32::MAX = 3.4e38): float64 spacing stays finite and self-recall is 1.0.
    x_huge = np.array([[float(i) * 1e20] for i in range(20)], dtype=np.float32)
    q_huge = np.zeros((1, 1), dtype=np.float32)
    t_ids, t_d = bench.exact_topk_distances(x_huge, q_huge, "l2", k=10)
    assert np.all(np.isfinite(t_d))
    assert bench.recall_at_k(x_huge, q_huge, t_ids, t_d, "l2", k=10) == 1.0

    # Cosine normalization on huge vectors must not overflow float32 norm to inf/NaN.
    normed = bench.normalize_rows(np.array([[1e20, 1e20]], dtype=np.float32))
    assert np.all(np.isfinite(normed))
    assert np.linalg.norm(normed[0]) == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("metric", ["cos", "ip", "l2"])
def test_oracle_multichunk_duplicates_and_small_n_guards(metric):
    bench = _load_bench()
    rng = np.random.default_rng(19)
    x = rng.standard_normal((400, 32), dtype=np.float32)
    x[10:20] = x[0]
    q = rng.standard_normal((25, 32), dtype=np.float32)
    q[0] = x[0]
    if metric == "cos":
        x = bench.normalize_rows(x)
        q = bench.normalize_rows(q)

    # Exercise multi-chunk item and query merging.
    truth_ids, truth_dists = bench.exact_topk_distances(x, q, metric, k=10, x_chunk=75, q_chunk=9)
    assert bench.recall_at_k(x, q, truth_ids, truth_dists, metric, k=10) == 1.0

    # Repeating the top-1 ID 10 times must earn at most 1/10 credit per query (never 1.0).
    repeated = np.repeat(truth_ids[:, :1], 10, axis=1)
    assert bench.recall_at_k(x, q, repeated, truth_dists, metric, k=10) == pytest.approx(0.1)

    # n < k and empty query sets must not crash or divide by zero.
    small_ids, small_d = bench.exact_topk_distances(x[:4], q[:2], metric, k=10)
    assert small_ids.shape == (2, 4)
    assert bench.recall_at_k(x[:4], q[:2], small_ids, small_d, metric, k=10) == 1.0
    empty_ids, empty_d = bench.exact_topk_distances(x, q[:0], metric, k=10)
    assert bench.recall_at_k(x, q[:0], empty_ids, empty_d, metric, k=10) == 1.0


def test_bench_helpers_and_catalog():
    """Verify PQ divisor helper, thread-sweep parser, summary edge cases, and SHA-256 dataset catalog."""
    bench = _load_bench()
    for d in (1, 7, 127, 128, 200, 512, 768, 960, 3072):
        m = bench.pick_pq_m(d)
        assert 1 <= m <= 128 and d % m == 0, f"invalid pick_pq_m({d})={m}"
    assert bench.parse_search_threads("1,4,all,1,99", 8) == [1, 4, 8]
    assert bench.parse_search_threads("", 4) == [1]

    # Unmeasured vs unreachable must remain distinct; 1t must not be mislabeled as all-core.
    s1 = bench.summarize_sweeps({"1": [{"recall": 0.90, "qps": 100.0}]}, [1], threads_all=8)
    assert s1["qps95_1t"] is None and bench.fmt_qps(s1["qps95_1t"]) == "never"
    assert s1["qps95_all"] == "unmeasured" and bench.fmt_qps(s1["qps95_all"]) == "—"
    s4 = bench.summarize_sweeps({"4": [{"recall": 0.96, "qps": 400.0}]}, [4], threads_all=8)
    assert s4["qps95_1t"] == "unmeasured" and s4["qps95_all"] == "unmeasured"

    # 1D latency must never silently time a point below target recall.
    assert bench.pick_point_at_recall([{"recall": 0.92, "qps": 500.0}], 0.95) is None
    assert bench.pick_point_at_recall([{"recall": 0.96, "qps": 200.0}, {"recall": 0.98, "qps": 100.0}], 0.95)["qps"] == 200.0

    for key in ("gooaq", "laion", "llama", "glove", "simplewiki", "landmark", "yandex"):
        spec = bench.DATASETS[key]
        assert len(spec["sha256"]) == 64 and all(c in "0123456789abcdef" for c in spec["sha256"])


def test_bench_vindex_handles_uncalibrated_day_zero():
    """Empty train_queries (Day-0 uncalibrated) must sweep fixed list_size cleanly without raising."""
    bench = _load_bench()
    rng = np.random.default_rng(13)
    x = np.ascontiguousarray(rng.standard_normal((150, 16)), dtype=np.float32)
    q_test = np.ascontiguousarray(rng.standard_normal((15, 16)), dtype=np.float32)
    x = bench.normalize_rows(x)
    q_test = bench.normalize_rows(q_test)
    _, truth_dists = bench.exact_topk_distances(x, q_test, "cos", k=10)
    ds = {"name": "tiny", "label": "tiny", "metric": "cos", "ood": False, "x": x, "q_train": np.empty((0, 16), dtype=np.float32), "q_test": q_test, "truth_dists": truth_dists}
    res = bench.bench_vindex(ds, tune="off", reps=1, threads_all=2, search_threads=[1, 2], with_telemetry=False)
    assert res["calibrated"] is False
    assert res["calibrated_target95"] is None
    assert res["qps95_1t"] is not None and res["latency_1d_us"]["recall"] >= 0.95


def test_bench_x86_end_to_end_smoke(tmp_path):
    """Run tools/bench_x86.py end-to-end in isolated subprocess mode on a tiny synthetic dataset."""
    rng = np.random.default_rng(3)
    pdir = tmp_path / "prepared" / "gist"
    pdir.mkdir(parents=True)
    x = np.ascontiguousarray(rng.normal(10.0, 0.5, (200, 16)), dtype=np.float32)
    q_train = np.ascontiguousarray(rng.normal(10.0, 0.5, (60, 16)), dtype=np.float32)
    q_test = np.ascontiguousarray(rng.normal(10.0, 0.5, (20, 16)), dtype=np.float32)
    np.save(pdir / "slice.npy", x)
    np.save(pdir / "q_train.npy", q_train)
    np.save(pdir / "q_test.npy", q_test)

    out_json = tmp_path / "out.json"
    res = subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "tools" / "bench_x86.py"),
            "--datasets",
            "gist",
            "--rivals",
            "none",
            "--data-dir",
            str(tmp_path / "cache"),
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--limit",
            "200",
            "--tune",
            "off",
            "--reps",
            "1",
            "--threads",
            "2",
            "--search-threads",
            "1,all",
            "--out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Benchmark summary" in res.stdout
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["environment"]["physical_cores"] >= 1
    assert report["environment"]["vindex_simd_backend"] != "unknown"
    assert report["search_threads"] == [1, 2]
    assert len(report["datasets"]) == 1
    vr = report["datasets"][0]["results"][0]
    assert vr["tool"] == "vindex:off"
    assert vr["telemetry"] is False
    assert vr["peak_rss_mb"] > 0
    assert set(vr["qps95_by_threads"].keys()) == {"1", "2"}
    assert vr["qps95_1t"] is not None and vr["qps99_1t"] is not None
    assert vr["latency_1d_us"]["recall"] >= 0.95
    assert vr["latency_1d_us"]["p50_us"] > 0 and vr["latency_1d_us"]["p99_us"] >= vr["latency_1d_us"]["p50_us"]
    assert vr["calibrated_target95"]["recall"] >= 0.90
