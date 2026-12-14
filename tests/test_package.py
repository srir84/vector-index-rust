"""Checks of the Python package on small random data. Run after tools/build_py.sh:
    .venv/bin/python -I -m pytest tests/
"""
import numpy as np
import pytest

import vindex

D, N = 24, 8_000


def exact_top10(x, q, metric):
    if metric == "cos":
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
    if metric == "l2":
        q64, x64 = q.astype(np.float64), x.astype(np.float64)
        diff = q64[:, None, :] - x64[None, :, :]
        d = (diff * diff).sum(axis=2)
    else:
        d = -(q @ x.T)
    return np.argsort(d, axis=1, kind="stable")[:, :10]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((N, D), dtype=np.float32)
    train = rng.standard_normal((2_000, D), dtype=np.float32)
    q = rng.standard_normal((100, D), dtype=np.float32)
    return x, train, q


def built(x, train, metric="cos", **settings):
    idx = vindex.Index(D, metric=metric, tune="off", **settings)
    idx.build(x, np.arange(len(x)), train_questions=train)
    return idx


@pytest.mark.parametrize("metric", ["cos", "ip", "l2"])
def test_finds_the_true_top_10(data, metric):
    x, train, q = data
    found, dists, checks = built(x, train, metric).search(q, k=10, target=0.95)
    assert found.shape == (100, 10) and dists.shape == (100, 10) and checks.shape == (100,)
    assert (np.diff(dists, axis=1) >= 0).all(), "closest first"
    truth = exact_top10(x, q, metric)
    recall = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth)])
    assert recall >= 0.9, recall


def test_refuses_bad_input(data):
    x, train, q = data
    idx = built(x, train)
    with pytest.raises(ValueError):
        idx.search(q, k=0)
    with pytest.raises(TypeError):
        idx.search(q.astype(np.float64), k=10)
    with pytest.raises(ValueError):
        idx.search(np.full((1, D), np.nan, dtype=np.float32), k=10)
    with pytest.raises(ValueError):
        vindex.Index(D, renumber="maybe")
    with pytest.raises(ValueError):
        idx.build(x, np.arange(len(x)), train_questions=train)   # already built


def test_changes(data):
    x, train, q = data
    idx = built(x, train)
    first = idx.search(q[:1], k=1, list_size=100)[0][0, 0]
    idx.delete(int(first))
    assert first not in idx.search(q[:1], k=10, list_size=100)[0]
    idx.update(5, q[1])
    assert idx.search(q[1:2], k=1, list_size=100)[0][0, 0] == 5, "an updated item is found by its new numbers"
    idx.add(10**9, q[2])
    assert idx.search(q[2:3], k=1, list_size=100)[0][0, 0] == 10**9


def test_save_and_load_give_the_same_answers(data, tmp_path):
    x, train, q = data
    idx = built(x, train)
    idx.save(str(tmp_path / "i"))
    for numbers in ("ram", "ssd"):
        back = vindex.Index.load(str(tmp_path / "i"), numbers=numbers)
        a, b = idx.search(q, k=10, target=0.95), back.search(q, k=10, target=0.95)
        assert (a[0] == b[0]).all() and (a[2] == b[2]).all()
    assert not list((tmp_path / "i").glob("*.tmp"))


def test_reports(data):
    x, train, q = data
    idx = built(x, train)
    idx.search(q, k=10, target=0.95)
    p = idx.build_progress()
    assert set(p) == {"phase", "step", "done", "total"}
    assert idx.usage()["questions"] == 100
    assert idx.memory()["total_bytes"] > 0


def test_adversarial_edge_cases(data, tmp_path):
    x, train, q = data
    # 1. SSD mode must refuse delete() cleanly without poisoning the lock
    idx = built(x, train, metric="l2")
    path = str(tmp_path / "ssd_idx")
    idx.save(path)
    ssd = vindex.Index.load(path, numbers="ssd")
    with pytest.raises(ValueError):
        ssd.delete(0)
    # Lock must not be poisoned: searches still succeed
    found, _, _ = ssd.search(q[:5], k=10, target=0.95)
    assert found.shape == (5, 10) and (found >= 0).all()

    # 2. Large k with learned effort must not truncate with -1 placeholders
    found50, _, _ = idx.search(q[:20], k=50, target=0.90)
    assert found50.shape == (20, 50)
    assert (found50 >= 0).all()
    assert all(len(set(row.tolist())) == 50 for row in found50)

    # 3. Non-finite target or threads=0 must be rejected cleanly
    with pytest.raises(ValueError):
        idx.search(q[:5], k=10, target=float("nan"))
    with pytest.raises(ValueError):
        idx.search(q[:5], k=10, target=0.95, threads=0)

    # 4. Shifted L2 vectors must retain high recall under 8-bit codes
    shift = np.float32(8192.0)
    xs, ts, qs = x[:2000] + shift, train[:600] + shift, q[:50] + shift
    idx_s = built(xs, ts, metric="l2")
    got, _, _ = idx_s.search(qs, k=10, target=0.95)
    truth = exact_top10(xs, qs, "l2")
    recall = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(got, truth)])
    assert recall >= 0.88, recall


def test_day_zero_quickstart_1d_search_and_adapt_queries(data, tmp_path):
    x, train, q = data
    # Day 0: build with zero training queries and auto-generated ids
    idx = vindex.Index(D, metric="cos")
    idx.build(x)

    # 1D single-query search returns 1D arrays and scalar int check count
    ids1, dists1, checks1 = idx.search(q[0], k=10)
    assert ids1.shape == (10,) and dists1.shape == (10,) and isinstance(checks1, int)
    assert (ids1 >= 0).all()

    # 2D batch search defaults to fixed list_size when uncalibrated
    ids2, dists2, checks2 = idx.search(q[:20], k=10)
    assert ids2.shape == (20, 10) and checks2.shape == (20,)
    assert (ids2[0] == ids1).all()

    # Explicit target=0.95 raises before calibration
    with pytest.raises(ValueError):
        idx.search(q[:5], k=10, target=0.95)

    # adapt_queries calibrates without rebuilding the base graph
    rep = idx.adapt_queries(train)
    assert rep["effort_questions"] > 0
    found, _, _ = idx.search(q, k=10, target=0.95)
    truth = exact_top10(x, q, "cos")
    recall = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth)])
    assert recall >= 0.90, recall

    # Fast O(1) diagnostics and clean vectors="ssd" load alias
    assert isinstance(idx.diagnostics(), list)
    path = str(tmp_path / "day0")
    idx.save(path)
    loaded = vindex.Index.load(path, vectors="ssd")
    ids_ssd, _, _ = loaded.search(q[0], k=10, target=0.95)
    assert (ids_ssd == found[0]).all()

    # Unbuilt index stats() must not panic
    empty = vindex.Index(16, "cos")
    assert empty.stats()["items"] == 0

    # Fortran-contiguous and unaligned NumPy arrays must produce exact C-order results
    x_small = np.array([[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]], dtype=np.float32)
    idx_f = vindex.Index(2, "l2", r=4, l_build=8, learned_effort=False)
    idx_f.build(np.asfortranarray(x_small))
    ids_f, dists_f, _ = idx_f.search(np.asfortranarray(x_small), k=1, list_size=10)
    assert ids_f.ravel().tolist() == [0, 1, 2], f"Fortran build/search corrupted data: {ids_f}"
    assert np.allclose(dists_f.ravel(), [0.0, 0.0, 0.0])

    # Unaligned float32 buffer view must be safely materialized without UB or corruption
    raw = bytearray(1 + x_small.nbytes)
    raw[1:] = x_small.tobytes()
    unaligned = np.frombuffer(raw, dtype=np.float32, offset=1).reshape(3, 2)
    ids_u, dists_u, _ = idx_f.search(unaligned, k=1, list_size=10)
    assert ids_u.ravel().tolist() == [0, 1, 2]
    assert np.allclose(dists_u.ravel(), [0.0, 0.0, 0.0])

    # Positional build(x, ids, train_queries, threads, order) and learn_effort(train_questions=...) compatibility
    idx_compat = vindex.Index(D, "cos", r=8, l_build=24, effort_questions=60)
    idx_compat.build(x[:100], np.arange(100, dtype=np.int64), train[:60], 2, np.arange(100, dtype=np.int64))
    idx_compat.learn_effort(train_questions=train[:60])

    # Research/debug helpers are excluded from default public builds
    assert not hasattr(vindex, "debug_distances")
    assert not hasattr(idx, "build_buckets")

    # Security caps: unbounded k and threads must raise ValueError cleanly (both 1D and 2D queries)
    with pytest.raises(ValueError):
        idx.search(q[:2], k=10**9, list_size=10)
    with pytest.raises(ValueError):
        idx.search(q[:2], k=5, list_size=10, threads=10**6)
    with pytest.raises(ValueError):
        idx.search(q[0], k=5, list_size=10, threads=10**6)


def test_python_ergonomics_memory_budget_and_concurrency(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(77)
    x = rng.standard_normal((240, 12)).astype(np.float32)
    q = rng.standard_normal((40, 12)).astype(np.float32)
    idx = vindex.Index(12, "cos", r=8, l_build=20, effort_questions=40, tune="off")
    idx.build(x)
    assert len(idx) == 240
    assert idx.dim == 12
    assert idx.metric == "cos"
    assert not idx.has_learned_effort()
    assert "dim=12" in repr(idx)
    assert idx.settings()["r"] == 8

    idx.learn_effort(q, threads=2)
    assert idx.has_learned_effort()
    table, cuts = idx.effort_table(0.95)
    assert len(table) == len(cuts) + 1

    # Save + load with explicit max_memory_bytes budget
    folder = tmp_path / "budget"
    idx.save(folder)
    with pytest.raises(ValueError):
        vindex.Index.load(folder, max_memory_bytes=128)
    loaded = vindex.Index.load(folder, max_memory_bytes=32 * 1024 * 1024)
    assert len(loaded) == 240

    # Concurrent search, audit, save, and add/delete across Python threads must never deadlock or crash
    def searcher(tid):
        for i in range(15):
            ids, dists, _ = loaded.search(q[(tid + i) % len(q)], k=5, target=0.95)
            assert ids.shape == (5,) and dists.shape == (5,)

    def mutator():
        for j in range(10):
            loaded.add(10_000 + j, x[j])
            loaded.delete(10_000 + j)
            loaded.audit()
            loaded.save(folder)

    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(searcher, t) for t in range(4)]
        futs.append(ex.submit(mutator))
        for f in futs:
            f.result()
    assert len(loaded) == 240


def test_pyi_stub_matches_runtime_defaults_and_surface():
    """Enforce exact parity between crates/vindex-py/python/vindex/__init__.pyi and runtime Index."""
    import ast
    from pathlib import Path

    pyi_path = Path(__file__).resolve().parent.parent / "crates" / "vindex-py" / "python" / "vindex" / "__init__.pyi"
    tree = ast.parse(pyi_path.read_text(encoding="utf-8"))
    index_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Index")
    init_fn = next(n for n in index_cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")

    assert init_fn.args.kwarg is None, "__init__.pyi must not use **kwargs escape hatch; list every setting"
    stub_defaults = {
        arg.arg: ast.literal_eval(default)
        for arg, default in zip(init_fn.args.kwonlyargs, init_fn.args.kw_defaults)
    }
    runtime_defaults = vindex.Index(4).settings()
    assert set(stub_defaults) == set(runtime_defaults), (
        f"stub vs runtime setting keys differ: "
        f"only_stub={set(stub_defaults) - set(runtime_defaults)}, "
        f"only_runtime={set(runtime_defaults) - set(stub_defaults)}"
    )
    for key, rt_val in runtime_defaults.items():
        st_val = stub_defaults[key]
        if isinstance(rt_val, float):
            assert isinstance(st_val, (int, float)) and abs(float(st_val) - rt_val) < 1e-6, (
                f"setting {key!r}: stub default {st_val!r} != runtime {rt_val!r}"
            )
        else:
            assert type(st_val) is type(rt_val) and st_val == rt_val, (
                f"setting {key!r}: stub default {st_val!r} != runtime {rt_val!r}"
            )

    stub_members = {n.name for n in index_cls.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")}
    runtime_members = {name for name in dir(vindex.Index) if not name.startswith("_")}
    assert stub_members == runtime_members, (
        f"Index public surface mismatch: "
        f"only_stub={stub_members - runtime_members}, "
        f"only_runtime={runtime_members - stub_members}"
    )


def test_search_reports_actual_dtype_and_ndim():
    rng = np.random.default_rng(11)
    x = rng.standard_normal((100, 8), dtype=np.float32)
    idx = vindex.Index(8, metric="cos")
    idx.build(x)

    with pytest.raises(TypeError, match="float64"):
        idx.search(np.zeros((2, 8), dtype=np.float64), k=5)
    with pytest.raises(TypeError, match="float64"):
        idx.search(np.zeros(8, dtype=np.float64), k=5)
    with pytest.raises(TypeError, match="3D"):
        idx.search(np.zeros((1, 2, 8), dtype=np.float32), k=5)
    with pytest.raises(TypeError, match="1D or 2D numpy float32"):
        idx.search([0.0] * 8, k=5)


def test_readme_python_quickstart_runs(tmp_path, monkeypatch):
    """Execute the README.md Python quickstart code fence verbatim so it cannot drift."""
    import re
    from pathlib import Path

    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    m = re.search(r"```python\n(.*?)```", readme, flags=re.DOTALL)
    assert m is not None, "README.md is missing its ```python quickstart block"

    monkeypatch.chdir(tmp_path)
    ns = {}
    exec(compile(m.group(1), "README.md", "exec"), ns, ns)
    assert (tmp_path / "my_index").is_dir()
    assert ns["ids"].shape == (50, 10)
    assert ns["dists"].shape == (50, 10)
    assert ns["checks"].shape == (50,)
    assert len(ns["ssd"]) == 5_001


def test_simd_backend_and_concurrent_saves_with_searches(tmp_path):
    """Verify simd_backend() reports a valid tier and concurrent save()+search() serialize cleanly."""
    from concurrent.futures import ThreadPoolExecutor

    known = {
        "avx512vnni",
        "avx512bw",
        "avx512f",
        "avx2+fma",
        "avx2",
        "neon+i8mm+dotprod",
        "neon+dotprod",
        "neon",
        "scalar",
    }
    assert vindex.simd_backend() in known

    rng = np.random.default_rng(29)
    x = rng.standard_normal((300, 16), dtype=np.float32)
    q = rng.standard_normal((16, 16), dtype=np.float32)
    idx = vindex.Index(16, metric="cos", tune="off")
    idx.build(x)
    folder = tmp_path / "concurrent_save"

    def saver():
        for _ in range(6):
            idx.save(folder)

    def searcher(tid):
        for i in range(20):
            ids, dists, _ = idx.search(q[(tid + i) % len(q)], k=5, list_size=40)
            assert ids.shape == (5,) and dists.shape == (5,)

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(saver), ex.submit(saver)]
        futs.extend(ex.submit(searcher, t) for t in range(4))
        for f in futs:
            f.result()

    reloaded = vindex.Index.load(folder, vectors="ram")
    assert len(reloaded) == 300


def test_batch_mutations_and_compact(tmp_path):
    """Verify add_batch, delete_batch, upsert_batch, compact(), tombstone_frac, and SSD rejection."""
    rng = np.random.default_rng(71)
    x = rng.standard_normal((400, 16), dtype=np.float32)
    tq = rng.standard_normal((120, 16), dtype=np.float32)
    idx = vindex.Index(16, metric="cos", tune="off", cleanup_batch=10_000)
    idx.build(x, train_queries=tq)

    # Atomic rejection on bad batch inputs
    with pytest.raises(ValueError):
        idx.add_batch(np.array([1000, 0], dtype=np.int64), rng.standard_normal((2, 16), dtype=np.float32))
    with pytest.raises(ValueError):
        idx.add_batch(np.array([1000, 1001], dtype=np.int64), rng.standard_normal((3, 16), dtype=np.float32))
    with pytest.raises(ValueError):
        idx.delete_batch(np.array([0, 999_999], dtype=np.int64))
    with pytest.raises(ValueError):
        idx.upsert_batch(np.array([5, 5], dtype=np.int64), rng.standard_normal((2, 16), dtype=np.float32))
    assert len(idx) == 400

    # Batch add + delete + upsert
    add_ids = np.arange(1000, 1050, dtype=np.int64)
    add_x = rng.standard_normal((50, 16), dtype=np.float32)
    idx.add_batch(add_ids, add_x, threads=2)
    assert len(idx) == 450

    del_ids = np.arange(0, 300, dtype=np.int64)
    idx.delete_batch(del_ids)
    assert len(idx) == 150
    assert idx.stats()["tombstone_frac"] > 0.5

    probe = np.zeros(16, dtype=np.float32)
    probe[0] = 1.0
    up_ids = np.array([350, 2000], dtype=np.int64)
    up_x = np.vstack([probe, rng.standard_normal(16, dtype=np.float32)]).astype(np.float32)
    idx.upsert_batch(up_ids, up_x, threads=2)
    assert len(idx) == 151

    # Compact reclaims tombstones, drops tombstone_frac to 0, and preserves searchability + save/load
    mem_before = idx.memory()["total_bytes"]
    rep = idx.compact(threads=2)
    assert rep["live_items"] == 151
    # 450 slots used before upsert; upsert recycled 2 of the 301 tombstones without growing n_used -> 299 reclaimed.
    assert rep["reclaimed_slots"] == 299
    assert rep["new_capacity"] < rep["old_capacity"]
    assert rep["unreachable"] == 0
    assert rep["effort_relearned"] is False
    assert idx.stats()["tombstone_frac"] == 0.0
    assert idx.memory()["total_bytes"] < mem_before

    ids, _, _ = idx.search(probe, k=5, target=0.95)
    assert int(ids[0]) == 350
    assert all(int(i) not in set(del_ids.tolist()) for i in ids)

    # Read-only SSD mode cleanly rejects batch mutations and compact
    folder = tmp_path / "compacted"
    idx.save(folder)
    ssd = vindex.Index.load(folder, vectors="ssd")
    assert len(ssd) == 151
    with pytest.raises(ValueError, match="SSD"):
        ssd.add_batch(np.array([9999], dtype=np.int64), rng.standard_normal((1, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="SSD"):
        ssd.delete_batch(np.array([350], dtype=np.int64))
    with pytest.raises(ValueError, match="SSD"):
        ssd.upsert_batch(np.array([350], dtype=np.int64), rng.standard_normal((1, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="SSD"):
        ssd.compact()

    # Delete-all + compact drops tombstone_frac to 0.0 (no infinite compact loop) and saves/loads cleanly
    surviving = np.concatenate([np.arange(300, 400, dtype=np.int64), np.arange(1000, 1050, dtype=np.int64), np.array([2000], dtype=np.int64)])
    idx.delete_batch(surviving)
    assert len(idx) == 0
    empty_rep = idx.compact()
    assert empty_rep["live_items"] == 0
    assert idx.stats()["tombstone_frac"] == 0.0
    assert idx.compact()["reclaimed_slots"] == 0
    empty_folder = tmp_path / "compacted_empty"
    idx.save(empty_folder)
    assert len(vindex.Index.load(empty_folder, vectors="ram")) == 0


def test_k_aware_effort_and_high_recall_rerank(tmp_path):
    """Verify k-aware effort tables (k=1..100), k>100 target rejection + default fallback, and effort_k.bin save/load."""
    rng = np.random.default_rng(83)
    x = rng.standard_normal((600, 24), dtype=np.float32)
    tq = rng.standard_normal((160, 24), dtype=np.float32)
    q = rng.standard_normal((32, 24), dtype=np.float32)

    idx = vindex.Index(24, metric="cos", r=20, l_build=48, code_bits=4, question_bits=16, rerank=15, tune="off", effort_questions=160)
    idx.build(x, train_queries=tq)

    assert vindex.MAX_CALIBRATED_K == 100
    t1, cuts1 = idx.effort_table(0.95, k=1)
    t10, cuts10 = idx.effort_table(0.95)
    t100, cuts100 = idx.effort_table(0.95, k=100)
    assert len(t1) == len(t10) == len(t100) == 8
    assert cuts1 == cuts10 == cuts100
    assert all(b >= 100 for b in t100)

    # Explicit target= for k > 100 raises ValueError; default search(q, k=101) falls back cleanly to fixed list_size.
    with pytest.raises(ValueError, match="k <= 100"):
        idx.search(q[:4], k=101, target=0.95)
    with pytest.raises(ValueError, match="k <= 100"):
        idx.effort_table(0.95, k=101)
    ids101, _, _ = idx.search(q[:4], k=101)
    assert ids101.shape == (4, 101)
    assert (ids101 >= 0).all()

    # High recall target=0.99 works cleanly even with 4-bit codes + small rerank=15, and k=100 search works.
    ids99, _, _ = idx.search(q, k=10, target=0.99)
    assert ids99.shape == (32, 10)
    ids100, _, _ = idx.search(q, k=100, target=0.95)
    assert ids100.shape == (32, 100)

    # Multi-k calibration persists across save/load.
    folder = tmp_path / "k_aware"
    idx.save(folder)
    loaded = vindex.Index.load(folder, vectors="ram")
    assert loaded.effort_table(0.95, k=1) == (t1, cuts1)
    assert loaded.effort_table(0.95, k=100) == (t100, cuts100)


def test_allowlist_filtering(tmp_path):
    """Verify allow= filtering, search_filtered metadata, target rejection, input validation, and audit isolation."""
    rng = np.random.default_rng(91)
    x = rng.standard_normal((1000, 16), dtype=np.float32)
    tq = rng.standard_normal((150, 16), dtype=np.float32)
    q = rng.standard_normal((16, 16), dtype=np.float32)

    idx = vindex.Index(16, metric="cos", r=16, l_build=48, tune="off", audit_budget=1e12, effort_questions=150)
    idx.build(x, train_queries=tq)

    # Small allowlist (numpy int64 + Python list/set) -> Exact strategy, recall == 1.0
    small_ids = np.arange(10, 30, dtype=np.int64)
    ids1, dists1, chk1, info1 = idx.search_filtered(q, small_ids, k=5, list_size=64, threads=2)
    assert info1["strategy"] == "exact"
    assert info1["exact"] is True
    assert info1["allowed_live"] == 20
    assert abs(info1["selectivity"] - 0.02) < 1e-9
    assert ids1.shape == (16, 5)
    assert set(ids1.ravel().tolist()).issubset(set(small_ids.tolist()))

    # Drop-in search(..., allow=...) matches and accepts Python list / set / 1D query
    ids_drop, _, _ = idx.search(q[0], k=5, allow=[10, 11, 12, 13, 14, 15, 10])
    assert ids_drop.shape == (5,)
    assert set(ids_drop.tolist()).issubset({10, 11, 12, 13, 14, 15})

    # Large allowlist (50%) -> GraphWalk strategy, honest exact=False
    large_ids = np.arange(0, 1000, 2, dtype=np.int64)
    ids2, _, _, info2 = idx.search_filtered(q, large_ids, k=10, list_size=80, threads=2)
    assert info2["strategy"] == "graph_walk"
    assert info2["exact"] is False
    assert info2["allowed_live"] == 500
    assert set(ids2.ravel().tolist()).issubset(set(large_ids.tolist()))

    # Explicit target= with allow= MUST raise ValueError (zero silent uncalibrated guarantees)
    with pytest.raises(ValueError, match="target"):
        idx.search(q[:2], k=5, target=0.95, allow=small_ids)

    # Bad allow types / values rejected cleanly (including str, bytes, dict, memoryview, bogus __len__)
    with pytest.raises(TypeError, match="bool"):
        idx.search(q[0], k=5, allow=[True, False])
    with pytest.raises(TypeError):
        idx.search(q[0], k=5, allow="123")
    with pytest.raises(TypeError):
        idx.search(q[0], k=5, allow=b"\x01\x02")
    with pytest.raises(TypeError):
        idx.search(q[0], k=5, allow=bytearray(b"\x01\x02"))
    with pytest.raises(TypeError):
        idx.search(q[0], k=5, allow={1: "a"})
    with pytest.raises(TypeError):
        idx.search(q[0], k=5, allow=memoryview(b"\x01\x02"))
    with pytest.raises(ValueError):
        idx.search(q[0], k=5, allow=[-1, 5])
    with pytest.raises(TypeError, match="allow"):
        idx.search(q[0], k=5, allow=np.array([1.5, 2.5], dtype=np.float32))
    with pytest.raises(TypeError, match="allow"):
        idx.search(q[0], k=5, allow=np.array([1, 2], dtype=np.int32))

    # Malicious __len__ hint (1<<62 / 1<<58) must NEVER panic or abort!
    class _BogusLen:
        def __init__(self, fake_len):
            self._n = fake_len
        def __len__(self):
            return self._n
        def __iter__(self):
            return iter([10, 11, 12])

    for fake_n in (1 << 58, 1 << 62):
        ids_bogus, _, _, info_bogus = idx.search_filtered(q[0], _BogusLen(fake_n), k=2)
        assert info_bogus["allowed_live"] == 3
        assert info_bogus["rescued_queries"] == 0
        assert set(ids_bogus.tolist()).issubset({10, 11, 12})

    # Oversized range (range(sys.maxsize)) must fail fast with ValueError instead of exhausting RAM
    import sys
    with pytest.raises(ValueError, match="maximum supported length"):
        idx.search_filtered(q[0], range(sys.maxsize), k=2)

    # Empty allowlist returns -1 padding cleanly
    ids_empty, dists_empty, _, info_empty = idx.search_filtered(q[0], [], k=5)
    assert (ids_empty == -1).all()
    assert np.isinf(dists_empty).all()
    assert info_empty["allowed_live"] == 0

    # Filtered searches are excluded from audit() and usage()
    aud = idx.audit()
    assert aud["accuracy"] == {} and aud["checks"] == 0 and aud["pending"] == 0
    assert idx.usage()["questions"] == 0

    # Works identically on read-only SSD load
    folder = tmp_path / "filtered_ssd"
    idx.save(folder)
    ssd = vindex.Index.load(folder, vectors="ssd")
    ids_ssd, _, _, info_ssd = ssd.search_filtered(q[:4], small_ids, k=5, list_size=64)
    assert info_ssd["strategy"] == "exact"
    assert np.array_equal(ids_ssd, ids1[:4])


def test_f16_bf16_conversion_build_cancel_memory_budget_and_checked_queries():
    """Verify float16/bfloat16 input conversion, build max_memory_bytes, cancel_build, and checked_queries alias."""
    import threading
    import time

    rng = np.random.default_rng(103)
    x16 = rng.standard_normal((300, 16)).astype(np.float16)
    tq16 = rng.standard_normal((80, 16)).astype(np.float16)
    q16 = rng.standard_normal((12, 16)).astype(np.float16)
    x32 = x16.astype(np.float32)
    tq32 = tq16.astype(np.float32)
    q32 = q16.astype(np.float32)

    # 1. float16 build/search/search_filtered/adapt/learn_effort/mutations match float32 exactly
    idx16 = vindex.Index(16, metric="l2", r=12, l_build=32, tune="off", code_bits=0, effort_questions=80, audit_budget=1e12)
    idx32 = vindex.Index(16, metric="l2", r=12, l_build=32, tune="off", code_bits=0, effort_questions=80, audit_budget=1e12)
    idx16.build(x16, train_queries=tq16)
    idx32.build(x32, train_queries=tq32)

    a = idx16.search(q16, k=5, target=0.95)
    b = idx32.search(q32, k=5, target=0.95)
    assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1], atol=0.0, rtol=0.0)

    a1 = idx16.search(q16[0], k=5, target=0.95)
    b1 = idx32.search(q32[0], k=5, target=0.95)
    assert np.array_equal(a1[0], b1[0]) and np.allclose(a1[1], b1[1], atol=0.0, rtol=0.0)

    fa = idx16.search_filtered(q16[:4], np.arange(20, dtype=np.int64), k=5, list_size=40)
    fb = idx32.search_filtered(q32[:4], np.arange(20, dtype=np.int64), k=5, list_size=40)
    assert np.array_equal(fa[0], fb[0]) and np.allclose(fa[1], fb[1], atol=0.0, rtol=0.0)

    # Mutations, adapt_queries, learn_effort with float16 (1D + 2D)
    v16 = rng.standard_normal(16).astype(np.float16)
    idx16.add(5000, v16)
    idx16.update(5000, q16[0])
    idx16.add_batch(np.array([5001, 5002], dtype=np.int64), q16[:2])
    idx16.upsert_batch(np.array([5001, 5003], dtype=np.int64), q16[2:4])
    idx16.adapt_queries(tq16)
    idx16.learn_effort(tq16)
    assert len(idx16) == 304

    # 2. checked_queries() matches checked_questions()
    idx16.search(q16, k=5, target=0.95)
    idx16.audit()
    cq1 = idx16.checked_queries()
    cq2 = idx16.checked_questions()
    assert cq1.shape == cq2.shape and cq1.shape[0] > 0
    assert np.array_equal(cq1, cq2)

    # 3. Non-contiguous, Fortran, negative-stride, unaligned, read-only, big-endian >f2 and >f4 arrays
    edge = np.array(
        [
            [0.0, -0.0, np.float16(2**-24), np.float16(-2**-15), np.float16(65504.0), np.float16(-1.5), np.float16(0.125), np.float16(42.0)],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        ],
        dtype=np.float16,
    )
    idx_e = vindex.Index(8, metric="l2", r=2, l_build=8, tune="off", code_bits=0, learned_effort=False)
    idx_e.build(edge)
    ro = edge.copy()
    ro.flags.writeable = False
    raw = bytearray(1 + edge.nbytes)
    raw[1:] = edge.tobytes()
    unaligned_f16 = np.frombuffer(raw, dtype=np.float16, offset=1).reshape(2, 8)
    for variant, expected_ids in (
        (ro, [0, 1]),
        (np.asfortranarray(edge), [0, 1]),
        (edge[::-1], [1, 0]),  # genuine negative stride
        (unaligned_f16, [0, 1]),
        (edge.astype(">f2"), [0, 1]),
        (edge.astype(">f4"), [0, 1]),
    ):
        ids_v, dists_v, _ = idx_e.search(variant, k=1, list_size=8)
        assert ids_v.ravel().tolist() == expected_ids
        assert np.allclose(dists_v.ravel(), [0.0, 0.0], atol=0.0)

    # 1D negative-stride and big-endian float16 search / add / update
    rev_1d = edge[0][::-1].copy()[::-1]
    be_1d = edge[1].astype(">f2")
    assert int(idx_e.search(edge[0, ::-1][::-1], k=1, list_size=8)[0][0]) == 0
    assert int(idx_e.search(be_1d, k=1, list_size=8)[0][0]) == 1
    idx_e.add(10, be_1d[::-1])  # genuine negative-stride big-endian 1D f16
    assert int(idx_e.search(be_1d[::-1], k=1, list_size=8)[0][0]) == 10
    idx_e.update(10, rev_1d)

    # 4. NaN / Inf in float16 raise ValueError; uint16 / float64 / 3D float16 / spoofed subclass raise TypeError
    nan16 = np.zeros((2, 16), dtype=np.float16)
    nan16[0, 3] = np.float16("nan")
    inf16 = np.zeros((2, 16), dtype=np.float16)
    inf16[1, 0] = np.float16("inf")
    with pytest.raises(ValueError, match="not finite"):
        idx16.search(nan16, k=5, list_size=20)
    with pytest.raises(ValueError, match="not finite"):
        idx16.search(inf16, k=5, list_size=20)
    with pytest.raises(TypeError):
        idx16.search(np.zeros((2, 16), dtype=np.uint16), k=5)
    with pytest.raises(TypeError, match="float64"):
        idx16.search(np.zeros((2, 16), dtype=np.float64), k=5)
    with pytest.raises(TypeError, match="3D"):
        idx16.search(np.zeros((1, 2, 16), dtype=np.float16), k=5)

    # Claude P1-4: ndarray subclass spoofing `.dtype = float16` over real float64 buffer MUST be rejected via C descriptor
    class _SpoofedF16(np.ndarray):
        @property
        def dtype(self):
            return np.dtype(np.float16)

    spoofed = np.zeros((2, 4), dtype=np.float64).view(_SpoofedF16)
    with pytest.raises(TypeError, match="float64"):
        idx16.search(spoofed, k=5)

    # Claude P1-1 & P1-2 / Codex P1-4: huge 0-stride broadcast arrays MUST fail fast BEFORE materializing!
    huge_bc = np.broadcast_to(np.ones(16, dtype=np.float16), (10_000_000, 16))
    with pytest.raises(ValueError, match="max_memory_bytes"):
        vindex.Index(16, metric="cos", tune="off").build(huge_bc, max_memory_bytes=1024)
    # Huge broadcast train_queries even when question_links="off" and learned_effort=False
    tiny_x = np.ones((2, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="max_memory_bytes"):
        vindex.Index(16, metric="cos", tune="off", question_links="off", learned_effort=False).build(
            tiny_x, train_queries=huge_bc, max_memory_bytes=1024
        )
    # Huge broadcast ids / order length mismatch rejected before materializing
    huge_ids = np.broadcast_to(np.int64(0), (10_000_000,))
    with pytest.raises(ValueError, match="entries"):
        vindex.Index(16, metric="cos", tune="off").build(tiny_x, ids=huge_ids)
    with pytest.raises(ValueError, match="entries"):
        vindex.Index(16, metric="cos", tune="off").build(tiny_x, order=huge_ids)
    wrong_cols_bc = np.broadcast_to(np.ones(17, dtype=np.float16), (10_000_000, 17))
    with pytest.raises(ValueError, match="columns"):
        idx16.search(wrong_cols_bc, k=5)

    # Codex R2 P1-2: cancel_build() during a failed Python validation attempt must NOT poison the next build
    idx_bad = vindex.Index(16, metric="cos", tune="off")
    idx_bad.cancel_build()
    with pytest.raises(ValueError, match="non-negative"):
        idx_bad.build(tiny_x, ids=np.array([-1, 0], dtype=np.int64))
    idx_bad.build(tiny_x)
    assert len(idx_bad) == 2

    # Real ml_dtypes.bfloat16 exact float32-reference round-trip (installed in CI)
    try:
        import ml_dtypes  # type: ignore[import-not-found]
    except ImportError:
        ml_dtypes = None
    if ml_dtypes is not None:
        xb = x32.astype(ml_dtypes.bfloat16)
        qb = q32.astype(ml_dtypes.bfloat16)
        xb32 = xb.astype(np.float32)
        qb32 = qb.astype(np.float32)
        idx_bf = vindex.Index(16, metric="l2", r=12, l_build=32, tune="off", code_bits=0, learned_effort=False)
        idx_bf_ref = vindex.Index(16, metric="l2", r=12, l_build=32, tune="off", code_bits=0, learned_effort=False)
        idx_bf.build(xb)
        idx_bf_ref.build(xb32)
        bf_out = idx_bf.search(qb, k=5, list_size=40)
        ref_out = idx_bf_ref.search(qb32, k=5, list_size=40)
        assert np.array_equal(bf_out[0], ref_out[0])
        assert np.allclose(bf_out[1], ref_out[1], atol=0.0, rtol=0.0)
        # Also test big-endian bfloat16 and 1D bfloat16 query
        bf_be = idx_bf.search(qb.astype(np.dtype(ml_dtypes.bfloat16).newbyteorder(">")), k=5, list_size=40)
        assert np.array_equal(bf_be[0], ref_out[0])
        bf_1d = idx_bf.search(qb[0], k=5, list_size=40)
        assert np.array_equal(bf_1d[0], ref_out[0][0])

    # 5. Build max_memory_bytes guard rejects undersized budgets cleanly and leaves index reusable
    idx_mem = vindex.Index(16, metric="cos", r=12, l_build=32, tune="off")
    with pytest.raises(ValueError, match="max_memory_bytes"):
        idx_mem.build(x32, max_memory_bytes=512)
    assert len(idx_mem) == 0
    idx_mem.build(x32, max_memory_bytes=32 * 1024 * 1024)
    assert len(idx_mem) == 300

    # 6. Cooperative cancel_build() (pre-cancelled + concurrent thread) leaves index clean and retryable
    idx_c = vindex.Index(16, metric="cos", r=12, l_build=32, tune="off")
    idx_c.cancel_build()
    with pytest.raises(ValueError, match="cancelled"):
        idx_c.build(x32)
    assert len(idx_c) == 0
    idx_c.build(x32)
    assert len(idx_c) == 300

    big_x = rng.standard_normal((2500, 16)).astype(np.float32)
    idx_cc = vindex.Index(16, metric="cos", r=24, l_build=96, tune="off")

    def _canceller():
        for _ in range(2000):
            if idx_cc.build_progress()["done"] > 0:
                break
            time.sleep(0.0002)
        idx_cc.cancel_build()

    th = threading.Thread(target=_canceller)
    th.start()
    try:
        idx_cc.build(big_x)
    except ValueError as exc:
        assert "cancelled" in str(exc)
        assert len(idx_cc) == 0
        # Retry cleanly after rollback
        idx_cc.build(x32)
        assert len(idx_cc) == 300
    else:
        assert len(idx_cc) == 2500
    finally:
        th.join()
