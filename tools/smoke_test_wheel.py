"""Real recall and packaging smoke test for a built vindex wheel."""

import pathlib
import sys
import tempfile

import numpy as np
import vindex


def main() -> None:
    pkg_dir = pathlib.Path(vindex.__file__).parent
    assert (pkg_dir / "py.typed").is_file(), "py.typed missing from wheel"
    assert (pkg_dir / "__init__.pyi").is_file(), "__init__.pyi missing from wheel"
    assert not hasattr(vindex, "debug_distances"), "research helpers leaked into release wheel"
    assert not hasattr(vindex.Index, "build_buckets"), "research buckets leaked into release wheel"

    rng = np.random.default_rng(7)
    x = rng.standard_normal((2000, 64), dtype=np.float32)
    q = rng.standard_normal((50, 64), dtype=np.float32)

    for metric in ("cos", "ip", "l2"):
        idx = vindex.Index(64, metric)
        idx.build(x)
        ids1, d1, c1 = idx.search(q[0], k=10)
        assert ids1.shape == (10,) and d1.shape == (10,) and isinstance(c1, int)
        ids, _, _ = idx.search(q, k=10)
        assert ids.shape == (50, 10)
        if metric == "cos":
            xn = x / np.linalg.norm(x, axis=1, keepdims=True)
            qn = q / np.linalg.norm(q, axis=1, keepdims=True)
            truth = np.argpartition(-(qn @ xn.T), 10, axis=1)[:, :10]
        elif metric == "ip":
            truth = np.argpartition(-(q @ x.T), 10, axis=1)[:, :10]
        else:
            d2 = np.sum(q**2, axis=1, keepdims=True) + np.sum(x**2, axis=1) - 2.0 * (q @ x.T)
            truth = np.argpartition(d2, 10, axis=1)[:, :10]
        recall = float(
            np.mean([len(set(ids[i].tolist()) & set(truth[i].tolist())) / 10.0 for i in range(50)])
        )
        assert recall >= 0.90, f"{metric} recall@10 too low: {recall:.3f}"

    idx = vindex.Index(64, "cos")
    idx.build(x)
    idx.adapt_queries(rng.standard_normal((200, 64), dtype=np.float32))
    ids_t, _, _ = idx.search(q, k=10, target=0.95)
    assert ids_t.shape == (50, 10)
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    qn = q / np.linalg.norm(q, axis=1, keepdims=True)
    truth_cos = np.argpartition(-(qn @ xn.T), 10, axis=1)[:, :10]
    recall_t = float(
        np.mean([len(set(ids_t[i].tolist()) & set(truth_cos[i].tolist())) / 10.0 for i in range(50)])
    )
    assert recall_t >= 0.90, f"adapted target=0.95 recall@10 too low: {recall_t:.3f}"
    assert isinstance(idx.diagnostics(), list)

    # Fortran-contiguous input must give identical results to C-contiguous input
    ids_f, _, _ = idx.search(np.asfortranarray(q[:10]), k=10, target=0.95)
    assert np.array_equal(ids_f, ids_t[:10]), "Fortran-order query batch diverged from C-order!"

    with tempfile.TemporaryDirectory() as d:
        idx.save(d)
        loaded = vindex.Index.load(d, vectors="ssd")
        ids_s, _, _ = loaded.search(q[:5], k=10, target=0.95)
        assert np.array_equal(ids_s, ids_t[:5]), "SSD reload results diverged from RAM index!"

    print(f"verified abi3 wheel vindex {vindex.__version__} on Python {sys.version_info.major}.{sys.version_info.minor}")


if __name__ == "__main__":
    main()
