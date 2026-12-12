"""Compare two native extensions on the same saved RAM index through the public search API."""
import argparse
import hashlib
import importlib.util
import json
import statistics
import time
from pathlib import Path

import numpy as np


TARGETS = (0.88, 0.90, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995)


def extension(path, label):
    spec = importlib.util.spec_from_file_location(label + "._vindex", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hits(ids, truth):
    assert ids.shape == truth.shape and (ids >= 0).all()
    assert all(len(set(row)) == 10 for row in ids)
    return sum(len(set(row) & set(expected)) for row, expected in zip(ids, truth))


def identical(expected, actual):
    for a, b in zip(expected, actual, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert np.array_equal(a.view(np.uint8), b.view(np.uint8)), "IDs, distance bits or checks differ"


def choose_target(idx, folder):
    tune = np.load(folder / "q_tune.npy")
    truth = np.load(folder / "truth_full_tune.npz")["ids"][:, :10]
    for target in TARGETS:
        ids = idx.search(tune, k=10, target=target, threads=16)[0]
        if hits(ids, truth) >= 0.955 * truth.size:
            return target
    raise ValueError("baseline missed the tuning recall floor")


def measure(indexes, q, truth, target, nt, args):
    def search(i):
        return indexes[i].search(q, k=10, target=target, threads=nt)

    expected, actual = search(0), search(1)
    identical(expected, actual)
    count = hits(expected[0], truth)
    times = [[], []]
    for r in range(args.pairs):
        for i in ([0, 1] if (r + args.reverse_load) % 2 == 0 else [1, 0]):
            start = time.perf_counter()
            for _ in range(args.repeat):
                search(i)
            times[i].append((time.perf_counter() - start) / args.repeat)
    sec = [statistics.median(t) for t in times]
    return dict(hits=count, denominator=truth.size, checks=float(np.mean(expected[2])),
                output_digest=hashlib.sha256(b"".join(x.tobytes() for x in expected)).hexdigest(),
                baseline_qps=len(q) / sec[0], candidate_qps=len(q) / sec[1],
                ratio=sec[0] / sec[1], seconds=times)


def benchmark(args):
    folder = args.data / args.dataset
    query = np.load(folder / f"q_{args.split}.npy")
    truth = np.load(folder / f"truth_full_{args.split}.npz")["ids"][:, :10]
    paths = [args.before, args.after]
    digest = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    if digest[0] == digest[1]:
        raise ValueError("the two binaries are identical")
    indexes = [None, None]
    for i in ([1, 0] if args.reverse_load else [0, 1]):
        indexes[i] = extension(paths[i], ["before", "after"][i]).Index.load(args.index, vectors="ram")
    target = choose_target(indexes[0], folder) if args.target is None else args.target
    result = dict(dataset=args.dataset, split=args.split, queries=len(query), target=target,
                  sha256=digest, pairs=args.pairs, repeat=args.repeat, reverse_load=args.reverse_load)
    for nt in args.threads:
        result[nt] = measure(indexes, query, truth, target, nt, args)

    if args.curve:
        # Report the fixed effort grid independently of deployment effort selection.
        # Only interpolate if two actual operating points bracket 95%.
        grid = []
        for t in TARGETS:
            a, b = [idx.search(query, k=10, target=t, threads=1) for idx in indexes]
            identical(a, b)
            grid.append((t, hits(a[0], truth)))
        result["grid_hits"] = grid
        need = 0.95 * truth.size
        result["at95"] = {}
        bracket = next(((lo, hi) for lo, hi in zip(grid, grid[1:]) if lo[1] < need <= hi[1]), None)
        if bracket is not None:
            (lo, a), (hi, b) = bracket
            weight = (need - a) / (b - a)
            for nt in args.threads:
                ends = [result[nt] if t == target else measure(indexes, query, truth, t, nt, args) for t in (lo, hi)]
                seconds = [(1 - weight) * statistics.median(ends[0]["seconds"][i])
                           + weight * statistics.median(ends[1]["seconds"][i]) for i in (0, 1)]
                result["at95"][nt] = dict(lo=lo, hi=hi, weight_high=weight, endpoints=ends,
                                           baseline_qps=len(query)/seconds[0], candidate_qps=len(query)/seconds[1],
                                           ratio=seconds[0]/seconds[1])
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["before", "after", "data", "index"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--target", type=float, help="fixed effort, default chosen on tuning queries")
    p.add_argument("--split", choices=["tune", "test"], required=True)
    p.add_argument("--threads", nargs="+", type=int, default=[1, 16])
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--reverse-load", action="store_true")
    p.add_argument("--curve", action="store_true")
    benchmark(p.parse_args())
