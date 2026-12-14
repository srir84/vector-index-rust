from collections.abc import Iterable
from os import PathLike
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

__version__: str
MAX_CALIBRATED_K: int

def simd_backend() -> str: ...

_Metric = Literal["cos", "cosine", "angular", "ip", "dot", "inner_product", "l2", "euclidean"]
_StorageMode = Literal["ram", "ssd"]
_Switch = Literal["auto", "on", "off"]
_BuildSpace = Literal["auto", "same", "flipped"]
_Tune = Literal["auto", "off"]
_Repair = Literal["occlude", "prune", "append"]
_VecArray = NDArray[np.float32] | NDArray[np.float16]

class Index:
    """Self-tuning embedded vector search index safe to share across Python threads.

    Searches and `save` execute concurrently under a shared read lock; mutations (`build`,
    `add`, `delete`, `update`, `adapt_queries`, `refresh_query_links`) acquire an exclusive write lock.
    """

    def __init__(
        self,
        dim: int,
        metric: _Metric = "cos",
        *,
        r: int = 32,
        l_build: int = 200,
        alpha: float = 1.2,
        degree_slack: float = 1.3,
        build_space: _BuildSpace = "auto",
        seed: int = 7,
        max_batch_frac: float = 0.02,
        code_bits: Literal[0, 4, 8] = 8,
        question_bits: Literal[8, 16, 32] = 16,
        rerank: int = 50,
        question_links: _Switch = "auto",
        popular_links: _Switch = "auto",
        ood_ratio: float = 1.5,
        q_topk: int = 32,
        q_links_max: int = 16,
        q_rounds: int = 2,
        learned_effort: bool = True,
        effort_questions: int = 3000,
        effort_apart: bool = True,
        n_replace: int = 8,
        repair: _Repair = "occlude",
        qlinks_refresh_every: int = 0,
        cleanup_batch: int = 1000,
        spare: float = 0.12,
        renumber: bool = True,
        track_usage: bool = True,
        audit_budget: float = 0.02,
        relearn_every: int = 500,
        tune: _Tune = "auto",
        tune_target: float = 0.95,
        max_bytes_per_item: int = 0,
    ) -> None: ...

    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

    @property
    def dim(self) -> int: ...
    @property
    def metric(self) -> Literal["cos", "ip", "l2"]: ...
    def has_learned_effort(self) -> bool: ...
    def settings(self) -> dict[str, Any]: ...

    def build(
        self,
        x: _VecArray,
        ids: NDArray[np.int64] | None = None,
        train_queries: _VecArray | None = None,
        threads: int | None = None,
        order: NDArray[np.int64] | None = None,
        *,
        train_questions: _VecArray | None = None,
        max_memory_bytes: int | None = None,
    ) -> None:
        """Build the index from `(n, dim)` `float32` (or `float16`/`bfloat16`) vectors.

        `ids` defaults to `0..n`. `train_queries` is optional: when provided (with `tune="auto"`,
        the default), the index self-tunes graph degree, slack, quantization width, rerank depth,
        and per-query search effort automatically. When omitted, the index builds immediately for
        Day-0 search and can be adapted later with `adapt_queries()`. Pass `max_memory_bytes` to
        enforce a peak RAM budget before allocating build buffers.
        """
        ...

    def cancel_build(self) -> None:
        """Request cooperative cancellation of an in-flight `build()` from another thread."""
        ...

    def search(
        self,
        q: _VecArray,
        k: int = 10,
        list_size: int | None = None,
        target: float | None = None,
        threads: int = 1,
        allow: NDArray[np.int64] | Iterable[int] | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.uint64]] | tuple[NDArray[np.int64], NDArray[np.float32], int]:
        """Search for the `k` nearest items.

        Accepts a 2D `(nq, dim)` batch (returning `(nq, k)` ids, `(nq, k)` dists, `(nq,)` checks)
        or a 1D `(dim,)` single query (returning `(k,)` ids, `(k,)` dists, and scalar `int` checks),
        in `float32`, `float16`, or `bfloat16`.
        When both `list_size` and `target` are `None`, uses `target=0.95` if calibrated and `k <= 100`, else `list_size=max(100, 2*k)`.
        Pass `allow` for constrained ID-allowlist filtering (incompatible with `target`).
        """
        ...

    def search_filtered(
        self,
        q: _VecArray,
        allow: NDArray[np.int64] | Iterable[int],
        k: int = 10,
        list_size: int | None = None,
        threads: int = 1,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.uint64], dict[str, Any]] | tuple[NDArray[np.int64], NDArray[np.float32], int, dict[str, Any]]:
        """Constrained ID-allowlist search returning `(ids, dists, checks, info)` with explicit strategy/selectivity metadata."""
        ...

    def adapt_queries(
        self,
        queries: _VecArray,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """Adapt an existing index to real query traffic without rebuilding the base graph.

        Detects OOD shift, wires query-guided and popular-node hub links when warranted, and
        calibrates the per-query learned effort table on a disjoint slice of `queries`.
        """
        ...

    def refresh_query_links(self, threads: int | None = None) -> int:
        """Refresh query-guided links from stored training queries; returns distance checks performed."""
        ...

    def save(self, path: str | PathLike[str]) -> None: ...

    @staticmethod
    def load(
        path: str | PathLike[str],
        vectors: _StorageMode | None = None,
        *,
        numbers: _StorageMode | None = None,
        max_memory_bytes: int | None = None,
    ) -> "Index":
        """Load a saved index folder. `vectors="ram"` (default) supports search + mutation; `vectors="ssd"` maps full vectors read-only."""
        ...

    def add(self, id: int, x: _VecArray) -> None: ...
    def delete(self, id: int) -> None: ...
    def update(self, id: int, x: _VecArray) -> None: ...
    def add_batch(self, ids: NDArray[np.int64], x: _VecArray, threads: int | None = None) -> None: ...
    def delete_batch(self, ids: NDArray[np.int64]) -> None: ...
    def upsert_batch(self, ids: NDArray[np.int64], x: _VecArray, threads: int | None = None) -> None: ...
    def compact(self, threads: int | None = None) -> dict[str, Any]: ...
    def learn_effort(
        self,
        train_queries: _VecArray | None = None,
        *,
        train_questions: _VecArray | None = None,
        threads: int | None = None,
    ) -> None: ...
    def effort_table(self, target: float, k: int = 10) -> tuple[list[int], list[float]]: ...
    def build_progress(self) -> dict[str, Any]: ...
    def memory(self) -> dict[str, int]: ...
    def stats(self) -> dict[str, Any]: ...
    def usage(self) -> dict[str, Any]: ...
    def audit(self, threads: int | None = None) -> dict[str, Any]: ...
    def relearn_effort(self, threads: int | None = None) -> int | None: ...
    def tuning(self) -> dict[str, Any] | None: ...
    def diagnostics(self) -> list[dict[str, Any]]: ...
    def suggest(self, threads: int | None = None) -> list[dict[str, Any]]: ...
    def checked_queries(self) -> NDArray[np.float32]: ...
    def checked_questions(self) -> NDArray[np.float32]: ...
    def reset_usage(self) -> None: ...
