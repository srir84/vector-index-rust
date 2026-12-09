from os import PathLike
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

__version__: str

_Metric = Literal["cos", "cosine", "angular", "ip", "dot", "inner_product", "l2", "euclidean"]
_StorageMode = Literal["ram", "ssd"]

class Index:
    """Self-tuning embedded vector search index safe to share across Python threads.

    Searches execute concurrently under a shared read lock; mutations (`build`, `add`,
    `delete`, `update`, `adapt_queries`, `save`) acquire an exclusive write lock.
    """

    def __init__(
        self,
        dim: int,
        metric: _Metric = "cos",
        **settings: Any,
    ) -> None: ...

    def build(
        self,
        x: NDArray[np.float32],
        ids: NDArray[np.int64] | None = None,
        train_queries: NDArray[np.float32] | None = None,
        threads: int | None = None,
        order: NDArray[np.int64] | None = None,
        *,
        train_questions: NDArray[np.float32] | None = None,
    ) -> None:
        """Build the index from `(n, dim)` float32 vectors.

        `ids` defaults to `0..n`. `train_queries` is optional: when provided (with `tune="auto"`,
        the default), the index self-tunes graph degree, slack, quantization width, rerank depth,
        and per-query search effort automatically. When omitted, the index builds immediately for
        Day-0 search and can be adapted later with `adapt_queries()`.
        """
        ...

    def search(
        self,
        q: NDArray[np.float32],
        k: int = 10,
        list_size: int | None = None,
        target: float | None = None,
        threads: int = 1,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.uint64]] | tuple[NDArray[np.int64], NDArray[np.float32], int]:
        """Search for the `k` nearest items.

        Accepts a 2D `(nq, dim)` batch (returning `(nq, k)` ids, `(nq, k)` dists, `(nq,)` checks)
        or a 1D `(dim,)` single query (returning `(k,)` ids, `(k,)` dists, and scalar `int` checks).
        When both `list_size` and `target` are `None`, uses `target=0.95` if calibrated, else `list_size=max(100, k)`.
        """
        ...

    def adapt_queries(
        self,
        queries: NDArray[np.float32],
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
    ) -> "Index":
        """Load a saved index folder. `vectors="ram"` (default) supports search + mutation; `vectors="ssd"` maps full vectors read-only."""
        ...

    def add(self, id: int, x: NDArray[np.float32]) -> None: ...
    def delete(self, id: int) -> None: ...
    def update(self, id: int, x: NDArray[np.float32]) -> None: ...
    def learn_effort(
        self,
        train_queries: NDArray[np.float32] | None = None,
        *,
        train_questions: NDArray[np.float32] | None = None,
    ) -> None: ...
    def effort_table(self, target: float) -> tuple[list[int], list[float]]: ...
    def build_progress(self) -> dict[str, Any]: ...
    def memory(self) -> dict[str, int]: ...
    def stats(self) -> dict[str, Any]: ...
    def usage(self) -> dict[str, Any]: ...
    def audit(self, threads: int | None = None) -> dict[str, Any]: ...
    def relearn_effort(self, threads: int | None = None) -> int | None: ...
    def tuning(self) -> dict[str, Any] | None: ...
    def diagnostics(self) -> list[dict[str, Any]]: ...
    def suggest(self, threads: int | None = None) -> list[dict[str, Any]]: ...
    def checked_questions(self) -> NDArray[np.float32]: ...
    def reset_usage(self) -> None: ...
