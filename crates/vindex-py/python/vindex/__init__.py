"""vindex: fast embedded vector search with quantized SIMD traversal, OOD/MIPS query links, and recall-targeted search."""

from ._vindex import MAX_CALIBRATED_K, Index, __version__, simd_backend

__all__ = ["Index", "MAX_CALIBRATED_K", "__version__", "simd_backend"]

# Research/validation helpers are exported only when compiled with `--features research`.
for _name in ("debug_distances", "debug_codes", "debug_search_graph"):
    if hasattr(_vindex := __import__(f"{__name__}._vindex", fromlist=[_name]), _name):
        globals()[_name] = getattr(_vindex, _name)
        __all__.append(_name)
del _name
