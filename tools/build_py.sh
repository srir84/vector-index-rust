#!/bin/sh
# Build the Python package (release) into ${VIRTUAL_ENV:-.venv}, then check that it loads.
# Extra arguments (e.g. --features research) are forwarded to maturin develop.
set -eu
cd "$(dirname "$0")/.."
venv="${VIRTUAL_ENV:-$PWD/.venv}"
case "$venv" in
    /*) ;;
    *) venv="$PWD/$venv" ;;
esac
if [ ! -x "$venv/bin/python" ] || [ ! -x "$venv/bin/maturin" ]; then
    printf 'error: %s needs python and maturin.\n' "$venv" >&2
    printf 'Run: uv venv .venv && uv pip install --python .venv numpy maturin\n' >&2
    exit 1
fi
printf 'Building vindex-rs into %s...\n' "$venv"
out=$(cd crates/vindex-py && VIRTUAL_ENV="$venv" "$venv/bin/maturin" develop --release -q "$@" 2>&1) || {
    printf '%s\n' "$out" >&2
    exit 1
}
# Remove stale interpreter-specific .so files only after the new abi3 extension succeeds.
if [ -f crates/vindex-py/python/vindex/_vindex.abi3.so ]; then
    rm -f crates/vindex-py/python/vindex/_vindex.cpython-*.so
fi
printf '%s\n' "$out" | grep -v "^🛠\|^📦\|^✏️" || true
"$venv/bin/python" -I -c "import vindex; print('vindex', vindex.__version__, 'built and loads')"
