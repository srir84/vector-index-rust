#!/bin/sh
# Build the Python package (release) into .venv, then check that it loads.
# Extra arguments (e.g. --features research) are forwarded to maturin develop.
set -eu
cd "$(dirname "$0")/.."
out=$(cd crates/vindex-py && VIRTUAL_ENV="$PWD/../../.venv" ../../.venv/bin/maturin develop --release -q "$@" 2>&1) || {
    printf '%s\n' "$out" >&2
    exit 1
}
# Remove stale interpreter-specific .so files only after the new abi3 extension succeeds.
if [ -f crates/vindex-py/python/vindex/_vindex.abi3.so ]; then
    rm -f crates/vindex-py/python/vindex/_vindex.cpython-*.so
fi
printf '%s\n' "$out" | grep -v "^🛠\|^📦\|^✏️" || true
.venv/bin/python -I -c "import vindex; print('vindex', vindex.__version__, 'built and loads')"
