#!/bin/sh
# Build the Python package (release) into .venv, then check that it loads.
set -eu
cd "$(dirname "$0")/.."
rm -f crates/vindex-py/python/vindex/_vindex*.so crates/vindex-py/python/vindex/_vindex*.pyd
out=$(cd crates/vindex-py && VIRTUAL_ENV="$PWD/../../.venv" ../../.venv/bin/maturin develop --release -q 2>&1) || {
    printf '%s\n' "$out" >&2
    exit 1
}
printf '%s\n' "$out" | grep -v "^🛠\|^📦\|^✏️" || true
.venv/bin/python -I -c "import vindex; print('vindex', vindex.__version__, 'built and loads')"
