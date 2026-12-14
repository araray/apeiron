#!/usr/bin/env bash
# Build the apeiron_native nanobind extension in place (into
# bindings/python/apeiron_native/), linking against a prebuilt
# libapeiron.so from a sibling build tree.
#
# Usage:
#   ./build_native.sh                       # default: .venv-nb, else python3
#   ./build_native.sh /path/to/python        # explicit interpreter ($1)
#   PYTHON=/path/to/python ./build_native.sh # explicit interpreter (env)
#   JOBS=6 ./build_native.sh                 # cap parallel compile jobs
#
# The interpreter must have nanobind installed (pip install nanobind numpy
# pytest). The engine must be built first: cmake -B build && cmake --build
# build -j  (or pass -DAPEIRON_LIBRARY=... to cmake below).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PY="${PYTHON:-}"
if [[ -z "$PY" && $# -ge 1 ]]; then
    PY="$1"
fi
if [[ -z "$PY" ]]; then
    if [[ -x "$here/.venv-nb/bin/python" ]]; then
        PY="$here/.venv-nb/bin/python"
    else
        PY="$(command -v python3)"
    fi
fi

"$PY" -c 'import nanobind' 2>/dev/null || {
    echo "error: nanobind is not installed in $PY" >&2
    echo "       fix with: $PY -m pip install nanobind numpy pytest" >&2
    exit 1
}

cmake -S "$here" -B "$here/build-ext" \
    -DPython_EXECUTABLE="$PY" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$here/build-ext" -j "${JOBS:-$(nproc)}"

echo "built:"
ls "$here"/apeiron_native/_native.*.so
