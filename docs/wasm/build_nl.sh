#!/usr/bin/env bash
# Build the neighbour list module: bash docs/wasm/build_nl.sh [path/to/emsdk]  (build.sh calls it)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:-$here/../assets/playground/engine}
emsdk=${1:-${EMSDK:-}}
if ! command -v em++ >/dev/null; then
  [ -n "$emsdk" ] || { echo "em++ not on PATH: pass the emsdk folder or set EMSDK" >&2; exit 1; }
  set +u
  EMSDK_QUIET=1 source "$emsdk/emsdk_env.sh"
  set -u
fi
mkdir -p "$out"
exports=$(printf '_nl_%s,' build set_cell off cj rev csh min_distance | sed 's/,$//')
em++ -O3 -msimd128 -std=gnu++17 -fno-math-errno "$here/neighbours.cpp" -o "$out/ilmlip_nl.js" \
  -sMODULARIZE=1 -sEXPORT_ES6=0 -sEXPORT_NAME=createNl -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1 \
  -sINITIAL_MEMORY=16777216 -sFILESYSTEM=0 -sEXPORTED_FUNCTIONS=$exports,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32,HEAPF64 -sNO_EXIT_RUNTIME=1
ls -l "$out"/ilmlip_nl.js "$out"/ilmlip_nl.wasm
