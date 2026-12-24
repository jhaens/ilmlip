#!/usr/bin/env bash
# Build the engine for the browser: bash docs/wasm/build.sh [path/to/emsdk]
# Needs Emscripten (https://emscripten.org/docs/getting_started/downloads.html); tested with 7.0.4.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${OUT:-$root/docs/assets/playground/engine}
emsdk=${1:-${EMSDK:-}}
if ! command -v em++ >/dev/null; then
  [ -n "$emsdk" ] || { echo "em++ not on PATH: pass the emsdk folder or set EMSDK" >&2; exit 1; }
  set +u
  EMSDK_QUIET=1 source "$emsdk/emsdk_env.sh"
  set -u
fi
mkdir -p "$out"
exports=$(printf '_vv_%s_%s,' create f32 create f64 compute f32 compute f64 free f32 free f64 nfeat f32 nfeat f64 features f32 features f64 prepare f32 prepare f64 finish f32 finish f64 timers f32 timers f64 | sed 's/,$//')
common="-O3 -msimd128 -std=gnu++17 -fno-math-errno -ffp-contract=fast -fwasm-exceptions"
link="-sMODULARIZE=1 -sEXPORT_ES6=0 -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=1048576 -sFILESYSTEM=0
  -sEXPORTED_FUNCTIONS=$exports,_malloc,_free -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32,HEAPF32,HEAPF64 -sNO_EXIT_RUNTIME=1"
# plain and relaxed-SIMD (fused multiply-add) builds; the worker picks _rs where the browser supports it
pids=()
for rs in "" _rs; do
  flag=${rs:+-mrelaxed-simd}
  (
  # single thread (no OpenMP: the pragmas are ignored), WebAssembly SIMD, C++ exceptions (the engine
  # reports errors with them), the same floating-point flags as the native build
  em++ $common $flag "$root/ilmlip/csrc/cpu_engine.cpp" -o "$out/ilmlip_engine$rs.js" $link \
    -sEXPORT_NAME=createEngine -sINITIAL_MEMORY=33554432
  # threaded: OpenMP on pthreads, shared memory (the page needs cross-origin isolation), a pool of 8 workers
  # created with the module (ilmlip_engine_api.js has the same number), memory growth up to 2 GB
  em++ $common $flag -pthread -fopenmp "$root/ilmlip/csrc/cpu_engine.cpp" -o "$out/ilmlip_engine_mt$rs.js" $link \
    -sEXPORT_NAME=createEngineMt -sINITIAL_MEMORY=67108864 -sMAXIMUM_MEMORY=2gb -sPTHREAD_POOL_SIZE=8 \
    -Wno-pthreads-mem-growth
  ) &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
ls -l "$out"/ilmlip_engine*.js "$out"/ilmlip_engine*.wasm
bash "$here/build_nl.sh"
