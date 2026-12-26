#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/fetch.py
python3 scripts/backend_revision.py
python3 scripts/cpu-hook.py
device=${DEVICE:-cpu}
case "$device" in
  cpu) flags=(-DGGML_CUDA=OFF -DGGML_HIP=OFF) ;;
  cuda) flags=(-DGGML_CUDA=ON -DGGML_HIP=OFF) ;;
  hip) python3 scripts/hip-hook.py; flags=(-DGGML_CUDA=OFF -DGGML_HIP=ON -DGGML_CUDA_FA_QUANTS=f16-f16 -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_COMPILER="$HIPCXX" -DAMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx1201}") ;;
  *) echo "unknown DEVICE: $device" >&2; exit 2 ;;
esac
root="$PWD/.deps/runtime-$device"
cmake -S .deps/llama -B ".deps/build-$device" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$root" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_INSTALL_RPATH='$ORIGIN' -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DGGML_NATIVE="${NATIVE:-ON}" -DGGML_LLAMAFILE=OFF -DGGML_CPU_REPACK=OFF \
  -DGIT_EXE:STRING=OFF -DGGML_OPENMP=ON -DGGML_CCACHE=ON "${flags[@]}"
cmake --build ".deps/build-$device" -j "${JOBS:-6}"
cmake --install ".deps/build-$device"
python3 scripts/backend_revision.py --check "$root"
scripts/runtime-id.sh "$device" >"$root/.aspec-build-id"
