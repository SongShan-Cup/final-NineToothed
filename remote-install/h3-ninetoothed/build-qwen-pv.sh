#!/usr/bin/env bash
# Build the optional P x V kernel on top of an existing H3 NineToothed install.
set -euo pipefail
base=$(realpath "${INFINI_ROOT:?activate the H3 NineToothed base installation}")
prefix=$(realpath -m "${1:?specify a new installation directory}")
src=$(cd "$(dirname "$0")/../.." && pwd)
test -f "$base/lib/libh3_nt_gated.so"
test -f "$base/lib/libh3_nt_adaln.so"
mkdir "$prefix"
mkdir "$prefix/lib"
ln -s "$base/include" "$prefix/include"
for lib in "$base"/lib/*; do
    case $(basename "$lib") in _infinilm*|libh3_qwen_pv.so) continue;; esac
    ln -s "$(realpath "$lib")" "$prefix/lib/$(basename "$lib")"
done
export INFINI_ROOT="$prefix" LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
export TRITON_CACHE_DIR="$prefix/triton-cache"
python "$src/remote-install/h3-ninetoothed/build-qwen-pv.py" --source "$src" --output "$prefix/pv-build"
install -m755 "$prefix/pv-build/libh3_qwen_pv.so" "$prefix/lib/"
cd "$src/InfiniLM"
xmake f --h3-nt-qwen-pv=y --h3-nt-gated-residual=y --h3-nt-adaln=y -m release -y
xmake build -j "${H3_BUILD_JOBS:-12}" _infinilm
xmake install -o "$prefix" _infinilm
