#!/usr/bin/env bash
# Build in the feature worktree. The first argument is a new private prefix.
set -eo pipefail
src=$(cd "$(dirname "$0")/../.." && pwd)
base=${INFINI_ROOT:?Activate the head-128 baseline first}
prefix=$(realpath -m "${1:?Specify a new output prefix}")
headers=${2:-$base/include}
case ${3:-} in
    "") adaln=n ;;
    --with-adaln) adaln=y ;;
    *) echo "Third argument must be --with-adaln or omitted" >&2; exit 2 ;;
esac
case ${4:-} in
    "") qwen=n ;;
    --with-qwen-pv) qwen=y ;;
    *) echo "Fourth argument must be --with-qwen-pv or omitted" >&2; exit 2 ;;
esac
tools="$src/remote-install/h3-ninetoothed"
test -f "$headers/infinicore/tensor.hpp"
test -f "$base/lib/libh3_ninetoothed.so"
mkdir "$prefix"
mkdir "$prefix/include" "$prefix/lib"
for header in "$headers"/*; do
    case "$(basename "$header")" in h3_nt_gated_residual.h|h3_nt_adaln.h) continue ;; esac
    ln -s "$(realpath "$header")" "$prefix/include/$(basename "$header")"
done
for lib in "$base"/lib/*; do
    case "$(basename "$lib")" in _infinilm*|libh3_nt_gated.so|libh3_nt_adaln.so|libh3_qwen_pv.so) continue ;; esac
    ln -s "$(realpath "$lib")" "$prefix/lib/"
done
export INFINI_ROOT="$prefix"
export LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
export TRITON_CACHE_DIR="$prefix/triton-cache"
python "$src/remote-install/h3-ninetoothed/build-gated-residual.py" --output "$prefix/build"
install -m644 "$src/remote-install/h3-ninetoothed/h3_nt_gated_residual.h" "$prefix/include/"
install -m755 "$prefix/build/libh3_nt_gated.so" "$prefix/lib/"
if [[ $adaln == y ]]; then
    python "$tools/build-gated-residual.py" --operator adaln --output "$prefix/build-adaln"
    install -m644 "$tools/h3_nt_adaln.h" "$prefix/include/"
    install -m755 "$prefix/build-adaln/libh3_nt_adaln.so" "$prefix/lib/"
fi
# 决赛组合只需链接一次 InfiniLM。未选中的算子显式关闭，避免继承上次 xmake 配置。
if [[ $qwen == y ]]; then
    python "$tools/build-qwen-pv.py" --source "$src" --output "$prefix/pv-build"
    install -m755 "$prefix/pv-build/libh3_qwen_pv.so" "$prefix/lib/"
fi
cd "$src/InfiniLM"
xmake f --h3-nt-qwen-pv="$qwen" --h3-nt-gated-residual=y --h3-nt-adaln="$adaln" -m release -y
xmake build -j "${H3_BUILD_JOBS:-12}" _infinilm
xmake install -o "$prefix" _infinilm
