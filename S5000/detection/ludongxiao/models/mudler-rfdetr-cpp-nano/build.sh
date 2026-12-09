#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

device=${1:-musa}
case "$device" in
    musa)
        export MUSA_PATH=/usr/local/musa
        export PATH="$MUSA_PATH/bin:$PATH"
        export LD_LIBRARY_PATH="$MUSA_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        flags=(-DGGML_MUSA=ON -DMUSA_ARCHITECTURES=31 -DCMAKE_CXX_FLAGS=-DRFDETR_USE_CUDA)
        ;;
    cpu)
        flags=(-DGGML_MUSA=OFF)
        ;;
    *)
        printf '%s\n' 'Usage: bash build.sh [musa|cpu]' >&2
        exit 2
        ;;
esac

sha256sum -c sources.sha256
cmake="$PWD/sources/cmake/cmake/data/bin/cmake"
if [[ ! -x "$cmake" ]]; then
    python3 -m zipfile -e sources/cmake-linux.zip sources/cmake
    chmod +x "$cmake"
fi

source="$PWD/sources/rf-detr.cpp"
if [[ ! -f "$source/third_party/ggml/CMakeLists.txt" ]]; then
    mkdir -p "$source/third_party/ggml"
    tar -xzf sources/rfdetr-upstream.tar.gz -C "$source"
    tar -xzf sources/ggml-upstream.tar.gz -C "$source/third_party/ggml"
    git init -q "$source/third_party/ggml"
    sed -i 's/\r$//' "$source/scripts/apply_ggml_patches.sh"
fi

runner='include("${CMAKE_CURRENT_LIST_DIR}/../../runner.cmake")'
if ! grep -Fxq "$runner" "$source/CMakeLists.txt"; then
    printf '\n%s\n' "$runner" >> "$source/CMakeLists.txt"
fi
"$cmake" -S "$source" -B "build-$device" -G Ninja "${flags[@]}"
"$cmake" --build "build-$device" --target rfdetr-coco --parallel "${RFDETR_BUILD_JOBS:-8}"
