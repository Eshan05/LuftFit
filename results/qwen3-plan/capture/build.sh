#!/bin/sh
set -eu

capture=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
output=${1:?Supply an output directory for the observer libraries}
mlx=$(brew --prefix mlx)
mkdir -p "$output"

clang++ -DNDEBUG -std=c++20 -O2 -dynamiclib -I"$mlx/include" -L"$mlx/lib" -lmlx \
    "$capture/trace-allocator.cpp" -o "$output/trace-allocator.dylib"
clang -O2 -fno-objc-arc -fblocks -dynamiclib -framework Foundation -framework Metal -framework QuartzCore \
    "$capture/trace-bindings.m" -o "$output/trace-bindings.dylib"
