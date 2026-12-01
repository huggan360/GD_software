#!/usr/bin/env bash
set -euo pipefail

# Kräver CMake, en C++-kompilator, OpenCV och HailoRT.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

cmake -S "$root" -B "$root/build" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$root/build" --parallel 2
