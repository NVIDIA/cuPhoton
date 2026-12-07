#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
set -euo pipefail
if (( $# < 3 )); then
    echo "Usage: CUDA_ARCH=sm_103 $0 BUILD_DIR ODD_STAMP_SIDE WEIGHT_COUNT..." >&2
    echo "       CUDA_ARCH=sm_103 $0 BUILD_DIR --square 4096|8192" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
out=$1
side=$2
shift 2
if [[ $side == --square ]]; then
    if (( $# != 1 )) || [[ $1 != 4096 && $1 != 8192 ]]; then
        echo "A square control needs order 4096 or 8192" >&2
        exit 2
    fi
    k=$1
else
    if [[ ! $side =~ ^[1-9][0-9]?$ ]] || (( side > 63 || side % 2 == 0 )); then
        echo "Stamp side must be odd, in [1, 63]" >&2
        exit 2
    fi
    for count; do
        if [[ ! $count =~ ^[1-9][0-9]{0,3}$ ]] || (( count > 1024 )); then
            echo "Weight counts must be in [1, 1024]" >&2
            exit 2
        fi
    done
    k=$((side * side))
fi
case "${CUDA_ARCH:-sm_100}" in
    sm_100|sm_103|sm_120) ;;
    *) echo "CUDA_ARCH must be sm_100, sm_103 or sm_120" >&2; exit 2 ;;
esac
cuda=${CUDA_HOME:-/usr/local/cuda}
py=${PYTHON:-python}
mkdir -p "$out/$k"
out=$(cd "$out" && pwd)
"$py" "$src/generate_scheme.py" --k "$k" --header "$out/$k/calibration_scheme.h" \
    --certificate "$out/$k/certificate.json"
"$py" "$src/verify_scheme.py" --k "$k" --header "$out/$k/calibration_scheme.h" \
    --output "$out/$k/verification.json"
"$cuda/bin/nvcc" -O3 -std=c++17 -shared --cudart shared -Xcompiler=-fPIC \
    "$src/calibration_gemm.cpp" -lcublas -o "$out/calibration_gemm.so"
for count; do
    # Bind the certified tables locally, including across multiple libraries
    # loaded by the same benchmark process at different contraction lengths.
    "$cuda/bin/nvcc" -O3 -std=c++17 -shared --cudart shared \
        -arch="${CUDA_ARCH:-sm_100}" -Xcompiler=-fPIC,-fno-gnu-unique -Xlinker=-Bsymbolic \
        -DCUPHOTON_CALIBRATION_K="$k" -DCUPHOTON_CALIBRATION_WEIGHTS="$count" \
        -I"$out/$k" "$src/paper_projection.cu" -lcublasLt \
        -o "$out/$k/paper-$count.so"
done
