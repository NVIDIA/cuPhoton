#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
set -euo pipefail
cd "$(dirname "$0")"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O3 -std=c++17 -shared --cudart shared \
    -DCUPHOTON_XPOIS_GATHER_TILE_ROWS="${XPOIS_GATHER_TILE_ROWS:-16384}" \
    -gencode arch=compute_100,code=sm_100 -gencode arch=compute_103,code=sm_103 \
    -Xcompiler=-fPIC paper_projection.cu -lcublasLt -lcublas -ldl -o paper_projection.so
