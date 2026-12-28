// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace cuphoton::xfit {

inline unsigned int grid_blocks(std::size_t items, int block_size) {
    if (block_size <= 0) {
        throw std::invalid_argument("xFit native block_size must be positive");
    }
    if (items == 0) {
        return 0;
    }
    const std::size_t stride = std::size_t(block_size);
    const std::size_t blocks = (items - 1) / stride + 1;
    if (blocks > std::size_t(std::numeric_limits<int>::max())) {
        throw std::overflow_error("xFit native grid exceeds CUDA X-grid limit");
    }
    return static_cast<unsigned int>(blocks);
}

inline std::size_t align_up(std::size_t value, std::size_t alignment) {
    if (alignment == 0) {
        throw std::invalid_argument("xFit native alignment must be positive");
    }
    const std::size_t remainder = value % alignment;
    if (remainder == 0) {
        return value;
    }
    const std::size_t pad = alignment - remainder;
    if (value > std::numeric_limits<std::size_t>::max() - pad) {
        throw std::overflow_error("xFit native aligned allocation overflow");
    }
    return value + pad;
}

}  // namespace cuphoton::xfit
