/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#ifdef __CUDACC__
#define CUPHOTON_IMAGING_HD __host__ __device__
#else
#define CUPHOTON_IMAGING_HD
#endif

namespace cuphoton::imaging {

constexpr std::int64_t kMaxExactDoubleIndex = 1LL << 53;

inline bool is_supported_dtype(char kind, int itemsize) {
    switch (kind) {
    case 'b':
        return itemsize == 1;
    case 'f':
        return itemsize == 2 || itemsize == 4 || itemsize == 8;
    case 'i':
    case 'u':
        return itemsize == 1 || itemsize == 2 || itemsize == 4 || itemsize == 8;
    default:
        return false;
    }
}

inline bool is_supported_typestr(const char* dtype, char& kind, int& itemsize) {
    if (!dtype || std::strlen(dtype) != 3) {
        return false;
    }
    if (dtype[2] < '0' || dtype[2] > '9') {
        return false;
    }
    const int parsed_size = dtype[2] - '0';
    const char endian = dtype[0];
    if (parsed_size == 1) {
        if (endian != '|' && endian != '<' && endian != '=') {
            return false;
        }
    } else if (endian != '<' && endian != '=') {
        return false;
    }
    if (!is_supported_dtype(dtype[1], parsed_size)) {
        return false;
    }
    kind = dtype[1];
    itemsize = parsed_size;
    return true;
}

inline unsigned int grid_blocks_1d(
    std::int64_t count, unsigned int block_size) {
    if (count <= 0 || block_size == 0) {
        throw std::invalid_argument("invalid CUDA kernel launch dimensions");
    }
    const auto step = static_cast<std::int64_t>(block_size);
    const std::int64_t blocks = (count - 1) / step + 1;
    if (blocks > INT_MAX) {
        throw std::invalid_argument("CUDA kernel launch exceeds grid bounds");
    }
    return static_cast<unsigned int>(blocks);
}

CUPHOTON_IMAGING_HD inline std::size_t stamp_box_offset(std::int64_t box) {
    return static_cast<std::size_t>(box) * 4;
}

CUPHOTON_IMAGING_HD inline std::int64_t stamp_tile_pixels(
    const std::int64_t* bounds, std::int64_t& span) {
    const std::int64_t height = bounds[1] - bounds[0];
    span = bounds[3] - bounds[2];
    return height * span;
}

CUPHOTON_IMAGING_HD inline std::int64_t stamp_pixel_index(
    const std::int64_t* bounds,
    std::int64_t span,
    std::int64_t width,
    std::int64_t pixel) {
    return (bounds[0] + pixel / span) * width + bounds[2] + pixel % span;
}

CUPHOTON_IMAGING_HD inline bool floor_in_support(
    double coord,
    std::int64_t limit,
    int start,
    int window,
    std::int64_t& base) {
    using std::floor;
    using std::isfinite;
    if (limit <= 0 || limit > kMaxExactDoubleIndex || !isfinite(coord)) {
        return false;
    }
    const double floored = floor(coord);
    const double min_base = static_cast<double>(-(start + window - 1));
    const double max_base = static_cast<double>(limit - 1 - start);
    if (floored < min_base || floored > max_base) {
        return false;
    }
    base = static_cast<std::int64_t>(floored);
    return true;
}

CUPHOTON_IMAGING_HD inline std::int64_t clamp_round(
    double coord, std::int64_t limit) {
    using std::isfinite;
    using std::llround;
    if (limit <= 0 || !isfinite(coord) || coord <= 0.0) {
        return 0;
    }
    if (limit > kMaxExactDoubleIndex) {
        return limit - 1;
    }
    if (coord >= static_cast<double>(limit - 1)) {
        return limit - 1;
    }
    const std::int64_t rounded = llround(coord);
    return rounded < 0 ? 0 : (rounded >= limit ? limit - 1 : rounded);
}

}  // namespace cuphoton::imaging

#undef CUPHOTON_IMAGING_HD
