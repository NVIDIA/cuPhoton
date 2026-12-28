// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

// Scaled row norms using the CuPy 14.1.1 CUB and singleton reduction order.
// Algorithm reference: cupy/cupy v14.1.1 cupy/_core/_cub_reduction.pyx.
// Singleton fallback reference: cupy/_core/_reduction.pyx at the same tag.
#include "native_bounds.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cuda_runtime.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

template <typename T>
struct Add {
    __device__ __forceinline__ T operator()(T a, T b) const {
        return a + b;
    }
};

template <typename T>
struct Maximum {
    __device__ __forceinline__ T operator()(T a, T b) const {
        return isnan(a) || isnan(b) ? T(NAN) : (a > b ? a : b);
    }
};

template <typename T, int block_size, bool Legacy>
__global__ void norm_rows(const T* input, T* output, int observations) {
    using Reduce = cub::BlockReduce<T, block_size>;
    __shared__ typename Reduce::TempStorage storage;
    const T* row = input + std::size_t(blockIdx.x) * observations;
    const std::size_t count = std::size_t(observations);
    T local_scale = Legacy ? T(1) : T(0);
    if constexpr (!Legacy) {
        for (std::size_t i = threadIdx.x; i < count; i += block_size) {
            local_scale = Maximum<T>()(local_scale, abs(row[i]));
        }
    }
    T reduced_scale = Reduce(storage).Reduce(local_scale, Maximum<T>());
    __shared__ T scale;
    if (threadIdx.x == 0) {
        scale = reduced_scale;
    }
    __syncthreads();
    T safe_scale = scale > T(0) ? scale : T(1);
    T aggregate = 0;
    for (std::size_t tile = 0; tile < count;
        tile += std::size_t(block_size) * 4) {
        T values[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            std::size_t index = tile + std::size_t(threadIdx.x) * 4 + j;
            T value = index < count ? row[index] / safe_scale : T(0);
            values[j] = value * value;
        }
        aggregate =
            Add<T>()(aggregate, Reduce(storage).Reduce(values, Add<T>()));
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        output[blockIdx.x] = scale * sqrt(aggregate);
    }
}

template <typename T, bool Legacy>
__global__ void norm_singleton(
    const T* input, T* output, int observations, int stride) {
    __shared__ T sums[512];
    int tid = threadIdx.x;
    int output_index = tid % stride;
    int first = output_index + tid / stride;
    const std::size_t count = std::size_t(observations);
    const std::size_t step = std::size_t(512 / stride);
    T local_scale = Legacy ? T(1) : T(0);
    if constexpr (!Legacy) {
        for (std::size_t index = std::size_t(first); index < count;
            index += step) {
            local_scale = Maximum<T>()(local_scale, abs(input[index]));
        }
    }
    sums[tid] = local_scale;
    __syncthreads();
    for (int offset = 256; offset > 0; offset /= 2) {
        if (tid < offset) {
            sums[tid] = Maximum<T>()(sums[tid], sums[tid + offset]);
        }
        __syncthreads();
    }
    T scale = sums[0];
    T safe_scale = scale > T(0) ? scale : T(1);
    __syncthreads();
    T value = 0;
    for (std::size_t index = std::size_t(first); index < count; index += step) {
        T normalized = input[index] / safe_scale;
        value += normalized * normalized;
    }
    sums[tid] = value;
    __syncthreads();
    // CuPy's singleton fallback reduces in descending offsets. CUB's
    // reduction tree changes rounding and can change LM stopping decisions;
    // use BlockReduce above only for CuPy's CUB-backed multirow path.
    for (int offset = 256; offset >= stride; offset /= 2) {
        if (tid < offset) {
            sums[tid] = sums[tid] + sums[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        output[0] = scale * sqrt(sums[0]);
    }
}

template <typename T, bool Legacy = false>
void launch(
    const T* input,
    T* output,
    int count,
    int observations,
    cudaStream_t stream) {
    // (1,m) is both C/F-contiguous. CuPy tests F order first and falls back
    // to its generic axis-one reduction for this shape.
    if (count == 1) {
        int ratio = 512 / observations;
        int stride = 1;
        while (stride <= ratio / 2) {
            stride *= 2;
        }
        norm_singleton<T, Legacy>
            <<<1, 512, 0, stream>>>(input, output, observations, stride);
        return;
    }
    const unsigned int tiles =
        cuphoton::xfit::grid_blocks(std::size_t(observations), 4);
    int blocks = 32;
    while (blocks < 512 && static_cast<unsigned int>(blocks) < tiles) {
        blocks *= 2;
    }
    switch (blocks) {
#define LAUNCH(B)                                                              \
    case B:                                                                    \
        norm_rows<T, B, Legacy>                                                \
            <<<count, B, 0, stream>>>(input, output, observations);            \
        break
        LAUNCH(32);
        LAUNCH(64);
        LAUNCH(128);
        LAUNCH(256);
        LAUNCH(512);
#undef LAUNCH
    }
}

extern "C" int xfit_library_norms(
    const void* input,
    void* output,
    int count,
    int observations,
    bool fp64,
    std::uintptr_t stream_ptr,
    bool legacy) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (legacy) {
        if (fp64) {
            launch<double, true>(
                static_cast<const double*>(input),
                static_cast<double*>(output),
                count,
                observations,
                stream);
        } else {
            launch<float, true>(
                static_cast<const float*>(input),
                static_cast<float*>(output),
                count,
                observations,
                stream);
        }
    } else if (fp64) {
        launch(
            static_cast<const double*>(input),
            static_cast<double*>(output),
            count,
            observations,
            stream);
    } else {
        launch(
            static_cast<const float*>(input),
            static_cast<float*>(output),
            count,
            observations,
            stream);
    }
    // The owning Workspace drains this stream on both success and failure.
    return cudaGetLastError();
}

template <typename Offset>
struct RowOffset {
    int observations;
    __host__ __device__ Offset operator()(int row) const {
        return Offset(row) * observations;
    }
};

template <typename T, typename Offset>
cudaError_t sum_rows(
    const void* input,
    void* output,
    int count,
    int observations,
    void* workspace,
    std::size_t& workspace_bytes,
    cudaStream_t stream) {
    auto offsets = thrust::make_transform_iterator(
        thrust::make_counting_iterator<int>(0),
        RowOffset<Offset>{observations});
    return cub::DeviceSegmentedReduce::Sum(
        workspace,
        workspace_bytes,
        static_cast<const T*>(input),
        static_cast<T*>(output),
        count,
        offsets,
        offsets + 1,
        stream);
}

// Public chi-square diagnostics use CuPy's contiguous segmented sum, unlike
// the scaled LM norms above. Matching that reduction order matters when two
// large chi-squares nearly cancel in the reported null-model improvement.
extern "C" int xfit_library_sums(
    const void* input,
    void* output,
    int count,
    int observations,
    bool fp64,
    void* workspace,
    std::size_t* workspace_bytes,
    std::uintptr_t stream_ptr) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (std::int64_t(count) * observations <= INT_MAX) {
        return fp64 ? sum_rows<double, int>(
                          input,
                          output,
                          count,
                          observations,
                          workspace,
                          *workspace_bytes,
                          stream)
                    : sum_rows<float, int>(
                          input,
                          output,
                          count,
                          observations,
                          workspace,
                          *workspace_bytes,
                          stream);
    }
    return fp64 ? sum_rows<double, std::int64_t>(
                      input,
                      output,
                      count,
                      observations,
                      workspace,
                      *workspace_bytes,
                      stream)
                : sum_rows<float, std::int64_t>(
                      input,
                      output,
                      count,
                      observations,
                      workspace,
                      *workspace_bytes,
                      stream);
}
