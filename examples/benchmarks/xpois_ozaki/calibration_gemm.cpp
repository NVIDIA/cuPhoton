// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

enum class CalibrationMode { Native, Dynamic, Fixed55 };

extern "C" int calibration_create(int mode, cublasHandle_t* result) {
    if (!result || mode < 0 || mode > 2) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    cublasHandle_t h = nullptr;
    auto status = cublasCreate(&h);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return status;
    }
    if (mode != int(CalibrationMode::Native)) {
        status = cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
        if (status == CUBLAS_STATUS_SUCCESS) {
            status = cublasSetFixedPointEmulationMantissaControl(
                h,
                mode == int(CalibrationMode::Dynamic)
                    ? CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC
                    : CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
        }
        if (status == CUBLAS_STATUS_SUCCESS
            && mode == int(CalibrationMode::Fixed55)) {
            status = cublasSetFixedPointEmulationMaxMantissaBitCount(h, 55);
        }
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        return status;
    }
    *result = h;
    return CUBLAS_STATUS_SUCCESS;
}

extern "C" int calibration_destroy(cublasHandle_t h) {
    return cublasDestroy(h);
}

extern "C" int calibration_product(
    cublasHandle_t h,
    bool emulate,
    int m,
    int n,
    int k,
    const double* weights,
    const double* windows,
    double* out,
    cudaStream_t stream) {
    auto status = cublasSetStream(h, stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return status;
    }
    // C-contiguous (m,k) and (n,k) buffers are column-major (k,m) and
    // (k,n). The m-by-n output is C-contiguous (n,m) in Python.
    const double one = 1.0, zero = 0.0;
    return cublasGemmEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        m,
        n,
        k,
        &one,
        weights,
        CUDA_R_64F,
        k,
        windows,
        CUDA_R_64F,
        k,
        &zero,
        out,
        CUDA_R_64F,
        m,
        emulate ? CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT : CUBLAS_COMPUTE_64F,
        CUBLAS_GEMM_DEFAULT);
}
