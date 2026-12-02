// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
// Experimental implementation of Mazumder et al., arXiv:2609.37693v1.
// The solver interposer uses its published 9-by-225 shapes. The calibration
// benchmark builds only the standalone contraction for a specified weight bank.
#ifdef CUPHOTON_CALIBRATION_K
#include <calibration_scheme.h>
#else
#include "scheme_tables.h"
#endif
#include <cuda_runtime.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <nvtx3/nvToolsExt.h>
#include <dlfcn.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

namespace {
using u64 = unsigned long long;
using u128 = unsigned __int128;
#ifdef CUPHOTON_CALIBRATION_K
constexpr int kActual = CUPHOTON_CALIBRATION_K;
constexpr int mActual = CUPHOTON_CALIBRATION_WEIGHTS;
constexpr int kPadded = (kActual + 127) / 128 * 128;
constexpr int mPadded = (mActual + 15) / 16 * 16;
static_assert(kActual > 0 && kActual <= 8192 && mActual > 0 && mActual <= 8192);
#else
constexpr int kActual = 225, kPadded = 256, mActual = 9, mPadded = 16;
#endif
#define CHECK_API(call)                                                        \
    do {                                                                       \
        const auto status_ = (call);                                           \
        if (status_ != 0) {                                                    \
            std::fprintf(                                                      \
                stderr,                                                        \
                "XPOIS paper scheme: %s failed with %d at line %d\n",          \
                #call,                                                         \
                int(status_),                                                  \
                __LINE__);                                                     \
            std::abort();                                                      \
        }                                                                      \
    } while (false)

struct Channel {
    int m, planes, weights[8];
    int left, right, inverse, radix64;
    u64 reciprocal, prefixLo, prefixHi;
};

struct Encoding {
    int m, planes, first, left, right;
    u64 reciprocal;
};

struct Config {
    std::vector<Encoding> encodings;
    int totalPlanes = 0;
    std::vector<Channel> channels;
    std::vector<unsigned char> lut;
    int maxPlanes = 0;
    u128 product = 1;
};

int modularInverse(int value, int modulus) {
    for (int i = 1; i < modulus; ++i) {
        if ((static_cast<long long>(i) * value) % modulus == 1) {
            return i;
        }
    }
    std::abort();
}

Config makeConfig(bool fp4) {
    Config cfg;
    auto scheme = xpois::get_scheme(fp4);
    for (int i = 0; i < scheme.count; ++i) {
        const auto& src = scheme.mods[i];
        Channel ch{};
        ch.m = src.m;
        ch.planes = src.planes;
        if (ch.planes < 1 || ch.planes > 8 || ch.m < 2 || ch.m > 32767) {
            std::abort();
        }
        std::copy_n(src.weights, ch.planes, ch.weights);
        ch.prefixLo = u64(cfg.product);
        ch.prefixHi = u64(cfg.product >> 64);
        ch.inverse = modularInverse(int(cfg.product % ch.m), ch.m);
        ch.radix64 = int((u128(1) << 64) % ch.m);
        ch.reciprocal = u64((u128(1) << 64) / ch.m);
        auto append = [&](const int* digits) {
            int start = int(cfg.lut.size());
            for (int n = 0; n < ch.m * ch.planes; ++n) {
                int v = digits[n];
                if (fp4) {
                    __nv_fp4_e2m1 encoded(0.5f * v);
                    if (float(encoded) * 2.0f != v) {
                        std::abort();
                    }
                    cfg.lut.push_back(encoded.__x);
                } else {
                    __nv_fp8_e4m3 encoded{float(v)};
                    if (float(encoded) != v) {
                        std::abort();
                    }
                    cfg.lut.push_back(encoded.__x);
                }
            }
            return start;
        };
        ch.left = append(src.digits);
        ch.right = src.right_digits ? append(src.right_digits) : ch.left;
        cfg.encodings.push_back(
            {ch.m,
                ch.planes,
                cfg.totalPlanes,
                ch.left,
                ch.right,
                ch.reciprocal});
        cfg.totalPlanes += ch.planes;
        cfg.channels.push_back(ch);
        cfg.maxPlanes = std::max(cfg.maxPlanes, ch.planes);
        if (cfg.product > ((u128(1) << 127) - 1) / ch.m) {
            std::abort();
        }
        cfg.product *= ch.m;
    }
    if (cfg.product <= (u128(kActual) << 107)) {
        std::abort();
    }
    return cfg;
}

// Each warp owns one row of A or one column of B. CUDA scalbn acts on the
// original exponent directly even when a scale itself would overflow FP64.
__global__ void quantize(
    const double* a,
    const double* b,
    int n,
    int nPadded,
    long long* quantized,
    int* exponents) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    if (row >= mPadded + nPadded) {
        return;
    }
    int lane = threadIdx.x % warpSize;
    bool left = row < mPadded;
    int local = left ? row : row - mPadded;
    bool valid = local < (left ? mActual : n);
    const auto* data = left ? a : b;
    double maximum = 0;
    if (valid) {
        for (int k = lane; k < kActual; k += warpSize) {
            maximum = fmax(
                maximum, fabs(data[static_cast<size_t>(local) * kActual + k]));
        }
    }
    for (int s = warpSize / 2; s; s /= 2) {
        maximum = fmax(maximum, __shfl_xor_sync(0xffffffff, maximum, s));
    }
    int scale = maximum == 0 ? 0 : 52 - ilogb(maximum);
    if (lane == 0) {
        exponents[row] = scale;
    }
    for (int k = lane; k < kPadded; k += warpSize) {
        long long value = 0;
        if (valid && k < kActual) {
            value = __double2ll_rz(
                scalbn(data[static_cast<size_t>(local) * kActual + k], scale));
        }
        quantized[static_cast<size_t>(row) * kPadded + k] = value;
    }
}

__device__ unsigned reduce64(u64 x, Channel ch) {
    u64 rem = x - __umul64hi(x, ch.reciprocal) * unsigned(ch.m);
    return unsigned(rem >= unsigned(ch.m) ? rem - ch.m : rem);
}

__device__ unsigned signedResidue(long long x, Channel ch) {
    // Quantization bounds |x| < 2^53, so negation is representable.
    unsigned rem = reduce64(u64(x < 0 ? -x : x), ch);
    return x < 0 && rem ? unsigned(ch.m) - rem : rem;
}

template <bool fp4>
__global__ void pack(
    const long long* q,
    int rowCount,
    const unsigned char* lut,
    Channel ch,
    unsigned char* packed) {
    constexpr int width = fp4 ? kPadded / 2 : kPadded;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int planeSize = rowCount * width;
    if (i >= planeSize) {
        return;
    }
    int row = i / width;
    auto* table = lut + (row < mPadded ? ch.left : ch.right);
    unsigned r0 = signedResidue(q[fp4 ? i * 2 : i], ch);
    const unsigned char* first = table + r0 * ch.planes;
    const unsigned char* second = nullptr;
    if constexpr (fp4) {
        second = table + signedResidue(q[2 * i + 1], ch) * ch.planes;
    }
    for (int j = 0; j < ch.planes; ++j) {
        unsigned char byte = first[j];
        if constexpr (fp4) {
            byte |= second[j] << 4;
        }
        packed[static_cast<size_t>(j) * planeSize + i] = byte;
    }
}

// Convert an unsigned integer times a power of two in one rounding,
// including at the binary64 subnormal boundary.
__device__ double roundedScaled(u128 magnitude, bool negative, int shift) {
    if (!magnitude) {
        return 0.0;
    }
    u64 hi = u64(magnitude >> 64);
    int bits = hi ? 128 - __clzll(hi) : 64 - __clzll(u64(magnitude));
    int drop = max(bits - 53, -1074 - shift);
    u64 retained;
    if (drop >= 128) {
        return negative ? -0.0 : 0.0;  // magnitude < 2^127
    }
    if (drop <= 0) {
        retained = u64(magnitude);
        drop = 0;
    } else {
        retained = u64(magnitude >> drop);
        u128 half = u128(1) << (drop - 1);
        u128 rem = magnitude & (half + half - 1);
        retained += rem > half || (rem == half && (retained & 1));
    }
    double val = scalbn(double(retained), shift + drop);
    return negative ? -val : val;
}

// Apply each weight after reduction. Incorporate the resulting residue into
// the unique mixed-radix integer x in [0, product of moduli seen so far).
template <bool fp4>
__global__ void reconstructChannel(
    const float* dots,
    int n,
    int nPadded,
    Channel ch,
    u128* crt,
    const int* scales,
    double* output,
    bool first,
    bool last,
    u64 productLo,
    u64 productHi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * mActual) {
        return;
    }
    int col = i / mActual, row = i % mActual;
    int weighted = 0;
    for (int j = 0; j < ch.planes; ++j) {
        float dot =
            dots[(static_cast<size_t>(j) * nPadded + col) * mPadded + row];
        int integer = __float2int_rn(fp4 ? 4.0f * dot : dot);
        // int64 avoids overflow over the complete supported modulus range.
        int term = int(
            (static_cast<long long>(integer % ch.m) * ch.weights[j]) % ch.m);
        weighted += term;
    }
    u128 x = first ? 0 : crt[i];
    unsigned hiRem = reduce64(u64(x >> 64), ch), loRem = reduce64(u64(x), ch);
    int oldResidue = reduce64(static_cast<u64>(hiRem) * ch.radix64 + loRem, ch);
    int delta = (weighted - oldResidue) % ch.m;
    if (delta < 0) {
        delta += ch.m;
    }
    int digit = reduce64(static_cast<u64>(delta) * ch.inverse, ch);
    x += ((u128(ch.prefixHi) << 64) | ch.prefixLo) * unsigned(digit);
    if (!last) {
        crt[i] = x;
        return;
    }
    u128 product = (u128(productHi) << 64) | productLo;
    bool negative = x > (product >> 1);
    output[i] = roundedScaled(
        negative ? product - x : x,
        negative,
        -scales[row] - scales[mPadded + col]);
}

struct LtPlan {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t a, b, d;
    cublasLtMatmulAlgo_t algo;
};

struct LtContext {
    cublasLtHandle_t handle;
    std::map<std::pair<bool, int>, LtPlan> plans;
    LtContext() {
        CHECK_API(cublasLtCreate(&handle));
    }
    LtPlan& get(bool fp4, int n, const void* unity) {
        auto key = std::make_pair(fp4, n);
        auto it = plans.find(key);
        if (it != plans.end()) {
            return it->second;
        }
        LtPlan p{};
        CHECK_API(
            cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        auto transpose = CUBLAS_OP_T;
        CHECK_API(cublasLtMatmulDescSetAttribute(
            p.desc,
            CUBLASLT_MATMUL_DESC_TRANSA,
            &transpose,
            sizeof(transpose)));
        if (fp4) {
            auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            for (auto attr : {CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                     CUBLASLT_MATMUL_DESC_B_SCALE_MODE}) {
                CHECK_API(cublasLtMatmulDescSetAttribute(
                    p.desc, attr, &mode, sizeof(mode)));
            }
        }
        if (fp4) {
            for (auto attr : {CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                     CUBLASLT_MATMUL_DESC_B_SCALE_POINTER}) {
                CHECK_API(cublasLtMatmulDescSetAttribute(
                    p.desc, attr, &unity, sizeof(unity)));
            }
        }
        auto type = fp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
        CHECK_API(
            cublasLtMatrixLayoutCreate(&p.a, type, kPadded, mPadded, kPadded));
        CHECK_API(cublasLtMatrixLayoutCreate(&p.b, type, kPadded, n, kPadded));
        CHECK_API(
            cublasLtMatrixLayoutCreate(&p.d, CUDA_R_32F, mPadded, n, mPadded));
        cublasLtMatmulPreference_t pref;
        CHECK_API(cublasLtMatmulPreferenceCreate(&pref));
        cublasLtMatmulHeuristicResult_t choice{};
        int count = 0;
        CHECK_API(cublasLtMatmulAlgoGetHeuristic(
            handle, p.desc, p.a, p.b, p.d, p.d, pref, 1, &choice, &count));
        CHECK_API(cublasLtMatmulPreferenceDestroy(pref));
        if (!count || choice.workspaceSize) {
            std::fprintf(
                stderr,
                "No zero-workspace %s cuBLASLt GEMM for %d columns\n",
                fp4 ? "FP4" : "FP8",
                n);
            std::abort();
        }
        p.algo = choice.algo;
        return plans.emplace(key, p).first->second;
    }
    ~LtContext() {
        for (auto& kv : plans) {
            auto& p = kv.second;
            cublasLtMatmulDescDestroy(p.desc);
            for (auto layout : {p.a, p.b, p.d}) {
                cublasLtMatrixLayoutDestroy(layout);
            }
        }
        cublasLtDestroy(handle);
    }
};

struct Arena {
    size_t bytes = 0;
    size_t reserve(size_t amount) {
        size_t offset = bytes;
        bytes += (amount + 255) & ~size_t(255);
        return offset;
    }
};

template <bool fp4>
void project(
    int n, const double* a, const double* b, double* c, cudaStream_t stream) {
    static const Config cfg = makeConfig(fp4);
    int device;
    CHECK_API(cudaGetDevice(&device));
    static thread_local std::map<int, LtContext> contexts;
    auto& ctx = contexts[device];
    int np = (n + 15) / 16 * 16, rows = mPadded + np;
    constexpr int width = fp4 ? kPadded / 2 : kPadded;
    size_t planeSize = static_cast<size_t>(rows) * width;
    size_t dotsPerPlane = static_cast<size_t>(np) * mPadded;
    Arena arena;
    auto qOff =
        arena.reserve(static_cast<size_t>(rows) * kPadded * sizeof(long long));
    auto exponentOff = arena.reserve(rows * sizeof(int));
    auto packOff = arena.reserve(planeSize * cfg.maxPlanes);
    auto dotsOff = arena.reserve(dotsPerPlane * sizeof(float) * cfg.maxPlanes);
    auto crtOff =
        arena.reserve(static_cast<size_t>(n) * mActual * sizeof(u128));
    auto lutOff = arena.reserve(cfg.lut.size());
    size_t scaleSize =
        (std::max(np, mPadded) + 127u) / 128 * 128 * (kPadded / 16);
    auto scaleOff = arena.reserve(fp4 ? scaleSize : 0);
    unsigned char* memory;
    CHECK_API(cudaMallocAsync(&memory, arena.bytes, stream));
    auto* quantized = reinterpret_cast<long long*>(memory + qOff);
    auto* exponents = reinterpret_cast<int*>(memory + exponentOff);
    auto* packed = memory + packOff;
    auto* dots = reinterpret_cast<float*>(memory + dotsOff);
    auto* crt = reinterpret_cast<u128*>(memory + crtOff);
    auto* lut = memory + lutOff;
    CHECK_API(cudaMemcpyAsync(
        lut, cfg.lut.data(), cfg.lut.size(), cudaMemcpyHostToDevice, stream));
    auto* unity = memory + scaleOff;
    auto& plan = ctx.get(fp4, np, unity);
    if constexpr (fp4) {
        CHECK_API(
            cudaMemsetAsync(unity, 0x38, scaleSize, stream));  // UE4M3 1.0
        for (auto attr : {CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                 CUBLASLT_MATMUL_DESC_B_SCALE_POINTER}) {
            CHECK_API(cublasLtMatmulDescSetAttribute(
                plan.desc, attr, &unity, sizeof(unity)));
        }
    }
    quantize<<<(rows + 7) / 8, 256, 0, stream>>>(
        a, b, n, np, quantized, exponents);
    const float one = 1.0f, zero = 0.0f;
    for (size_t j = 0; j < cfg.channels.size(); ++j) {
        auto ch = cfg.channels[j];
        pack<fp4><<<(planeSize + 255) / 256, 256, 0, stream>>>(
            quantized, rows, lut, ch, packed);
        for (int i = 0; i < ch.planes; ++i) {
            auto* left = packed + i * planeSize;
            auto* right = left + mPadded * width;
            auto* out = dots + i * dotsPerPlane;
            CHECK_API(cublasLtMatmul(
                ctx.handle,
                plan.desc,
                &one,
                left,
                plan.a,
                right,
                plan.b,
                &zero,
                out,
                plan.d,
                out,
                plan.d,
                &plan.algo,
                nullptr,
                0,
                stream));
        }
        reconstructChannel<fp4><<<(n * mActual + 255) / 256, 256, 0, stream>>>(
            dots,
            n,
            np,
            ch,
            crt,
            exponents,
            c,
            j == 0,
            j + 1 == cfg.channels.size(),
            u64(cfg.product),
            u64(cfg.product >> 64));
    }
    CHECK_API(cudaPeekAtLastError());
    CHECK_API(cudaFreeAsync(memory, stream));
}

}  // namespace

extern "C" int xpois_paper_project(
    int fp4,
    int rows,
    const double* a,
    const double* b,
    double* c,
    cudaStream_t stream) {
    if ((fp4 != 0 && fp4 != 1) || rows < 1 || rows > 65536 || !a || !b || !c) {
        return 1;
    }
    if (fp4) {
        project<true>(rows, a, b, c, stream);
    } else {
        project<false>(rows, a, b, c, stream);
    }
    return 0;
}

#ifdef CUPHOTON_CALIBRATION_K
extern "C" bool calibration_shape_matches(int k, int weights) {
    return k == kActual && weights == mActual;
}
#else
namespace {
// A CTA holds one 15 x 15 patch in registers through its maximum reduction
// and packs all residue planes before advancing to another selected pixel.
// Basis rows use the same arithmetic and the left-hand tables.
template <bool fp4, bool basis>
__global__ void gatherPack(
    const double* values,
    int imageWidth,
    const int* selected,
    int realRows,
    int paddedRows,
    const Encoding* encodings,
    int channelCount,
    const unsigned char* lut,
    int* exponents,
    unsigned char* packed) {
    constexpr int width = fp4 ? kPadded / 2 : kPadded;
    constexpr int warps = width / 32;
    __shared__ double maxima[warps];
    __shared__ int exponent;
    int row = blockIdx.x, thread = threadIdx.x, lane = thread % 32;
    int center = (!basis && row < realRows) ? selected[row] : 0;
    double valuesHere[fp4 ? 2 : 1];
    double maximum = 0;
#pragma unroll
    for (int part = 0; part < (fp4 ? 2 : 1); ++part) {
        int k = fp4 ? thread * 2 + part : thread;
        double v = 0.0;
        if (row < realRows && k < kActual) {
            if constexpr (basis) {
                v = values[row * kActual + k];
            } else {
                v = values[center + (k / 15 - 7) * imageWidth + (k % 15 - 7)];
            }
        }
        valuesHere[part] = v;
        maximum = fmax(maximum, fabs(v));
    }
    for (int s = 16; s; s /= 2) {
        maximum = fmax(maximum, __shfl_down_sync(0xffffffff, maximum, s));
    }
    if (lane == 0) {
        maxima[thread / 32] = maximum;
    }
    __syncthreads();
    if (thread < 32) {
        maximum = lane < warps ? maxima[lane] : 0;
        for (int s = 16; s; s /= 2) {
            maximum = fmax(maximum, __shfl_down_sync(0xffffffff, maximum, s));
        }
        if (lane == 0) {
            exponent = maximum == 0 ? 0 : 52 - ilogb(maximum);
            exponents[row] = exponent;
        }
    }
    __syncthreads();
    long long q[fp4 ? 2 : 1];
#pragma unroll
    for (int part = 0; part < (fp4 ? 2 : 1); ++part) {
        q[part] = __double2ll_rz(scalbn(valuesHere[part], exponent));
    }
    for (int j = 0; j < channelCount; ++j) {
        const auto ch = encodings[j];
        auto* table = lut + (basis ? ch.left : ch.right);
        unsigned res[fp4 ? 2 : 1];
#pragma unroll
        for (int part = 0; part < (fp4 ? 2 : 1); ++part) {
            u64 magnitude = u64(q[part] < 0 ? -q[part] : q[part]);
            unsigned rem = unsigned(
                magnitude - __umul64hi(magnitude, ch.reciprocal) * ch.m);
            if (rem >= unsigned(ch.m)) {
                rem -= ch.m;
            }
            res[part] = q[part] < 0 && rem ? ch.m - rem : rem;
        }
        auto* leftDigit = table + res[0] * ch.planes;
        const unsigned char* rightDigit = nullptr;
        if constexpr (fp4) {
            rightDigit = table + res[1] * ch.planes;
        }
        auto* out = packed
            + (static_cast<size_t>(ch.first) * paddedRows + row) * width
            + thread;
        for (int p = 0; p < ch.planes; ++p) {
            unsigned char byte = leftDigit[p];
            if constexpr (fp4) {
                byte |= rightDigit[p] << 4;
            }
            out[static_cast<size_t>(p) * paddedRows * width] = byte;
        }
    }
}

#ifndef CUPHOTON_XPOIS_GATHER_TILE_ROWS
#define CUPHOTON_XPOIS_GATHER_TILE_ROWS 16384
#endif
constexpr int gatherTileRows = CUPHOTON_XPOIS_GATHER_TILE_ROWS;
static_assert(
    gatherTileRows >= 16 && gatherTileRows <= 65536 && gatherTileRows % 16 == 0,
    "Tile size must be a multiple of 16 in [16,65536]");
struct GatherState {
    bool fp4;
    int maxRows;
    cudaStream_t stream;
    const Config& cfg;
    unsigned char *memory, *left, *right, *lut, *unity;
    Encoding* encodings;
    int* exponents;
    float* dots;
    u128* crt;

    GatherState(bool useFp4, int rows, cudaStream_t stream, const Config& cfg)
        : fp4(useFp4),
          maxRows(rows),
          stream(stream),
          cfg(cfg) {
        int n = (std::min(rows, gatherTileRows) + 15) / 16 * 16;
        int width = fp4 ? kPadded / 2 : kPadded;
        Arena arena;
        auto l = arena.reserve(size_t(cfg.totalPlanes) * mPadded * width);
        auto r = arena.reserve(size_t(cfg.totalPlanes) * n * width);
        auto exps = arena.reserve((mPadded + n) * sizeof(int));
        auto channels = arena.reserve(cfg.encodings.size() * sizeof(Encoding));
        auto lutOff = arena.reserve(cfg.lut.size());
        size_t unityBytes = (n + 127u) / 128 * 128 * (kPadded / 16);
        auto scale = arena.reserve(fp4 ? unityBytes : 0);
        auto dotsOff =
            arena.reserve(size_t(n) * mPadded * sizeof(float) * cfg.maxPlanes);
        auto crtOff = arena.reserve(size_t(n) * mActual * sizeof(u128));
        CHECK_API(cudaMallocAsync(&memory, arena.bytes, stream));
        left = memory + l;
        right = memory + r;
        exponents = reinterpret_cast<int*>(memory + exps);
        encodings = reinterpret_cast<Encoding*>(memory + channels);
        lut = memory + lutOff;
        unity = memory + scale;
        dots = reinterpret_cast<float*>(memory + dotsOff);
        crt = reinterpret_cast<u128*>(memory + crtOff);
        CHECK_API(cudaMemcpyAsync(
            encodings,
            cfg.encodings.data(),
            cfg.encodings.size() * sizeof(Encoding),
            cudaMemcpyHostToDevice,
            stream));
        CHECK_API(cudaMemcpyAsync(
            lut,
            cfg.lut.data(),
            cfg.lut.size(),
            cudaMemcpyHostToDevice,
            stream));
        if (fp4) {
            CHECK_API(cudaMemsetAsync(unity, 0x38, unityBytes, stream));
        }
    }
    ~GatherState() {
        CHECK_API(cudaFreeAsync(memory, stream));
    }
};

template <bool fp4>
GatherState* beginGather(
    int maxRows, const double* reversed, cudaStream_t stream) {
    constexpr int width = fp4 ? kPadded / 2 : kPadded;
    static const Config cfg = makeConfig(fp4);
    auto* state = new GatherState(fp4, maxRows, stream, cfg);
    gatherPack<fp4, true><<<mPadded, width, 0, stream>>>(
        reversed,
        0,
        nullptr,
        mActual,
        mPadded,
        state->encodings,
        int(cfg.encodings.size()),
        state->lut,
        state->exponents,
        state->left);
    CHECK_API(cudaPeekAtLastError());
    return state;
}

template <bool fp4>
void projectGather(
    GatherState& state,
    int n,
    const double* reference,
    int imageWidth,
    const int* selected,
    double* output) {
    constexpr int width = fp4 ? kPadded / 2 : kPadded;
    auto& cfg = state.cfg;
    int device;
    CHECK_API(cudaGetDevice(&device));
    static thread_local std::map<int, LtContext> contexts;
    auto& ctx = contexts[device];
    const float one = 1.0f, zero = 0.0f;
    for (int start = 0; start < n; start += gatherTileRows) {
        int tile = std::min(gatherTileRows, n - start);
        int np = (tile + 15) / 16 * 16;
        gatherPack<fp4, false><<<np, width, 0, state.stream>>>(
            reference,
            imageWidth,
            selected + start,
            tile,
            np,
            state.encodings,
            int(cfg.encodings.size()),
            state.lut,
            state.exponents + mPadded,
            state.right);
        auto& plan = ctx.get(fp4, np, state.unity);
        if constexpr (fp4) {
            for (auto attr : {CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                     CUBLASLT_MATMUL_DESC_B_SCALE_POINTER}) {
                CHECK_API(cublasLtMatmulDescSetAttribute(
                    plan.desc, attr, &state.unity, sizeof(state.unity)));
            }
        }
        for (size_t j = 0; j < cfg.channels.size(); ++j) {
            const auto ch = cfg.channels[j];
            const int first = cfg.encodings[j].first;
            for (int i = 0; i < ch.planes; ++i) {
                auto* left = state.left + size_t(first + i) * mPadded * width;
                auto* right = state.right + size_t(first + i) * np * width;
                auto* dots = state.dots + size_t(i) * np * mPadded;
                CHECK_API(cublasLtMatmul(
                    ctx.handle,
                    plan.desc,
                    &one,
                    left,
                    plan.a,
                    right,
                    plan.b,
                    &zero,
                    dots,
                    plan.d,
                    dots,
                    plan.d,
                    &plan.algo,
                    nullptr,
                    0,
                    state.stream));
            }
            reconstructChannel<fp4>
                <<<(tile * mActual + 255) / 256, 256, 0, state.stream>>>(
                    state.dots,
                    tile,
                    np,
                    ch,
                    state.crt,
                    state.exponents,
                    output + size_t(start) * mActual,
                    j == 0,
                    j + 1 == cfg.channels.size(),
                    u64(cfg.product),
                    u64(cfg.product >> 64));
        }
    }
    CHECK_API(cudaPeekAtLastError());
}

const char* mode() {
    const char* s = std::getenv("XPOIS_PROJECTION_MODE");
    return s ? s : "standalone";
}
std::atomic<unsigned long> calls{}, others{}, basisPacks{}, gatherTiles{};
std::atomic<unsigned long long> rowCount{};
__attribute__((destructor)) void reportCalls() {
    std::fprintf(
        stderr,
        "XPOIS_PROJECTION mode=%s calls=%lu rows=%llu other_gemm=%lu basis_packs=%lu gather_tiles=%lu\n",
        mode(),
        calls.load(std::memory_order_relaxed),
        rowCount.load(std::memory_order_relaxed),
        others.load(std::memory_order_relaxed),
        basisPacks.load(std::memory_order_relaxed),
        gatherTiles.load(std::memory_order_relaxed));
}
}  // namespace

extern "C" void xpois_projection_counts(
    unsigned long long* completedCalls, unsigned long long* rows) {
    *completedCalls = calls.load(std::memory_order_relaxed);
    *rows = rowCount.load(std::memory_order_relaxed);
}

extern "C" int xpois_gather_mode() {
    if (std::strcmp(mode(), "fp4-gather") == 0) {
        return 1;
    }
    if (std::strcmp(mode(), "fp8-gather") == 0) {
        return 0;
    }
    return -1;
}

extern "C" void* xpois_gather_begin(
    int fp4, int maxRows, const double* reversed, cudaStream_t stream) {
    if ((fp4 != 0 && fp4 != 1) || maxRows < 1 || maxRows > 65536 || !reversed) {
        return nullptr;
    }
    bool trace = std::getenv("XPOIS_MARK_PROJECTION") != nullptr;
    if (trace) {
        nvtxRangePushA("xpois_basis_pack");
    }
    GatherState* state = fp4 ? beginGather<true>(maxRows, reversed, stream)
                             : beginGather<false>(maxRows, reversed, stream);
    if (trace) {
        nvtxRangePop();
    }
    basisPacks.fetch_add(1, std::memory_order_relaxed);
    return state;
}

extern "C" int xpois_gather_project(
    void* opaque,
    int n,
    const double* reference,
    int width,
    const int* selected,
    double* output) {
    auto* state = static_cast<GatherState*>(opaque);
    if (!state || n < 1 || n > state->maxRows || !reference || width < 15
        || !selected || !output) {
        return 1;
    }
    bool trace = std::getenv("XPOIS_MARK_PROJECTION") != nullptr;
    if (trace) {
        nvtxRangePushA("xpois_projection");
    }
    if (state->fp4) {
        projectGather<true>(*state, n, reference, width, selected, output);
    } else {
        projectGather<false>(*state, n, reference, width, selected, output);
    }
    if (trace) {
        nvtxRangePop();
    }
    calls.fetch_add(1, std::memory_order_relaxed);
    rowCount.fetch_add(n, std::memory_order_relaxed);
    gatherTiles.fetch_add(
        (n + gatherTileRows - 1) / gatherTileRows, std::memory_order_relaxed);
    return 0;
}

extern "C" void xpois_gather_end(void* state) {
    delete static_cast<GatherState*>(state);
}

extern "C" cublasStatus_t cublasGemmEx(
    cublasHandle_t h,
    cublasOperation_t ta,
    cublasOperation_t tb,
    int m,
    int n,
    int k,
    const void* alpha,
    const void* a,
    cudaDataType_t at,
    int lda,
    const void* b,
    cudaDataType_t bt,
    int ldb,
    const void* beta,
    void* c,
    cudaDataType_t ct,
    int ldc,
    cublasComputeType_t compute,
    cublasGemmAlgo_t algo) {
    static const bool fp4 = std::strcmp(mode(), "fp4") == 0;
    static const bool fp8 = std::strcmp(mode(), "fp8") == 0;
    cublasPointerMode_t pointer;
    bool projection = (fp4 || fp8) && h && a && b && c && alpha && beta
        && m == mActual && n > 0 && n <= 65536 && k == kActual && lda == kActual
        && ldb == kActual && ldc == mActual && ta == CUBLAS_OP_T
        && tb == CUBLAS_OP_N && at == CUDA_R_64F && bt == CUDA_R_64F
        && ct == CUDA_R_64F && compute == CUBLAS_COMPUTE_64F
        && (algo == CUBLAS_GEMM_DEFAULT
            || algo == CUBLAS_GEMM_DEFAULT_TENSOR_OP)
        && cublasGetPointerMode(h, &pointer) == CUBLAS_STATUS_SUCCESS
        && pointer == CUBLAS_POINTER_MODE_HOST
        && *static_cast<const double*>(alpha) == 1.0
        && *static_cast<const double*>(beta) == 0.0;
    if (!projection) {
        others.fetch_add(1, std::memory_order_relaxed);
        using Func = cublasStatus_t (*)(
            cublasHandle_t,
            cublasOperation_t,
            cublasOperation_t,
            int,
            int,
            int,
            const void*,
            const void*,
            cudaDataType_t,
            int,
            const void*,
            cudaDataType_t,
            int,
            const void*,
            void*,
            cudaDataType_t,
            int,
            cublasComputeType_t,
            cublasGemmAlgo_t);
        static void* library =
            dlopen("libcublas.so.13", RTLD_NOW | RTLD_NOLOAD);
        static Func real = library
            ? reinterpret_cast<Func>(dlsym(library, "cublasGemmEx"))
            : nullptr;
        if (!real) {
            return CUBLAS_STATUS_NOT_INITIALIZED;
        }
        return real(
            h,
            ta,
            tb,
            m,
            n,
            k,
            alpha,
            a,
            at,
            lda,
            b,
            bt,
            ldb,
            beta,
            c,
            ct,
            ldc,
            compute,
            algo);
    }
    static const bool trace = std::getenv("XPOIS_MARK_PROJECTION") != nullptr;
    cudaStream_t stream;
    cublasStatus_t streamStatus = cublasGetStream(h, &stream);
    if (streamStatus != CUBLAS_STATUS_SUCCESS) {
        return streamStatus;
    }
    calls.fetch_add(1, std::memory_order_relaxed);
    rowCount.fetch_add(n, std::memory_order_relaxed);
    if (trace) {
        nvtxRangePushA("xpois_projection");
    }
    int status = xpois_paper_project(
        fp4,
        n,
        static_cast<const double*>(a),
        static_cast<const double*>(b),
        static_cast<double*>(c),
        stream);
    if (trace) {
        nvtxRangePop();
    }
    return status == 0 ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_SUPPORTED;
}
#endif  // CUPHOTON_CALIBRATION_K
