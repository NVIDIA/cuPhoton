# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CuPy interpolation kernels for the CuPy backend.

The validated Lanczos implementation uses a single-launch fused
``ElementwiseKernel`` that computes per-pixel weights and accumulates in
registers (no materialised footprint tensor). Bilinear sampling and mask
propagation mirror the CPU reference semantics in ``xrep.interpolation`` so
the CuPy backend is interchangeable with the CPU and Torch backends.
"""

from __future__ import annotations

import operator

import cupy as cp
import numpy as np

# Register window of the fused Lanczos kernels; the 2a footprint reaches it
# at lanczos_a=8 and the 2a+1 footprint at lanczos_a=7.
_MAX_LANCZOS_WINDOW = 16


def _validate_lanczos_window(
    lanczos_a: int,
    two_a_footprint: bool,
) -> tuple[int, bool]:
    """Validate that a Lanczos radius fits inside the 16-tap window."""

    if isinstance(lanczos_a, (bool, np.bool_)):
        raise ValueError(
            f"lanczos_a must be an integer, got bool ({lanczos_a!r})"
        )
    try:
        radius = operator.index(lanczos_a)
    except TypeError as exc:
        raise ValueError(
            f"lanczos_a must be an integer, got {lanczos_a!r}"
        ) from exc

    if not isinstance(two_a_footprint, (bool, np.bool_)):
        raise ValueError(
            f"two_a_footprint must be a bool, got {two_a_footprint!r}"
        )
    two_a = bool(two_a_footprint)

    largest_a = (_MAX_LANCZOS_WINDOW - (0 if two_a else 1)) // 2
    if not 1 <= radius <= largest_a:
        raise ValueError(
            f"lanczos_a must be between 1 and {largest_a} for "
            f"two_a_footprint={two_a} (fused kernel window of "
            f"{_MAX_LANCZOS_WINDOW} taps), got {radius}"
        )
    return radius, two_a


def _validate_2d_nonempty_array(
    array: cp.ndarray, name: str
) -> tuple[int, int]:
    """Validate that ``array`` is non-empty 2D and return ``(H, W)``."""

    if getattr(array, "ndim", None) != 2:
        raise ValueError(f"{name} must be 2D")
    height, width = (int(array.shape[0]), int(array.shape[1]))
    if height < 1 or width < 1:
        raise ValueError(
            f"{name} must be non-empty, got shape {(height, width)}"
        )
    return height, width


def _validate_mapping_planes(
    x: cp.ndarray,
    y: cp.ndarray,
    valid: cp.ndarray | None = None,
    area: cp.ndarray | None = None,
) -> tuple[int, int]:
    """Validate that destination mapping planes are 2D and share one shape."""

    if getattr(x, "ndim", None) != 2:
        raise ValueError("x must be 2D")
    shape = (int(x.shape[0]), int(x.shape[1]))
    for name, plane in (("y", y), ("valid", valid), ("area", area)):
        if plane is None:
            continue
        plane_shape = getattr(plane, "shape", None)
        if (
            getattr(plane, "ndim", None) != 2
            or plane_shape is None
            or tuple(int(dim) for dim in plane_shape) != shape
        ):
            raise ValueError(
                f"{name} must be a 2D array with shape {shape}, "
                f"got {plane_shape}"
            )
    return shape


_MASK_OR_RAW_SOURCE = r"""
#define DEFINE_MASK_OR_KERNEL(NAME, T)                                         \
extern "C" __global__ void NAME(                                               \
    const T* __restrict__ source_mask,                                         \
    long long H,                                                               \
    long long W,                                                               \
    const double* __restrict__ x_in,                                           \
    const double* __restrict__ y_in,                                           \
    T invalid_mask_value,                                                      \
    T* __restrict__ out,                                                       \
    long long n                                                                \
) {                                                                            \
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;          \
    if (idx >= n) {                                                            \
        return;                                                                \
    }                                                                          \
                                                                               \
    double x = x_in[idx];                                                      \
    double y = y_in[idx];                                                      \
    if (!isfinite(x) || !isfinite(y)) {                                        \
        out[idx] = invalid_mask_value;                                         \
        return;                                                                \
    }                                                                          \
                                                                               \
    long long x0 = (long long)floor(x);                                        \
    long long y0 = (long long)floor(y);                                        \
    long long x1 = x0 + 1;                                                     \
    long long y1 = y0 + 1;                                                     \
                                                                               \
    double fx = x - (double)x0;                                                \
    double fy = y - (double)y0;                                                \
    double w0x = 1.0 - fx;                                                     \
    double w1x = fx;                                                           \
    double w0y = 1.0 - fy;                                                     \
    double w1y = fy;                                                           \
                                                                               \
    bool in00 = (x0 >= 0) && (x0 < W) && (y0 >= 0) && (y0 < H);                \
    bool in10 = (x1 >= 0) && (x1 < W) && (y0 >= 0) && (y0 < H);                \
    bool in01 = (x0 >= 0) && (x0 < W) && (y1 >= 0) && (y1 < H);                \
    bool in11 = (x1 >= 0) && (x1 < W) && (y1 >= 0) && (y1 < H);                \
                                                                               \
    bool k00 = in00 && (w0x > 0.0) && (w0y > 0.0);                             \
    bool k10 = in10 && (w1x > 0.0) && (w0y > 0.0);                             \
    bool k01 = in01 && (w0x > 0.0) && (w1y > 0.0);                             \
    bool k11 = in11 && (w1x > 0.0) && (w1y > 0.0);                             \
                                                                               \
    long long cx0 = x0 < 0 ? 0 : (x0 >= W ? W - 1 : x0);                       \
    long long cy0 = y0 < 0 ? 0 : (y0 >= H ? H - 1 : y0);                       \
    long long cx1 = x1 < 0 ? 0 : (x1 >= W ? W - 1 : x1);                       \
    long long cy1 = y1 < 0 ? 0 : (y1 >= H ? H - 1 : y1);                       \
                                                                               \
    T value = (T)0;                                                            \
    if (k00) {                                                                 \
        value = (T)(value | source_mask[cy0 * W + cx0]);                       \
    }                                                                          \
    if (k10) {                                                                 \
        value = (T)(value | source_mask[cy0 * W + cx1]);                       \
    }                                                                          \
    if (k01) {                                                                 \
        value = (T)(value | source_mask[cy1 * W + cx0]);                       \
    }                                                                          \
    if (k11) {                                                                 \
        value = (T)(value | source_mask[cy1 * W + cx1]);                       \
    }                                                                          \
                                                                               \
    bool invalid = !(                                                          \
        (x >= 0.0) && (x <= (double)(W - 1)) &&                                \
        (y >= 0.0) && (y <= (double)(H - 1))                                   \
    );                                                                         \
    out[idx] = invalid ? (T)(value | invalid_mask_value) : value;              \
}

DEFINE_MASK_OR_KERNEL(mask_or_bool, bool)
DEFINE_MASK_OR_KERNEL(mask_or_i8, signed char)
DEFINE_MASK_OR_KERNEL(mask_or_u8, unsigned char)
DEFINE_MASK_OR_KERNEL(mask_or_i16, short)
DEFINE_MASK_OR_KERNEL(mask_or_u16, unsigned short)
DEFINE_MASK_OR_KERNEL(mask_or_i32, int)
DEFINE_MASK_OR_KERNEL(mask_or_u32, unsigned int)
DEFINE_MASK_OR_KERNEL(mask_or_i64, long long)
DEFINE_MASK_OR_KERNEL(mask_or_u64, unsigned long long)
"""  # noqa: E501 - CUDA macro continuation backslashes use column 80.

_MASK_OR_RAW_KERNELS = {
    ("b", 1): cp.RawKernel(_MASK_OR_RAW_SOURCE, "mask_or_bool"),
    ("i", 1): cp.RawKernel(_MASK_OR_RAW_SOURCE, "mask_or_i8"),
    ("u", 1): cp.RawKernel(_MASK_OR_RAW_SOURCE, "mask_or_u8"),
    ("i", 2): cp.RawKernel(_MASK_OR_RAW_SOURCE, "mask_or_i16"),
    ("u", 2): cp.RawKernel(_MASK_OR_RAW_SOURCE, "mask_or_u16"),
    ("i", 4): cp.RawKernel(_MASK_OR_RAW_SOURCE, "mask_or_i32"),
    ("u", 4): cp.RawKernel(_MASK_OR_RAW_SOURCE, "mask_or_u32"),
    ("i", 8): cp.RawKernel(_MASK_OR_RAW_SOURCE, "mask_or_i64"),
    ("u", 8): cp.RawKernel(_MASK_OR_RAW_SOURCE, "mask_or_u64"),
}

# ------------------------------------------------------------------------- #
# Lanczos
# ------------------------------------------------------------------------- #
_LANCZOS_PREAMBLE = r"""
extern "C" {

__device__ __forceinline__ double sincpi(double t) {
    const double PI = 3.14159265358979323846;
    double at = fabs(t);
    if (at < 1e-18) {
        return 1.0;
    }
    if (t == trunc(t)) {
        return 0.0;
    }
    return sin(PI * t) / (PI * t);
}

__device__ __forceinline__ double lanczos_w(double t, int a) {
    // Inclusive boundary (|t| <= a) to match AFW edges
    double at = fabs(t);
    if (at <= (double)a) {
        return sincpi(t) * sincpi(t / (double)a);
    } else {
        return 0.0;
    }
}

} // extern "C"
"""

_lanczos_elem = cp.ElementwiseKernel(
    in_params=r"""
        raw float64 src,
        int64 H,
        int64 W,
        float64 xf,
        float64 yf,
        int32 a,
        int32 two_a_footprint,
        float64 eps
    """,
    out_params="float64 out",
    operation=r"""
        double x = xf;
        double y = yf;
        if (!isfinite(x) || !isfinite(y)) {
            out = nan("");
            return;
        }

        long long i0 = (long long)floor(x);
        long long j0 = (long long)floor(y);
        double fx = x - (double)i0;
        double fy = y - (double)j0;

        int a_loc = a;
        int start = two_a_footprint ? (-(a_loc - 1)) : (-a_loc);
        int win   = two_a_footprint ? (2*a_loc)      : (2*a_loc + 1);

        const int MAXWIN = 16;  // kept in step with _MAX_LANCZOS_WINDOW
        double wx[MAXWIN];
        double wy[MAXWIN];

        double sum_wx = 0.0, sum_wy = 0.0;

        for (int k=0; k<win; ++k){
            int off = start + k;
            long long xx = i0 + (long long)off;
            double w = 0.0;
            if (xx >= 0 && xx < W){
                w = lanczos_w((double)off - fx, a_loc);
                sum_wx += w;
            }
            wx[k] = w;
        }

        for (int k=0; k<win; ++k){
            int off = start + k;
            long long yy = j0 + (long long)off;
            double w = 0.0;
            if (yy >= 0 && yy < H){
                w = lanczos_w((double)off - fy, a_loc);
                sum_wy += w;
            }
            wy[k] = w;
        }

        double ksum = sum_wx * sum_wy;

        double num = 0.0;
        for (int iy=0; iy<win; ++iy){
            double wyv = wy[iy];
            if (wyv == 0.0) {
                continue;
            }
            long long yy = j0 + (long long)(start + iy);
            if (yy < 0 || yy >= H) {
                continue;
            }
            long long base = yy * W;

            for (int ix=0; ix<win; ++ix){
                double wxv = wx[ix];
                if (wxv == 0.0) {
                    continue;
                }
                long long xx = i0 + (long long)(start + ix);
                if (xx < 0 || xx >= W) {
                    continue;
                }

                double weight = wyv * wxv;
                double v = src[base + xx];
                num += weight * v;
            }
        }

        if (ksum > eps) {
            out = num / ksum;
        } else {
            long long nnx = llround(x);
            long long nny = llround(y);
            if (nnx < 0) {
                nnx = 0;
            } else if (nnx >= W) {
                nnx = W-1;
            }
            if (nny < 0) {
                nny = 0;
            } else if (nny >= H) {
                nny = H-1;
            }
            out = src[nny * W + nnx];
        }
    """,
    name="lanczos_sample_elem_fp64",
    preamble=_LANCZOS_PREAMBLE,
)


_LANCZOS3_RAW_SOURCE = r"""
extern "C" {

__device__ __forceinline__ double xrep_sincpi(double t) {
    const double PI = 3.14159265358979323846;
    double at = fabs(t);
    if (at < 1e-18) {
        return 1.0;
    }
    if (t == trunc(t)) {
        return 0.0;
    }
    return sin(PI * t) / (PI * t);
}

__device__ __forceinline__ double xrep_lanczos3_w(double t) {
    double at = fabs(t);
    if (at <= 3.0) {
        return xrep_sincpi(t) * xrep_sincpi(t / 3.0);
    } else {
        return 0.0;
    }
}

__device__ __forceinline__ double xrep_lanczos3_sample_one(
    const double* __restrict__ src,
    long long H,
    long long W,
    double x,
    double y,
    double eps
) {
    if (!isfinite(x) || !isfinite(y)) {
        return nan("");
    }
    long long i0 = (long long)floor(x);
    long long j0 = (long long)floor(y);
    double fx = x - (double)i0;
    double fy = y - (double)j0;

    const int start = -2;
    const int win = 6;
    double wx[6];
    double wy[6];
    double sum_wx = 0.0;
    double sum_wy = 0.0;

    #pragma unroll
    for (int k = 0; k < win; ++k) {
        int off = start + k;
        long long xx = i0 + (long long)off;
        double w = 0.0;
        if (xx >= 0 && xx < W) {
            w = xrep_lanczos3_w((double)off - fx);
            sum_wx += w;
        }
        wx[k] = w;
    }

    #pragma unroll
    for (int k = 0; k < win; ++k) {
        int off = start + k;
        long long yy = j0 + (long long)off;
        double w = 0.0;
        if (yy >= 0 && yy < H) {
            w = xrep_lanczos3_w((double)off - fy);
            sum_wy += w;
        }
        wy[k] = w;
    }

    double ksum = sum_wx * sum_wy;
    double num = 0.0;

    #pragma unroll
    for (int iy = 0; iy < win; ++iy) {
        double wyv = wy[iy];
        if (wyv == 0.0) {
            continue;
        }
        long long yy = j0 + (long long)(start + iy);
        if (yy < 0 || yy >= H) {
            continue;
        }
        long long base = yy * W;

        #pragma unroll
        for (int ix = 0; ix < win; ++ix) {
            double wxv = wx[ix];
            if (wxv == 0.0) {
                continue;
            }
            long long xx = i0 + (long long)(start + ix);
            if (xx < 0 || xx >= W) {
                continue;
            }

            double v = src[base + xx];
            num += (wyv * wxv) * v;
        }
    }

    if (ksum > eps) {
        return num / ksum;
    } else {
        long long nnx = llround(x);
        long long nny = llround(y);
        if (nnx < 0) {
            nnx = 0;
        } else if (nnx >= W) {
            nnx = W - 1;
        }
        if (nny < 0) {
            nny = 0;
        } else if (nny >= H) {
            nny = H - 1;
        }
        return src[nny * W + nnx];
    }
}

__global__ void lanczos3_sample_raw_fp64(
    const double* __restrict__ src,
    long long H,
    long long W,
    const double* __restrict__ x_in,
    const double* __restrict__ y_in,
    double eps,
    double* __restrict__ out,
    long long n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    out[idx] = xrep_lanczos3_sample_one(
        src,
        H,
        W,
        x_in[idx],
        y_in[idx],
        eps
    );
}

__global__ void lanczos3_reproject_raw_fp64(
    const double* __restrict__ src,
    long long H,
    long long W,
    const double* __restrict__ x_in,
    const double* __restrict__ y_in,
    const bool* __restrict__ valid,
    const double* __restrict__ area,
    int area_scaling,
    double fill_value,
    double eps,
    double* __restrict__ out,
    long long n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    if (!valid[idx]) {
        out[idx] = fill_value;
        return;
    }

    double value = xrep_lanczos3_sample_one(
        src,
        H,
        W,
        x_in[idx],
        y_in[idx],
        eps
    );
    if (area_scaling) {
        value *= area[idx];
    }
    out[idx] = value;
}

} // extern "C"
"""

_LANCZOS3_RAW_KERNEL = cp.RawKernel(
    _LANCZOS3_RAW_SOURCE,
    "lanczos3_sample_raw_fp64",
)

_LANCZOS3_REPROJECT_RAW_KERNEL = cp.RawKernel(
    _LANCZOS3_RAW_SOURCE,
    "lanczos3_reproject_raw_fp64",
)


def sample_lanczos_cupy(
    source: cp.ndarray,
    x: cp.ndarray,
    y: cp.ndarray,
    *,
    a: int = 3,
    two_a_footprint: bool = True,
    eps: float = 1e-12,
) -> cp.ndarray:
    """Single-launch fused Lanczos sampling (AFW-aligned numerics)."""

    height, width = _validate_2d_nonempty_array(source, "source")
    hout, wout = _validate_mapping_planes(x, y)
    radius, two_a = _validate_lanczos_window(a, two_a_footprint)
    if hout == 0 or wout == 0:
        return cp.empty((hout, wout), dtype=cp.float64)

    src64 = cp.ascontiguousarray(
        source.astype(cp.float64, copy=False)
    ).ravel()
    xf = x.astype(cp.float64, copy=False)
    yf = y.astype(cp.float64, copy=False)

    out64 = _lanczos_elem(
        src64,
        height,
        width,
        xf,
        yf,
        radius,
        1 if two_a else 0,
        eps,
    )
    return out64.reshape(hout, wout)


def sample_lanczos3_cupy_raw(
    source: cp.ndarray,
    x: cp.ndarray,
    y: cp.ndarray,
    *,
    eps: float = 1e-12,
) -> cp.ndarray:
    """Specialized RawKernel Lanczos3 sampler for the AFW 6-tap footprint."""

    height, width = _validate_2d_nonempty_array(source, "source")
    out_shape = _validate_mapping_planes(x, y)
    output = cp.empty(out_shape, dtype=cp.float64)
    n = int(output.size)
    if n == 0:
        return output

    src64 = cp.ascontiguousarray(
        source.astype(cp.float64, copy=False)
    ).ravel()
    x64 = cp.ascontiguousarray(x.astype(cp.float64, copy=False)).ravel()
    y64 = cp.ascontiguousarray(y.astype(cp.float64, copy=False)).ravel()
    out64 = output.ravel()

    block_size = 128
    grid_size = ((n + block_size - 1) // block_size,)
    _LANCZOS3_RAW_KERNEL(
        grid_size,
        (block_size,),
        (
            src64,
            height,
            width,
            x64,
            y64,
            float(eps),
            out64,
            n,
        ),
    )
    return output


def reproject_lanczos3_cupy_raw(
    source: cp.ndarray,
    x: cp.ndarray,
    y: cp.ndarray,
    valid: cp.ndarray,
    area: cp.ndarray,
    *,
    area_scaling: bool,
    fill_value: float,
    eps: float = 1e-12,
) -> cp.ndarray:
    """Reproject with a Lanczos3 RawKernel that fuses validity and area."""

    height, width = _validate_2d_nonempty_array(source, "source")
    out_shape = _validate_mapping_planes(x, y, valid, area)
    output = cp.empty(out_shape, dtype=cp.float64)
    n = int(output.size)
    if n == 0:
        return output

    src64 = cp.ascontiguousarray(
        source.astype(cp.float64, copy=False)
    ).ravel()
    x64 = cp.ascontiguousarray(x.astype(cp.float64, copy=False)).ravel()
    y64 = cp.ascontiguousarray(y.astype(cp.float64, copy=False)).ravel()
    valid_bool = cp.ascontiguousarray(valid.astype(cp.bool_, copy=False))
    area64 = cp.ascontiguousarray(area.astype(cp.float64, copy=False)).ravel()
    out64 = output.ravel()

    block_size = 128
    grid_size = ((n + block_size - 1) // block_size,)
    _LANCZOS3_REPROJECT_RAW_KERNEL(
        grid_size,
        (block_size,),
        (
            src64,
            height,
            width,
            x64,
            y64,
            valid_bool.ravel(),
            area64,
            int(area_scaling),
            float(fill_value),
            float(eps),
            out64,
            n,
        ),
    )
    return output


# ------------------------------------------------------------------------- #
# Bilinear (mirrors xrep.interpolation.sample_bilinear_array)
# ------------------------------------------------------------------------- #
def sample_bilinear_cupy(
    source: cp.ndarray,
    x: cp.ndarray,
    y: cp.ndarray,
    *,
    fill_value: float = float("nan"),
    eps: float = 1e-12,
) -> cp.ndarray:
    height, width = _validate_2d_nonempty_array(source, "source")
    _validate_mapping_planes(x, y)
    finite = cp.isfinite(x) & cp.isfinite(y)
    safe_x = cp.where(finite, x, 0.0)
    safe_y = cp.where(finite, y, 0.0)
    x0 = cp.floor(safe_x).astype(cp.int64)
    y0 = cp.floor(safe_y).astype(cp.int64)
    x1 = x0 + 1
    y1 = y0 + 1

    fx = safe_x - x0
    fy = safe_y - y0
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    in00 = (x0 >= 0) & (x0 < width) & (y0 >= 0) & (y0 < height)
    in10 = (x1 >= 0) & (x1 < width) & (y0 >= 0) & (y0 < height)
    in01 = (x0 >= 0) & (x0 < width) & (y1 >= 0) & (y1 < height)
    in11 = (x1 >= 0) & (x1 < width) & (y1 >= 0) & (y1 < height)

    w00 = cp.where(in00, w00, 0.0)
    w10 = cp.where(in10, w10, 0.0)
    w01 = cp.where(in01, w01, 0.0)
    w11 = cp.where(in11, w11, 0.0)
    norm = w00 + w10 + w01 + w11

    cx0 = cp.clip(x0, 0, width - 1)
    cy0 = cp.clip(y0, 0, height - 1)
    cx1 = cp.clip(x1, 0, width - 1)
    cy1 = cp.clip(y1, 0, height - 1)

    source64 = source.astype(cp.float64, copy=False)
    value = cp.zeros_like(norm, dtype=cp.float64)
    for weight, sample in (
        (w00, source64[cy0, cx0]),
        (w10, source64[cy0, cx1]),
        (w01, source64[cy1, cx0]),
        (w11, source64[cy1, cx1]),
    ):
        value += weight * cp.where(weight != 0.0, sample, 0.0)
    out = cp.full_like(value, fill_value, dtype=cp.float64)
    safe = finite & (norm > eps)
    out = cp.where(safe, value / cp.where(safe, norm, 1.0), out)
    return out


# ------------------------------------------------------------------------- #
# Image plus diagonal variance (mirrors xrep.reproject_masked_array)
# ------------------------------------------------------------------------- #
_PAIR_PREAMBLE = r"""
__device__ __forceinline__ double xrep_pair_sincpi(double t) {
    const double PI = 3.14159265358979323846;
    if (fabs(t) < 1e-18) return 1.0;
    if (t == trunc(t)) return 0.0;
    return sin(PI * t) / (PI * t);
}

__device__ __forceinline__ double xrep_pair_lanczos_w(double t, int a) {
    if (fabs(t) <= (double)a) {
        return xrep_pair_sincpi(t) * xrep_pair_sincpi(t / (double)a);
    }
    return 0.0;
}

// Normalized Lanczos sample of src and squared-weight sample of var with
// one set of weights. The weight-sum fallback is defensive: the callers
// only reach this function at valid positions, where the central tap is in
// bounds and the weight sum is positive. It keeps the device image behavior
// (nearest source value) and the host variance behavior (fill).
__device__ __forceinline__ void xrep_lanczos_pair(
    const double* __restrict__ src,
    const double* __restrict__ var,
    long long H,
    long long W,
    double x,
    double y,
    int a,
    bool two_a,
    double var_fill,
    double eps,
    double* value,
    double* variance
) {
    if (!isfinite(x) || !isfinite(y)) {
        return;
    }
    long long i0 = (long long)floor(x);
    long long j0 = (long long)floor(y);
    double fx = x - (double)i0;
    double fy = y - (double)j0;
    int start = two_a ? -(a - 1) : -a;
    int win = two_a ? 2 * a : 2 * a + 1;

    const int MAXWIN = 16;  // kept in step with _MAX_LANCZOS_WINDOW
    double wx[MAXWIN];
    double wy[MAXWIN];
    double sum_wx = 0.0;
    double sum_wy = 0.0;
    #pragma unroll
    for (int k = 0; k < win; ++k) {
        long long xx = i0 + (long long)(start + k);
        double w = 0.0;
        if (xx >= 0 && xx < W) {
            w = xrep_pair_lanczos_w((double)(start + k) - fx, a);
            sum_wx += w;
        }
        wx[k] = w;
    }
    #pragma unroll
    for (int k = 0; k < win; ++k) {
        long long yy = j0 + (long long)(start + k);
        double w = 0.0;
        if (yy >= 0 && yy < H) {
            w = xrep_pair_lanczos_w((double)(start + k) - fy, a);
            sum_wy += w;
        }
        wy[k] = w;
    }

    double ksum = sum_wx * sum_wy;
    double num = 0.0;
    double num_var = 0.0;
    #pragma unroll
    for (int iy = 0; iy < win; ++iy) {
        double wyv = wy[iy];
        if (wyv == 0.0) continue;
        long long yy = j0 + (long long)(start + iy);
        if (yy < 0 || yy >= H) continue;
        long long base = yy * W;
        #pragma unroll
        for (int ix = 0; ix < win; ++ix) {
            double wxv = wx[ix];
            if (wxv == 0.0) continue;
            long long xx = i0 + (long long)(start + ix);
            if (xx < 0 || xx >= W) continue;
            double weight = wyv * wxv;
            num += weight * src[base + xx];
            num_var += weight * weight * var[base + xx];
        }
    }

    if (ksum > eps) {
        *value = num / ksum;
        *variance = num_var / (ksum * ksum);
    } else {
        long long nnx = llround(x);
        long long nny = llround(y);
        if (nnx < 0) nnx = 0; else if (nnx >= W) nnx = W - 1;
        if (nny < 0) nny = 0; else if (nny >= H) nny = H - 1;
        *value = src[nny * W + nnx];
        *variance = var_fill;
    }
}
"""

_PAIR_PARAMS = r"""
    raw float64 src,
    raw float64 var,
    int64 H,
    int64 W,
    float64 x,
    float64 y,
    bool valid,
    float64 area,
    int32 area_scaling,
    float64 fill,
    float64 var_fill,
    float64 eps
"""

# Invalid or non-finite pixels take the fills; valid finite pixels scale the
# image by the relative area and the variance by its square.
_PAIR_FINISH = r"""
    if (valid && isfinite(x) && isfinite(y) && area_scaling) {
        value *= area;
        variance *= area * area;
    }
    out = value;
    out_var = variance;
"""

_bilinear_pair_elem = cp.ElementwiseKernel(
    in_params=_PAIR_PARAMS,
    out_params="float64 out, float64 out_var",
    operation=r"""
        double value = fill;
        double variance = var_fill;
        if (valid && isfinite(x) && isfinite(y)) {
            long long x0 = (long long)floor(x);
            long long y0 = (long long)floor(y);
            long long x1 = x0 + 1;
            long long y1 = y0 + 1;
            double fx = x - (double)x0;
            double fy = y - (double)y0;
            double w[4] = {
                (1.0 - fx) * (1.0 - fy),
                fx * (1.0 - fy),
                (1.0 - fx) * fy,
                fx * fy,
            };
            long long xs[4] = {x0, x1, x0, x1};
            long long ys[4] = {y0, y0, y1, y1};
            double norm = 0.0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (xs[k] < 0 || xs[k] >= W || ys[k] < 0 || ys[k] >= H) {
                    w[k] = 0.0;
                }
                norm += w[k];
            }
            double num = 0.0;
            double num_var = 0.0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (w[k] == 0.0) continue;
                long long idx = ys[k] * W + xs[k];
                num += w[k] * src[idx];
                num_var += w[k] * w[k] * var[idx];
            }
            if (norm > eps) {
                value = num / norm;
                variance = num_var / (norm * norm);
            }
        }
    """
    + _PAIR_FINISH,
    name="xrep_bilinear_pair_fp64",
)

_lanczos_pair_elem = cp.ElementwiseKernel(
    in_params=_PAIR_PARAMS + ", int32 a, int32 two_a_footprint",
    out_params="float64 out, float64 out_var",
    operation=r"""
        double value = fill;
        double variance = var_fill;
        if (valid) {
            xrep_lanczos_pair(
                &src[0], &var[0], H, W, x, y, a, two_a_footprint != 0,
                var_fill, eps, &value, &variance
            );
        }
    """
    + _PAIR_FINISH,
    name="xrep_lanczos_pair_fp64",
    preamble=_PAIR_PREAMBLE,
)

# Compile-time a=3 with the 2a footprint, the variant selected by
# CUPHOTON_XREP_CUPY_LANCZOS_KERNEL=raw.
_lanczos3_pair_elem = cp.ElementwiseKernel(
    in_params=_PAIR_PARAMS,
    out_params="float64 out, float64 out_var",
    operation=r"""
        double value = fill;
        double variance = var_fill;
        if (valid) {
            xrep_lanczos_pair(
                &src[0], &var[0], H, W, x, y, 3, true,
                var_fill, eps, &value, &variance
            );
        }
    """
    + _PAIR_FINISH,
    name="xrep_lanczos3_pair_fp64",
    preamble=_PAIR_PREAMBLE,
)


def reproject_with_variance_cupy(
    source: cp.ndarray,
    source_variance: cp.ndarray,
    x: cp.ndarray,
    y: cp.ndarray,
    valid: cp.ndarray,
    area: cp.ndarray,
    *,
    interpolation: str,
    lanczos_a: int = 3,
    two_a_footprint: bool = True,
    lanczos3_specialized: bool = False,
    area_scaling: bool,
    fill_value: float,
    variance_fill_value: float,
    eps: float = 1e-12,
) -> tuple[cp.ndarray, cp.ndarray]:
    """Reproject an image and its diagonal variance in one launch.

    Each interpolation weight is computed once and applied to the image and,
    squared, to the variance. Validity, both fill values, and relative-area
    scaling (squared for the variance) are applied in the same kernel, with
    the semantics of :func:`cuphoton.xrep.reproject_masked_array`.
    """

    source_shape = _validate_2d_nonempty_array(source, "source")
    variance_shape = _validate_2d_nonempty_array(
        source_variance, "source_variance"
    )
    if variance_shape != source_shape:
        raise ValueError("source and variance must be matching 2D arrays")
    height, width = source_shape
    hout, wout = _validate_mapping_planes(x, y, valid, area)
    if interpolation not in {"bilinear", "lanczos3"}:
        raise ValueError("interpolation must be 'bilinear' or 'lanczos3'")
    radius = 3
    two_a = True
    if interpolation == "lanczos3":
        radius, two_a = _validate_lanczos_window(lanczos_a, two_a_footprint)
    if hout == 0 or wout == 0:
        return (
            cp.empty((hout, wout), dtype=cp.float64),
            cp.empty((hout, wout), dtype=cp.float64),
        )
    args = (
        cp.ascontiguousarray(source, dtype=cp.float64).ravel(),
        cp.ascontiguousarray(source_variance, dtype=cp.float64).ravel(),
        height,
        width,
        x.astype(cp.float64, copy=False),
        y.astype(cp.float64, copy=False),
        valid.astype(cp.bool_, copy=False),
        area.astype(cp.float64, copy=False),
        int(area_scaling),
        float(fill_value),
        float(variance_fill_value),
        float(eps),
    )
    if interpolation == "bilinear":
        return _bilinear_pair_elem(*args)
    if lanczos3_specialized and radius == 3 and two_a:
        return _lanczos3_pair_elem(*args)
    return _lanczos_pair_elem(*args, radius, int(two_a))


# ------------------------------------------------------------------------- #
# Mask propagation (mirrors xrep.interpolation.propagate_mask_or)
# ------------------------------------------------------------------------- #
def propagate_mask_or_cupy(
    source_mask: cp.ndarray,
    x: cp.ndarray,
    y: cp.ndarray,
    *,
    interpolation: str = "bilinear",
    lanczos_a: int = 3,
    two_a_footprint: bool = True,
    invalid_mask_value: int | bool = 1,
) -> cp.ndarray:
    mask = source_mask
    height, width = _validate_2d_nonempty_array(mask, "source_mask")
    out_shape = _validate_mapping_planes(x, y)
    if interpolation not in {"bilinear", "lanczos3"}:
        raise ValueError("interpolation must be 'bilinear' or 'lanczos3'")
    radius = 3
    two_a = True
    if interpolation == "lanczos3":
        radius, two_a = _validate_lanczos_window(lanczos_a, two_a_footprint)

    finite = cp.isfinite(x) & cp.isfinite(y)
    safe_x = cp.where(finite, x, 0.0)
    safe_y = cp.where(finite, y, 0.0)
    x0 = cp.floor(safe_x).astype(cp.int64)
    y0 = cp.floor(safe_y).astype(cp.int64)
    fx = safe_x - x0
    fy = safe_y - y0

    x_contributors: tuple[tuple[int, cp.ndarray], ...]
    y_contributors: tuple[tuple[int, cp.ndarray], ...]
    if interpolation == "bilinear":
        x_contributors = ((0, (1.0 - fx) != 0.0), (1, fx != 0.0))
        y_contributors = ((0, (1.0 - fy) != 0.0), (1, fy != 0.0))
    else:
        start = -(radius - 1) if two_a else -radius
        window = 2 * radius if two_a else 2 * radius + 1
        x_contributors = tuple(
            (
                offset,
                _lanczos_weight_is_nonzero_cupy(
                    offset - fx,
                    radius,
                ),
            )
            for offset in range(start, start + window)
        )
        y_contributors = tuple(
            (
                offset,
                _lanczos_weight_is_nonzero_cupy(
                    offset - fy,
                    radius,
                ),
            )
            for offset in range(start, start + window)
        )

    out = cp.zeros(out_shape, dtype=mask.dtype)
    for offset_y, nonzero_y in y_contributors:
        yy = y0 + offset_y
        cy = cp.clip(yy, 0, height - 1)
        valid_y = nonzero_y & (yy >= 0) & (yy < height)
        for offset_x, nonzero_x in x_contributors:
            xx = x0 + offset_x
            cx = cp.clip(xx, 0, width - 1)
            contributes = finite & valid_y & nonzero_x
            contributes &= (xx >= 0) & (xx < width)
            out |= cp.where(
                contributes,
                mask[cy, cx],
                cp.zeros_like(mask[cy, cx]),
            )

    invalid_value = cp.asarray(invalid_mask_value, dtype=mask.dtype)

    invalid = ~(
        finite
        & (x >= 0.0)
        & (x <= float(width - 1))
        & (y >= 0.0)
        & (y <= float(height - 1))
    )
    return cp.where(invalid, out | invalid_value, out).astype(mask.dtype)


def propagate_mask_or_cupy_raw(
    source_mask: cp.ndarray,
    x: cp.ndarray,
    y: cp.ndarray,
    *,
    interpolation: str = "bilinear",
    lanczos_a: int = 3,
    two_a_footprint: bool = True,
    invalid_mask_value: int | bool = 1,
) -> cp.ndarray:
    """Single-kernel mask propagation for bool and integer mask arrays."""

    mask = cp.asarray(source_mask)
    height, width = _validate_2d_nonempty_array(mask, "source_mask")
    out_shape = _validate_mapping_planes(x, y)
    if interpolation != "bilinear":
        return propagate_mask_or_cupy(
            mask,
            x,
            y,
            interpolation=interpolation,
            lanczos_a=lanczos_a,
            two_a_footprint=two_a_footprint,
            invalid_mask_value=invalid_mask_value,
        )
    kernel = _MASK_OR_RAW_KERNELS.get((mask.dtype.kind, mask.dtype.itemsize))
    if kernel is None:
        return propagate_mask_or_cupy(
            mask,
            x,
            y,
            invalid_mask_value=invalid_mask_value,
        )

    output = cp.empty(out_shape, dtype=mask.dtype)
    n = int(output.size)
    if n == 0:
        return output

    mask_contig = cp.ascontiguousarray(mask).ravel()
    x64 = cp.ascontiguousarray(x.astype(cp.float64, copy=False)).ravel()
    y64 = cp.ascontiguousarray(y.astype(cp.float64, copy=False)).ravel()
    out = output.ravel()
    invalid_value = mask.dtype.type(invalid_mask_value)

    block_size = 128
    grid_size = ((n + block_size - 1) // block_size,)
    kernel(
        grid_size,
        (block_size,),
        (
            mask_contig,
            height,
            width,
            x64,
            y64,
            invalid_value,
            out,
            n,
        ),
    )
    return output


def _lanczos_weight_is_nonzero_cupy(t: cp.ndarray, a: int) -> cp.ndarray:
    """Return the mathematical nonzero support of a Lanczos weight."""

    within_support = cp.abs(t) < float(a)
    sinc_nonzero = (t == 0.0) | (t != cp.trunc(t))
    return within_support & sinc_nonzero
