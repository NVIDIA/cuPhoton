# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
import sys
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from cuphoton.xdr import gds, prefetch, reader
from cuphoton.xdr.gds import HeapReadHandle
from cuphoton.xdr.reader import GpuCompImageReader, _validate_comp_geometry


def test_hardware_read_requires_stream_before_planning(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("planning started for unsupported non-pooled decode")

    monkeypatch.setattr(GpuCompImageReader, "prepare_plan", forbidden)
    comp_reader = object.__new__(GpuCompImageReader)
    with pytest.raises(ValueError, match="requires an explicit stream"):
        comp_reader.read(decompression_backend="hardware")


@pytest.mark.parametrize("decode", [False, True])
def test_hardware_device_heap_requires_keepalive_before_import(
    monkeypatch, decode
):
    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(ValueError, match="requires an explicit keepalive"):
        if decode:
            GpuCompImageReader.decode_from_device_heap(
                None, [], {}, decompression_backend="hardware"
            )
        else:
            GpuCompImageReader.inflate_device_heap(
                None,
                [],
                lengths=[],
                out_bytes=[],
                decompression_backend="hardware",
            )


@pytest.mark.parametrize("use_loader", [False, True])
@pytest.mark.parametrize(
    ("contiguous", "short_read"),
    [(False, False), (True, False), (True, True)],
)
def test_image_reader_validates_output_before_io(
    monkeypatch, use_loader, contiguous, short_read
):
    output = np.zeros((2, 4), dtype=np.int16)
    if not contiguous:
        output = np.zeros((2, 8), dtype=np.int16)[:, ::2]
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "cupy",
        SimpleNamespace(
            dtype=np.dtype,
            cuda=SimpleNamespace(Stream=SimpleNamespace(null=nullcontext())),
        ),
    )

    def pread(out, *, size, file_offset):
        assert out is output
        assert size == output.nbytes
        assert file_offset == 2880
        calls.append("pread")

        def wait():
            calls.append("wait")
            return size - 1 if short_read else size

        return SimpleNamespace(get=wait)

    monkeypatch.setattr(
        gds,
        "open_cufile",
        lambda path: nullcontext(SimpleNamespace(pread=pread)),
    )
    monkeypatch.setattr(
        reader, "byteswap_inplace", lambda *args: calls.append("byteswap")
    )
    image_reader = reader.GpuImageReader(
        SimpleNamespace(
            header={"NAXIS": 2, "BITPIX": 16, "NAXIS1": 4, "NAXIS2": 2},
            _file=SimpleNamespace(name="image.fits"),
            _data_offset=2880,
        )
    )
    loader = (
        SimpleNamespace(_file=lambda: SimpleNamespace(pread=pread))
        if use_loader
        else None
    )
    if short_read:
        with pytest.raises(OSError, match="xDR read size differs"):
            image_reader.read(out=output, loader=loader)
        assert calls == ["pread", "wait"]
    elif contiguous:
        assert image_reader.read(out=output, loader=loader) is output
        assert calls == ["pread", "wait", "byteswap"]
    else:
        with pytest.raises(
            ValueError, match="out buffer must be C-contiguous"
        ):
            image_reader.read(out=output, loader=loader)
        assert calls == []


@pytest.mark.parametrize(
    ("data", "bzero"),
    [
        # Astropy writes the FITS unsigned convention, BZERO = 2**31.
        (np.array([[0, 2**24 + 1, 2**32 - 1]], dtype=np.uint32), None),
        (np.array([[2**24 + 1, -3]], dtype=np.int32), 0.5),
    ],
)
def test_image_reader_scales_int32_images_without_rounding(
    tmp_path, data, bzero
):
    cp = pytest.importorskip("cupy")
    kvikio = pytest.importorskip("kvikio")
    defaults = pytest.importorskip("kvikio.defaults")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("CUDA device unavailable")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA runtime unavailable")
    from astropy.io import fits

    from cuphoton.xdr import GpuImageReader

    hdu = fits.ImageHDU(data)
    if bzero is not None:
        hdu.header["BZERO"] = bzero
    path = tmp_path / "image.fits"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)

    with (
        defaults.set("compat_mode", kvikio.CompatMode.ON),
        fits.open(path) as hdus,
    ):
        # Read on the GPU first: loading .data makes Astropy rewrite the
        # in-memory header (BITPIX -64, no BZERO) for non-integer scaling.
        actual = cp.asnumpy(GpuImageReader(hdus[1]).read())
        expected = np.asarray(hdus[1].data, dtype=np.float64)

    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("decode_fails", [False, True])
@pytest.mark.parametrize("sync_fails", [False, True])
@pytest.mark.parametrize("owns_loader", [False, True])
def test_comp_reader_retains_buffers_through_completion(
    monkeypatch, decode_fails, sync_fails, owns_loader
):
    class Device:
        def __init__(self, device_id=2):
            self.id = device_id

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Stream:
        done = False

        def __init__(self):
            self.synchronize_calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def synchronize(self):
            self.synchronize_calls += 1
            # Input and caller output must survive even if decode fails.
            assert "device-input" in keepalives[0]
            assert "caller-output" in keepalives[0]
            if sync_fails:
                raise RuntimeError("synchronize failed")
            self.done = True

    class Handle:
        def wait(self):
            return "device-input", "relative-offsets"

    class Loader:
        closed = False

        def load_tiles_async(self, offsets, lengths):
            return Handle()

        def close(self):
            self.closed = True

    loader = Loader()
    stream = Stream()
    quarantine = []
    keepalives = []
    monkeypatch.setattr(prefetch, "_UNRESOLVED_GPU_BATCHES", quarantine)
    monkeypatch.setitem(
        sys.modules,
        "cupy",
        SimpleNamespace(
            cuda=SimpleNamespace(
                Stream=SimpleNamespace(null=None), Device=Device
            )
        ),
    )
    monkeypatch.setattr(
        GpuCompImageReader,
        "prepare_plan",
        lambda self, section=None: {
            "sel_abs_offsets": "absolute-offsets",
            "sel_lengths": "lengths",
        },
    )
    monkeypatch.setattr(reader, "GdsHeapLoader", lambda path: loader)

    def decode(d_concat, rel_offsets, plan, **kwargs):
        keepalives.append(kwargs["keepalive"])
        kwargs["keepalive"].append("decode-scratch")
        if decode_fails:
            raise ValueError("decode failed")
        return "decoded"

    monkeypatch.setattr(
        GpuCompImageReader,
        "decode_from_device_heap",
        staticmethod(decode),
    )
    comp_reader = object.__new__(GpuCompImageReader)
    comp_reader.path = "test.fits"
    kwargs = dict(
        loader=None if owns_loader else loader,
        stream=stream,
        out="caller-output",
    )
    if decode_fails:
        with pytest.raises(ValueError, match="decode failed"):
            comp_reader.read(**kwargs)
    elif sync_fails:
        with pytest.raises(RuntimeError, match="synchronize failed"):
            comp_reader.read(**kwargs)
    else:
        assert comp_reader.read(**kwargs) == "decoded"

    assert stream.synchronize_calls == 1
    assert loader.closed is owns_loader
    if sync_fails:
        assert len(quarantine) == 1
        assert quarantine[0].device_id == 2
        assert quarantine[0].keepalive is keepalives[0]
        assert "decode-scratch" in quarantine[0].keepalive
        # Both standalone and batched reads must respect the same gate.
        with pytest.raises(RuntimeError, match="previous xDR GPU work"):
            comp_reader.read(**kwargs)
        assert len(keepalives) == 1
    else:
        assert quarantine == []


@pytest.mark.parametrize(
    ("error_type", "error_stage"),
    [
        (KeyboardInterrupt, "load"),
        (KeyboardInterrupt, "wait"),
        (KeyboardInterrupt, "decode"),
        (SystemExit, "load"),
        (SystemExit, "wait"),
        (SystemExit, "decode"),
        (RuntimeError, "load"),
        (RuntimeError, "wait"),
    ],
)
@pytest.mark.parametrize("owns_loader", [False, True])
@pytest.mark.parametrize("use_stream", [False, True])
def test_comp_reader_early_failure_quarantines_without_waiting(
    monkeypatch, error_type, error_stage, owns_loader, use_stream
):
    error = error_type("failed during " + error_stage)
    quarantine = []
    output = object()
    device_input = object()
    decode_scratch = object()
    failed = False
    partial_owner_refs = []

    class PartialReadOwner:
        pass

    def maybe_fail(stage):
        nonlocal failed
        if stage == error_stage and not failed:
            failed = True
            raise error

    class Device:
        def __init__(self, device_id=2):
            self.id = device_id

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    class Stream:
        done = False
        synchronize_calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def synchronize(self):
            self.synchronize_calls += 1
            self.done = True

    class Handle:
        done = False

        def wait(self):
            maybe_fail("wait")
            self.done = True
            return device_input, "relative-offsets"

    handle = Handle()

    class Loader:
        closed = False
        load_calls = 0

        def load_tiles_async(self, offsets, lengths):
            self.load_calls += 1
            if error_stage == "load" and not failed:
                partial_owner = PartialReadOwner()
                partial_owner_refs.append(weakref.ref(partial_owner))
            maybe_fail("load")
            return handle

        def close(self):
            self.closed = True

    loader = Loader()
    loaders = [loader]
    loader_creations = 0

    def make_loader(path):
        nonlocal loader_creations
        loader_creations += 1
        if loader_creations == 1:
            return loader
        new_loader = Loader()
        loaders.append(new_loader)
        return new_loader

    def load_count():
        return sum(item.load_calls for item in loaders)

    stream = Stream()
    monkeypatch.setattr(prefetch, "_UNRESOLVED_GPU_BATCHES", quarantine)
    monkeypatch.setitem(
        sys.modules,
        "cupy",
        SimpleNamespace(
            cuda=SimpleNamespace(
                Device=Device, Stream=SimpleNamespace(null=stream)
            )
        ),
    )
    monkeypatch.setattr(reader, "GdsHeapLoader", make_loader)
    monkeypatch.setattr(
        GpuCompImageReader,
        "prepare_plan",
        lambda *args, **kwargs: {
            "sel_abs_offsets": "absolute-offsets",
            "sel_lengths": "lengths",
        },
    )

    def decode(*args, **kwargs):
        if kwargs.get("keepalive") is not None:
            kwargs["keepalive"].append(decode_scratch)
        maybe_fail("decode")
        return output

    monkeypatch.setattr(
        GpuCompImageReader, "decode_from_device_heap", staticmethod(decode)
    )
    comp_reader = object.__new__(GpuCompImageReader)
    comp_reader.path = "test.fits"
    kwargs = dict(
        loader=None if owns_loader else loader,
        stream=stream if use_stream else None,
        out=output,
    )

    with pytest.raises(error_type) as exc_info:
        comp_reader.read(**kwargs)

    assert exc_info.value is error
    error.__traceback__ = None
    del exc_info
    gc.collect()
    assert stream.synchronize_calls == 0
    assert loader.closed is (owns_loader and error_stage == "decode")
    assert len(quarantine) == 1
    completion = quarantine[0]
    assert completion.actively_awaited is False
    assert completion.device_id == 2
    assert output in completion.keepalive
    if error_stage != "load":
        assert handle in completion.keepalive
    if error_stage == "decode":
        assert device_input in completion.keepalive
        if use_stream:
            assert decode_scratch in completion.keepalive
    if error_stage == "load":
        assert len(partial_owner_refs) == 1
        assert partial_owner_refs[0]() is not None

    with pytest.raises(RuntimeError, match="previous xDR GPU work"):
        comp_reader.read(**kwargs)
    assert load_count() == 1
    assert stream.synchronize_calls == 0
    assert quarantine == [completion]

    stream.done = True
    if error_stage != "decode":
        with pytest.raises(RuntimeError, match="previous xDR GPU work"):
            comp_reader.read(**kwargs)
        assert load_count() == 1
        assert quarantine == [completion]
        assert stream.synchronize_calls == 0
        assert loader.closed is False
        handle.done = True
        if error_stage == "load":
            # The load never returned its handle: even an idle CUDA stream
            # cannot establish completion of the unknown partial I/O.
            with pytest.raises(RuntimeError, match="previous xDR GPU work"):
                comp_reader.read(**kwargs)
            assert load_count() == 1
            assert quarantine == [completion]
            assert completion.actively_awaited is False
            assert loader.closed is False
            return

    assert comp_reader.read(**kwargs) is output
    assert load_count() == 2
    assert stream.synchronize_calls == int(use_stream)
    assert quarantine == []


def test_heap_read_handle_done_checks_all_futures_without_waiting():
    class Future:
        get_calls = 0

        def __init__(self, ready):
            self.ready = ready

        def done(self):
            return self.ready

        def get(self):
            self.get_calls += 1
            return 4

    first = Future(True)
    second = Future(False)
    handle = HeapReadHandle(
        "device-input", "offsets", [(first, 4), (second, 4)]
    )
    assert handle.done is False
    first.ready, second.ready = False, True
    assert handle.done is False
    first.ready = True
    assert handle.done is True
    assert first.get_calls == second.get_calls == 0

    assert handle.wait() == ("device-input", "offsets")
    assert first.get_calls == second.get_calls == 1
    first.ready = second.ready = False
    assert handle.done is True
    assert HeapReadHandle("empty-input", "offsets", []).done is True


def test_inflate_device_heap_uses_native_pool_for_event_keepalive(
    monkeypatch,
):
    class NullStream:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    captured = {}

    def decompress(*args, **kwargs):
        captured.update(kwargs)
        return "pixels", "offsets"

    monkeypatch.setitem(
        sys.modules,
        "cupy",
        SimpleNamespace(
            cuda=SimpleNamespace(Stream=SimpleNamespace(null=NullStream()))
        ),
    )
    monkeypatch.setattr(reader, "gpu_gzip_decompress_batch", decompress)
    keepalive = []

    result = GpuCompImageReader.inflate_device_heap(
        "device-bytes",
        [0],
        lengths=[20],
        out_bytes=[1],
        keepalive=keepalive,
        header_sizes=[10],
    )

    assert result == ("pixels", "offsets")
    assert captured["header_sizes"] == [10]
    assert captured["use_native_pool"] is True
    assert captured["keepalive"] is keepalive


@pytest.mark.parametrize(
    ("data_shape", "tile_shape"),
    [
        ((100, 100), (0, 64)),
        ((100, 100), (64, 0)),
        ((100, 100), (-1, 64)),
        ((0, 100), (64, 64)),
        ((100, -5), (64, 64)),
    ],
)
def test_comp_geometry_rejects_nonpositive_dims(data_shape, tile_shape):
    with pytest.raises(ValueError, match="must be positive"):
        _validate_comp_geometry(data_shape, tile_shape)


def test_comp_geometry_accepts_positive_dims_case():
    _validate_comp_geometry((100, 100), (64, 64))


@pytest.mark.parametrize("io_complete", [False, True])
def test_read_completion_requires_io_before_cuda_wait(io_complete):
    from cuphoton.xdr.reader import _ReadCompletion

    waits = []

    class Stream:
        def synchronize(self):
            waits.append("cuda")

    completion = _ReadCompletion(Stream())
    completion.io_complete = io_complete
    if io_complete:
        completion.synchronize()
        assert waits == ["cuda"]
    else:
        with pytest.raises(RuntimeError, match="GDS I/O completes"):
            completion.synchronize()
        assert waits == []


@pytest.mark.parametrize(
    ("data_shape", "tile_shape", "section", "match"),
    [
        (
            (0, 16),
            (4, 4),
            None,
            "all dimensions must be positive",
        ),
        (
            (16, 16),
            (-1, 4),
            None,
            "all dimensions must be positive",
        ),
        (
            (1, 2**31 + 1),
            (1, 16384),
            None,
            "output dimensions exceed supported int32 range",
        ),
        (
            (2**31 + 1, 1),
            (16384, 1),
            None,
            "output dimensions exceed supported int32 range",
        ),
        (
            (2**32, 2**32),
            (1, 1),
            (slice(0, 1), slice(0, 1)),
            "tile grid size exceeds int64",
        ),
        (
            (1, 2**31 + 1),
            (1, 2**31 + 1),
            (slice(0, 1), slice(0, 1)),
            "tile full width exceeds supported int32 range",
        ),
        (
            (2**31 + 1, 1),
            (2**31 + 1, 1),
            (slice(2**31, 2**31 + 1), slice(0, 1)),
            "tile source row offset exceeds supported int32 range",
        ),
        (
            (2**31, 2**31),
            (2**31, 2**31),
            (slice(0, 1), slice(0, 1)),
            "tile byte size exceeds int64",
        ),
    ],
)
def test_tile_grid_2d_rejects_int32_and_int64_overflows(
    data_shape, tile_shape, section, match
):
    comp_reader = object.__new__(GpuCompImageReader)
    comp_reader.data_shape = data_shape
    comp_reader.tile_shape = tile_shape
    comp_reader.itemsize = 4
    with pytest.raises(ValueError, match=match):
        comp_reader._tile_grid_2d(section=section)


def test_tile_grid_2d_allows_small_roi_across_int32_column_boundary():
    comp_reader = object.__new__(GpuCompImageReader)
    comp_reader.data_shape = (1, 2**31 + 1)
    comp_reader.tile_shape = (1, 16384)
    comp_reader.itemsize = 4
    grid = comp_reader._tile_grid_2d(
        section=(slice(0, 1), slice(2**31 - 8, 2**31 + 1))
    )
    (
        tile_idx,
        origins_r,
        origins_c,
        heights,
        widths,
        out_bytes,
        sr,
        sc,
        shape,
    ) = grid
    assert shape == (1, 9)
    np.testing.assert_array_equal(tile_idx, [131071, 131072])
    np.testing.assert_array_equal(origins_r, [0, 0])
    np.testing.assert_array_equal(origins_c, [0, 8])
    np.testing.assert_array_equal(heights, [1, 1])
    np.testing.assert_array_equal(widths, [8, 1])
    np.testing.assert_array_equal(out_bytes, [16384 * 4, 4])
    np.testing.assert_array_equal(sr, [0, 0])
    np.testing.assert_array_equal(sc, [16384 - 8, 0])


def test_tile_grid_2d_roi_planning_is_o_roi_on_large_unit_grid():
    comp_reader = object.__new__(GpuCompImageReader)
    comp_reader.data_shape = (2**31, 2**31)
    comp_reader.tile_shape = (1, 1)
    comp_reader.itemsize = 4
    (
        tile_idx,
        origins_r,
        origins_c,
        heights,
        widths,
        out_bytes,
        sr,
        sc,
        shape,
    ) = comp_reader._tile_grid_2d(
        section=(slice(2**31 - 2, 2**31), slice(2**31 - 2, 2**31))
    )
    assert shape == (2, 2)
    base = (2**31 - 2) * (2**31) + (2**31 - 2)
    np.testing.assert_array_equal(
        tile_idx,
        [base, base + 1, base + 2**31, base + 2**31 + 1],
    )
    np.testing.assert_array_equal(origins_r, [0, 0, 1, 1])
    np.testing.assert_array_equal(origins_c, [0, 1, 0, 1])
    np.testing.assert_array_equal(heights, [1, 1, 1, 1])
    np.testing.assert_array_equal(widths, [1, 1, 1, 1])
    np.testing.assert_array_equal(out_bytes, [4, 4, 4, 4])
    np.testing.assert_array_equal(sr, [0, 0, 0, 0])
    np.testing.assert_array_equal(sc, [0, 0, 0, 0])


def test_prepare_plan_populates_tile_full_widths_for_roi():
    comp_reader = object.__new__(GpuCompImageReader)
    comp_reader.data_shape = (4, 10)
    comp_reader.tile_shape = (2, 4)
    comp_reader.itemsize = 4
    comp_reader.compression_type = "GZIP_2"
    comp_reader.dtype_char = "i4"
    comp_reader.zbitpix = 32
    comp_reader.quantized = False
    comp_reader.abs_offsets = np.arange(6, dtype=np.int64) * 100
    comp_reader.lengths = np.full(6, 32, dtype=np.int64)

    plan = comp_reader.prepare_plan(section=(slice(1, 4), slice(3, 10)))
    assert plan["out_shape"] == (3, 7)
    np.testing.assert_array_equal(plan["tile_idx"], [0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(plan["tile_full_w"], [4, 4, 2, 4, 4, 2])
    assert plan["tile_full_w"].dtype == np.int32
    np.testing.assert_array_equal(plan["out_bytes"], [32, 32, 16, 32, 32, 16])


def _install_fake_cupy(monkeypatch):
    from cuphoton.xdr import kernels

    launches = []
    sources = {}

    class SpyKernel:
        def __init__(self, src, name):
            self.name = name
            sources[name] = src

        def __call__(self, grid, block, args):
            launches.append((self.name, grid, block, args))

    fake_cupy = SimpleNamespace(
        RawKernel=SpyKernel,
        int32=np.int32,
        int64=np.int64,
        float32=np.float32,
        float64=np.float64,
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    for fn in (
        kernels._scatter_tiles_2d_kernel,
        kernels._scatter_native_tiles_2d_kernel,
        kernels._unshuffle_gzip2_kernel,
        kernels._dequantize_int_to_float_kernel,
    ):
        fn.cache_clear()
    return kernels, launches, sources


def _clear_kernel_caches(kernels):
    for fn in (
        kernels._scatter_tiles_2d_kernel,
        kernels._scatter_native_tiles_2d_kernel,
        kernels._unshuffle_gzip2_kernel,
        kernels._dequantize_int_to_float_kernel,
    ):
        fn.cache_clear()


def test_xdr_kernels_skip_zero_tile_launches_and_use_64bit_indexing(
    monkeypatch,
):
    kernels, launches, sources = _install_fake_cupy(monkeypatch)
    try:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_f64 = np.empty(0, dtype=np.float64)
        empty_u8 = np.empty(0, dtype=np.uint8)
        out_i4 = np.empty((2, 2), dtype=np.int32)
        out_f4 = np.empty((2, 2), dtype=np.float32)

        kernels.scatter_tiles_2d(
            empty_u8,
            out_i4,
            empty_i64,
            empty_i64,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            4,
            shuffled=True,
        )
        kernels.scatter_native_tiles_2d(
            empty_u8,
            out_i4,
            empty_i64,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            4,
        )
        kernels.unshuffle_gzip2_tiles(
            empty_u8, empty_u8, empty_i64, empty_i64, 4
        )
        kernels.dequantize_int_to_float(
            out_i4,
            out_f4,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_f64,
            empty_f64,
        )
        assert launches == []

        # Verify non-empty launches pass exact 64-bit scalar types and order.
        tiles_u8 = np.empty(16, dtype=np.uint8)
        interleaved_u8 = np.empty(16, dtype=np.uint8)
        one_i64 = np.array([0], dtype=np.int64)
        len_i64 = np.array([16], dtype=np.int64)
        one_i32 = np.array([0], dtype=np.int32)
        dim_i32 = np.array([2], dtype=np.int32)
        one_f64 = np.array([1.0], dtype=np.float64)
        guard = (100, 200, 300)

        kernels.scatter_tiles_2d(
            tiles_u8,
            out_i4,
            one_i64,
            len_i64,
            one_i32,
            one_i32,
            dim_i32,
            dim_i32,
            one_i32,
            one_i32,
            dim_i32,
            4,
            shuffled=True,
            decode_guard=guard,
        )
        kernels.scatter_native_tiles_2d(
            tiles_u8,
            out_i4,
            one_i64,
            one_i32,
            one_i32,
            dim_i32,
            dim_i32,
            one_i32,
            one_i32,
            dim_i32,
            4,
        )
        kernels.unshuffle_gzip2_tiles(
            tiles_u8, interleaved_u8, one_i64, len_i64, 4
        )
        kernels.dequantize_int_to_float(
            out_i4,
            out_f4,
            one_i32,
            one_i32,
            dim_i32,
            dim_i32,
            one_f64,
            one_f64,
            decode_guard=guard,
        )

        assert len(launches) == 4
        name, grid, block, args = launches[0]
        assert name == "scatter_fits_tiles_4_1_1"
        assert grid == (1,) and block == (256,)
        assert len(args) == 18
        assert type(args[1]) is np.int64 and args[1] == 16
        assert type(args[3]) is np.int64 and args[3] == 2
        assert type(args[4]) is np.int64 and args[4] == 2
        assert type(args[14]) is np.int64 and args[14] == 8
        assert [type(a) for a in args[15:]] == [np.uint64] * 3
        assert tuple(int(a) for a in args[15:]) == guard

        name, grid, block, args = launches[1]
        assert name == "scatter_tiles_4"
        assert grid == (1,) and block == (256,)
        assert len(args) == 14
        assert type(args[1]) is np.int64 and args[1] == 16
        assert type(args[3]) is np.int64 and args[3] == 2
        assert type(args[4]) is np.int64 and args[4] == 2
        assert type(args[13]) is np.int64 and args[13] == 8

        name, grid, block, args = launches[2]
        assert name == "unshuffle_gzip2_4"
        assert grid == (1,) and block == (256,)
        assert len(args) == 5
        assert type(args[2]) is np.int64 and args[2] == 16

        name, grid, block, args = launches[3]
        assert name == "dequantize_tiles_i4_f4_1"
        assert grid == (1,) and block == (256,)
        assert len(args) == 14
        assert type(args[2]) is np.int64 and args[2] == 2
        assert type(args[3]) is np.int64 and args[3] == 2
        assert type(args[10]) is np.int64 and args[10] == 2
        assert [type(a) for a in args[11:]] == [np.uint64] * 3
        assert tuple(int(a) for a in args[11:]) == guard

        # Verify generated CUDA sources use 64-bit indexing and bounds.
        for name, src in sources.items():
            if name.startswith(("scatter_", "dequantize_")):
                assert "const long long total = h * w;" in src
                assert "for (long long i = threadIdx.x; i < total;" in src
                assert "r0 + h > out_height" in src
                assert "c0 + w > out_width" in src
            if name.startswith("scatter_fits_tiles_"):
                assert "src_off > tiles_nbytes - src_len" in src
                assert "max_src_linear >= n_pixels" in src
            if name.startswith("scatter_tiles_"):
                assert (
                    "avail_pixels = (tiles_nbytes - src_off) / ITEMSIZE;"
                    in src
                )
                assert "max_src_linear >= avail_pixels" in src
            if name.startswith("unshuffle_gzip2_"):
                assert "off > nbytes - total" in src
    finally:
        _clear_kernel_caches(kernels)


@pytest.mark.parametrize(
    "wrapper_name",
    [
        "scatter_tiles_2d",
        "scatter_native_tiles_2d",
        "unshuffle_gzip2_tiles",
        "dequantize_int_to_float",
    ],
)
def test_xdr_kernels_reject_tile_count_above_cuda_grid_limit(
    monkeypatch, wrapper_name
):
    kernels, launches, _ = _install_fake_cupy(monkeypatch)
    try:
        fake_tiles = SimpleNamespace(size=2**31)
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_f64 = np.empty(0, dtype=np.float64)
        empty_u8 = np.empty(0, dtype=np.uint8)
        out_i4 = np.empty((2, 2), dtype=np.int32)
        out_f4 = np.empty((2, 2), dtype=np.float32)

        with pytest.raises(ValueError, match="exceeds CUDA grid limit"):
            if wrapper_name == "scatter_tiles_2d":
                kernels.scatter_tiles_2d(
                    empty_u8,
                    out_i4,
                    fake_tiles,
                    empty_i64,
                    empty_i32,
                    empty_i32,
                    empty_i32,
                    empty_i32,
                    empty_i32,
                    empty_i32,
                    empty_i32,
                    4,
                    shuffled=False,
                )
            elif wrapper_name == "scatter_native_tiles_2d":
                kernels.scatter_native_tiles_2d(
                    empty_u8,
                    out_i4,
                    fake_tiles,
                    empty_i32,
                    empty_i32,
                    empty_i32,
                    empty_i32,
                    empty_i32,
                    empty_i32,
                    empty_i32,
                    4,
                )
            elif wrapper_name == "unshuffle_gzip2_tiles":
                kernels.unshuffle_gzip2_tiles(
                    empty_u8, empty_u8, fake_tiles, empty_i64, 4
                )
            else:
                kernels.dequantize_int_to_float(
                    out_i4,
                    out_f4,
                    fake_tiles,
                    empty_i32,
                    empty_i32,
                    empty_i32,
                    empty_f64,
                    empty_f64,
                )
        assert launches == []
    finally:
        _clear_kernel_caches(kernels)


def test_xdr_kernels_validate_output_strides_and_unshuffle_sizes(monkeypatch):
    kernels, launches, _ = _install_fake_cupy(monkeypatch)
    try:
        one_i64 = np.array([0], dtype=np.int64)
        len_i64 = np.array([16], dtype=np.int64)
        one_i32 = np.array([0], dtype=np.int32)
        tiles_u8 = np.empty(16, dtype=np.uint8)
        base = np.empty((4, 4), dtype=np.int32)
        neg_stride_out = base[::-1, :]
        overlapping_row_out = np.lib.stride_tricks.as_strided(
            base, shape=(2, 4), strides=(4, 4)
        )
        one_d_out = np.empty(4, dtype=np.int32)

        for bad_out, match in [
            (one_d_out, "output array must be 2D"),
            (neg_stride_out, "output row stride"),
            (overlapping_row_out, "output row stride"),
        ]:
            with pytest.raises(ValueError, match=match):
                kernels.scatter_tiles_2d(
                    tiles_u8,
                    bad_out,
                    one_i64,
                    len_i64,
                    one_i32,
                    one_i32,
                    one_i32,
                    one_i32,
                    one_i32,
                    one_i32,
                    one_i32,
                    4,
                    shuffled=False,
                )
            with pytest.raises(ValueError, match=match):
                kernels.scatter_native_tiles_2d(
                    tiles_u8,
                    bad_out,
                    one_i64,
                    one_i32,
                    one_i32,
                    one_i32,
                    one_i32,
                    one_i32,
                    one_i32,
                    one_i32,
                    4,
                )

        with pytest.raises(ValueError, match="must have the same size"):
            kernels.unshuffle_gzip2_tiles(
                np.empty(16, dtype=np.uint8),
                np.empty(8, dtype=np.uint8),
                one_i64,
                len_i64,
                4,
            )
        assert launches == []
    finally:
        _clear_kernel_caches(kernels)
