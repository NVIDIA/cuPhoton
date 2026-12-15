# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gzip
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from cuphoton.core import fits_io
from cuphoton.core.fits_options import merge_xdr_options


@pytest.mark.parametrize(
    ("gzip_decoder", "decompression_backend"),
    [
        ("auto", "auto"),
        ("auto", "cuda"),
        ("gzip", "auto"),
        ("gzip", "cuda"),
        ("deflate", "auto"),
        ("deflate", "cuda"),
        ("auto", "hardware"),
        ("gzip", "hardware"),
    ],
)
@pytest.mark.parametrize("postprocess", ["fused", "separate"])
def test_xdr_options_reach_batch_dispatch(
    tmp_path, monkeypatch, postprocess, gzip_decoder, decompression_backend
):
    import cuphoton.xdr as xdr

    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    path = _write(tmp_path, data, compression="GZIP_2")
    observed = {}

    def batch(paths, hdus, **options):
        observed.update(options)
        return [data[None]]

    monkeypatch.setattr(fits_io, "_xdr_available", lambda: True)
    monkeypatch.setattr(xdr, "batch_to_device_stream", batch)
    result = fits_io.read_fits_images(
        path,
        [1],
        reader="xdr",
        device=True,
        xdr_options={
            "postprocess": postprocess,
            "gzip_decoder": gzip_decoder,
            "decompression_backend": decompression_backend,
        },
    )
    assert observed["postprocess"] == postprocess
    assert observed["gzip_decoder"] == gzip_decoder
    assert observed["decompression_backend"] == decompression_backend
    assert result.metadata()["xdr_options"] == {
        "postprocess": postprocess,
        "gzip_decoder": gzip_decoder,
        "decompression_backend": decompression_backend,
    }
    np.testing.assert_array_equal(result.arrays[0], data)


@pytest.mark.parametrize(
    "options",
    [
        "fused",
        {"unknown": "auto"},
        {"postprocess": True},
        {"gzip_decoder": "deflate", "decompression_backend": "hardware"},
    ],
)
def test_invalid_xdr_options_fail_before_input_access(tmp_path, options):
    with pytest.raises(ValueError, match="xDR|xdr_options"):
        fits_io.read_fits_images(
            tmp_path / "missing.fits", [1], xdr_options=options
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_merged_xdr_options_reject_incompatible_decoder(reverse):
    options = [
        {"gzip_decoder": "deflate"},
        {"decompression_backend": "hardware"},
    ]
    if reverse:
        options.reverse()
    with pytest.raises(
        ValueError, match="requires gzip_decoder='auto' or 'gzip'"
    ):
        merge_xdr_options(*options)


def _write(tmp_path, array, *, compression=None, blank=None, **kwargs):
    path = tmp_path / "images.fits"
    hdu = (
        fits.ImageHDU(array, **kwargs)
        if compression is None
        else fits.CompImageHDU(
            array, compression_type=compression, quantize_level=0, **kwargs
        )
    )
    if blank is not None:
        hdu.header["BLANK"] = blank
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    return path


@pytest.mark.parametrize("compression", [None, "GZIP_1", "GZIP_2"])
@pytest.mark.parametrize(
    "dtype", ["i2", "i4", "i8", "u2", "u4", "u8", "f4", "f8"]
)
def test_host_matches_astropy_dtype_bits_and_section(
    tmp_path, compression, dtype
):
    array = np.arange(35, dtype=dtype).reshape(5, 7)
    if array.dtype.kind == "f":
        array[0, 0], array[0, 1] = -0.0, np.nan
    if dtype == "u8":
        array[-1, -1] = 2**63 + 17
    path = _write(tmp_path, array, compression=compression)
    info = fits_io.inspect_fits_image(path)
    with fits.open(path, memmap=False) as source:
        oracle = np.array(
            source[1].data, dtype=source[1].data.dtype.newbyteorder("=")
        )
    result = fits_io.read_fits_images(path, [1, 1])
    assert info.dtype == oracle.dtype
    assert result.arrays[0].tobytes() == oracle.tobytes()
    assert result.arrays[0] is result.arrays[1]
    section = (slice(1, 4), slice(2, 6))
    crop = fits_io.read_fits_images(path, [1], section=section)
    assert crop.arrays[0].tobytes() == oracle[section].tobytes()
    assert crop.metadata()["hdus"][0]["shape"] == [3, 4]


@pytest.mark.parametrize("bitpix", [8, 16, 32, 64, -32, -64])
def test_scaled_images_keep_astropy_semantics(tmp_path, bitpix):
    dtype = fits_io._BITPIX_DTYPES[bitpix]
    data = np.arange(12, dtype=dtype).reshape(3, 4)
    header = fits.Header({"BSCALE": 1.125, "BZERO": 128.25})
    path = _write(tmp_path, data, header=header)
    # Astropy constructors normalize scaling cards; set the stored header.
    with fits.open(
        path, mode="update", do_not_scale_image_data=True
    ) as source:
        source[1].header["BSCALE"] = 1.125
        source[1].header["BZERO"] = 128.25
    result = fits_io.read_fits_images(path, [1], reader="auto")
    with fits.open(path, memmap=False) as source:
        oracle = source[1].data
    np.testing.assert_array_equal(result.arrays[0], oracle)
    assert result.arrays[0].dtype == oracle.dtype.newbyteorder("=")
    assert result.reader == "astropy"
    assert "scaling" in result.fallback_reason


@pytest.mark.parametrize("dtype", ["i2", "i4", "i8"])
def test_blank_pixels_fall_back_before_gpu_probe(
    tmp_path, monkeypatch, dtype
):
    path = _write(tmp_path, np.arange(12, dtype=dtype).reshape(3, 4))
    with fits.open(path, mode="update") as source:
        source[1].header["BLANK"] = 3
    monkeypatch.setattr(
        fits_io, "_xdr_available", lambda: pytest.fail("GPU probe")
    )
    result = fits_io.read_fits_images(path, [1], reader="auto")
    assert np.isnan(result.arrays[0][0, 3])
    assert "BLANK" in result.fallback_reason
    with pytest.raises(ValueError, match="BLANK"):
        fits_io.read_fits_images(path, [1], reader="xdr")


def _astropy_oracle(path, section):
    # Decoding an image changes the HDU's state, so each read opens the file
    # again.
    with fits.open(path, memmap=False) as source:
        full = np.array(source[1].data)
    with fits.open(path, memmap=False) as source:
        return full, np.array(source[1].section[section])


@pytest.mark.parametrize("compression", [None, "GZIP_1", "RICE_1"])
@pytest.mark.parametrize("dtype", ["u2", "u4", "u8"])
def test_unsigned_image_with_blank_matches_astropy(
    tmp_path, compression, dtype
):
    if compression == "RICE_1" and dtype == "u8":
        pytest.skip("RICE_1 does not store 64-bit integers")
    array = np.arange(35, dtype=dtype).reshape(5, 7)
    bits = array.dtype.itemsize * 8
    # BLANK holds the stored value: the unsigned pixel minus BZERO.
    path = _write(
        tmp_path,
        array,
        compression=compression,
        blank=int(array[0, 3]) - (1 << (bits - 1)),
    )
    section = (slice(0, 3), slice(2, 6))
    oracle, oracle_section = _astropy_oracle(path, section)

    info = fits_io.inspect_fits_images(path)[0]
    result = fits_io.read_fits_images(path, [1], reader="auto")
    cutout = fits_io.read_fits_images(path, [1], section=section)

    # Astropy releases differ on this layout: unsigned integers, or floats
    # with NaN at the null. The inventory and both reads follow the release.
    assert info.dtype == oracle.dtype.newbyteorder("=")
    assert "BLANK" in info.xdr_unsupported_reason
    assert result.reader == "astropy"
    assert "BLANK" in result.fallback_reason
    np.testing.assert_array_equal(result.arrays[0], oracle)
    assert result.arrays[0].dtype == info.dtype
    np.testing.assert_array_equal(cutout.arrays[0], oracle_section)
    assert cutout.arrays[0].dtype == info.dtype
    if oracle.dtype.kind == "f":
        assert np.isnan(result.arrays[0][0, 3])
        assert info.dtype == np.dtype("f4" if bits == 16 else "f8")


@pytest.mark.filterwarnings("ignore::astropy.io.fits.verify.VerifyWarning")
@pytest.mark.parametrize("dtype", ["u2", "i2"])
def test_non_integer_blank_card_is_ignored_like_astropy(tmp_path, dtype):
    array = np.arange(35, dtype=dtype).reshape(5, 7)
    path = _write(tmp_path, array, blank=3.0)
    oracle, _ = _astropy_oracle(path, (slice(0, 3), slice(2, 6)))

    info = fits_io.inspect_fits_images(path)[0]
    result = fits_io.read_fits_images(path, [1])

    assert oracle.dtype.kind == array.dtype.kind
    assert info.dtype == array.dtype
    np.testing.assert_array_equal(result.arrays[0], array)


@pytest.mark.parametrize("floats", [True, False])
@pytest.mark.parametrize("dtype", ["u2", "u4", "u8"])
def test_unsigned_blank_dtype_follows_astropy_release(
    monkeypatch, floats, dtype
):
    monkeypatch.setattr(
        fits_io, "_unsigned_blank_decodes_as_float", lambda: floats
    )
    bits = np.dtype(dtype).itemsize * 8
    header = fits.Header(
        {"BITPIX": bits, "BZERO": 1 << (bits - 1), "BLANK": 0}
    )
    expected = ("f4" if bits == 16 else "f8") if floats else dtype
    assert fits_io._logical_dtype(header) == np.dtype(expected)
    del header["BLANK"]
    assert fits_io._logical_dtype(header) == np.dtype(dtype)


def test_unsigned_blank_probe_matches_a_file_read(tmp_path):
    array = np.arange(12, dtype="u2").reshape(3, 4)
    path = _write(tmp_path, array, blank=-32768)
    oracle, _ = _astropy_oracle(path, (slice(0, 1), slice(0, 1)))
    assert fits_io._unsigned_blank_decodes_as_float() == (
        oracle.dtype.kind == "f"
    )


def test_unsigned_blank_probe_ignores_global_uint_setting():
    probe = fits_io._unsigned_blank_decodes_as_float
    probe.cache_clear()
    try:
        with fits.conf.set_temp("enable_uint", False):
            answer = probe()
        probe.cache_clear()
        assert answer == probe()
    finally:
        probe.cache_clear()


def test_metadata_never_accesses_pixels_or_table_data(tmp_path, monkeypatch):
    path = _write(tmp_path, np.ones((3, 4), dtype="f4"), compression="GZIP_2")

    def forbidden(*args):
        pytest.fail("metadata inspection decoded pixels")

    monkeypatch.setattr(fits.CompImageHDU, "data", property(forbidden))
    monkeypatch.setattr(fits.BinTableHDU, "data", property(forbidden))
    (info,) = fits_io.inspect_fits_images(path)
    assert info.hdu == 1 and info.shape == (3, 4)
    assert info.compression == "GZIP_2"
    assert info.xdr_unsupported_reason is None


def test_cpu_reader_does_not_import_gpu_dependencies(tmp_path, monkeypatch):
    path = _write(tmp_path, np.ones((3, 4), dtype="i4"))
    for name in ("cupy", "kvikio", "nvidia.nvcomp", "cuphoton.xdr"):
        monkeypatch.setitem(sys.modules, name, None)
    result = fits_io.read_fits_images(
        path, [1], xdr_options={"decompression_backend": "hardware"}
    )
    assert result.reader == "astropy"
    assert result.metadata()["xdr_options"] == {
        "decompression_backend": "hardware"
    }


def test_explicit_selection_rejects_table_empty_and_invalid_hdu(tmp_path):
    path = tmp_path / "images.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.BinTableHDU.from_columns([]),
            fits.ImageHDU(np.ones((3, 4), dtype="f4")),
        ]
    ).writeto(path)
    assert fits_io.inspect_fits_image(path).hdu == 2
    for hdu in (True, -1, 1.5, 0, 1, 9):
        with pytest.raises(ValueError):
            fits_io.inspect_fits_image(path, hdu=hdu)


@pytest.mark.parametrize(
    "section",
    [
        (slice(-1, 3), slice(None)),
        (slice(0, 99), slice(None)),
        (slice(2, 2), slice(None)),
        (slice(None, None, 2), slice(None)),
        (slice(None),),
    ],
)
def test_invalid_sections_reject_before_read(tmp_path, section):
    path = _write(tmp_path, np.ones((3, 4), dtype="f4"))
    with pytest.raises(ValueError, match="section"):
        fits_io.read_fits_images(path, [1], section=section)


def test_auto_does_not_retry_failed_gpu_payload(tmp_path, monkeypatch):
    path = _write(tmp_path, np.ones((3, 4), dtype="f4"))
    monkeypatch.setattr(fits_io, "_xdr_available", lambda: True)

    def fail(*args, **kwargs):
        raise OSError("short payload read")

    monkeypatch.setattr(fits_io, "_read_xdr", fail)
    with pytest.raises(OSError, match="short payload"):
        fits_io.read_fits_images(path, [1], reader="auto")


def test_xdr_preserves_selector_order_and_reports_host_transfer(
    tmp_path, monkeypatch
):
    data = np.arange(12, dtype="i4").reshape(3, 4)
    path = _write(tmp_path, data)
    monkeypatch.setattr(fits_io, "_xdr_available", lambda: True)
    monkeypatch.setattr(
        fits_io, "_read_xdr", lambda *args, **kwargs: [data[None]]
    )
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(asnumpy=np.copy))
    result = fits_io.read_fits_images(path, [1, 1], reader="xdr")
    assert result.reader == "xdr" and result.device is False
    np.testing.assert_array_equal(result.arrays[1], data)
    assert result.metadata()["decoded_bytes"] == 2 * data.nbytes
    assert result.metadata()["location"] == "host"


def test_rice_and_quantization_require_astropy(tmp_path, monkeypatch):
    path = _write(
        tmp_path,
        np.arange(12, dtype="i4").reshape(3, 4),
        compression="RICE_1",
    )
    monkeypatch.setattr(
        fits_io, "_xdr_available", lambda: pytest.fail("GPU probe")
    )
    result = fits_io.read_fits_images(path, [1], reader="auto")
    assert "RICE_1" in result.fallback_reason
    path.unlink()
    data = np.random.default_rng(1).normal(size=(40, 40)).astype("f4")
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data)]).writeto(path)
    info = fits_io.inspect_fits_image(path)
    assert info.xdr_unsupported_reason is not None


def test_outer_compression_is_detected_from_file_not_suffix(
    tmp_path, monkeypatch
):
    path = _write(tmp_path, np.arange(12, dtype="i4").reshape(3, 4))
    payload = gzip.compress(path.read_bytes())
    path.write_bytes(payload)
    monkeypatch.setattr(
        fits_io, "_xdr_available", lambda: pytest.fail("GPU probe")
    )
    result = fits_io.read_fits_images(path, [1], reader="auto")
    assert result.reader == "astropy"
    assert "externally compressed" in result.fallback_reason
    with pytest.raises(ValueError, match="externally compressed"):
        fits_io.read_fits_images(path, [1], reader="xdr")


def test_auto_requires_native_planner_before_reading(tmp_path, monkeypatch):
    path = _write(tmp_path, np.ones((3, 4), dtype="f4"))
    monkeypatch.setitem(
        sys.modules,
        "cuphoton.xdr",
        SimpleNamespace(gpu_available=lambda: True),
    )
    monkeypatch.setitem(
        sys.modules,
        "cuphoton.xdr.nvcomp_batch",
        SimpleNamespace(native_plan_files_available=lambda: False),
    )
    result = fits_io.read_fits_images(path, [1], reader="auto")
    assert result.reader == "astropy"
    assert "unavailable" in result.fallback_reason


@pytest.mark.parametrize("reader", ["xdr", "auto"])
def test_native_postprocess_dependencies_checked_before_pixels(
    tmp_path, monkeypatch, reader
):
    from cuphoton.core import _native_imaging

    data = np.ones((7, 9), dtype="f4")
    path = _write(tmp_path, data, compression="GZIP_2")
    monkeypatch.setattr(fits_io, "_xdr_available", lambda: True)

    def unavailable():
        raise RuntimeError("libcufft.so.12: cannot open shared object file")

    monkeypatch.setattr(_native_imaging, "extension", unavailable)
    monkeypatch.setattr(
        fits_io,
        "_read_xdr",
        lambda *a, **kw: pytest.fail("pixels read before dependency check"),
    )
    options = dict(reader=reader, xdr_options={"postprocess": "native"})
    if reader == "xdr":
        with pytest.raises(ValueError, match="Cannot use xDR: libcufft"):
            fits_io.read_fits_images(path, [1], **options)
    else:
        result = fits_io.read_fits_images(path, [1], **options)
        assert result.reader == "astropy"
        assert "libcufft" in result.fallback_reason
        np.testing.assert_array_equal(result.arrays[0], data)
