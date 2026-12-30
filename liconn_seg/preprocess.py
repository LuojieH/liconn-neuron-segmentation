"""Axis-aligned resampling between grids using the voxel-centre convention in common.py."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import affine_transform


def resample(vol: np.ndarray, in_voxel, in_offset, out_voxel, out_offset, out_shape, order: int,
             out_dtype=None, slab: int = 32, threads: int = 16) -> np.ndarray:
    """Resample `vol` (z, y, x) from one axis-aligned grid to another.

    Output voxel o has centre p = out_offset + (o + 0.5) * out_voxel; it reads the input at the
    continuous index i = (p - in_offset) / in_voxel - 0.5 (linear for order=1, nearest for order=0).
    Out-of-range samples clamp to the edge. Processed in z-slabs on a thread pool.
    """
    in_voxel, in_offset = np.asarray(in_voxel, float), np.asarray(in_offset, float)
    out_voxel, out_offset = np.broadcast_to(np.asarray(out_voxel, float), (3,)), np.asarray(out_offset, float)
    out_shape = tuple(int(s) for s in out_shape)
    scale = out_voxel / in_voxel
    shift = (out_offset - in_offset + 0.5 * out_voxel) / in_voxel - 0.5
    out = np.empty(out_shape, dtype=out_dtype or vol.dtype)
    src = vol if order == 0 else vol.astype(np.float32, copy=False)

    def run(z0):
        z1 = min(z0 + slab, out_shape[0])
        off = shift + scale * np.array([z0, 0, 0])
        res = affine_transform(src, scale, offset=off, output_shape=(z1 - z0,) + out_shape[1:],
                               order=order, mode="nearest", prefilter=False,
                               output=np.float32 if order else vol.dtype)
        if order and np.issubdtype(out.dtype, np.integer):
            res = np.rint(res)
        out[z0:z1] = res.astype(out.dtype, copy=False)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(run, range(0, out_shape[0], slab)))
    return out


def _fourier_axis(x: np.ndarray, axis: int, ratio_num: int, ratio_den: int, n_out: int, pad_mult: int = 4,
                  slab: int = 16) -> np.ndarray:
    """Band-limited resampling of `x` along `axis` by the factor r = ratio_num / ratio_den (output samples per input
    sample, r > 1), voxel-centre convention: output i sits at input index (i + 0.5) / r - 0.5.

    The line is mirror-padded by P input samples (P a multiple of ratio_den, so P * r is an integer), shifted by the
    fractional offset c = 0.5 / r - 0.5 with a Fourier phase ramp, zero-padded in frequency to r times its length
    (Nyquist bin split, as scipy.signal.resample), transformed back, and cropped: output i = padded sample P*r + i.
    Every output position gets the same interpolation kernel (a sinc), so the noise level does not depend on the
    output position, unlike linear or spline interpolation. Processed in slabs along another axis."""
    from scipy import fft as sfft

    r = ratio_num / ratio_den
    n_in = x.shape[axis]
    P = pad_mult * ratio_den
    extra = (-(n_in + 2 * P)) % ratio_den  # far end padded a little more so that L * r is an integer
    L = n_in + 2 * P + extra
    M = L * ratio_num // ratio_den
    assert M * ratio_den == L * ratio_num
    c = 0.5 / r - 0.5
    j0 = P * ratio_num // ratio_den
    f = sfft.fftfreq(L)
    phase = np.exp(2j * np.pi * f * c)
    shape = [1] * x.ndim
    shape[axis] = L
    phase = phase.reshape(shape)
    out_shape = list(x.shape)
    out_shape[axis] = n_out
    out = np.empty(out_shape, np.float32)
    other = 0 if axis != 0 else 1
    for s0 in range(0, x.shape[other], slab):
        sl = [slice(None)] * x.ndim
        sl[other] = slice(s0, s0 + slab)
        part = np.asarray(x[tuple(sl)], dtype=np.float64)
        pad = [(0, 0)] * x.ndim
        pad[axis] = (P, P + extra)
        part = np.pad(part, pad, mode="symmetric")
        X = sfft.fft(part, axis=axis, workers=-1) * phase
        Y = np.zeros(X.shape[:axis] + (M,) + X.shape[axis + 1:], np.complex128)
        h = L // 2
        lo = [slice(None)] * x.ndim
        hi = [slice(None)] * x.ndim
        lo[axis], hi[axis] = slice(0, h), slice(L - h, L)
        ylo, yhi = list(lo), [slice(None)] * x.ndim
        yhi[axis] = slice(M - h, M)
        Y[tuple(ylo)] = X[tuple(lo)]
        Y[tuple(yhi)] = X[tuple(hi)]
        if L % 2 == 0:  # split the Nyquist bin between +f and -f
            nyq = [slice(None)] * x.ndim
            nyq[axis] = slice(h, h + 1)
            ny = X[tuple(nyq)] / 2
            a, b = [slice(None)] * x.ndim, [slice(None)] * x.ndim
            a[axis], b[axis] = slice(h, h + 1), slice(M - h, M - h + 1)
            Y[tuple(a)] = ny
            Y[tuple(b)] += ny
        y = sfft.ifft(Y, axis=axis, workers=-1).real * (M / L)
        crop = [slice(None)] * x.ndim
        crop[axis] = slice(j0, j0 + n_out)
        osl = [slice(None)] * x.ndim
        osl[other] = slice(s0, s0 + slab)
        out[tuple(osl)] = y[tuple(crop)]
    return out


def resample_fourier(vol: np.ndarray, in_voxel, out_voxel, out_shape, out_dtype=np.uint16) -> np.ndarray:
    """Band-limited (Fourier) resampling from in_voxel to out_voxel (nm, per axis), both grids starting at the same
    physical origin, voxel-centre convention (as `resample`). Ratios must be rational with small denominators
    (25 / 8 and 10 / 8 here). Axis by axis; rounded and clipped to `out_dtype`."""
    from fractions import Fraction

    x = vol.astype(np.float32)
    for axis in range(3):
        fr = Fraction(float(in_voxel[axis]) / float(out_voxel[axis] if np.ndim(out_voxel) else out_voxel)
                      ).limit_denominator(64)
        x = _fourier_axis(x, axis, fr.numerator, fr.denominator, int(out_shape[axis]))
    if np.issubdtype(np.dtype(out_dtype), np.integer):
        info = np.iinfo(out_dtype)
        x = np.clip(np.rint(x), info.min, info.max)
    return x.astype(out_dtype)
