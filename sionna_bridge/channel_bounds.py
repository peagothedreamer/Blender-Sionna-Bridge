# SPDX-License-Identifier: GPL-3.0-or-later
"""Error bounds for two supplied CIRs, conditional on their solved paths.

The frequency is a baseband offset in [-B/2, B/2]. No path, phase or delay
alignment is performed. Analytic remainder bounds are inflated for ordinary
float64 roundoff. This is not an interval-arithmetic implementation.
"""
import math

import numpy as np


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)
_NODES = (_NODES + 1.) / 2.
_WEIGHTS = _WEIGHTS / 2.
_GAP = max(np.diff(np.r_[0., _NODES, 1.]))
_MAX_PANELS = 2048


def _paths(coeff, delay):
    if np.iscomplexobj(delay):
        raise ValueError('Delays must be real')
    a = np.asarray(coeff, dtype=np.complex128)
    t = np.asarray(delay, dtype=np.float64)
    if (a.ndim != 3 or min(a.shape[:2]) < 1 or t.shape != (a.shape[2],)
            or not np.isfinite(a).all() or not np.isfinite(t).all() or (t < 0).any()):
        raise ValueError('Expected finite [nr,nt,path] coefficients and nonnegative delays')
    keep = np.any(a != 0, axis=(0, 1))
    return a[..., keep], t[keep]


def _metrics(a, t):
    # Do not merge equal delays for the noncoherent path power or delay spread.
    scale = max(np.abs(a.real).max(), np.abs(a.imag).max())
    power = np.mean((a.real / scale)**2 + (a.imag / scale)**2, axis=(0, 1))
    total = power.sum()
    gain = 20 * math.log10(scale) + 10 * math.log10(total)
    shift = t - t.min()
    span = shift.max()
    if span == 0:
        return gain, 0.
    x = shift / span
    mean = np.dot(x, power) / total
    return gain, span * math.sqrt(np.dot((x - mean)**2, power) / total)


def _combine(a, t):
    """Sum only identical delays, retaining small residuals after cancellation."""
    order = np.argsort(t)
    times = t[order]
    start = np.flatnonzero(np.r_[True, times[1:] != times[:-1]])
    c = a.reshape(-1, t.size)[:, order]
    merged = np.add.reduceat(c, start, axis=1)
    sizes = np.diff(np.r_[start, t.size])
    for k in np.flatnonzero(sizes > 2):
        for i, row in enumerate(c[:, start[k]:start[k] + sizes[k]]):
            merged[i, k] = complex(math.fsum(row.real), math.fsum(row.imag))
    if not np.isfinite(merged).all():
        raise OverflowError('CIR sum exceeds float64 range')
    keep = np.any(merged != 0, axis=0)
    return merged[:, keep], times[start[keep]]


def _envelope(a, t, bandwidth, tones):
    """Return lower/upper band RMS and upper peak of the Frobenius norm."""
    if not t.size:
        return 0., 0., 0.
    c, t = _combine(a, t)
    if not t.size:
        return 0., 0., 0.
    scale = float(max(np.abs(c.real).max(), np.abs(c.imag).max()))
    c = c.real / scale + 1j * (c.imag / scale)
    amplitudes = np.linalg.norm(c, axis=0)
    mass = float(amplitudes.sum())
    # A common delay shift rotates every array element by the same phase.
    # Work on x=f/B in [-1/2,1/2]. Centre the delays to reduce curvature.
    span = float(t[-1] - t[0]) * bandwidth
    if span > 4 * _MAX_PANELS:
        upper = scale * (mass * (1 + 16 * np.finfo(float).eps * (sum(c.shape) + 1)))
        upper = math.nextafter(upper, math.inf)
        return 0., upper, upper
    u = (t - t[0]) * bandwidth - .5 * span
    panels = min(_MAX_PANELS, max((tones + 6) // 8, math.ceil(2 * span)))
    x = (np.arange(panels)[:, None] + _NODES).ravel() / panels - .5
    x = np.r_[-.5, x, .5]
    norms = np.empty_like(x)
    # Bound scratch space independently of path count times frequency count.
    step = max(1, 262144 // sum(c.shape))
    for i in range(0, x.size, step):
        phases = np.exp((-2j * np.pi * u[:, None]) * x[None, i:i + step])
        norms[i:i + step] = np.linalg.norm(c @ phases, axis=0)
    energy = float(((norms[1:-1]**2).reshape(-1, 8) @ _WEIGHTS).mean())

    # g=||H||_F^2 is a sum of exponentials with delay DIFFERENCES <= span.
    # Thus sup |g^(16)| <= mass^2 (2 pi span)^16. The 8-point Gauss rule
    # has remainder coefficient (8!)^4 / (17 (16!)^3) on a unit interval.
    remainder = 1.698e-23 * (2 * np.pi * span / panels)**16 * mass**2
    # Linear interpolation of H between consecutive nodes has error at
    # most gap^2 sup ||H''||_F / 8. Include both band endpoints above.
    curvature = (2 * np.pi)**2 * np.dot(amplitudes, u**2)
    interp = (_GAP / panels)**2 * curvature / 8
    # Allow for phase evaluation, complex summation and norm reductions.
    pad = np.finfo(float).eps * (128 + 16 * sum(c.shape) + 64 * span) * mass
    lower = max(0., max(0., math.sqrt(energy) - pad)**2 - remainder)
    upper = (math.sqrt(energy) + pad)**2 + remainder
    peak = min(mass, float(norms.max() + interp)) + pad
    # Direct the final rescaling outwards, including subnormal amplitudes.
    low = scale * math.sqrt(lower)
    return (math.nextafter(low, 0.) if math.isfinite(low) else 0.,
            math.nextafter(scale * min(math.sqrt(upper), peak), math.inf),
            math.nextafter(scale * peak, math.inf))


def _finite(value):
    return float(value) if math.isfinite(value) else None


def link_bounds(a, tau, b, sigma, bandwidth_hz, tones=65):
    """Compare [nr,nt,path] CIRs with absolute delays in seconds.

    nmse bounds the ratio of integrated squared Frobenius norms (linear),
    peak_abs bounds the worst absolute Frobenius error over the whole band.
    tones sets the requested grid density, not the scope of the guarantee.
    Undefined metrics, including a nonpositive reference energy lower bound,
    are None. Missing coverage is reported separately for each CIR.
    """
    bandwidth = float(bandwidth_hz)
    if (not 0 < bandwidth < math.inf or not isinstance(tones, (int, np.integer))
            or tones < 2):
        raise ValueError('Expected positive bandwidth and at least two tones')
    a, tau = _paths(a, tau)
    b, sigma = _paths(b, sigma)
    if a.shape[:2] != b.shape[:2]:
        raise ValueError('Array layout mismatch')
    out = dict(reference_active=bool(tau.size), candidate_active=bool(sigma.size),
               gain_db=None, first_ns=None, rms_ns=None, nmse=None, peak_abs=None)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        if tau.size and sigma.size:
            gain, rms = _metrics(a, tau)
            other_gain, other_rms = _metrics(b, sigma)
            out.update(gain_db=_finite(abs(gain - other_gain)),
                       first_ns=_finite(abs(tau.min() - sigma.min()) * 1e9),
                       rms_ns=_finite(abs(rms - other_rms) * 1e9))
        try:
            reference, _, _ = _envelope(a, tau, bandwidth, int(tones))
            _, error, peak = _envelope(np.concatenate((a, -b), axis=2),
                                       np.r_[tau, sigma], bandwidth, int(tones))
        except (OverflowError, FloatingPointError):
            return out
        out['peak_abs'] = _finite(peak)
        if 0 < reference < math.inf:
            ratio = float(error) / float(reference)
            nmse = ratio * ratio
            if error > 0 and nmse == 0:
                nmse = math.ulp(0.)
            out['nmse'] = _finite(nmse) if sigma.size else 1.
    return out
