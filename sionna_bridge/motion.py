# SPDX-License-Identifier: GPL-3.0-or-later
"""Slow-time comparisons of equally spaced, phase-coherent CIR snapshots."""
import math

import numpy as np


MIN_FRAMES = 4
# A -120 dB dynamic-to-total energy floor guards against complex64 roundoff.
MIN_DYNAMIC_FRACTION = 1e-12


def _series(frames, layout, tx, rx):
    """Return [frame, rx, tx, antenna pair] center-frequency responses."""
    samples = []
    for frame in frames:
        a, tau, valid = frame['a'], frame['tau_s'], frame['valid']
        if (a.ndim != 5 or a.shape[:4] != layout or not np.iscomplexobj(a)
                or tau.shape != a.shape[::2] or valid.shape != tau.shape
                or valid.dtype != np.bool_ or not np.isfinite(a).all()
                or not np.isfinite(tau[valid]).all() or (tau[valid] < 0).any()):
            raise ValueError('Invalid CIR layout, mask or values')
        if not np.array_equal(frame['tx'], tx) or not np.array_equal(frame['rx'], rx):
            raise ValueError('TX/RX order mismatch')
        # a already includes the carrier phase. A blocked frame contributes zero.
        h = a.sum(axis=-1, dtype=np.complex128, where=valid[:, None, :, None, :])
        samples.append(h.transpose(0, 2, 1, 3).reshape(len(rx), len(tx), -1))
    return np.stack(samples)


def _spectrum(h, window, frequencies):
    centered = h - h.mean(axis=0)
    total = float(np.vdot(h, h).real)
    fraction = float(np.vdot(centered, centered).real) / total if total else 0.
    weighted = centered * window[:, None]
    # Windowing can reintroduce DC. Exclude it from both comparisons.
    spectrum = np.fft.fft(weighted, axis=0)[1:]
    amplitudes = np.linalg.norm(spectrum, axis=1)
    if not (math.isfinite(total) and math.isfinite(fraction) and np.isfinite(amplitudes).all()):
        raise ValueError('Nonfinite slow-time energy or spectrum')
    peak = None
    if fraction > MIN_DYNAMIC_FRACTION and amplitudes.max() > 0:
        peak = float(frequencies[np.argmax(amplitudes)])
    return weighted, spectrum, amplitudes, fraction, peak


def _compare_link(left, right, window, frequencies, max_nmse, max_shift):
    a, ref, ra, rf, rp = _spectrum(left, window, frequencies)
    b, test, ta, tf, tp = _spectrum(right, window, frequencies)
    # Reverse triangle inequality then triangle inequality, for every FFT bin k:
    # | ||R_k||_F - ||T_k||_F | <= ||R_k - T_k||_F <= sum_n ||a_n - b_n||_F.
    row = dict(reference_peak_hz=rp, trial_peak_hz=tp, peak_shift_hz=None,
               reference_dynamic_fraction=rf, trial_dynamic_fraction=tf,
               peak_abs_error=float(np.max(np.abs(ra - ta))),
               peak_abs_bound=float(np.linalg.norm(a - b, axis=1).sum()),
               nmse=None, status='dynamic', failed=[])
    if rp is None:
        if np.array_equal(left, right):
            row['status'] = 'static_identical'
        else:
            row['status'] = 'insufficient_reference_energy'
            row['failed'].append(row['status'])
        return row
    delta = ref - test
    energy = float(np.vdot(ref, ref).real)
    if not math.isfinite(energy) or energy <= 0:
        raise ValueError('Reference spectral energy is outside numerical range')
    row['nmse'] = float(np.vdot(delta, delta).real) / energy
    if not math.isfinite(row['nmse']):
        raise ValueError('Nonfinite spectral NMSE')
    if row['nmse'] > max_nmse:
        row['failed'].append('nmse')
    if tp is None:
        row['failed'].append('insufficient_trial_energy')
    else:
        row['peak_shift_hz'] = abs(rp - tp)
        if row['peak_shift_hz'] > max_shift:
            row['failed'].append('peak_shift_hz')
    return row


def compare_motion(reference, trial, limits, dt_s):
    """Compare signed FFT peaks and complex spectral NMSE on every MIMO link.

    Frames must share carrier, clock, ordering and phase convention. The window
    has unit sum, so a bin-centered tone retains its complex amplitude. A bin's
    amplitude is the Frobenius norm across antenna pairs. peak_abs_bound bounds
    its absolute change at every sampled bin, not the peak's frequency shift.
    Identical static links are neutral. At least one dynamic reference is needed.
    """
    n = len(reference)
    if n < MIN_FRAMES or len(trial) != n:
        raise ValueError('Expected equal sequences of at least four frames')
    dt_s = float(dt_s)
    db, shift = float(limits['nmse_db']), float(limits['doppler_hz'])
    if (not math.isfinite(dt_s) or dt_s <= 0 or not math.isfinite(1 / dt_s)
            or not math.isfinite(shift) or shift < 0 or not -100 <= db <= 0):
        raise ValueError('Invalid sample interval or motion limits')
    layout = reference[0]['a'].shape[:4]
    tx, rx = (np.asarray(reference[0][key]) for key in ('tx', 'rx'))
    if (len(layout) != 4 or min(layout) <= 0 or tx.shape != (layout[2],)
            or rx.shape != (layout[0],) or len(set(tx)) != len(tx) or len(set(rx)) != len(rx)):
        raise ValueError('Invalid array dimensions or device labels')
    rate = 1 / dt_s
    frequencies = np.fft.fftfreq(n)[1:] * rate
    window = np.hanning(n + 1)[:-1]
    window /= window.sum()
    links = []
    left = _series(reference, layout, tx, rx)
    right = _series(trial, layout, tx, rx)
    for j, i in np.ndindex(len(rx), len(tx)):
        row = _compare_link(left[:, j, i], right[:, j, i], window, frequencies,
                            10 ** (db / 10), shift)
        row.update(tx=str(tx[i]), rx=str(rx[j]), passed=not row['failed'])
        links.append(row)
    active = sum(row['reference_peak_hz'] is not None for row in links)
    warnings = ['Aliasing cannot be excluded. Physical Doppler must be below Nyquist in magnitude.']
    if shift < rate / n:
        warnings.append('Doppler tolerance is below FFT bin spacing. Only bin agreement is tested.')
    if not active:
        warnings.append('No dynamic reference link. Micro-Doppler is unverified.')
    return dict(passed=active > 0 and all(row['passed'] for row in links), links=links,
                method='Center-frequency CIR sum, temporal mean removal, unit-sum periodic Hann, '
                       'non-DC complex FFT, Frobenius peak over antenna pairs',
                frames=n, dt_s=dt_s, nyquist_hz=rate / 2, resolution_hz=rate / n,
                min_dynamic_fraction=MIN_DYNAMIC_FRACTION, active=active, warnings=warnings)
