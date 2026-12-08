import numpy as np
import pytest
from scipy import integrate

from quadratic_estimator.signal import SignalMatrices, band_multipoles
from quadratic_estimator.window import window_moments

PIXEL = np.deg2rad(0.12)


def window_sqr(ell, phi, size):
    return (np.sinc(ell * size / (2 * np.pi) * np.cos(phi))**2
            * np.sinc(ell * size / (2 * np.pi) * np.sin(phi))**2)


@pytest.mark.parametrize('ell', [100., 1000., 2000., 3000., 5000.])
def test_window_moments_match_quadrature(ell):
    w0, w4 = window_moments([ell], PIXEL)
    ref0 = integrate.quad(lambda p: window_sqr(ell, p, PIXEL), 0, 2 * np.pi, limit=200)[0] / (2 * np.pi)
    ref4 = integrate.quad(lambda p: window_sqr(ell, p, PIXEL) * np.cos(4 * p), 0, 2 * np.pi, limit=200)[0] / np.pi
    assert w0[0] == pytest.approx(ref0, rel=1e-10, abs=1e-14)
    assert w4[0] == pytest.approx(ref4, rel=1e-8, abs=1e-14)


def test_w4_keeps_its_sign():
    # the old code returned |w4|; below the pixel scale w4 is negative
    _, w4 = window_moments([1000., 2000.], PIXEL)
    assert np.all(w4 < 0)


# E/B response of (g_a g_b) for each band type, as a function of the angle phi_l
# of the multipole vector, from gamma(l) = exp(2 i phi_l) (E(l) + i B(l)).
def response(band, comp, phi_l):
    c, s = np.cos(2 * phi_l), np.sin(2 * phi_l)
    table = {
        'EE': {'11': c * c, '12': c * s, '22': s * s},
        'BB': {'11': s * s, '12': -s * c, '22': c * c},
        'EB': {'11': -2 * c * s, '12': c * c - s * s, '22': 2 * c * s},
    }
    return table[band][comp]


@pytest.mark.parametrize('band', ['EE', 'BB', 'EB'])
def test_signal_matrix_from_first_principles(band):
    """Each element equals 1/(l+1) <response * |W|^2 * cos(l . r)>_{phi_l}, with |W|^2 = w0 + w4 cos(4 phi_l).

    The reference does not use the I/Q table of `signal.py`; it would have caught
    the old EB typo (Q_12 = 2*J0*+2*c8*J8).
    """
    size = np.deg2rad(0.2)
    xx, yy = np.meshgrid(np.arange(3) * size, np.arange(3) * size)
    x, y = xx.ravel(), yy.ravel()
    ell = 1700.
    matrix = SignalMatrices(x, y, size).matrix([ell], band)

    w0, w4 = window_moments([ell], size)
    phi_l = np.arange(1024) * 2 * np.pi / 1024
    w_sqr = w0[0] + w4[0] * np.cos(4 * phi_l)
    n = x.size
    for a, comp_row in enumerate('12'):
        for b, comp_col in enumerate('12'):
            comp = ''.join(sorted(comp_row + comp_col))
            for i in range(n):
                for j in range(n):
                    dx, dy = x[j] - x[i], y[j] - y[i]
                    phase = np.cos(ell * (dx * np.cos(phi_l) + dy * np.sin(phi_l)))
                    expected = np.mean(response(band, comp, phi_l) * w_sqr * phase) / (ell + 1)
                    assert matrix[a * n + i, b * n + j] == pytest.approx(expected, abs=1e-12)


def test_band_matrix_is_sum_of_single_multipoles():
    size = np.deg2rad(0.2)
    xx, yy = np.meshgrid(np.arange(4) * size, np.arange(3) * size)
    signal = SignalMatrices(xx.ravel(), yy.ravel(), size)
    ells = band_multipoles(100, 140)
    total = sum(signal.matrix([ell], 'EE') for ell in ells)
    np.testing.assert_allclose(signal.matrix(ells, 'EE'), total, rtol=1e-12, atol=1e-18)
    band = signal.matrix(ells, 'EE')
    np.testing.assert_allclose(band, band.T, atol=1e-18)
