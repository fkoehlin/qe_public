"""Shear signal matrices (derivatives of the pixel covariance w.r.t. band powers).

Band powers are D_l = l (l + 1) C_l / (2 pi), assumed constant within a band.
For a pixel pair with separation r and angle phi (of the separation vector to
the x-axis), the contribution of one integer multipole l to the correlation of
shear components a, b in {1, 2} is

    1 / (2 (l + 1)) * [ w0(l) I_ab(l r, phi) + 1/2 w4(l) Q_ab(l r, phi) ],

where w0, w4 are the pixel window moments (see `window.py`). The I and Q terms
are linear combinations of J0, cos(4 phi) J4, sin(4 phi) J4, cos(8 phi) J8 and
sin(8 phi) J8. They follow from gamma(l) = exp(2 i phi_l) (E(l) + i B(l)):
I_ab is twice the angular transform of the E/B response, Q_ab is the same for
the response multiplied by cos(4 phi_l) (the w4 part of the pixel window).

This is Eq. (12) of Hu & White (2001), int l dl/(4 pi) C_l [...], with
C_l = 2 pi p / (l (l + 1)), and Eq. (10) of Koehlinger et al. (2016). The I and Q
matrices are Eqs. (29)-(34) of Koehlinger et al. (2016); Hu & White (2001) have
a misprint in Q^BB_22 (-c8 J8 instead of +c8 J8, see Lin et al. 2012).
tests/test_window_and_signal.py derives all elements independently.

A band matrix is the sum of these contributions over all integer l in the band.
The full matrix is ordered as (g1 of all pixels, g2 of all pixels).
"""
import numpy as np
from scipy import special

from .window import window_moments

# Basis terms: (Bessel order, angular function of phi)
_TERMS = {
    'J0': (0, lambda phi: np.ones_like(phi)),
    'c4J4': (4, lambda phi: np.cos(4. * phi)),
    's4J4': (4, lambda phi: np.sin(4. * phi)),
    'c8J8': (8, lambda phi: np.cos(8. * phi)),
    's8J8': (8, lambda phi: np.sin(8. * phi)),
}

# _COEFFS[band][component] = (I coefficients, Q coefficients)
_COEFFS = {
    'EE': {
        '11': ({'J0': 1., 'c4J4': 1.}, {'J0': 1., 'c4J4': 2., 'c8J8': 1.}),
        '12': ({'s4J4': 1.}, {'s8J8': 1.}),
        '22': ({'J0': 1., 'c4J4': -1.}, {'J0': -1., 'c4J4': 2., 'c8J8': -1.}),
    },
    'BB': {
        '11': ({'J0': 1., 'c4J4': -1.}, {'J0': -1., 'c4J4': 2., 'c8J8': -1.}),
        '12': ({'s4J4': -1.}, {'s8J8': -1.}),
        '22': ({'J0': 1., 'c4J4': 1.}, {'J0': 1., 'c4J4': 2., 'c8J8': 1.}),
    },
    'EB': {
        '11': ({'s4J4': -2.}, {'s8J8': -2.}),
        '12': ({'c4J4': 2.}, {'J0': 2., 'c8J8': 2.}),
        '22': ({'s4J4': 2.}, {'s8J8': 2.}),
    },
}

BAND_TYPES = tuple(_COEFFS)

# rounding scale (radians) used to find identical pixel separations
_ROUND = 1e-10
# maximal number of Bessel evaluations per chunk (memory bound)
_CHUNK = 2_000_000


def band_multipoles(l_min, l_max):
    """Integer multipoles l_min <= l <= l_max of a band."""
    return np.arange(int(np.ceil(l_min)), int(np.floor(l_max)) + 1)


class SignalMatrices:
    """Builds signal matrices for a fixed set of pixel centres.

    Parameters
    ----------
    x, y : 1D arrays
        Pixel centres on the tangent plane, in radians.
    pixel_size : float
        Pixel side length in radians.
    """

    def __init__(self, x, y, pixel_size):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        self.npix = x.size
        self.pixel_size = pixel_size

        dx = (x[None, :] - x[:, None]).ravel()
        dy = (y[None, :] - y[:, None]).ravel()
        keys = np.round(np.column_stack((dx, dy)) / _ROUND).astype(np.int64)
        _, first, self._pair_index = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        self._pair_index = self._pair_index.ravel()
        dx, dy = dx[first], dy[first]
        self._phi = np.arctan2(dy, dx)
        r = np.hypot(dx, dy)
        r_keys = np.round(r / _ROUND).astype(np.int64)
        _, r_first, self._r_index = np.unique(r_keys, return_index=True, return_inverse=True)
        self._r = r[r_first]
        self._r_index = self._r_index.ravel()

    def matrix(self, ells, band='EE'):
        """Signal matrix (2 npix x 2 npix) for the integer multipoles `ells`."""
        if band not in _COEFFS:
            raise ValueError('band must be one of {}, got {!r}'.format(BAND_TYPES, band))
        ells = np.atleast_1d(np.asarray(ells, dtype=float))
        radial_w0, radial_w4 = self._radial_sums(ells)

        blocks = {}
        for comp, (coeff_i, coeff_q) in _COEFFS[band].items():
            values = np.zeros_like(self._phi)
            for term in set(coeff_i) | set(coeff_q):
                order, angular = _TERMS[term]
                radial = coeff_i.get(term, 0.) * radial_w0[order] + coeff_q.get(term, 0.) * radial_w4[order]
                values += angular(self._phi) * radial[self._r_index]
            blocks[comp] = values[self._pair_index].reshape(self.npix, self.npix)

        return np.block([[blocks['11'], blocks['12']], [blocks['12'], blocks['22']]])

    def _radial_sums(self, ells):
        """sum_l 1/(2(l+1)) w0 J_n(l r) and sum_l 1/(2(l+1)) w4/2 J_n(l r), for n = 0, 4, 8."""
        w0, w4 = window_moments(ells, self.pixel_size)
        prefactor = 0.5 / (ells + 1.)
        weight_w0 = prefactor * w0
        weight_w4 = prefactor * 0.5 * w4

        sums_w0 = {n: np.zeros_like(self._r) for n in (0, 4, 8)}
        sums_w4 = {n: np.zeros_like(self._r) for n in (0, 4, 8)}
        step = max(1, _CHUNK // max(1, self._r.size))
        for start in range(0, ells.size, step):
            sl = slice(start, start + step)
            arg = ells[sl, None] * self._r[None, :]
            for n in (0, 4, 8):
                bessel = special.jv(n, arg)
                sums_w0[n] += weight_w0[sl] @ bessel
                sums_w4[n] += weight_w4[sl] @ bessel
        return sums_w0, sums_w4
