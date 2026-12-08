"""Angular moments of the square-pixel window function (Hu & White 2001).

The squared Fourier transform of a square top-hat pixel of side s is

    |W(l)|^2 = sinc^2(l_x s / 2) sinc^2(l_y s / 2).

It is expanded in the angle phi of the multipole vector l as

    |W(l)|^2 ~ w0(l) + w4(l) cos(4 phi)    (w8 and higher are dropped),

so w0 = <|W|^2> and w4 = 2 <|W|^2 cos(4 phi)>, averaged over phi.

This is Eq. (11) of Hu & White (2001), W^2 = sum_n w_n cos(n phi_l): the w_n are
signed Fourier coefficients. Their Fig. 2 is a log plot and so shows |w_n|.
"""
import numpy as np


def window_moments(ells, pixel_size, n_phi=256):
    """Return (w0, w4) for multipoles `ells` and pixel side `pixel_size` (radians).

    w4 changes sign with l (it is negative below roughly the pixel scale), so it
    must keep its sign. The integrand is periodic in phi, so a plain mean over
    an even grid converges very quickly.
    """
    ells = np.atleast_1d(np.asarray(ells, dtype=float))
    phi = np.arange(n_phi) * (2. * np.pi / n_phi)
    # np.sinc(x) = sin(pi x) / (pi x), hence the division by 2 pi instead of 2
    x = ells[:, None] * pixel_size / (2. * np.pi)
    w_sqr = np.sinc(x * np.cos(phi))**2 * np.sinc(x * np.sin(phi))**2
    w0 = w_sqr.mean(axis=1)
    w4 = 2. * (w_sqr * np.cos(4. * phi)).mean(axis=1)
    return w0, w4
