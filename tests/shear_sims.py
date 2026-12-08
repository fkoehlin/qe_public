"""Gaussian shear fields with known band powers, simulated independently of the estimator."""
import numpy as np


def band_power_spectrum(bands, powers):
    """D_l = l(l+1)C_l/(2 pi), constant `powers[k]` for l in bands[k] = (l_min, l_max), 0 elsewhere."""
    def spectrum(ell):
        out = np.zeros_like(ell, dtype=float)
        for (lo, hi), p in zip(bands, powers):
            out[(ell >= lo) & (ell <= hi)] = p
        return out
    return spectrum


def simulate_pixel_shear(rng, n_grid, grid_step, pixel_factor, n_side, d_ee, d_bb=None, d_eb=None):
    """Simulate g1, g2 averaged over square pixels.

    The field lives on a periodic n_grid x n_grid box with spacing `grid_step`
    (radians). Pixels have side pixel_factor * grid_step; their average is applied
    exactly as the top-hat window in Fourier space. Returns (x, y, g) for an
    n_side x n_side patch of pixels, g = (g1 of all pixels, g2 of all pixels).

    d_ee, d_bb, d_eb are functions of l giving l(l+1)C_l/(2 pi).
    """
    k = 2. * np.pi * np.fft.fftfreq(n_grid, d=grid_step)
    kx, ky = np.meshgrid(k, k, indexing='xy')     # arrays indexed [iy, ix]
    ell = np.hypot(kx, ky)
    phi = np.arctan2(ky, kx)
    with np.errstate(divide='ignore', invalid='ignore'):
        to_cl = np.where(ell > 0, 2. * np.pi / (ell * (ell + 1.)), 0.)
    c_ee = d_ee(ell) * to_cl
    c_bb = d_bb(ell) * to_cl if d_bb else np.zeros_like(ell)
    c_eb = d_eb(ell) * to_cl if d_eb else np.zeros_like(ell)

    # white noise with unit variance per grid cell -> power spectrum C_l after scaling by sqrt(C_l / area)
    area = grid_step**2
    white_e = np.fft.fft2(rng.standard_normal((n_grid, n_grid)))
    white_b = np.fft.fft2(rng.standard_normal((n_grid, n_grid)))
    e_mode = np.sqrt(c_ee / area) * white_e
    with np.errstate(divide='ignore', invalid='ignore'):
        rho = np.where(c_ee * c_bb > 0, c_eb / np.sqrt(c_ee * c_bb), 0.)
    b_mode = np.sqrt(c_bb / area) * (rho * white_e + np.sqrt(1. - rho**2) * white_b)

    size = pixel_factor * grid_step
    window = np.sinc(kx * size / (2. * np.pi)) * np.sinc(ky * size / (2. * np.pi))
    shear = np.fft.ifft2(np.exp(2j * phi) * (e_mode + 1j * b_mode) * window)

    # pixel centres on grid points, spaced by pixel_factor
    idx = np.arange(n_side) * pixel_factor
    patch = shear[np.ix_(idx, idx)]                # [iy, ix]
    xx, yy = np.meshgrid(idx * grid_step, idx * grid_step, indexing='xy')
    g = np.concatenate((patch.real.ravel(), patch.imag.ravel()))
    return xx.ravel(), yy.ravel(), g
