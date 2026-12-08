import os

import numpy as np
import pytest

from quadratic_estimator import catalog
from quadratic_estimator.__main__ import log_spaced_integers, main


def make_catalog(rng, n, ra_range, dec_range, g=(0.01, -0.02), sigma=0.25, m=0.):
    ra = rng.uniform(*ra_range, n)
    dec = rng.uniform(*dec_range, n)
    e1 = g[0] * (1 + m) + sigma * rng.standard_normal(n)
    e2 = g[1] * (1 + m) + sigma * rng.standard_normal(n)
    w = rng.uniform(0.5, 1.5, n)
    return ra, dec, e1, e2, w, np.full(n, m), np.full(n, m), None


def test_pixelize_constant_shear_and_noise():
    rng = np.random.default_rng(0)
    cats = [make_catalog(rng, 200000, (0, 1), (0, 1), m=0.1) for _ in range(2)]
    field = catalog.pixelize(cats, 0.25, flat_coordinates=True, sigma_int_mode='avg')
    assert field.shape == (4, 4)
    for b in field.bins:
        g1, g2 = b.shear.reshape(2, -1)
        # m-correction applied, shear recovered within the per-pixel noise
        assert np.all(np.abs(g1 - 0.01) < 5 * np.sqrt(b.noise[:g1.size]))
        assert np.all(np.abs(g2 + 0.02) < 5 * np.sqrt(b.noise[g1.size:]))
        assert b.sigma_int == pytest.approx(0.25, rel=0.01)
        # noise = sigma^2 / N_eff / (1 + m)^2
        np.testing.assert_allclose(b.noise[:g1.size], b.sigma_int**2 / b.n_eff / 1.1**2, rtol=1e-10)


def test_pixelize_per_pixel_sigma_has_variance_units():
    rng = np.random.default_rng(1)
    cats = [make_catalog(rng, 100000, (0, 1), (0, 1), sigma=0.3)]
    field = catalog.pixelize(cats, 0.25, flat_coordinates=True, sigma_int_mode='pix')
    b = field.bins[0]
    # per-pixel dispersion ~0.3, so noise ~ 0.09 / N_eff (the old code returned sqrt of a wrongly normalised value)
    np.testing.assert_allclose(b.noise[:b.n_eff.size] * b.n_eff, 0.09, rtol=0.1)


def test_pixel_grid_covers_all_galaxies():
    # 1 deg wide field, 0.3 deg pixels: the old np.arange grid dropped the last 0.1 deg
    rng = np.random.default_rng(2)
    cats = [make_catalog(rng, 10000, (0, 1), (0, 1))]
    field = catalog.pixelize(cats, 0.3, flat_coordinates=True, sigma_int=[0.25])
    assert field.shape == (4, 4)


def test_common_tangent_point_for_all_bins():
    rng = np.random.default_rng(3)
    cats = [make_catalog(rng, 20000, (30, 32), (-6, -4)), make_catalog(rng, 20000, (30.5, 32.5), (-5.5, -3.5))]
    field = catalog.pixelize(cats, 0.2, sigma_int=[0.25, 0.25])
    assert 30.5 <= field.tangent_point[0] <= 32 and -5.5 <= field.tangent_point[1] <= -4


def test_log_spaced_integers_are_distinct():
    ells = log_spaced_integers(10, 3600, 100)
    assert ells[0] == 10 and ells[-1] == 3600 and ells.size == 100
    assert np.all(np.diff(ells) > 0)


def test_cli_end_to_end(tmp_path):
    """Plumbing only (files, formats); the statistics are tested elsewhere."""
    from astropy.io import fits

    rng = np.random.default_rng(4)
    for zmin, zmax in [(0.5, 0.85), (0.85, 1.3)]:
        ra, dec, e1, e2, w, _, _, _ = make_catalog(rng, 40000, (0, 2), (0, 2), g=(0, 0))
        folder = tmp_path / 'cats' / '{:.2f}z{:.2f}'.format(zmin, zmax)
        folder.mkdir(parents=True)
        cols = [fits.Column(name=n, format='D', array=a) for n, a in
                [('RA', ra), ('DEC', dec), ('e1', e1), ('e2', e2), ('weight', w)]]
        fits.BinTableHDU.from_columns(cols).writeto(folder / 'field.fits')

    config = tmp_path / 'params.ini'
    config.write_text('\n'.join([
        "root_run = {!r}".format(str(tmp_path / 'out')),
        "root_path_data = {!r}".format(str(tmp_path / 'cats')),
        "z_min = [0.50, 0.85]", "z_max = [0.85, 1.30]",
        "identifier_in = 'field'", "mode = 'mocks'",
        "column_ra = 'RA'", "column_dec = 'DEC'", "column_weight = 'weight'",
        "side_length = 0.25", "estimate_sigma_int_avg = True", "marginalize_over_noise = True",
        "bands = ['EE', 'BB']",
        "bands_EE_min = [20., 201., 801.]", "bands_EE_max = [200., 800., 1500.]",
        "band_window = True", "ell_min = 20", "ell_max = 1500", "nell = 10",
    ]))
    main([str(config)])

    run_dir = tmp_path / 'out' / 'sigma_int_est_avg' / 'pix0.250' / '0.50z1.30' / '2zbins' / 'field'
    for name in ['band_powers_EE_z1xz2.dat', 'band_powers_BB_z2xz2.dat', 'fisher_matrix.dat',
                 'band_window_matrix_nell10.npz', 'band_window_matrix_EE_z1xz1_nell10.dat']:
        assert (run_dir / name).is_file(), name
    powers = np.loadtxt(run_dir / 'band_powers_EE_z1xz2.dat')
    assert powers.shape == (3, 5) and np.all(np.isfinite(powers))
    assert os.listdir(tmp_path / 'out' / 'signal_matrices')
