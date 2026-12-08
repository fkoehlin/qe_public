"""End-to-end check on shear fields simulated with FFTs (independent of the signal matrices).

The simulations apply the exact square-pixel window, so these tests check the
signal matrices, the window moments (incl. the sign of w4) and the E/B sign
conventions together. The estimator truncates the pixel window after w4 (as in
Hu & White 2001), so the spectra stop at l = 1800 (about the pixel scale).
"""
import numpy as np

from quadratic_estimator import estimator
from quadratic_estimator.signal import SignalMatrices, band_multipoles
from shear_sims import band_power_spectrum, simulate_pixel_shear

N_GRID = 512
GRID_STEP = np.deg2rad(0.05)
PIXEL_FACTOR = 4                      # pixel side 0.2 deg
N_SIDE = 10                           # 2 x 2 deg patch
EE_BANDS = [(30, 150), (151, 400), (401, 900), (901, 1800)]
NOISE = 2e-5                          # realistic shape noise per pixel


def fit(bands_by_type, truth_by_type, seed, n_realisations):
    size = PIXEL_FACTOR * GRID_STEP
    spectra = {t: band_power_spectrum(bands_by_type[t], truth_by_type[t]) for t in truth_by_type}
    rng = np.random.default_rng(seed)

    x, y, _ = simulate_pixel_shear(rng, N_GRID, GRID_STEP, PIXEL_FACTOR, N_SIDE, spectra['EE'])
    signal = SignalMatrices(x, y, size)
    derivs, truth = [], []
    for band_type, bands in bands_by_type.items():
        for k, band in enumerate(bands):
            derivs.append(estimator.Derivative((band_type, k), signal.matrix(band_multipoles(*band), band_type), (0, 0),
                                               '{} {}'.format(band_type, band)))
            truth.append(truth_by_type.get(band_type, np.zeros(len(bands)))[k])
    model = estimator.TomographicModel(derivs, 1, fixed_noise=np.full(2 * x.size, NOISE))
    truth = np.array(truth)
    initial = np.where([d.key[0] == 'EE' for d in derivs], 1e-4, 0.)

    estimates, errors = [], []
    for _ in range(n_realisations):
        _, _, g = simulate_pixel_shear(rng, N_GRID, GRID_STEP, PIXEL_FACTOR, N_SIDE, spectra['EE'],
                                       spectra.get('BB'), spectra.get('EB'))
        g = g + np.sqrt(NOISE) * rng.standard_normal(g.size)
        result = estimator.newton_raphson(model, g, initial, log=lambda *a: None)
        # a few realisations run into the singular-covariance boundary (see newton_raphson)
        if result.converged:
            estimates.append(result.params)
            errors.append(result.errors)
    assert len(estimates) >= 0.95 * n_realisations
    estimates = np.array(estimates)
    error_of_mean = np.median(errors, axis=0) / np.sqrt(len(estimates))
    return derivs, truth, estimates.mean(axis=0), error_of_mean


def test_e_mode_field():
    # 1000 realisations resolve biases of ~2%; the old abs(w4) gave +8% in the top EE band
    # and E->B leakage, failing this test at ~4.7 sigma.
    truth_ee = np.array([2e-4, 1.5e-4, 1e-4, 1e-4])
    derivs, truth, mean, err = fit({'EE': EE_BANDS, 'BB': EE_BANDS[1:]}, {'EE': truth_ee}, seed=10,
                                   n_realisations=1000)
    pull = (mean - truth) / err
    assert np.all(np.abs(pull) < 3.5), list(zip([d.label for d in derivs], pull))


def test_correlated_e_and_b_modes():
    bands = EE_BANDS[1:]
    power = np.array([1.5e-4, 1e-4, 1e-4])
    rho = 0.5
    truth = {'EE': power, 'BB': power, 'EB': rho * power}
    # mainly checks the EB sign convention and E/B/EB coupling; the EB matrix elements
    # themselves are checked exactly in test_window_and_signal.py
    derivs, truth, mean, err = fit({'EE': bands, 'BB': bands, 'EB': bands}, truth, seed=11, n_realisations=300)
    pull = (mean - truth) / err
    assert np.all(np.abs(pull) < 4), list(zip([d.label for d in derivs], pull))
