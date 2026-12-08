import numpy as np
import pytest

from quadratic_estimator import estimator
from quadratic_estimator.signal import SignalMatrices, band_multipoles

SIZE = np.deg2rad(0.2)
EE_BANDS = [(30, 400), (401, 900), (901, 1800)]
BB_BANDS = EE_BANDS[1:]
# realistic shape noise per pixel (sigma_int^2 / N_eff), comparable to the signal
NOISE = 2e-5


def pixel_grid(nx, ny):
    xx, yy = np.meshgrid(np.arange(nx) * SIZE, np.arange(ny) * SIZE)
    return xx.ravel(), yy.ravel()


def two_bin_model(signal, ee_bands, bb_bands, marginalize_noise=False):
    templates = {('EE', k): signal.matrix(band_multipoles(*b), 'EE') for k, b in enumerate(ee_bands)}
    templates.update({('BB', k): signal.matrix(band_multipoles(*b), 'BB') for k, b in enumerate(bb_bands)})
    derivs = [estimator.Derivative(key, s, pair, '{} {}'.format(key, pair))
              for key, s in templates.items() for pair in [(0, 0), (0, 1), (1, 1)]]
    m = 2 * signal.npix
    if marginalize_noise:
        derivs += [estimator.Derivative(('noise', i), NOISE * np.eye(m), (i, i)) for i in range(2)]
        return estimator.TomographicModel(derivs, 2)
    return estimator.TomographicModel(derivs, 2, fixed_noise=np.full(2 * m, NOISE))


def truth_for(model):
    # auto power 1e-4 (bin 1) and 2e-4 (bin 2), cross power 0.7 sqrt(auto1 auto2), BB = 0, noise amplitude 1
    values = {(0, 0): 1e-4, (1, 1): 2e-4, (0, 1): 0.7 * np.sqrt(2e-8)}
    truth = []
    for d in model.derivatives:
        if d.key[0] == 'EE':
            truth.append(values[d.zbins])
        elif d.key[0] == 'noise':
            truth.append(1.)
        else:
            truth.append(0.)
    return np.array(truth)


def test_draws_from_model_are_recovered_with_fisher_errors():
    # 2 x 2 deg: enough modes per band. On much smaller patches the singular-covariance
    # boundary of the likelihood (see newton_raphson) lies within ~1 sigma of zero power.
    signal = SignalMatrices(*pixel_grid(10, 10), SIZE)
    model = two_bin_model(signal, EE_BANDS, BB_BANDS)
    truth = truth_for(model)
    chol = np.linalg.cholesky(model.covariance(truth))
    initial = np.where(truth > 0, 1.5e-4, 0.)

    rng = np.random.default_rng(1)
    estimates, errors = [], []
    for _ in range(200):
        data = chol @ rng.standard_normal(model.dim)
        result = estimator.newton_raphson(model, data, initial, log=lambda *a: None)
        assert result.converged
        estimates.append(result.params)
        errors.append(result.errors)
    estimates = np.array(estimates)

    fisher_error = np.median(errors, axis=0)
    pull = (estimates.mean(axis=0) - truth) / (fisher_error / np.sqrt(len(estimates)))
    assert np.all(np.abs(pull) < 4), pull
    # scatter of the estimates matches the Fisher errors
    ratio = estimates.std(axis=0) / fisher_error
    assert np.all((ratio > 0.85) & (ratio < 1.25)), ratio


def test_noise_amplitude_is_recovered():
    signal = SignalMatrices(*pixel_grid(10, 10), SIZE)
    model = two_bin_model(signal, EE_BANDS, BB_BANDS, marginalize_noise=True)
    truth = truth_for(model)
    chol = np.linalg.cholesky(model.covariance(truth))
    rng = np.random.default_rng(2)
    noise_idx = [a for a, d in enumerate(model.derivatives) if d.key[0] == 'noise']
    estimates = []
    for _ in range(100):
        initial = np.where(truth > 0, 1.5e-4, 0.)
        initial[noise_idx] = 0.8
        result = estimator.newton_raphson(model, chol @ rng.standard_normal(model.dim), initial, log=lambda *a: None)
        if result.converged:
            estimates.append(result.params[noise_idx])
            error = result.errors[noise_idx]
    assert len(estimates) >= 95
    assert np.all(np.abs(np.mean(estimates, axis=0) - 1.) < 4 * error / np.sqrt(len(estimates)))


def test_band_window_matrix_sums_to_identity_over_each_band():
    """C_b = sum_{l in b} C_l, hence sum_{l in b} W_al = delta_ab (exact for any covariance)."""
    # bands the 4 x 3 pixel patch can tell apart, so that F is well conditioned
    signal = SignalMatrices(*pixel_grid(4, 3), SIZE)
    ee_bands = [(200, 500), (501, 1000), (1001, 1600)]
    bb_bands = ee_bands[1:]
    model = two_bin_model(signal, ee_bands, bb_bands, marginalize_noise=True)
    params = truth_for(model)
    pairs = [(0, 0), (0, 1), (1, 1)]
    ells = np.arange(200, 1601)

    def groups():
        for band in ('EE', 'BB'):
            for ell in ells:
                template = signal.matrix([ell], band)
                yield [estimator.Derivative(('ell', band, ell), template, pair) for pair in pairs]

    window = estimator.band_window_matrix(model, params, groups())
    columns = [(band, ell, pair) for band in ('EE', 'BB') for ell in ells for pair in pairs]
    for b, deriv_b in enumerate(model.derivatives):
        if deriv_b.key[0] == 'noise':
            continue
        band, k = deriv_b.key
        lo, hi = (ee_bands if band == 'EE' else bb_bands)[k]
        cols = [c for c, (bt, ell, pair) in enumerate(columns) if bt == band and lo <= ell <= hi and pair == deriv_b.zbins]
        expected = np.zeros(len(model.derivatives))
        expected[b] = 1.
        np.testing.assert_allclose(window[:, cols].sum(axis=1), expected, atol=1e-8)


def test_half_trace_matches_dense_computation():
    signal = SignalMatrices(*pixel_grid(3, 3), SIZE)
    model = two_bin_model(signal, EE_BANDS, BB_BANDS, marginalize_noise=True)
    params = truth_for(model)
    inv_cov = model.inverse_covariance(params)
    data = np.random.default_rng(3).standard_normal(model.dim)

    def dense(index):
        unit = np.zeros(len(model.derivatives))
        unit[index] = 1.
        return estimator.TomographicModel(model.derivatives, 2).covariance(unit)

    mats = [inv_cov @ dense(a) for a in range(len(model.derivatives))]
    fisher = np.array([[0.5 * np.trace(a @ b) for b in mats] for a in mats])
    grad = np.array([0.5 * (data @ a @ inv_cov @ data - np.trace(a)) for a in mats])
    np.testing.assert_allclose(model.fisher(inv_cov), fisher, rtol=1e-9)
    np.testing.assert_allclose(model.gradient(inv_cov, data), grad, rtol=1e-9, atol=1e-12 * np.abs(grad).max())
