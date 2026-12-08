"""Run the quadratic estimator on shear catalogues.

    python -m quadratic_estimator /path/to/params.ini [identifier]

The optional identifier overrides `identifier_in` of the parameter file (handy
for looping over many catalogues).
"""
import argparse
import hashlib
import os
from timeit import default_timer as timer

import numpy as np

from . import catalog, estimator
from .config import load_config
from .signal import SignalMatrices, band_multipoles


def log_spaced_integers(start, end, n):
    """n distinct integers from start to end (inclusive), log-spaced where possible."""
    result = [float(start)]
    while len(result) < n:
        ratio = (float(end) / result[-1])**(1. / (n - len(result)))
        result.append(max(result[-1] * ratio, result[-1] + 1.))
    return np.round(result).astype(int)


def band_limits(cfg):
    """{band type: list of (l_min, l_max)}; BB and EB bands omit the lowest EE band."""
    ee = list(zip(cfg.bands_EE_min, cfg.bands_EE_max))
    return {band: (ee if band == 'EE' else ee[1:]) for band in cfg.bands}


def output_paths(cfg, nzbins):
    if cfg.sigma_int_mode == 'fixed':
        sigma_name = 'sigma_int{:.2f}'.format(cfg.sigma_int[0])
    else:
        sigma_name = 'sigma_int_est_' + cfg.sigma_int_mode
    zrange = '{:.2f}z{:.2f}'.format(min(cfg.z_min), max(cfg.z_max))
    run_dir = os.path.join(cfg.root_run, sigma_name, 'pix{:.3f}'.format(cfg.side_length), zrange,
                           '{}zbins'.format(nzbins), cfg.identifier_in)
    signal_dir = os.path.join(cfg.root_signal, 'signal_matrices')
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(signal_dir, exist_ok=True)
    return run_dir, signal_dir


def cached_signal_matrix(signal, signal_dir, geometry_id, band, l_min, l_max):
    """Signal matrix of one band, cached on disk per pixel geometry."""
    fname = os.path.join(signal_dir, 'signal_{}_{:.0f}-{:.0f}_{}.npy'.format(band, l_min, l_max, geometry_id))
    if os.path.isfile(fname):
        return np.load(fname)
    t0 = timer()
    matrix = signal.matrix(band_multipoles(l_min, l_max), band)
    np.save(fname, matrix)
    print('Signal matrix {} {:.0f} <= l <= {:.0f}: {:.1f}s'.format(band, l_min, l_max, timer() - t0))
    return matrix


def initial_guess(cfg, limits):
    centres = 0.5 * (np.asarray(cfg.bands_EE_min) + np.asarray(cfg.bands_EE_max))
    if cfg.theory_for_initial_guess_file:
        ells, power = np.loadtxt(cfg.theory_for_initial_guess_file, usecols=(0, 1), unpack=True)
        guess_ee = np.interp(centres, ells, power)
    else:
        guess_ee = np.full(centres.size, 1e-6)
    return {band: (guess_ee if band == 'EE' else np.zeros(len(limits[band]))) for band in limits}


def build_model(cfg, field, templates, limits):
    """Derivatives for all band types, bands and redshift bin pairs (plus noise amplitudes)."""
    nz = len(field.bins)
    pairs = [(i, j) for i in range(nz) for j in range(i, nz)]
    guesses = initial_guess(cfg, limits)
    derivs, initial = [], []
    for band in cfg.bands:
        for k in range(len(limits[band])):
            for i, j in pairs:
                derivs.append(estimator.Derivative((band, k), templates[band][k], (i, j),
                                                   '{} band{} z{}xz{}'.format(band, k + 1, i + 1, j + 1)))
                initial.append(guesses[band][k])

    fixed_noise = None
    if cfg.subtract_noise_power:
        noise = np.concatenate([b.noise for b in field.bins])
        if cfg.marginalize_over_noise:
            for i, b in enumerate(field.bins):
                derivs.append(estimator.Derivative(('noise', i), np.diag(b.noise), (i, i),
                                                   'noise amplitude z{}'.format(i + 1)))
                initial.append(1.)
        else:
            fixed_noise = noise
    return estimator.TomographicModel(derivs, nz, fixed_noise), np.array(initial), pairs


def write_band_powers(run_dir, cfg, model, result, limits):
    labels = [d.label for d in model.derivatives]
    errors = result.errors
    for band in cfg.bands:
        lims = np.array(limits[band], dtype=float)
        np.savetxt(os.path.join(run_dir, 'multipoles_{}.dat'.format(band)),
                   np.column_stack((lims.mean(axis=1), lims[:, 0], lims[:, 1])),
                   header='naive bin centre, l_min, l_max')
        for i, j in sorted({d.zbins for d in model.derivatives if d.key[0] == band}):
            idx = [a for a, d in enumerate(model.derivatives) if d.key[0] == band and d.zbins == (i, j)]
            np.savetxt(os.path.join(run_dir, 'band_powers_{}_z{}xz{}.dat'.format(band, i + 1, j + 1)),
                       np.column_stack((lims.mean(axis=1), lims[:, 0], lims[:, 1], result.params[idx], errors[idx])),
                       header='naive bin centre, l_min, l_max, band power l(l+1)C_l/(2pi), Fisher error')
    header = 'parameters (in this order):\n' + '\n'.join(labels)
    np.savetxt(os.path.join(run_dir, 'fisher_matrix.dat'), result.fisher, header=header)
    np.savetxt(os.path.join(run_dir, 'band_power_covariance.dat'), np.linalg.inv(result.fisher), header=header)
    np.savetxt(os.path.join(run_dir, 'all_estimates.dat'), result.history,
               header='one row per iteration (row 0: initial guess); ' + header)
    with open(os.path.join(run_dir, 'parameters.txt'), 'w') as f:
        f.write('\n'.join(labels) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config')
    parser.add_argument('identifier', nargs='?')
    args = parser.parse_args(argv)
    t_start = timer()

    cfg = load_config(args.config)
    if args.identifier:
        cfg.identifier_in = args.identifier
    nz = len(cfg.z_min)
    run_dir, signal_dir = output_paths(cfg, nz)

    catalogs = []
    for zmin, zmax in zip(cfg.z_min, cfg.z_max):
        fname = os.path.join(cfg.root_path_data, '{:.2f}z{:.2f}'.format(zmin, zmax), cfg.identifier_in + '.fits')
        print('Reading', fname)
        catalogs.append(catalog.read_catalog(fname, cfg.columns))
    field = catalog.pixelize(catalogs, cfg.side_length, flat_coordinates=(cfg.mode != 'data'),
                             min_n_eff=cfg.minimal_number_elements_per_pixel,
                             sigma_int=cfg.sigma_int, sigma_int_mode=cfg.sigma_int_mode)
    print('Tangent point: RA = {:.5f}, Dec = {:.5f} deg'.format(*field.tangent_point))
    print('Pixel grid {} x {}, {} unmasked pixels'.format(field.shape[1], field.shape[0], field.x.size))
    for i, b in enumerate(field.bins):
        print('z-bin {}: sigma_int = {:.4f}, N_eff = {:.1f}'.format(i + 1, b.sigma_int, b.n_eff.sum()))
        np.savetxt(os.path.join(run_dir, 'pixels_z{}.dat'.format(i + 1)),
                   np.column_stack((field.x, field.y, b.shear.reshape(2, -1).T, b.noise.reshape(2, -1).T, b.n_eff)),
                   header='x [rad], y [rad], g1, g2, noise variance g1, noise variance g2, N_eff')

    geometry_id = hashlib.sha1(np.round(np.column_stack((field.x, field.y)), 12).tobytes()
                               + np.float64(field.pixel_size).tobytes()).hexdigest()[:12]
    signal = SignalMatrices(field.x, field.y, field.pixel_size)
    limits = band_limits(cfg)
    templates = {band: [cached_signal_matrix(signal, signal_dir, geometry_id, band, lo, hi) for lo, hi in limits[band]]
                 for band in cfg.bands}
    model, initial, pairs = build_model(cfg, field, templates, limits)
    data = np.concatenate([b.shear for b in field.bins])
    state_file = os.path.join(run_dir, 'estimate.npz')

    if cfg.optimize:
        t0 = timer()
        result = estimator.newton_raphson(model, data, initial, step=cfg.lambda0, tolerance=cfg.convergence_criterion,
                                          max_iterations=cfg.max_iterations)
        print('{} after {} iterations ({:.1f}s).'.format('Converged' if result.converged else 'NOT converged',
                                                       result.iterations, timer() - t0))
        write_band_powers(run_dir, cfg, model, result, limits)
        np.savez(state_file, params=result.params, labels=[d.label for d in model.derivatives])
        params = result.params
    else:
        params = np.load(state_file)['params']

    if cfg.band_window:
        t0 = timer()
        ells = log_spaced_integers(cfg.ell_min, cfg.ell_max, cfg.nell)

        def groups():
            for band in cfg.bands:
                for ell in ells:
                    template = signal.matrix([ell], band)
                    yield [estimator.Derivative(('ell', band, ell), template, pair) for pair in pairs]

        window = estimator.band_window_matrix(model, params, groups())
        columns = [(band, pair, ell) for band in cfg.bands for ell in ells for pair in pairs]
        np.savez(os.path.join(run_dir, 'band_window_matrix_nell{}.npz'.format(cfg.nell)), window=window, ells=ells,
                 rows=[d.label for d in model.derivatives],
                 columns=['{} z{}xz{} l={}'.format(b, p[0] + 1, p[1] + 1, l) for b, p, l in columns])
        np.savetxt(os.path.join(run_dir, 'multipole_nodes_for_band_window_functions_nell{}.dat'.format(cfg.nell)), ells)
        # convenience files: window of each band power w.r.t. its own band type and z-bin pair
        for band in cfg.bands:
            for pair in pairs:
                rows = [a for a, d in enumerate(model.derivatives) if d.key[0] == band and d.zbins == pair]
                cols = [c for c, (b, p, _) in enumerate(columns) if b == band and p == pair]
                np.savetxt(os.path.join(run_dir, 'band_window_matrix_{}_z{}xz{}_nell{}.dat'.format(
                    band, pair[0] + 1, pair[1] + 1, cfg.nell)), window[np.ix_(rows, cols)])
        print('Band window matrix: {:.1f}s'.format(timer() - t0))

    print('Done in {:.1f} min. Results in {}'.format((timer() - t_start) / 60., run_dir))


if __name__ == '__main__':
    main()
