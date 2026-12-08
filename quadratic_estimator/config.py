"""Reading the parameter file (Python syntax, see input/default.ini)."""
import runpy
from types import SimpleNamespace

DEFAULTS = {
    'root_signal': None,                # defaults to root_run
    'mode': 'data',
    'column_ra': 'ALPHA_J2000',
    'column_dec': 'DELTA_J2000',
    'column_e1': 'e1',
    'column_e2': 'e2',
    'column_weight': None,
    'column_m1': None,
    'column_m2': None,
    'column_c1': None,
    'column_c2': None,
    'minimal_number_elements_per_pixel': 1.,
    'subtract_noise_power': True,
    'estimate_sigma_int_avg': False,
    'estimate_sigma_int_pix': False,
    'sigma_int_e1': None,
    'sigma_int_e2': None,
    'sigma_int': None,
    'marginalize_over_noise': False,
    'bands': ['EE', 'BB'],
    'optimize': True,
    'band_window': False,
    'ell_min': 10.,
    'ell_max': 3600.,
    'nell': 100,
    'theory_for_initial_guess_file': None,
    'lambda0': 1.,
    'convergence_criterion': 0.05,
    'max_iterations': 50,
}

REQUIRED = ('root_run', 'root_path_data', 'z_min', 'z_max', 'identifier_in', 'side_length',
            'bands_EE_min', 'bands_EE_max')

# options of the old implementation that have no effect any more
OBSOLETE = ('root_store', 'root_signal_store', 'share_signal_matrices', 'shared_identifier_SM',
            'make_BASH_loopable', 'do_not_invert_that_matrix', 'delete_cache', 'use_sparse_matrices',
            'reset_negative_band_powers', 'resetting_value', 'max_ncpus', 'ncpus_SM', 'ncpus_BWM',
            'numerical_test', 'include_BB_in_convergence', 'calculate_SM_fast',
            'calculate_only_signal_matrices_for_derivatives',
            'calculate_only_signal_matrices_for_band_window_matrix')


def load_config(filename, log=print):
    values = {k: v for k, v in runpy.run_path(filename).items() if not k.startswith('_')}
    missing = [k for k in REQUIRED if k not in values]
    if missing:
        raise ValueError('Missing parameters in {}: {}'.format(filename, ', '.join(missing)))
    ignored = [k for k in OBSOLETE if k in values]
    if ignored:
        log('Ignoring obsolete parameters: {}'.format(', '.join(ignored)))

    cfg = SimpleNamespace(**{**DEFAULTS, **values})
    if cfg.root_signal is None:
        cfg.root_signal = cfg.root_run
    if len(cfg.z_min) != len(cfg.z_max):
        raise ValueError('z_min and z_max must have the same length.')
    unknown = set(cfg.bands) - {'EE', 'BB', 'EB'}
    if unknown or 'EE' not in cfg.bands:
        raise ValueError("bands must contain 'EE' and only 'EE', 'BB', 'EB', got {}".format(cfg.bands))
    if cfg.marginalize_over_noise and not cfg.subtract_noise_power:
        raise ValueError('marginalize_over_noise requires subtract_noise_power.')

    if cfg.estimate_sigma_int_avg:
        cfg.sigma_int_mode = 'avg'
    elif cfg.estimate_sigma_int_pix:
        cfg.sigma_int_mode = 'pix'
    else:
        cfg.sigma_int_mode = 'fixed'
        if cfg.sigma_int_e1 is not None and cfg.sigma_int_e2 is not None:
            cfg.sigma_int = [((a**2 + b**2) / 2.)**0.5 for a, b in zip(cfg.sigma_int_e1, cfg.sigma_int_e2)]
        if cfg.sigma_int is None or len(cfg.sigma_int) != len(cfg.z_min):
            raise ValueError('Give sigma_int (or sigma_int_e1 and sigma_int_e2) for every redshift bin.')

    cfg.columns = {'RA': cfg.column_ra, 'Dec': cfg.column_dec, 'e1': cfg.column_e1, 'e2': cfg.column_e2,
                   'weight': cfg.column_weight, 'm1': cfg.column_m1, 'm2': cfg.column_m2,
                   'c1': cfg.column_c1, 'c2': cfg.column_c2}
    return cfg
