This repository contains code for a quadratic estimator algorithm in order to estimate the weak gravitational lensing shear power spectrum in multipole band powers and in tomographic bins (i.e. redshift slices along the line-of-sight). The algorithm was proposed in [Hu & White 2001 (ApJ, 554, 67)](http://adsabs.harvard.edu/abs/2001ApJ...554...67H), further described in [Lin et al. 2012 (ApJ, 761, 15)](http://adsabs.harvard.edu/abs/2012ApJ...761...15L) and it was expanded in [Köhlinger et al. 2016 (MNRAS, 456, 1508)](http://adsabs.harvard.edu/abs/2016MNRAS.456.1508K) to allow for a tomographic analysis, including its application to shear catalogues from CFHTLenS. Most recently it was used in [Köhlinger et al. 2017 (MNRAS, 471, 4412)](http://adsabs.harvard.edu/abs/2017MNRAS.471.4412K) on shear catalogues from KiDS-450.

The last two papers also include a self-consistent description of the algorithm. The code is under the MIT license and please consider citing the two papers if results based on this code are being published!

## Installation

Python 3.9 or newer with numpy, scipy and astropy:

```
python -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest
```

## Usage

```
python -m quadratic_estimator /your/path/to/your_parameters.ini [identifier] > logfile.out
```

All settings are explained in `input/default.ini`. The optional `identifier` overrides `identifier_in` (handy for looping over many catalogues).

The repository contains:

* `quadratic_estimator` -- the package:
  * `window.py` -- angular moments of the square-pixel window function
  * `signal.py` -- signal matrices (derivatives of the covariance w.r.t. band powers)
  * `estimator.py` -- joint tomographic covariance, Fisher matrix, Newton-Raphson iteration, band window matrix
  * `catalog.py` -- reading catalogues, tangent-plane projection, pixelisation, shape noise
  * `__main__.py` -- the pipeline and its output files
* `tests` -- unit tests and end-to-end tests on simulated shear fields
* `input` -- example parameter file
* `theory_for_initial_guess` -- a theory power spectrum (CFHTLenS-like) that can be used as initial guess

## Outputs

All redshift bins are fitted jointly. Files per band type `<EE, BB, EB>` and redshift bin pair `z<i>xz<j>` (i <= j):

* `band_powers_<type>_z<i>xz<j>.dat` -- columns: naive band centre, l_min, l_max, band power l(l+1)C_l/(2pi), Fisher error
* `multipoles_<type>.dat` -- band centres and limits
* `fisher_matrix.dat`, `band_power_covariance.dat` -- joint Fisher matrix (normalised as Eq. 36 of Hu & White 2001) and its inverse for all parameters; the order is listed in the header and in `parameters.txt`
* `all_estimates.dat` -- parameters after each iteration
* `estimate.npz` -- final parameters (used for a later band window run with `optimize = False`)
* `pixels_z<i>.dat` -- the pixelised shear and noise per redshift bin
* `band_window_matrix_nell<n>.npz` -- full band window matrix (Eqs. 25-28 of Köhlinger et al. 2017): rows are all parameters, columns all (type, pair, l) combinations. It is evaluated at the multipole nodes only; to predict band powers, interpolate it to all integer l and use <B_A> = sum_l sum_(type, pair) W_A(type, pair, l) l(l+1)C(type, pair, l)/(2pi) (their Eq. 10)
* `band_window_matrix_<type>_z<i>xz<j>_nell<n>.dat` -- the block for the same band type and pair, at the multipoles in `multipole_nodes_for_band_window_functions_nell<n>.dat`

## Changes in version 2

Version 2 is a rewrite of the version used in the papers (commit `cf8d5ae`). It fixes these errors:

* The joint tomographic covariance is used again. Commit `169ded2` fitted every redshift bin pair separately with the covariance of a single bin, which is wrong for cross-correlations.
* The EB signal matrix had a stray `*` instead of `+` in `Q_12`: `2*J0*+2*c8*J8`, which Python evaluates as 4·J0·c8·J8, instead of `2*J0 + 2*c8*J8`. This only affects runs that fit EB, mainly the highest bands.
* The window moment w4 was used as an absolute value. It is negative below the pixel scale.
* Convergence compared each estimate with the one two iterations before.
* The per-pixel estimate of sigma_int had wrong units and normalisation.
* The pixel grid dropped galaxies in the last partial row and column of pixels.
* Without a tangent point in the FITS header, every redshift bin got its own tangent point.

Other changes: no temporary files, no global state and no multiprocessing (numpy's linear algebra is already parallel); Cholesky solves instead of explicit inverses; negative band powers are no longer reset; instead each Newton-Raphson (Fisher-scoring) step is halved until the likelihood increases. Note that with negative band powers allowed the likelihood is unbounded where the covariance becomes singular; with few modes per band (small fields) the iteration can run into that boundary, in which case it stops and reports that it did not converge. Convergence is measured in units of the Fisher error; the noise variance includes the multiplicative bias correction; the band window matrix keeps the noise parameters in the Fisher matrix and is given per band type and redshift bin pair.

If you want to contribute to this project, please use a dedicated branch per feature/bugfix.

For questions/comments/issues/requests please use the issue-tracking system!

Last but not least you might want to play around with some real data, hence here are links to a personal choice of public shear catalogues (follow their acknowledgement policy if you use them!):

* CFHTLenS: http://www.cfhtlens.org/astronomers/data-store
* KiDS-450: http://kids.strw.leidenuniv.nl/sciencedata.php
