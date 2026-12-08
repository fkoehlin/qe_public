"""Maximum-likelihood band powers for tomographic shear data.

Implements the quadratic estimator of Hu & White (2001, ApJ 554, 67), iterated
to the maximum of the likelihood, extended to tomographic bins as in
Koehlinger et al. (2016, MNRAS 456, 1508), and the band window matrix of
Lin et al. (2012, ApJ 761, 15).

The data vector is the concatenation d = (d_1, ..., d_nz) of the pixelised
shear of all redshift bins (each d_i of length m = 2 npix). The model
covariance is

    C = N + sum_a p_a C_a,

where each derivative C_a = dC/dp_a places one m x m template S_a into the
blocks (i, j) and (j, i) of the redshift bin pair of parameter a.

All Fisher matrices and window matrices here follow the paper definitions,
including the factor 1/2:

    F_ab = 1/2 Tr[C^-1 C_a C^-1 C_b]
    q_a  = 1/2 (d^T C^-1 C_a C^-1 d - Tr[C^-1 C_a])
    dp   = F^-1 q
    W_al = sum_b (F^-1)_ab 1/2 Tr[C^-1 C_b C^-1 C_l]

(Hu & White 2001, Eqs. 35-36; Lin et al. 2012, Eq. 21; Koehlinger et al. 2016,
Eqs. 11-15). The step size `step` is the lambda of Hu & White's Eq. (35).
As in Koehlinger et al. (2017, KiDS-450, App. A, Eqs. 25-28), W has one column
per (band type, redshift pair, l), including all cross-terms. Koehlinger et al.
(2016, Eq. 47) and the old code used one derivative C_l summed over all pairs and
types; summing the columns gives that version.

Because C_a is block sparse, the traces are summed block by block with the
blocks of G = C^-1:  1/2 Tr[G (E_pq x S_a) G (E_rs x S_b)] = 1/2 Tr[G_sp S_a G_qr S_b].
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import linalg


@dataclass(frozen=True, eq=False)
class Derivative:
    """One parameter derivative dC/dp = S placed at redshift bin pair (i, j).

    `key` identifies the template S; derivatives sharing a key must share S.
    It is used to compute the products G_kl S only once per template.
    """
    key: object
    template: np.ndarray = field(repr=False)
    zbins: tuple
    label: str = ''

    @property
    def placements(self):
        i, j = self.zbins
        return ((i, j),) if i == j else ((i, j), (j, i))


class TomographicModel:
    """Covariance model C = diag(fixed_noise) + sum_a p_a C_a."""

    def __init__(self, derivatives, nzbins, fixed_noise=None):
        self.derivatives = list(derivatives)
        self.nzbins = nzbins
        self.block_size = self.derivatives[0].template.shape[0]
        self.dim = nzbins * self.block_size
        if fixed_noise is None:
            fixed_noise = np.zeros(self.dim)
        self.fixed_noise = np.asarray(fixed_noise, dtype=float)

    def covariance(self, params):
        m = self.block_size
        cov = np.diag(self.fixed_noise)
        for p, deriv in zip(params, self.derivatives):
            for k, l in deriv.placements:
                cov[k * m:(k + 1) * m, l * m:(l + 1) * m] += p * deriv.template
        return cov

    def inverse_covariance(self, params):
        """C^-1 via Cholesky; raises numpy.linalg.LinAlgError if C is not positive definite."""
        factor = linalg.cho_factor(self.covariance(params), lower=True)
        inv = linalg.cho_solve(factor, np.eye(self.dim))
        return 0.5 * (inv + inv.T)

    def log_likelihood(self, params, data):
        """-1/2 (d^T C^-1 d + ln det C), or -inf if C is not positive definite."""
        try:
            factor = linalg.cho_factor(self.covariance(params), lower=True)
        except linalg.LinAlgError:
            return -np.inf
        return -0.5 * (data @ linalg.cho_solve(factor, data) + 2. * np.sum(np.log(np.diag(factor[0]))))

    def _blocks(self, inv_cov):
        m = self.block_size
        return inv_cov.reshape(self.nzbins, m, self.nzbins, m).transpose(0, 2, 1, 3)

    def fisher(self, inv_cov):
        return half_trace_matrix(self._blocks(inv_cov), self.derivatives, self.derivatives)

    def gradient(self, inv_cov, data):
        """q_a = 1/2 (d^T G C_a G d - Tr[G C_a])."""
        blocks = self._blocks(inv_cov)
        v = (inv_cov @ data).reshape(self.nzbins, self.block_size)
        grad = np.zeros(len(self.derivatives))
        for a, deriv in enumerate(self.derivatives):
            S = deriv.template
            for p, q in deriv.placements:
                grad[a] += v[p] @ S @ v[q] - np.einsum('ij,ji->', blocks[q, p], S)
        return 0.5 * grad


def template_products(blocks, derivs):
    """Products G_kl S for all k, l (shape nz x nz x m x m), once per template."""
    products = {}
    for deriv in derivs:
        if deriv.key not in products:
            products[deriv.key] = blocks @ deriv.template
    return products


def half_trace_matrix(blocks, derivs_a, derivs_b, products_a=None):
    """M_ab = 1/2 Tr[G C_a G C_b] for block-sparse derivatives; `blocks[k, l]` = G_kl.

    `products_a` (from `template_products(blocks, derivs_a)`) can be passed in
    to reuse it between calls.
    """
    if products_a is None:
        products_a = template_products(blocks, derivs_a)

    # b-templates are handled one at a time, so they need not all be in memory
    groups_b = {}
    for b, deriv in enumerate(derivs_b):
        groups_b.setdefault(deriv.key, []).append(b)

    result = np.zeros((len(derivs_a), len(derivs_b)))
    for key, indices in groups_b.items():
        prod_b = products_a.get(key)
        if prod_b is None:
            prod_b = blocks @ derivs_b[indices[0]].template
        for b in indices:
            deriv_b = derivs_b[b]
            for a, deriv_a in enumerate(derivs_a):
                prod_a = products_a[deriv_a.key]
                total = 0.
                for p, q in deriv_a.placements:
                    for r, s in deriv_b.placements:
                        total += np.einsum('ij,ji->', prod_a[s, p], prod_b[q, r])
                result[a, b] = 0.5 * total
    return result


@dataclass
class EstimationResult:
    params: np.ndarray
    fisher: np.ndarray            # Fisher matrix at the final estimate
    history: np.ndarray           # parameters after each iteration (row 0: initial guess)
    converged: bool
    iterations: int

    @property
    def errors(self):
        return np.sqrt(np.diag(np.linalg.inv(self.fisher)))


def newton_raphson(model, data, initial, step=1., tolerance=0.05, max_iterations=50, log=print):
    """Iterate p <- p + lam * F^-1 q until every parameter changes by less than
    `tolerance` times its Fisher error.

    lam starts at `step` and is halved until the likelihood increases (which also
    keeps the covariance positive definite). Plain Fisher-scoring steps can
    overshoot towards a nearly singular covariance and then diverge.
    """
    params = np.array(initial, dtype=float)
    history = [params.copy()]
    converged = False
    iteration = 0
    log_like = model.log_likelihood(params, data)
    if not np.isfinite(log_like):
        raise ValueError('The covariance at the initial guess is not positive definite.')
    for iteration in range(1, max_iterations + 1):
        inv_cov = model.inverse_covariance(params)
        fisher = model.fisher(inv_cov)
        variances = np.diag(np.linalg.inv(fisher))
        try:
            if np.any(variances <= 0):
                raise linalg.LinAlgError('Fisher matrix not positive definite')
            delta = linalg.solve(fisher, model.gradient(inv_cov, data), assume_a='pos')
        except linalg.LinAlgError:
            # With negative band powers allowed, the likelihood is unbounded where C becomes
            # singular; with few modes per band the iteration can run into that boundary.
            log('Fisher matrix singular in iteration {:d}: the covariance is close to singular '
                '(too few modes per band?). Stopping.'.format(iteration))
            break

        lam = step
        while True:
            trial_log_like = model.log_likelihood(params + lam * delta, data)
            if trial_log_like >= log_like:
                break
            lam *= 0.5
            if lam < 1e-8:
                # no improvement along the step: we are at the maximum within numerical precision
                lam = 0.
                trial_log_like = log_like
                break
        params = params + lam * delta
        log_like = trial_log_like
        history.append(params.copy())

        change = np.max(np.abs(lam * delta) / np.sqrt(variances))
        log('Iteration {:d}: step = {:.3g}, max |change| / error = {:.3g}'.format(iteration, lam, change))
        if change < tolerance:
            converged = True
            break

    fisher = model.fisher(model.inverse_covariance(params))
    return EstimationResult(params, fisher, np.array(history), converged, iteration)


def band_window_matrix(model, params, ell_derivative_groups):
    """W = F^-1 T with T_al = 1/2 Tr[C^-1 C_a C^-1 C_l], at the parameters `params`.

    `ell_derivative_groups` is an iterable of lists of Derivative; it may be a
    generator, so that only one group of templates is in memory at a time.
    Rows of W follow `model.derivatives` (noise parameters included, as they
    are part of the estimator), columns follow the concatenated groups.
    """
    blocks = model._blocks(model.inverse_covariance(params))
    products = template_products(blocks, model.derivatives)
    fisher = half_trace_matrix(blocks, model.derivatives, model.derivatives, products)
    traces = [half_trace_matrix(blocks, model.derivatives, group, products) for group in ell_derivative_groups]
    return linalg.solve(fisher, np.hstack(traces), assume_a='pos')
