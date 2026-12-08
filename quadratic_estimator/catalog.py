"""Reading shear catalogues and binning them into square pixels on the tangent plane."""
from dataclasses import dataclass

import numpy as np

# column names that may be set to None (or the legacy value 'dummy') if absent
OPTIONAL_COLUMNS = ('weight', 'm1', 'm2', 'c1', 'c2')


def read_catalog(filename, columns):
    """Read a FITS catalogue. Returns (ra, dec, e1, e2, weight, m1, m2, header).

    `columns` maps 'RA', 'Dec', 'e1', 'e2', 'weight', 'm1', 'm2', 'c1', 'c2' to
    column names. Additive biases c1, c2 are subtracted here.
    """
    from astropy.io import fits

    with fits.open(filename, memmap=True) as hdul:
        table = hdul[1].data
        header = hdul[0].header

        def column(name, default):
            colname = columns.get(name)
            if colname in (None, 'dummy'):
                return np.full(len(table), default)
            return np.asarray(table[colname], dtype=float)

        ra = column('RA', np.nan)
        dec = column('Dec', np.nan)
        e1 = column('e1', np.nan) - column('c1', 0.)
        e2 = column('e2', np.nan) - column('c2', 0.)
        weight = column('weight', 1.)
        m1 = column('m1', 0.)
        m2 = column('m2', 0.)
        tp = (header['TP_ALPHA_J2000'], header['TP_DELTA_J2000']) if 'TP_ALPHA_J2000' in header else None
    return ra, dec, e1, e2, weight, m1, m2, tp


def gnomonic(ra, dec, ra0, dec0):
    """Gnomonic projection (degrees in, radians out) with x pointing to decreasing RA."""
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    a0, d0 = np.deg2rad(ra0), np.deg2rad(dec0)
    cos_c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    x = -np.cos(d) * np.sin(a - a0) / cos_c
    y = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cos_c
    return x, y


def tangent_point(ra, dec):
    """Intersection of the great circles through the diagonals of the RA/Dec bounding box."""
    def unit_vector(ra_deg, dec_deg):
        a, d = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
        return np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])

    ra_min, ra_max, dec_min, dec_max = ra.min(), ra.max(), dec.min(), dec.max()
    normal1 = np.cross(unit_vector(ra_min, dec_max), unit_vector(ra_max, dec_min))
    normal2 = np.cross(unit_vector(ra_max, dec_max), unit_vector(ra_min, dec_min))
    point = np.cross(normal1, normal2)
    point /= np.linalg.norm(point)
    for candidate in (point, -point):
        ra0 = np.rad2deg(np.arctan2(candidate[1], candidate[0])) % 360.
        dec0 = np.rad2deg(np.arcsin(candidate[2]))
        if ra_min <= ra0 <= ra_max and dec_min <= dec0 <= dec_max:
            return ra0, dec0
    return ra0, dec0


@dataclass
class PixelizedBin:
    """Pixelised shear of one redshift bin on the common (unmasked) pixels."""
    shear: np.ndarray       # (g1 of all pixels, g2 of all pixels)
    noise: np.ndarray       # shape-noise variance per entry of `shear`
    n_eff: np.ndarray       # effective number of galaxies per pixel
    sigma_int: float        # intrinsic ellipticity dispersion (per component)


@dataclass
class PixelizedField:
    x: np.ndarray           # pixel centres (radians) of unmasked pixels
    y: np.ndarray
    pixel_size: float       # radians
    bins: list
    tangent_point: tuple
    shape: tuple            # (ny, nx) of the full pixel grid


def pixelize(catalogs, pixel_size_deg, flat_coordinates=False, min_n_eff=1., sigma_int=None, sigma_int_mode='fixed'):
    """Bin shear catalogues of all redshift bins on one common pixel grid.

    catalogs : list of tuples (ra, dec, e1, e2, weight, m1, m2, tangent_point), one per bin
    flat_coordinates : if True, RA/Dec are used as flat x/y (e.g. for mocks)
    min_n_eff : pixels must contain at least this effective number of galaxies in all bins
    sigma_int_mode : 'fixed' (use `sigma_int` per bin), 'avg' (estimate one value per bin)
                     or 'pix' (estimate per pixel)
    """
    nz = len(catalogs)
    if flat_coordinates:
        tp = (0., 0.)
        coords = [(np.deg2rad(c[0]), np.deg2rad(c[1])) for c in catalogs]
    else:
        tp = catalogs[0][7]
        if tp is None:
            tp = tangent_point(np.concatenate([c[0] for c in catalogs]), np.concatenate([c[1] for c in catalogs]))
        coords = [gnomonic(c[0], c[1], *tp) for c in catalogs]

    # common region of all bins
    xmin = max(x.min() for x, _ in coords)
    xmax = min(x.max() for x, _ in coords)
    ymin = max(y.min() for _, y in coords)
    ymax = min(y.max() for _, y in coords)
    size = np.deg2rad(pixel_size_deg)
    nx = int(np.ceil((xmax - xmin) / size))
    ny = int(np.ceil((ymax - ymin) / size))
    npix = nx * ny

    sums = []
    for (x, y), cat in zip(coords, catalogs):
        _, _, e1, e2, w, m1, m2, _ = cat
        ix = np.floor((x - xmin) / size).astype(int)
        iy = np.floor((y - ymin) / size).astype(int)
        # galaxies exactly on the upper edge belong to the last pixel
        ix[x == xmax] = nx - 1
        iy[y == ymax] = ny - 1
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        pix = iy[inside] * nx + ix[inside]
        w, e1, e2, m1, m2 = (v[inside] for v in (w, e1, e2, m1, m2))

        def total(values):
            return np.bincount(pix, weights=values, minlength=npix)

        sums.append(dict(pix=pix, w=w, e1=e1, e2=e2,
                         sum_w=total(w), sum_w2=total(w * w), sum_we1=total(w * e1),
                         sum_we2=total(w * e2), sum_wm1=total(w * m1), sum_wm2=total(w * m2)))

    with np.errstate(invalid='ignore', divide='ignore'):
        n_eff_all = [s['sum_w']**2 / s['sum_w2'] for s in sums]
        mask = np.all([np.nan_to_num(n) >= min_n_eff for n in n_eff_all], axis=0)

    bins = []
    for index, s in enumerate(sums):
        sum_w = s['sum_w'][mask]
        n_eff = n_eff_all[index][mask]
        m1_avg = s['sum_wm1'][mask] / sum_w
        m2_avg = s['sum_wm2'][mask] / sum_w
        g1 = s['sum_we1'][mask] / sum_w / (1. + m1_avg)
        g2 = s['sum_we2'][mask] / sum_w / (1. + m2_avg)

        if sigma_int_mode == 'fixed':
            sigma_sqr = sigma_int[index]**2 * np.ones_like(n_eff)
        else:
            # weighted dispersion of galaxies in unmasked pixels around their mean
            used = mask[s['pix']]
            w, e1, e2 = s['w'][used], s['e1'][used], s['e2'][used]
            e1_mean = np.average(e1, weights=w)
            e2_mean = np.average(e2, weights=w)
            if sigma_int_mode == 'avg':
                var = 0.5 * (np.average((e1 - e1_mean)**2, weights=w) + np.average((e2 - e2_mean)**2, weights=w))
                sigma_sqr = var * np.ones_like(n_eff)
            elif sigma_int_mode == 'pix':
                pix = s['pix'][used]
                sum_dev = np.bincount(pix, weights=0.5 * w * ((e1 - e1_mean)**2 + (e2 - e2_mean)**2), minlength=npix)
                sigma_sqr = sum_dev[mask] / sum_w
            else:
                raise ValueError('sigma_int_mode must be fixed, avg or pix, got {!r}'.format(sigma_int_mode))

        # variance of the weighted mean ellipticity, propagated through the m-correction
        noise = np.concatenate((sigma_sqr / n_eff / (1. + m1_avg)**2, sigma_sqr / n_eff / (1. + m2_avg)**2))
        bins.append(PixelizedBin(shear=np.concatenate((g1, g2)), noise=noise, n_eff=n_eff,
                                 sigma_int=float(np.sqrt(np.mean(sigma_sqr)))))

    x_centres = xmin + (np.arange(nx) + 0.5) * size
    y_centres = ymin + (np.arange(ny) + 0.5) * size
    xx, yy = np.meshgrid(x_centres, y_centres)
    return PixelizedField(x=xx.ravel()[mask], y=yy.ravel()[mask], pixel_size=size, bins=bins,
                          tangent_point=tp, shape=(ny, nx))
