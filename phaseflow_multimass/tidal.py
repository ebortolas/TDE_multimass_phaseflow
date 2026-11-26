"""Tidal-disruption and direct-capture radii."""

import numpy as np

from .units import RSUN_PC, gravitational_radius_pc


def eta_ryu2020(mstar, mbh):
    """Tidal-radius form factor ``eta`` of Ryu et al. (2020).

    The physical tidal radius is ``r_t = eta * (M_bh/m)^(1/3) * R``, with

        eta = (0.80 + 0.26 (M_bh / 1e6 Msun)^0.5)
              * (1.47 + exp[(m - 0.669)/0.137]) / (1 + 2.34 exp[(m - 0.669)/0.137])

    Parameters
    ----------
    mstar : float or array_like
        Stellar mass [Msun].
    mbh : float
        Black hole mass [Msun].
    """
    mstar = np.asarray(mstar, dtype=float)
    x = np.exp((mstar - 0.669) / 0.137)
    return (0.80 + 0.26 * (mbh * 1e-6) ** 0.5) * (1.47 + x) / (1.0 + 2.34 * x)


def tidal_radius_pc(mstar, rstar_rsun, mbh, eta=1.0):
    """Tidal radius ``eta * (M_bh/m)^(1/3) * R`` in pc.

    Parameters
    ----------
    mstar : array_like
        Mass of the object [Msun].
    rstar_rsun : array_like
        Radius of the object [Rsun].
    mbh : float
        Black hole mass [Msun].
    eta : float or array_like
        Dimensionless form factor.
    """
    return eta * (mbh / np.asarray(mstar)) ** (1.0 / 3.0) * np.asarray(rstar_rsun) * RSUN_PC


def capture_radius_pc(mstar, rstar_rsun, mbh, eta=1.0, n_rg=4.0):
    """Capture radius: the tidal radius, or ``n_rg`` gravitational radii if that is larger.

    Objects without a radius (NaN, i.e. neutron stars and black holes) are
    always captured directly.

    Returns
    -------
    r_capt : ndarray
        Capture radius [pc].
    direct : ndarray of bool
        True where the object is swallowed whole instead of disrupted.
    """
    r_direct = n_rg * gravitational_radius_pc(mbh)
    with np.errstate(invalid="ignore"):
        rt = tidal_radius_pc(mstar, rstar_rsun, mbh, eta)
        direct = ~(rt > r_direct)          # True for NaN radii too
    return np.where(direct, r_direct, rt), direct
