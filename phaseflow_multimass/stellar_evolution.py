"""Simple stellar-evolution prescriptions used to evolve the IMF.

Every function takes masses in Msun and returns radii in solar radii, and
every function works on arrays.

Contents
--------
* main-sequence (MS) radii: :func:`ms_radius_powerlaw` and :class:`BressanRadius`;
* white-dwarf (WD) masses and radii: :func:`wd_mass` and :func:`wd_radius`;
* neutron-star / black-hole remnant masses: :class:`RemnantMassTable` and
  :func:`remnant_mass_madau`;
* stellar lifetime and turn-off mass: :func:`ms_lifetime_gyr` and :func:`turnoff_mass`,
  with a fit to Raiteri et al. (1996) and PARSEC lifetimes by default, or the
  ``m^-2.5`` power law of Bortolas (2022).
"""

import glob
import os
from functools import lru_cache

import numpy as np
from scipy import interpolate

#: Initial mass [Msun] above which stars end up as neutron stars or black holes
#: rather than white dwarfs.
M_WD_MAX = 8.7

#: Solar radius in cm.
RSUN_CM = 6.957e10

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


# ============================================================================ #
# Main-sequence lifetime
# ============================================================================ #
#: Available stellar-lifetime prescriptions; the first is the default.
LIFETIME_PRESCRIPTIONS = ("fit", "powerlaw")

#: Coefficients of the default lifetime fit (see :func:`ms_lifetime_gyr`):
#: ``t = T_INF + 10**(a0 + a1 x + a2 x**2)`` Gyr with ``x = log10(m / Msun)``.
LIFETIME_FIT_COEFFS = (0.99338, -3.26633, 0.62009)
#: Asymptotic lifetime of the most massive stars [Gyr] in the default fit.
LIFETIME_FIT_TINF_GYR = 2.3005e-3


def _check_prescription(prescription):
    if prescription not in LIFETIME_PRESCRIPTIONS:
        raise ValueError(f"prescription must be one of {LIFETIME_PRESCRIPTIONS}, "
                         f"not {prescription!r}")


def ms_lifetime_gyr(m, prescription="fit"):
    """Stellar lifetime [Gyr] of a star of initial mass ``m`` [Msun].

    This is the time after which the star leaves the main sequence and turns
    into a remnant.

    Parameters
    ----------
    m : array_like
        Initial mass [Msun].
    prescription : {"fit", "powerlaw"}
        * ``"fit"`` (default): ``t = t_inf + 10**(a0 + a1 x + a2 x²)`` Gyr,
          ``x = log10(m)``, with ``a0 = 0.99338``, ``a1 = -3.26633``,
          ``a2 = 0.62009`` and ``t_inf = 2.30 Myr``
          (:data:`LIFETIME_FIT_COEFFS`, :data:`LIFETIME_FIT_TINF_GYR`).
          It is a least-squares fit in ``log t`` to two sets of solar-metallicity
          (Z = 0.02) lifetimes:

          - 0.6-2 Msun: the fit of Raiteri, Villata & Navarro (1996, A&A 315,
            105, eq. 3) to the Padova tracks (combined H and He burning time);
          - 2-150 Msun: the PARSEC tracks (Bressan et al. 2012) as tabulated
            in SEVN (Iorio et al. 2023, ``SEVNtracks_parsec_ov05_AGB``,
            Z = 0.02), time at which the remnant forms.

          The quadratic term reproduces the flattening of the lifetime of
          massive stars and ``t_inf`` their minimum lifetime of ~3 Myr, which
          a single power law cannot describe. The fit matches the data within
          10% below 2 Msun and above 8 Msun, and within 20% in between: around
          2 Msun the PARSEC lifetimes (with convective overshooting) are ~20%
          longer than Raiteri's, and the fit lies between them. Lifetimes at
          Z = 0.002 differ from the fit by up to ~25%. It is meant for
          0.6-150 Msun; below 0.6 Msun it is an extrapolation (lifetimes much
          longer than a Hubble time).
        * ``"powerlaw"``: ``t = 10 Gyr * m^-2.5``. This is the prescription of
          the original code, used in Bortolas (2022, MNRAS,
          doi:10.1093/mnras/stac262). It is accurate to a few % above ~5 Gyr
          (m <~ 1.3 Msun), overestimates the turn-off mass by 15-25% between
          ~30 Myr and ~3 Gyr, and fails for massive stars (it gives 0.1 Myr at
          100 Msun instead of ~3 Myr). Use it to reproduce the paper.
    """
    _check_prescription(prescription)
    m = np.asarray(m, dtype=float)
    if prescription == "powerlaw":
        return 10.0 * m ** -2.5
    a0, a1, a2 = LIFETIME_FIT_COEFFS
    x = np.log10(m)
    return LIFETIME_FIT_TINF_GYR + 10.0 ** (a0 + a1 * x + a2 * x * x)


def turnoff_mass(t_gyr, prescription="fit"):
    """Main-sequence turn-off mass [Msun] at age ``t_gyr``; the inverse of :func:`ms_lifetime_gyr`.

    The break mass ``mBreak`` used to build the initial conditions is the
    turn-off mass at the age the stellar population is assumed to have, for
    a population born in a single burst.

    Parameters
    ----------
    t_gyr : array_like
        Age of the population [Gyr].
    prescription : {"fit", "powerlaw"}
        Lifetime prescription, see :func:`ms_lifetime_gyr`. For ``"fit"`` the
        quadratic in ``log m`` is inverted analytically. The default
        ``"fit"`` differs from the ``"powerlaw"`` of Bortolas (2022).

    Returns
    -------
    ndarray
        Turn-off mass. It is infinite while no star has evolved yet: at
        ``t = 0`` and, for ``"fit"``, at ages below ~2.8 Myr.
    """
    _check_prescription(prescription)
    t = np.asarray(t_gyr, dtype=float)
    if prescription == "powerlaw":
        with np.errstate(divide="ignore"):
            return (t / 10.0) ** (-1.0 / 2.5)
    a0, a1, a2 = LIFETIME_FIT_COEFFS
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log10(t - LIFETIME_FIT_TINF_GYR)
        disc = a1 * a1 - 4.0 * a2 * (a0 - y)
        x = (-a1 - np.sqrt(disc)) / (2.0 * a2)      # decreasing branch of the quadratic
        return np.where((t > LIFETIME_FIT_TINF_GYR) & (disc >= 0), 10.0 ** x, np.inf)


# ============================================================================ #
# Main-sequence radii
# ============================================================================ #
def ms_radius_powerlaw(m):
    """Broken power-law main-sequence radius ``R/Rsun``.

    ``R = m^0.85`` for ``m <= 1`` and ``R = m^0.6`` for ``m > 1``, following
    appendix A of 2019MNRAS.485.4413D.
    """
    m = np.asarray(m, dtype=float)
    return np.where(m > 1.0, m ** 0.6, m ** 0.85)


class BressanRadius:
    """Main-sequence radius interpolated from Bressan et al. (PARSEC) tracks.

    The radius of each track is taken at the first point where the PARSEC
    phase is ``>= 4``, near the end of the main sequence. The radius is
    interpolated linearly in log-log between tracks. Below the lowest tabulated
    mass it is extended as ``R ∝ m^0.85``.

    Parameters
    ----------
    track_dir : str
        Directory with the ``Z0.02Y0.284OUTA1.7*`` track files. In the
        original setup this was ``TDE_bh_cusp/old/Z0.02Y0.284/``.
    patterns : sequence of str
        Glob patterns, relative to ``track_dir``, that select the track files.

    Notes
    -----
    The original code re-read every table at each call. Here the tables are
    read once, when the object is created.
    """

    def __init__(self, track_dir,
                 patterns=("Z0.02Y0.284OUTA1.77*", "Z0.02Y0.284OUTA1.74_F7_M???????.DAT")):
        files = []
        for pat in patterns:
            files += sorted(glob.glob(os.path.join(track_dir, pat)))
        if not files:
            raise FileNotFoundError(f"No Bressan track files found in {track_dir!r}")
        masses = np.array([float(os.path.basename(f).split("M")[1][:7]) for f in files])
        radii = np.array([self._read_ms_radius(f) for f in files])
        order = np.argsort(masses)
        self.masses, self.radii = masses[order], radii[order]
        self._interp = interpolate.interp1d(np.log10(self.masses), np.log10(self.radii))

    @staticmethod
    def _read_ms_radius(fname):
        """Return the radius [Rsun] at the first point with PARSEC phase >= 4 in one track file."""
        _, _, logr, phase = np.loadtxt(fname, usecols=(1, 2, 5, 23), unpack=True, skiprows=1)
        return 10.0 ** logr[phase >= 4.0][0] / RSUN_CM

    def __call__(self, m):
        m = np.asarray(m, dtype=float)
        low = m < self.masses[0]
        out = np.empty_like(m)
        out[~low] = 10.0 ** self._interp(np.log10(m[~low]))
        out[low] = self.radii[0] * (m[low] / self.masses[0]) ** 0.85
        return out


# ============================================================================ #
# White dwarfs
# ============================================================================ #
def wd_mass(m):
    """White-dwarf mass for a progenitor of initial mass ``m``.

    The relation is piecewise linear (Cummings et al. 2018):

    * ``0.87 <= m < 2.8``  : ``0.0873 m + 0.476``
    * ``2.8  <= m < 3.65`` : ``0.181 m + 0.210``
    * ``3.65 <= m < 9.0``  : ``0.0835 m + 0.565``

    For ``m < 0.87`` the input mass is returned unchanged, because such stars
    do not leave the main sequence within a Hubble time. For ``m >= 9`` the
    result is NaN.
    """
    m = np.asarray(m, dtype=float)
    return np.select(
        [m < 0.87, m < 2.8, m < 3.65, m < 9.0],
        [m, 0.0873 * m + 0.476, 0.181 * m + 0.210, 0.0835 * m + 0.565],
        default=np.nan,
    )


def wd_radius(m, m_ch=1.4):
    """White-dwarf radius [Rsun] for a WD mass ``m``.

    ``R = 0.011 * sqrt(1 - (m/M_ch)^(4/3)) / (m/M_ch)^(1/3)``, where ``M_ch``
    is the Chandrasekhar mass.
    """
    x = np.asarray(m, dtype=float) / m_ch
    return 1.1e-2 * np.sqrt(1.0 - x ** (4.0 / 3.0)) / x ** (1.0 / 3.0)


# ============================================================================ #
# Neutron stars and black holes
# ============================================================================ #
@lru_cache(maxsize=None)
def _load_remnant_spline(path):
    _, mzams, _, mrem = np.loadtxt(path, unpack=True)
    return interpolate.splrep(mzams, mrem, k=3)


class RemnantMassTable:
    """Initial-to-remnant mass relation interpolated from a table.

    The table has four columns: ``t_final  m_ZAMS  m_final  m_remnant``.
    Three tables ship with the package. ``"delayed"`` and ``"rapid"`` use the
    Fryer et al. (2012) supernova prescriptions, and ``"startrack"`` uses the
    StarTrack prescription. The original runs used ``"delayed"``.

    Parameters
    ----------
    table : str
        ``"delayed"``, ``"rapid"`` or ``"startrack"``, or the path to a table
        file with the same format.
    """

    BUILTIN = ("delayed", "rapid", "startrack")

    def __init__(self, table="delayed"):
        if table in self.BUILTIN:
            table = os.path.join(_DATA_DIR, f"tfin_mzams_mfin_mrem_{table}.dat")
        self.path = os.path.abspath(table)
        self._spline = _load_remnant_spline(self.path)

    def __call__(self, m):
        """Return the remnant mass [Msun] for an initial mass ``m`` [Msun] (cubic spline)."""
        m = np.asarray(m, dtype=float)
        if m.size == 0:                 # splev rejects empty input (e.g. no remnant family)
            return np.zeros_like(m)
        return interpolate.splev(m, self._spline)


def remnant_mass_madau(m):
    """Remnant mass prescription provided by P. Madau, used in Tang et al. (2023, arXiv:2312.11887).

    * ``m < 16``       : 1.4 (neutron star)
    * ``16 <= m < 27`` : ``(0.041 m^3 - 0.673 m^2 + 2.18 m + 0.361) / (0.952 m + 0.15)``
    * ``27 <= m < 36`` : ``(0.0563 m^3 - 1.10 m^2 + 2.49 m + 0.318) / (0.952 m + 0.15)``
    * ``m >= 36``      : ``0.952 m + 1.45``

    Notes
    -----
    The original function also had a branch ``0.17 m - 0.882`` under the
    condition ``m < 16``, which could never be reached because the first
    branch already catches ``m < 16``. It is left out here, so the results
    match the original code exactly. Check with the source of the
    prescription whether that branch was meant to cover an interval such as
    ``[x, 16)``.
    """
    m = np.asarray(m, dtype=float)
    return np.select(
        [m < 16.0, m < 27.0, m < 36.0],
        [np.full_like(m, 1.4),
         (0.041 * m ** 3 - 0.673 * m ** 2 + 2.18 * m + 0.361) / (0.952 * m + 0.15),
         (0.0563 * m ** 3 - 1.10 * m ** 2 + 2.49 * m + 0.318) / (0.952 * m + 0.15)],
        default=0.952 * m + 1.45,
    )
