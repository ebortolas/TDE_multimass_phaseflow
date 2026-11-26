"""Simple stellar-evolution prescriptions used to evolve the IMF.

Every function takes masses in Msun and returns radii in solar radii, and
every function works on arrays.

Contents
--------
* main-sequence (MS) radii: :func:`ms_radius_powerlaw` and :class:`BressanRadius`;
* white-dwarf (WD) masses and radii: :func:`wd_mass` and :func:`wd_radius`;
* neutron-star / black-hole remnant masses: :class:`RemnantMassTable` and
  :func:`remnant_mass_madau`;
* MS lifetime and turn-off mass: :func:`ms_lifetime_gyr` and :func:`turnoff_mass`.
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
def ms_lifetime_gyr(m):
    """Main-sequence lifetime ``t_MS = 10 Gyr * m^-2.5``."""
    return 10.0 * np.asarray(m, dtype=float) ** -2.5


def turnoff_mass(t_gyr):
    """Main-sequence turn-off mass at age ``t_gyr``; the inverse of :func:`ms_lifetime_gyr`.

    The break mass ``mBreak`` used to build the initial conditions is the
    turn-off mass at the age the stellar population is assumed to have.
    At ``t = 0`` the turn-off mass is infinite.
    """
    with np.errstate(divide="ignore"):
        return (np.asarray(t_gyr, dtype=float) / 10.0) ** (-1.0 / 2.5)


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
        return interpolate.splev(np.asarray(m, dtype=float), self._spline)


def remnant_mass_madau(m):
    """Remnant mass prescription provided by P. Madau.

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
