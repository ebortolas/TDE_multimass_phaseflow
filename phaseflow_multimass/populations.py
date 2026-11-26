"""Turn an IMF into the discrete mass families ("species") that Phaseflow evolves.

The IMF is split into logarithmically spaced bins in *initial* mass. Each bin
becomes one Phaseflow family, and its objects are evolved to the age set by
the break (turn-off) mass ``mbreak``:

====================  ==========================  ================  =========================
initial mass          object                      evolved mass      radius
====================  ==========================  ================  =========================
m <= mbreak           main-sequence star          m                 MS mass-radius relation
mbreak < m <= 8.7     white dwarf                 :func:`wd_mass`   :func:`wd_radius`
m > max(mbreak, 8.7)  neutron star / black hole   remnant relation  none (direct capture)
====================  ==========================  ================  =========================

Each family also gets the two loss-cone parameters that Phaseflow needs:

* ``captureMassFraction``: the fraction of the mass of a captured object that
  is added to the central black hole. It is 0.3 for tidal disruptions and 1
  for direct captures.
* ``captureRadiusScalingExp``: the exponent ``beta`` in
  ``r_capt ∝ M_bh^beta`` as the black hole grows. It is 1/3 for tidal
  disruptions of MS stars (``r_t ∝ M_bh^(1/3)``) and 1 for direct captures
  (``r_capt ∝ r_g ∝ M_bh``).

  The post-processing (:mod:`phaseflow_multimass.postprocessing`) uses this
  exponent to tell MS tidal disruption events (``beta < 0.5``) from
  compact-object events (``beta > 0.5``). White dwarfs always get
  ``beta = 1``, so they count as compact objects even when they are tidally
  disrupted.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from .stellar_evolution import (M_WD_MAX, RemnantMassTable, ms_radius_powerlaw,
                                wd_mass, wd_radius)
from .tidal import capture_radius_pc, eta_ryu2020

#: Kinds of object a family can contain.
MAIN_SEQUENCE, WHITE_DWARF, COMPACT_REMNANT = "MS", "WD", "NS/BH"

#: Remnant mass [Msun] that separates "low-mass" remnants (neutron stars and
#: light black holes) from "heavy" stellar black holes, used for the retention
#: fractions.
M_HEAVY_BH = 10.0


@dataclass
class MassFamilies:
    """The mass families (one per IMF bin) that make up the stellar population.

    All arrays have one entry per family and are sorted by initial mass.

    Attributes
    ----------
    m_edges : ndarray
        Bin edges in initial mass [Msun], with ``n + 1`` entries.
    m_initial : ndarray
        Logarithmic bin centres, i.e. the initial (ZAMS) masses [Msun].
    number : ndarray
        Relative number of objects in each bin. For the IMF as a whole this
        sums to one; remnant retention fractions lower it.
    mass : ndarray
        Evolved mass per object [Msun], the ``Mstar`` of Phaseflow.
    radius_rsun : ndarray
        Radius of the object [Rsun], NaN for neutron stars and black holes.
    kind : ndarray of str
        ``"MS"``, ``"WD"`` or ``"NS/BH"``.
    capture_mass_fraction : ndarray
        Phaseflow ``captureMassFraction``.
    capture_radius_exponent : ndarray
        Phaseflow ``captureRadiusScalingExp``.
    capture_radius_pc : ndarray or None
        Phaseflow ``captureRadius`` in pc, set by :func:`assign_capture_radii`.
    """

    m_edges: np.ndarray
    m_initial: np.ndarray
    number: np.ndarray
    mass: np.ndarray
    radius_rsun: np.ndarray
    kind: np.ndarray
    capture_mass_fraction: np.ndarray
    capture_radius_exponent: np.ndarray
    capture_radius_pc: np.ndarray = field(default=None)

    def __len__(self):
        return len(self.m_initial)

    @property
    def total_mass(self):
        """Total mass ``sum(N_i m_i)``, in the same normalisation as :attr:`number`."""
        return np.sum(self.number * self.mass)

    @property
    def mean_mass(self):
        """Number-weighted mean object mass [Msun]."""
        return self.total_mass / np.sum(self.number)

    def mass_fractions(self, reference=None):
        """Fraction of the stellar mass in each family.

        Parameters
        ----------
        reference : MassFamilies, optional
            If given, divide by the total mass of ``reference`` instead of
            this population's own. Both populations must come from the same
            IMF and binning. This fixes the *number* of objects rather than
            the total mass: for example, a population evolved to an older age
            (lower ``mbreak``) keeps the objects of a younger reference
            population but has less total mass. This was the
            ``--fixed-nob-mass`` option of the original code.
        """
        norm = self.total_mass if reference is None else reference.total_mass
        return self.number * self.mass / norm

    def coulomb_logarithm(self, mbh, prefactor=0.4):
        """Coulomb logarithm ``ln(prefactor * M_bh / <m>)``.

        Notes
        -----
        The original code used ``sum(N_i m_i)`` as ``<m>``. That equals the
        mean mass only while ``sum(N_i) = 1``, which stops holding once
        remnants are removed through the retention fractions. Here the true
        mean is used. With full retention the result is identical.
        """
        return np.log(prefactor * mbh / self.mean_mass)


def initial_mass_bins(nbins=100, mmin=0.07, mmax=150.0):
    """Logarithmic bin centres in initial mass, as used by :func:`generate_families`.

    These are the ``mcen`` array of the original code. The post-processing
    needs them for ``earlymasstimecorrection``.
    """
    edges = np.logspace(np.log10(mmin), np.log10(mmax), nbins + 1)
    return np.sqrt(edges[:-1] * edges[1:])


def generate_families(imf, nbins, mbreak, ms_radius=ms_radius_powerlaw,
                      remnant_mass=None, f_bh=1.0, f_low_mass_remnant=1.0,
                      m_wd_max=M_WD_MAX):
    """Bin an IMF in initial mass and evolve each bin to a given age.

    Parameters
    ----------
    imf : BrokenPowerLawIMF
        Initial mass function. The bins span ``[imf.mmin, imf.mmax]``.
    nbins : int
        Number of logarithmically spaced bins, i.e. of families. The original
        code took ``nbins + 1`` edges as its argument.
    mbreak : float
        Main-sequence turn-off mass [Msun]. Stars with ``m > mbreak`` have
        already evolved off the main sequence.
    ms_radius : callable
        Main-sequence radius [Rsun] as a function of mass [Msun].
    remnant_mass : callable, optional
        Initial-to-remnant mass relation for neutron stars and black holes.
        Defaults to ``RemnantMassTable("delayed")``.
    f_bh : float
        Fraction of heavy remnants (remnant mass >= 10 Msun) that stay in the
        system.
    f_low_mass_remnant : float
        Fraction of light remnants (neutron stars and black holes below
        10 Msun) that stay in the system.
    m_wd_max : float
        Largest initial mass that forms a white dwarf.

    Returns
    -------
    MassFamilies
        The families. Capture radii are not set yet; call
        :func:`assign_capture_radii` for that.
    """
    if remnant_mass is None:
        remnant_mass = RemnantMassTable("delayed")

    edges = np.logspace(np.log10(imf.mmin), np.log10(imf.mmax), nbins + 1)
    m_ini = initial_mass_bins(nbins, imf.mmin, imf.mmax)   # logarithmic bin centres
    number = imf.number_between(edges[:-1], edges[1:])

    ms = m_ini <= mbreak
    wd = (m_ini > mbreak) & (m_ini <= m_wd_max)
    rem = (m_ini > mbreak) & (m_ini > m_wd_max)

    mass = np.zeros_like(m_ini)
    radius = np.full_like(m_ini, np.nan)
    kind = np.empty(len(m_ini), dtype=object)
    mcapt = np.ones_like(m_ini)
    rexp = np.ones_like(m_ini)

    # main-sequence stars: tidal disruptions
    mass[ms] = m_ini[ms]
    radius[ms] = ms_radius(m_ini[ms])
    kind[ms] = MAIN_SEQUENCE
    mcapt[ms] = 0.3
    rexp[ms] = 1.0 / 3.0

    # white dwarfs
    mass[wd] = wd_mass(m_ini[wd])
    radius[wd] = wd_radius(mass[wd])
    kind[wd] = WHITE_DWARF
    mcapt[wd] = 0.3
    rexp[wd] = 1.0

    # neutron stars and black holes: direct captures
    mass[rem] = remnant_mass(m_ini[rem])
    kind[rem] = COMPACT_REMNANT
    mcapt[rem] = 1.0
    rexp[rem] = 1.0
    number[rem & (mass < M_HEAVY_BH)] *= f_low_mass_remnant
    number[rem & (mass >= M_HEAVY_BH)] *= f_bh

    return MassFamilies(m_edges=edges, m_initial=m_ini, number=number, mass=mass,
                        radius_rsun=radius, kind=kind.astype(str),
                        capture_mass_fraction=mcapt, capture_radius_exponent=rexp)


def assign_capture_radii(families, mbh, n_rg=4.0, use_eta_ryu=False, eta_wd=None):
    """Compute the Phaseflow capture radius of each family.

    The capture radius is the tidal radius
    ``r_t = eta * (M_bh / m)^(1/3) * R``. If that is smaller than ``n_rg``
    gravitational radii, the object is swallowed whole: the capture radius
    becomes ``n_rg * G M_bh / c^2`` and ``captureMassFraction`` and
    ``captureRadiusScalingExp`` are both set to 1. Neutron stars and black
    holes are always direct captures.

    Parameters
    ----------
    families : MassFamilies
        Output of :func:`generate_families`. It is not modified.
    mbh : float
        Initial mass of the central black hole [Msun].
    n_rg : float
        Direct-capture radius in units of the gravitational radius.
    use_eta_ryu : bool
        If True, main-sequence stars get the form factor ``eta(m, M_bh)`` of
        Ryu et al. (2020), see :func:`~phaseflow_multimass.tidal.eta_ryu2020`.
        Otherwise ``eta = 1``.
    eta_wd : float, optional
        Form factor for white dwarfs. Defaults to 0.85 with ``use_eta_ryu``
        and to 1 without it.

    Returns
    -------
    MassFamilies
        A copy of ``families`` with the capture radii (in pc) and the updated
        capture parameters.
    """
    if eta_wd is None:
        eta_wd = 0.85 if use_eta_ryu else 1.0
    m = families.mass
    eta = np.ones_like(m)
    ms = families.kind == MAIN_SEQUENCE
    if use_eta_ryu:
        eta[ms] = eta_ryu2020(m[ms], mbh)
    eta[~ms] = eta_wd

    rt, direct = capture_radius_pc(m, families.radius_rsun, mbh, eta=eta, n_rg=n_rg)
    mcapt = families.capture_mass_fraction.copy()
    rexp = families.capture_radius_exponent.copy()
    mcapt[direct] = 1.0
    rexp[direct] = 1.0
    return replace(families, capture_radius_pc=rt, capture_mass_fraction=mcapt,
                   capture_radius_exponent=rexp)
