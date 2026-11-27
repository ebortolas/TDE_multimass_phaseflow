"""Turn an IMF into the discrete mass families ("species") that Phaseflow evolves.

The IMF is split into logarithmically spaced bins in *initial* mass. Each bin
becomes one Phaseflow family, and its objects are evolved to the age set by
the break (turn-off) mass ``mbreak``:

=========================  ==========================  ================  =========================
initial mass               object                      evolved mass      radius
=========================  ==========================  ================  =========================
m <= mbreak                main-sequence star          m                 MS mass-radius relation
mbreak < m <= m_wd_max     white dwarf                 :func:`wd_mass`   :func:`wd_radius`
m > max(mbreak, m_wd_max)  neutron star / black hole   remnant relation  none (direct capture)
=========================  ==========================  ================  =========================

``m_wd_max`` is 8.7 Msun by default. Bins are logarithmic by default, or set by
explicit ``edges`` (:func:`complete_mass_edges`).

Each family also gets the two loss-cone parameters that Phaseflow needs:

* ``captureMassFraction``: the fraction of the mass of a captured object that
  is added to the central black hole. It is 0.3 for tidal disruptions
  (``tde_mass_fraction``, CLI ``--tde-accreted-fraction``) and 1 for direct
  captures.
* ``captureRadiusScalingExp``: the exponent ``beta`` in
  ``r_capt ∝ M_bh^beta`` as the black hole grows. It is 1/3 for tidal
  disruptions of MS stars and white dwarfs (``r_t ∝ M_bh^(1/3)``) and 1 for
  direct captures (``r_capt ∝ r_g ∝ M_bh``).

The kind of each family (MS, WD, NS, BH) is saved in the families file
(:func:`save_families`), which the post-processing
(:mod:`phaseflow_multimass.analysis`) uses to tell main-sequence TDEs from
compact-object events. Runs made before 2026-11-26 have no such file; there,
white dwarfs had ``beta = 1`` and the post-processing falls back on the rule
``beta < 0.5`` = MS TDE family.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from .stellar_evolution import (M_WD_MAX, RemnantMassTable, ms_radius_powerlaw,
                                wd_mass, wd_radius)
from .tidal import capture_radius_pc, eta_ryu2020

#: Kinds of object a family can contain.
MAIN_SEQUENCE, WHITE_DWARF, COMPACT_REMNANT = "MS", "WD", "NS/BH"

#: Remnant mass [Msun] above which a compact remnant counts as a black hole
#: rather than a neutron star (also used by the post-processing).
M_BH_REMNANT_MIN = 3.0

#: Default ``captureMassFraction`` of tidal disruptions (MS stars and white
#: dwarfs): fraction of the mass of a disrupted star accreted by the black hole.
TDE_MASS_FRACTION = 0.3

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
    retained : ndarray or None
        Fraction of the objects of each bin kept in the system (the remnant
        retention fractions; 1 for stars). ``number / retained`` is the number
        of progenitors. None means 1 everywhere.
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
    retained: np.ndarray = field(default=None)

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


def required_mass_edges(mbreak, mmin, mmax, m_wd_max=M_WD_MAX):
    """Initial masses that must be bin edges so that no bin mixes kinds of object.

    * ``mbreak``: main-sequence stars below, evolved objects above;
    * ``m_wd_max`` (8.7 Msun by default), if ``mbreak < m_wd_max``: white
      dwarfs below, neutron stars and black holes above.

    Neutron stars and black holes are treated alike (direct captures), so no
    edge is required between them. Only edges strictly inside
    ``(mmin, mmax)`` are returned.
    """
    req = [mbreak]
    if mbreak < m_wd_max:
        req.append(m_wd_max)
    return [float(m) for m in sorted(set(req)) if mmin < m < mmax]


def complete_mass_edges(edges, mbreaks, m_wd_max=M_WD_MAX, rtol=1e-6):
    """Add the required edges (:func:`required_mass_edges`) missing from ``edges``.

    Parameters
    ----------
    edges : array_like
        Bin edges in initial mass [Msun], strictly increasing.
    mbreaks : float or sequence of float
        Turn-off mass(es); give several when two populations must share the
        same bins (``--fixed-nob-mass``).
    rtol : float
        An existing edge within this relative distance of a required one
        counts as that edge.

    Returns
    -------
    edges : ndarray
        The completed edges.
    added : list of float
        The edges that were added.
    """
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0) or edges[0] <= 0:
        raise ValueError("mass edges must be at least two positive, strictly increasing values")
    added = []
    for mb in np.atleast_1d(mbreaks):
        for m in required_mass_edges(mb, edges[0], edges[-1], m_wd_max):
            if np.all(np.abs(edges - m) > rtol * m) and all(abs(a - m) > rtol * m for a in added):
                added.append(m)
    if added:
        edges = np.sort(np.concatenate([edges, added]))
    return edges, sorted(added)


def generate_families(imf, nbins, mbreak, ms_radius=ms_radius_powerlaw,
                      remnant_mass=None, f_bh=1.0, f_low_mass_remnant=1.0,
                      m_wd_max=M_WD_MAX, edges=None, tde_mass_fraction=TDE_MASS_FRACTION):
    """Bin an IMF in initial mass and evolve each bin to a given age.

    Parameters
    ----------
    imf : BrokenPowerLawIMF
        Initial mass function. The bins span ``[imf.mmin, imf.mmax]``.
    nbins : int
        Number of logarithmically spaced bins, i.e. of families. The original
        code took ``nbins + 1`` edges as its argument. Ignored if ``edges``
        is given.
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
        Largest initial mass that forms a white dwarf (8.7 Msun by default).
        Must be below 9 Msun, where the WD initial-final mass relation ends.
    edges : array_like, optional
        Bin edges in initial mass [Msun], instead of ``nbins`` log bins. They
        must lie within ``[imf.mmin, imf.mmax]``. Each bin is classified by its
        centre ``sqrt(a b)``, so an edge must sit at every change of kind:
        at ``mbreak`` and, if ``mbreak < m_wd_max``, at ``m_wd_max``. Use
        :func:`complete_mass_edges` to add them; here a bin that mixes kinds
        raises a ValueError.
    tde_mass_fraction : float
        ``captureMassFraction`` of tidally disrupted objects (MS stars and
        white dwarfs): the fraction of the mass of a disrupted star that is
        accreted by the black hole (default 0.3). Direct captures always
        have 1.

    Returns
    -------
    MassFamilies
        The families. Capture radii are not set yet; call
        :func:`assign_capture_radii` for that.
    """
    if remnant_mass is None:
        remnant_mass = RemnantMassTable("delayed")

    if not 0 < m_wd_max < 9.0:
        raise ValueError(f"m_wd_max = {m_wd_max} must be below 9 Msun, where wd_mass is defined")
    if edges is None:
        edges = np.logspace(np.log10(imf.mmin), np.log10(imf.mmax), nbins + 1)
    else:
        edges = np.asarray(edges, dtype=float)
        if np.any(np.diff(edges) <= 0):
            raise ValueError("mass edges must be strictly increasing")
        tol = 1e-12
        if edges[0] < imf.mmin * (1 - tol) or edges[-1] > imf.mmax * (1 + tol):
            raise ValueError(f"mass edges [{edges[0]}, {edges[-1]}] outside the IMF range "
                             f"[{imf.mmin}, {imf.mmax}]")
        missing = [m for m in required_mass_edges(mbreak, edges[0], edges[-1], m_wd_max)
                   if np.all(np.abs(edges - m) > 1e-6 * m)]
        if missing:
            raise ValueError("these initial masses must be bin edges (changes of kind of "
                             "object): " + ", ".join("%.6g" % m for m in missing)
                             + "; see complete_mass_edges")
    m_ini = np.sqrt(edges[:-1] * edges[1:])                # logarithmic bin centres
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
    mcapt[ms] = tde_mass_fraction
    rexp[ms] = 1.0 / 3.0

    # white dwarfs
    mass[wd] = wd_mass(m_ini[wd])
    radius[wd] = wd_radius(mass[wd])
    kind[wd] = WHITE_DWARF
    mcapt[wd] = tde_mass_fraction
    rexp[wd] = 1.0 / 3.0          # tidal disruption: r_t ∝ M_bh^(1/3)

    # neutron stars and black holes: direct captures
    mass[rem] = remnant_mass(m_ini[rem])
    kind[rem] = COMPACT_REMNANT
    mcapt[rem] = 1.0
    rexp[rem] = 1.0
    retained = np.ones(len(m_ini))
    retained[rem & (mass < M_HEAVY_BH)] = f_low_mass_remnant
    retained[rem & (mass >= M_HEAVY_BH)] = f_bh
    number = number * retained

    return MassFamilies(m_edges=edges, m_initial=m_ini, number=number, mass=mass,
                        radius_rsun=radius, kind=kind.astype(str),
                        capture_mass_fraction=mcapt, capture_radius_exponent=rexp,
                        retained=retained)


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


def save_families(fname, families, fractions, header_lines=()):
    """Write a table of the mass families, for the post-processing.

    One row per family, in the order of the ``.ini`` sections, with columns
    ``i m_lo m_hi m_ini Mstar kind number mass_frac r_capt_pc capt_exp capt_frac retained``:
    aligned for reading (a comment line above the names gives the units):
    the bin edges and centre in initial mass [Msun], the evolved mass, the
    kind (``MS``, ``WD``, ``NS``, ``BH``), the relative number of objects, the
    mass fraction, the capture parameters, and the retained fraction of the
    bin (``number / retained`` is the number of progenitors). Lines starting with ``#`` hold
    ``header_lines`` (e.g. the settings used); a line ``fileOut = <prefix>``
    there links the file to the Phaseflow run, so that the post-processing
    finds it next to the run's log. Read it back with
    :func:`phaseflow_multimass.outputs.read_mass_families`.
    """
    f = families
    kind = np.where(f.kind == COMPACT_REMNANT,
                    np.where(f.mass > M_BH_REMNANT_MIN, "BH", "NS"), f.kind)
    rc = f.capture_radius_pc if f.capture_radius_pc is not None else np.full(len(f), np.nan)
    ret = f.retained if f.retained is not None else np.ones(len(f))
    # (name, unit, width, format): aligned columns, one family per row
    cols = [("i", "", 3, "%d"), ("m_lo", "Msun", 9, "%.5g"), ("m_hi", "Msun", 9, "%.5g"),
            ("m_ini", "Msun", 11, "%.7g"), ("Mstar", "Msun", 11, "%.7g"), ("kind", "", 4, "%s"),
            ("number", "", 12, "%.5e"), ("mass_frac", "", 12, "%.5e"),
            ("r_capt_pc", "pc", 12, "%.5e"), ("capt_exp", "", 8, "%.4f"),
            ("capt_frac", "", 9, "%.4g"), ("retained", "", 8, "%.4g")]
    rows = [(i, f.m_edges[i], f.m_edges[i + 1], f.m_initial[i], f.mass[i], kind[i],
             f.number[i], fractions[i], rc[i], f.capture_radius_exponent[i],
             f.capture_mass_fraction[i], ret[i]) for i in range(len(f))]
    with open(fname, "w") as out:
        for line in header_lines:
            out.write("# %s\n" % line)
        # units line (a comment, skipped by the reader), then the column names
        units = "  ".join(("[%s]" % u if u else "").rjust(w) for _, u, w, _ in cols)
        out.write("#" + units[1:].rstrip() + "\n")
        out.write("  ".join(n.rjust(w) for n, _, w, _ in cols) + "\n")
        for row in rows:
            out.write("  ".join((fmt % v).rjust(w) for v, (_, _, w, fmt) in zip(row, cols))
                      + "\n")
