"""Post-processing of Phaseflow runs: event rates, density profiles, loss-cone quantities.

Conventions
-----------
* Times from the ``.log`` file are in code units. Multiply by
  :data:`~phaseflow_multimass.units.T0_GYR` to get Gyr. The original notebooks
  used the rounded factor 1.5e-2; you can pass ``t0_gyr=1.5e-2`` where it is
  accepted to reproduce them exactly.
* "Events" are cumulative *numbers* of objects captured or disrupted,
  ``N(t) = -Msink(t) / Mstar``. :func:`get_noncumul_rate` differentiates them
  into a rate.
* Families are classified with the families file written with the initial
  conditions (``<ini>_standard_families.dat``, column ``kind``: MS, WD, NS,
  BH), found automatically next to the run's ``.log`` file or passed as
  ``families=``. A family is a main-sequence TDE family if it is ``MS`` and
  tidally disrupted (``captureRadiusScalingExp < 0.5``); every other family
  (WDs, NSs, BHs, and MS stars swallowed whole) is a compact-object family.
* Without a families file (runs made before 2026-11-26, where WDs had
  ``captureRadiusScalingExp = 1``), the exponent alone is used:
  ``< 0.5`` means an MS TDE family.

Typical use::

    run = find_snapshots("mbreak2_n2/kroupa/output_st*")
    t_gyr, rate = event_rate_vs_time(run, masstimecorrection=True,
                                     earlymasstimecorrection=True)   # m_ini from the families file
"""

import os
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import splev, splrep

from .outputs import (RunFiles, family_index, find_families_file, find_snapshots,
                      global_param, read_family_snapshot, read_header, read_log_file,
                      read_mass_families, read_param_values)
from .populations import M_BH_REMNANT_MIN
from .stellar_evolution import turnoff_mass
from .units import T0_GYR

#: Mass [Msun] above which a compact remnant counts as a black hole in
#: :func:`get_event_rate`.
M_BH_MIN = M_BH_REMNANT_MIN
#: Mass [Msun] above which a compact remnant counts as a neutron star (up to
#: :data:`M_BH_MIN`). Objects below this are white dwarfs and directly
#: captured low-mass stars or brown dwarfs.
M_NS_MIN = 1.27


def _as_family_list(family_list):
    """Return a list of family ids from one id (str or int) or a sequence of ids."""
    if np.ndim(family_list) == 0:
        return [family_list]
    return list(family_list)


def _family_column(dflog, prefix, idx):
    """Column ``<prefix><idx>`` of the log (e.g. ``Msink3``).

    Single-family runs name it just ``<prefix>``, so columns are picked by
    position among those starting with ``prefix``.
    """
    cols = [c for c in dflog.columns
            if c == prefix or (c.startswith(prefix) and c[len(prefix):].isdigit())]
    return dflog[cols[idx]]


def default_t_to_m(t_code, t0_gyr=T0_GYR, age_offset_gyr=0.0, prescription="fit"):
    """Main-sequence turn-off mass at code time ``t_code``.

    ``age_offset_gyr`` is the age of the population at ``t = 0``. The notebooks
    used it for restarted runs, e.g. ``age_offset_gyr=5.0``.
    ``prescription`` selects the stellar lifetimes (see
    :func:`~phaseflow_multimass.stellar_evolution.ms_lifetime_gyr`); use
    ``"powerlaw"`` to reproduce Bortolas (2022).
    """
    return turnoff_mass(np.asarray(t_code) * t0_gyr + age_offset_gyr, prescription)


# ============================================================================ #
# Event rates
# ============================================================================ #
def resolve_families(families="auto", logname=None):
    """Return the families table of a run as a DataFrame, or None.

    Parameters
    ----------
    families : "auto", str, os.PathLike, pandas.DataFrame or None
        ``"auto"``: look for the families file next to ``logname``
        (:func:`~phaseflow_multimass.outputs.find_families_file`). A path:
        read that file. A DataFrame (from
        :func:`~phaseflow_multimass.outputs.read_mass_families`): use it.
        None: no table.
    logname : str, optional
        The run's ``.log`` file, for ``"auto"``.
    """
    if families is None or families is False:
        return None
    if isinstance(families, pd.DataFrame):
        return families
    if isinstance(families, str) and families == "auto":
        found = find_families_file(logname) if logname else None
        if found is None:
            if logname:
                warnings.warn(f"no families file found next to {logname}: classifying families "
                              "by captureRadiusScalingExp (< 0.5 = MS TDE), which is correct "
                              "only for runs made before 2026-11-26", stacklevel=3)
            return None
        families = found
    return read_mass_families(families)


def _reference_family(m_ini_all, fam_table, m_ref):
    """Index of the reference MS family for ``earlymasstimecorrection``.

    With ``m_ref`` None: the most massive tidally disrupted MS family of the
    families table (Bortolas 2022: "the largest stellar mass still in the main
    sequence"), or, without a table, the last family with ``m_ini <= 2``.
    """
    if m_ref is None:
        if fam_table is not None:
            ms = np.flatnonzero((fam_table["kind"].astype(str) == "MS").to_numpy()
                                & (fam_table["capt_exp"].to_numpy() < 0.5))
            if len(ms):
                return int(ms[np.argmax(m_ini_all[ms])])
        m_ref = 2.0
    return int(np.flatnonzero(m_ini_all <= m_ref)[-1])


def get_event_rate(family, logname=None, dflog=None, line_params=None, tde=True,
                   capture=False, masstimecorrection=False, earlymasstimecorrection=None,
                   t_to_m=default_t_to_m, capture_bh=True, capture_ns=True, capture_bd=True,
                   m_ref=None, families="auto"):
    """Cumulative number of events of one family as a function of time.

    Parameters
    ----------
    family : str or int
        Family id.
    logname : str, optional
        Path to the ``.log`` file. If None, pass ``dflog`` and ``line_params``
        (from :func:`read_log_file`) instead, which avoids reading the file again.
    dflog, line_params : optional
        See ``logname``.
    tde : bool
        Count tidal disruptions of main-sequence stars (MS families with
        ``captureRadiusScalingExp < 0.5``; see the module notes).
    capture : bool
        Count events of compact-object families (WDs, NSs, BHs, and MS stars
        swallowed whole), filtered by ``capture_bh``, ``capture_ns`` and
        ``capture_bd``.
    masstimecorrection : bool
        For MS families, stop counting once the turn-off mass
        ``t_to_m(t)`` falls below the stellar mass: the stars have left the
        main sequence. Phaseflow does not evolve stars, so it would otherwise
        keep disrupting them.
    earlymasstimecorrection : True, array_like or str, optional
        Initial (ZAMS) masses of all families in file order: True to take them
        from the families file (``families``), an array such as
        ``initial_mass_bins(100)`` or ``MassFamilies.m_initial``, or the path
        of a families file. Runs with ``--mass-edges`` need the families file,
        since their bins are not logarithmic. If given and
        ``tde`` is True, compact-remnant families whose progenitors would
        still be on the MS at time ``t`` (``t_to_m(t) > m_ini``) get an
        estimated TDE count instead. The estimate is the TDE history of the
        last MS family with ``m_ini <= m_ref``, rescaled by the ratio of
        initial numbers of objects. Counting stops when the progenitors turn
        into remnants. With a families file, the number of progenitors
        includes the remnants removed by the retention fractions (column
        ``retained``).
    t_to_m : callable
        Turn-off mass [Msun] as a function of code time.
    capture_bh, capture_ns, capture_bd : bool
        With ``capture=True``, which compact families to count: BHs, NSs, and
        light objects (WDs and MS stars swallowed whole). With a families
        file the ``kind`` column decides; without it, ``Mstar > 3`` (BH),
        ``1.27 < Mstar <= 3`` (NS) and ``Mstar <= 1.27`` (light objects).
    m_ref : float, optional
        Largest initial mass of the reference MS family for
        ``earlymasstimecorrection``. By default (None) the reference is the
        most massive tidally disrupted MS family of the families file, or,
        without one, the last family with ``m_ini <= 2`` (the choice of
        Bortolas 2022, where ``mBreak = 2``).
    families : "auto", str, DataFrame or None
        Families table used to classify the family; see
        :func:`resolve_families`. ``"auto"`` finds it next to ``logname``
        (when ``dflog`` is passed instead, pass the table or its path).

    Returns
    -------
    time : pandas.Series
        Time in code units.
    events : numpy.ndarray
        Cumulative number of events.
    """
    fam_table = resolve_families(families, logname)
    if logname:
        dflog, line_params = read_log_file(logname)
    idx = family_index(family)
    mstar, _, cap_exp, _ = read_param_values(line_params, family)
    kind = str(fam_table["kind"].iloc[idx]) if fam_table is not None else None
    time = dflog["Time"]
    zero = np.zeros(len(time))

    def sink_events(i, m):
        return -np.asarray(_family_column(dflog, "Msink", i), dtype=float) / m

    if cap_exp < 0.5 and kind in (None, "MS"):          # main-sequence TDE family
        if not tde:
            return time, zero
        events = sink_events(idx, mstar)
        if masstimecorrection:
            off_ms = np.asarray(t_to_m(time)) <= mstar
            if np.any(off_ms):
                events[off_ms] = events[off_ms][0]       # freeze at the turn-off time
        return time, events

    # compact-object family: WD, NS, BH, or an MS star swallowed whole
    # (the notebook passed ``False`` to disable the correction)
    early = earlymasstimecorrection is not None and earlymasstimecorrection is not False
    if tde and early:
        if earlymasstimecorrection is True:
            if fam_table is None:
                raise ValueError("earlymasstimecorrection=True needs the families file "
                                 "(pass families=<path>)")
            earlymasstimecorrection = fam_table["m_ini"]
        elif isinstance(earlymasstimecorrection, (str, os.PathLike)):
            earlymasstimecorrection = read_mass_families(earlymasstimecorrection)["m_ini"]
        m_ini_all = np.asarray(earlymasstimecorrection, dtype=float)
        m_ini = m_ini_all[idx]
        still_ms = np.asarray(t_to_m(time)) > m_ini
        if not np.any(still_ms):
            return time, zero
        i_ref = _reference_family(m_ini_all, fam_table, m_ref)
        m_ref_ini = m_ini_all[i_ref]
        # number of progenitors: objects in the run divided by the retained fraction
        retained = 1.0
        if fam_table is not None and "retained" in fam_table.columns:
            retained = float(fam_table["retained"].iloc[idx])
        n_fam = _family_column(dflog, "Mass", idx).iloc[0] / mstar / retained
        n_ref = _family_column(dflog, "Mass", i_ref).iloc[0] / m_ref_ini
        events = sink_events(i_ref, m_ref_ini) * n_fam / n_ref
        if np.any(~still_ms):
            events[~still_ms] = events[~still_ms][0]
        return time, events
    if capture:
        if kind == "BH":
            wanted = capture_bh
        elif kind == "NS":
            wanted = capture_ns
        elif kind in ("WD", "MS"):
            wanted = capture_bd
        elif mstar > M_BH_MIN:
            wanted = capture_bh
        elif mstar > M_NS_MIN:
            wanted = capture_ns
        else:
            wanted = capture_bd
        return time, (sink_events(idx, mstar) if wanted else zero)
    return time, zero


def get_total_event_rate(logname, family_list, nskip=1, capture_bd=False, **kwargs):
    """Cumulative number of events summed over families.

    Parameters
    ----------
    logname : str
        Path to the ``.log`` file.
    family_list : str, int or sequence
        One family id, or several: for example ``RunFiles.family_list`` or a
        subset of it.
    nskip : int
        Keep one log row in every ``nskip``. The original version applied the
        thinning twice, keeping one row in ``nskip**2``.
    capture_bd : bool
        See :func:`get_event_rate`. The default here is False, as in the
        original code; in :func:`get_event_rate` it is True.
    **kwargs
        Passed to :func:`get_event_rate`. ``families`` defaults to
        ``"auto"``: the families file next to ``logname``.

    Returns
    -------
    time : numpy.ndarray
        Time in code units.
    events : numpy.ndarray
        Cumulative number of events.
    """
    kwargs["families"] = resolve_families(kwargs.get("families", "auto"), logname)
    dflog, line_params = read_log_file(logname, nskip=nskip)
    total = np.zeros(len(dflog))
    for fam in _as_family_list(family_list):
        total += get_event_rate(fam, None, dflog, line_params, capture_bd=capture_bd,
                                **kwargs)[1]
    return np.asarray(dflog["Time"]), total


def get_noncumul_rate(t, events, normalize=1e9):
    """Differentiate cumulative events into a rate.

    With ``t`` in Gyr and the default ``normalize=1e9``, the rate is per year.
    Returns ``(t, rate)``.
    """
    return t, np.gradient(events, t) / normalize


def compute_avg_event_rate(t, events, tmin=0.0, tmax=np.inf):
    """Mean rate between ``tmin`` and ``tmax``: ``ΔN / Δt`` using the closest samples inside the interval."""
    t = np.asarray(t)
    events = np.asarray(events)
    i0 = np.flatnonzero(t >= tmin)[0]
    i1 = np.flatnonzero(t <= tmax)[-1]
    return (events[i1] - events[i0]) / (t[i1] - t[i0])


def event_rate_vs_time(run, family_list=None, t0_gyr=T0_GYR, nskip=1, **kwargs):
    """Total event rate per year against time in Gyr, for one run.

    This bundles the steps the paper notebook repeated for every curve:
    :func:`get_total_event_rate`, conversion to Gyr, and
    :func:`get_noncumul_rate`.

    Parameters
    ----------
    run : RunFiles or str
        Output of :func:`~phaseflow_multimass.outputs.find_snapshots`, or a
        glob pattern to pass to it.
    family_list : str, int or sequence, optional
        One family id, or several; all by default.
    t0_gyr : float
        Code time unit in Gyr.
    **kwargs
        Passed to :func:`get_event_rate`. When ``t_to_m`` is not given, it is
        built from ``t0_gyr``.

    Returns
    -------
    t_gyr, rate_per_yr : numpy.ndarray
    """
    if not isinstance(run, RunFiles):
        run = find_snapshots(run)
    if family_list is None:
        family_list = run.family_list
    kwargs.setdefault("t_to_m", lambda t: default_t_to_m(t, t0_gyr))
    t, events = get_total_event_rate(run.logname, family_list, nskip=nskip, **kwargs)
    return get_noncumul_rate(t * t0_gyr, events)


# ============================================================================ #
# Density / mass profiles
# ============================================================================ #
def tot_density(basename, timestring, family_list):
    """Total density of the given families at one time. Returns ``(rho, r)``.

    ``family_list`` is one family id or a sequence of ids.
    """
    family_list = _as_family_list(family_list)
    r = np.asarray(read_family_snapshot(basename, timestring, family_list[0])["r"])
    rho = np.zeros_like(r)
    for fam in family_list:
        rho += np.asarray(read_family_snapshot(basename, timestring, fam)["rho(r)"])
    return rho, r


def tot_mass(basename, timestring, family_list):
    """Total enclosed mass of the given families at one time. Returns ``(M, r)``.

    ``family_list`` is one family id or a sequence of ids. The black hole is
    not included.
    """
    family_list = _as_family_list(family_list)
    r = np.asarray(read_family_snapshot(basename, timestring, family_list[0])["r"])
    mass = np.zeros_like(r)
    for fam in family_list:
        mass += np.asarray(read_family_snapshot(basename, timestring, fam)["M(r)"])
    return mass, r


def get_global_properties(basename, family_list, timestring):
    """Total enclosed mass and density at one time. Returns ``(M_tot, rho_tot)``.

    The original version always read the first snapshot (``time_list[0]``,
    from a global variable) and ignored ``timestring``. This version reads the
    requested time.
    """
    m_tot, _ = tot_mass(basename, timestring, family_list)
    rho_tot, _ = tot_density(basename, timestring, family_list)
    return m_tot, rho_tot


def log_slope(r, y, rmin, rmax):
    """Logarithmic slope ``d ln y / d ln r`` between ``rmin`` and ``rmax``.

    The slope is taken between the first sample with ``r > rmin`` and the last
    one with ``r < rmax``. It is used to measure cusp slopes, e.g. ``-1.75``.
    """
    r, y = np.asarray(r), np.asarray(y)
    i0 = np.flatnonzero(r > rmin)[0]
    i1 = np.flatnonzero(r < rmax)[-1]
    return (np.log(y[i0]) - np.log(y[i1])) / (np.log(r[i0]) - np.log(r[i1]))


# ============================================================================ #
# Diffusion coefficient, loss-cone parameter q, and fluxes
# ============================================================================ #
def obtain_diff_coeff(basename, logname, timestring, family_list, mass_norm="current"):
    """Orbit-averaged angular-momentum diffusion coefficient of the whole population.

    This is ``mu(E)`` of Vasiliev (2017, eq. 13c), the coefficient Phaseflow
    uses for the loss-cone draining rate. Phaseflow writes, for each family
    ``i``, the column ``D_RR/R(0) = M_i * mu_i / (m_i ln Lambda)``, where
    ``M_i`` is the current mass of the family and ``mu_i`` its contribution
    to ``mu``. Hence ``mu = ln Lambda * sum_i D_RR/R(0)_i * m_i / M_i``.

    Parameters
    ----------
    mass_norm : {"current", "initial"}
        ``M_i`` to divide by. ``"current"`` (default) takes the family mass
        in the same snapshot (last row of ``M(E)``) and reproduces the
        coefficient used by Phaseflow (checked against the ``Aux`` column to
        about 1 per cent). ``"initial"`` divides by the mass at ``t = 0`` from
        the log, as the original script and Bortolas (2022) did: this is off
        by a factor ``M_i(t) / M_i(0)``, negligible in the galactic-nucleus
        runs of that paper but up to tens of per cent in clusters that lose
        mass.
    """
    if mass_norm not in ("current", "initial"):
        raise ValueError("mass_norm must be 'current' or 'initial'")
    dflog, line_params = read_log_file(logname)
    coulomb_log = global_param(line_params, "coulombLog")
    diff = 0.0
    for fam in family_list:
        mstar = read_param_values(line_params, fam).mstar
        snap = read_family_snapshot(basename, timestring, fam)
        if mass_norm == "current":
            m_fam = float(snap["M(E)"].iloc[-1])
        else:
            m_fam = _family_column(dflog, "Mass", family_index(fam)).iloc[0]
        diff = diff + np.asarray(snap["D_RR/R(0)"]) * mstar / m_fam
    return diff * coulomb_log


def obtain_q(basename, logname, timestring, family_list, chosen_family, D=None,
             mass_norm="current"):
    """Loss-cone filling parameter ``q(E)`` of one family.

    ``q = D * T_rad(E) / R_lc(E)`` (Vasiliev 2017, eq. 13), where
    ``R_lc = 2 M_bh r_capt / L_circ(E)^2`` is the loss-cone size and
    ``r_capt = r_capt,0 (M_bh/M_bh,0)^beta`` is the current capture radius.
    ``q >> 1`` is the full loss-cone regime and ``q << 1`` the empty one.
    This is the same ``q`` Phaseflow uses in its loss-cone boundary condition.

    Parameters
    ----------
    D : array_like, optional
        Diffusion coefficient from :func:`obtain_diff_coeff`. Pass it to avoid
        recomputing it when calling this for several families.
    mass_norm : {"current", "initial"}
        Passed to :func:`obtain_diff_coeff` when ``D`` is not given.
    """
    if D is None:
        D = obtain_diff_coeff(basename, logname, timestring, family_list, mass_norm)
    df, mbh, params = read_family_snapshot(basename, timestring, chosen_family,
                                           return_mbh=True, return_params=True)
    mbh0 = global_param(read_header(logname), "Mbh")
    r_capt = params.capture_radius * (mbh / mbh0) ** params.capture_exponent
    return D * np.asarray(df["Trad(E)"]) / (2.0 * mbh * r_capt / np.asarray(df["Lcirc(E)"]) ** 2)


def get_flux(basename, timestring, family_list, objmass=None):
    """Loss-cone flux in energy space, summed over the given families.

    The flux density is ``f(h) / Aux``. In Phaseflow snapshots ``Aux`` is the
    drain time ``1/nu(h)`` of the loss-cone sink term (Vasiliev 2017, eq. 14),
    and ``f`` is the mass distribution function per unit phase volume, so
    ``f / Aux = nu f`` is the mass lost into the loss cone per unit time and
    unit ``h``. Its integral over ``h`` matches ``-dMsink/dt`` from the log
    to within ~5-20 per cent (Phaseflow applies the sink to the finite-element
    projection of ``f``), so use it for *where* events come from and the log
    for the rates. Where the whole energy shell is inside the loss cone
    (``Aux = 0``), and wherever the ratio is not finite, the flux is set to
    zero. Pass ``objmass`` to divide each family by its object mass, which
    turns a mass flux into a number flux.

    Parameters
    ----------
    family_list : str or sequence
        One family id, or several.
    objmass : float or sequence, optional
        Object mass(es) matching ``family_list``.

    Returns
    -------
    flux : ndarray
        Flux density per unit ``h``.
    fluxint : ndarray
        Flux per logarithmic interval of ``h``, ``flux * h * Δln h``. The
        ``h`` grid is assumed to be logarithmically spaced.
    fluxtot : ndarray
        Cumulative sum of ``fluxint``.
    """
    fams = _as_family_list(family_list)
    if objmass is not None:
        objmass = [objmass] if np.ndim(objmass) == 0 else list(objmass)

    flux = None
    for j, fam in enumerate(fams):
        df = read_family_snapshot(basename, timestring, fam)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.asarray(df["f(E)"], dtype=float) / np.asarray(df["Aux"], dtype=float)
        f[~np.isfinite(f)] = 0.0
        if objmass is not None:
            f = f / objmass[j]
        flux = f if flux is None else flux + f

    h = np.asarray(df["h(E)"], dtype=float)
    nh = len(h) // 2
    fluxint = flux * h * np.log(h[nh] / h[nh - 1])
    return flux, fluxint, np.cumsum(fluxint)


def peak_radius(r, y, refine=200):
    """Radius where the positive function ``y(r)`` peaks.

    The peak is refined with a cubic spline in log-log space around the
    sampled maximum. The paper uses it on ``fluxint`` to find where most
    events come from.
    """
    r, y = np.asarray(r), np.asarray(y)
    i = int(np.argmax(y))
    pos = y > 0
    spl = splrep(np.log10(r[pos]), np.log10(y[pos]))
    lo, hi = r[max(i - 1, 0)], r[min(i + 1, len(r) - 1)]
    rr = np.logspace(np.log10(lo), np.log10(hi), refine)
    return rr[np.argmax(splev(np.log10(rr), spl))]


def log_interpolator(x, y):
    """Cubic-spline interpolator in log-log space, keeping only ``x > 0``.

    Outside the data range it returns the boundary value. The notebook used
    this to divide multi-mass rates by single-mass rates sampled at different
    times.
    """
    x, y = np.asarray(x), np.asarray(y)
    ok = x > 0
    spl = splrep(np.log10(x[ok]), np.log10(y[ok]))
    return lambda t: 10.0 ** splev(np.log10(t), spl, ext=3)
