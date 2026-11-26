"""Diagnostic plots of the initial conditions (``phaseflow-multimass-ic --make-plot``)."""

import matplotlib.pyplot as plt
import numpy as np

from .stellar_evolution import M_WD_MAX, ms_radius_powerlaw, wd_mass, wd_radius
from .tidal import eta_ryu2020, tidal_radius_pc
from .units import gravitational_radius_pc


def _loglog(ax, xlabel, ylabel):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(linestyle=":")


def plot_ic_diagnostics(fam, imf, mbh, r, m_enc, ms_radius=ms_radius_powerlaw,
                        remnant_mass=None, use_eta_ryu=False, n_rg=4.0, mbreak=None,
                        m_wd_max=M_WD_MAX):
    """Make the diagnostic figures of a set of initial conditions.

    Parameters
    ----------
    fam : MassFamilies
        Families with capture radii assigned.
    imf : BrokenPowerLawIMF
        The IMF used to build them.
    mbh : float
        BH mass [Msun].
    r, m_enc : ndarray
        Total enclosed-mass profile [pc, Msun].
    ms_radius, remnant_mass : callable
        The prescriptions used to build ``fam``.
    use_eta_ryu, n_rg : optional
        The capture-radius options used to build ``fam``.
    mbreak : float, optional
        Turn-off mass, marked on the plots.
    m_wd_max : float
        Largest initial mass that forms a white dwarf.

    Returns
    -------
    dict of str to matplotlib.figure.Figure
        Figures named ``"mass_profile"``, ``"mass_function"``, ``"evolved_mass"``,
        ``"radius"`` and ``"capture_radius"``.
    """
    figs = {}
    mplot = np.logspace(np.log10(imf.mmin), np.log10(imf.mmax), 500)
    wd_range = (mplot >= 0.87) & (mplot < m_wd_max)
    edges, mcen = fam.m_edges, fam.m_initial
    width = np.diff(edges)

    # enclosed mass profile
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(r, m_enc, ":")
    _loglog(ax, "r [pc]", "M(<r) [Msun]")
    figs["mass_profile"] = fig

    # IMF, number and mass per bin
    fig, ax = plt.subplots(figsize=(7, 6))
    n_imf = imf.number_between(edges[:-1], edges[1:])
    mass_imf = n_imf * mcen / np.sum(n_imf * mcen)
    ax.plot(mplot, imf(mplot), "-", label="IMF dN/dm")
    ax.bar(mcen, n_imf, width=width, align="center", fc="C1", alpha=0.3, lw=0,
           label="number per bin (IMF)")
    ax.bar(mcen, mass_imf, width=width, align="center", fc="C2", alpha=0.3, lw=0,
           label="mass fraction per bin (IMF)")
    ax.plot(mcen, fam.number, ".-", c="C1", label="number per bin (evolved)")
    ax.plot(mcen, fam.mass_fractions(), ".-", c="C3", label="mass fraction per bin (evolved)")
    for m in imf.mass_limits[1:-1]:
        ax.axvline(m, c="k", alpha=0.2)
    ax.set_ylim(1e-6, 1e1)
    _loglog(ax, "initial mass [Msun]", "number or mass (normalised)")
    ax.legend()
    figs["mass_function"] = fig

    # initial vs evolved mass
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(mcen, fam.mass, ".", alpha=0.6, label="families")
    ax.plot(mcen, mcen, "-", c="k", alpha=0.4, label="no evolution")
    ax.plot(mplot[wd_range], wd_mass(mplot[wd_range]), "--", label="WD mass")
    if remnant_mass is not None:
        sel = mplot > m_wd_max
        ax.plot(mplot[sel], remnant_mass(mplot[sel]), "-.", label="NS/BH remnant mass")
    if mbreak is not None:
        ax.axvline(mbreak, c="k", ls=":", label="turn-off mass")
    ax.axvline(m_wd_max, c="r", ls=":", label="WD / NS-BH boundary")
    _loglog(ax, "initial mass [Msun]", "evolved mass [Msun]")
    ax.legend()
    figs["evolved_mass"] = fig

    # radii
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(mcen, fam.radius_rsun, ".-", label="families")
    ax.plot(mplot, ms_radius(mplot), "-", label="main-sequence radius")
    ax.plot(mplot[wd_range], wd_radius(wd_mass(mplot[wd_range])), "-", label="WD radius")
    _loglog(ax, "initial mass [Msun]", "radius [Rsun]")
    ax.legend()
    figs["radius"] = fig

    # capture radii
    fig, ax = plt.subplots(figsize=(7, 6))
    eta = eta_ryu2020(mplot, mbh) if use_eta_ryu else 1.0
    eta_wd = 0.85 if use_eta_ryu else 1.0
    ax.plot(mplot, tidal_radius_pc(mplot, ms_radius(mplot), mbh, eta), "-",
            label="MS tidal radius")
    mwd = wd_mass(mplot[wd_range])
    ax.plot(mplot[wd_range], tidal_radius_pc(mwd, wd_radius(mwd), mbh, eta_wd), "-",
            label="WD tidal radius")
    ax.axhline(n_rg * gravitational_radius_pc(mbh), c="k", ls="--",
               label=f"{n_rg:g} gravitational radii")
    ax.plot(mcen, fam.capture_radius_pc, ".-", label="families")
    _loglog(ax, "initial mass [Msun]", "capture radius [pc]")
    ax.legend()
    figs["capture_radius"] = fig
    return figs
