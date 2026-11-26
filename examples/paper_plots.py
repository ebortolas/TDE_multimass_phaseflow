"""Figures of Bortolas (2022, MNRAS, arXiv:2201.08397) from a grid of Phaseflow runs.

This ports the main cells of the original ``paper_plots.ipynb`` to the
``phaseflow_multimass`` API. It expects the directory layout of the paper runs::

    ROOT/mbreak2_n{2,3,5}/{kroupa,alpha15,alpha17,alpha19}/output_standard_*
    ROOT/mbreak2_n{2,3,5}/kroupa/output_singleM1.00R1.00_*     (monochromatic runs)

Usage::

    python examples/paper_plots.py ROOT [--outdir figures]

The functions can also be imported and used in a notebook on other layouts.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

import phaseflow_multimass as pm

SERSIC = {"2": "-", "3": "--", "5": ":"}
IMFS = {"alpha15": ("C1", r"$\alpha=1.5$"), "alpha17": ("C2", r"$\alpha=1.7$"),
        "alpha19": ("C3", r"$\alpha=1.9$"), "kroupa": ("C0", "Kroupa")}


def rate_curve(pattern, multimass=True, nbins=100, t0_gyr=pm.T0_GYR, lifetimes="powerlaw"):
    """TDE history of one run.

    For multi-mass runs the main-sequence lifetime corrections are switched
    on (``masstimecorrection`` and ``earlymasstimecorrection``), as in the paper.
    The paper used the ``m^-2.5`` lifetimes (``lifetimes="powerlaw"``), so that
    is the default here; pass ``lifetimes="fit"`` for the package default.

    Returns
    -------
    t_gyr, rate_per_yr, cumulative_events : ndarray
    """
    kw = {}
    if multimass:
        kw = dict(masstimecorrection=True, earlymasstimecorrection=pm.initial_mass_bins(nbins))
    # the paper runs predate the families file: classify by captureRadiusScalingExp
    kw["families"] = None
    run = pm.find_snapshots(pattern)
    t2m = lambda tc: pm.analysis.default_t_to_m(tc, t0_gyr, prescription=lifetimes)
    t, events = pm.get_total_event_rate(run.logname, run.family_list, t_to_m=t2m, **kw)
    t_gyr, rate = pm.get_noncumul_rate(t * t0_gyr, events)
    return t_gyr, rate, events


def early_late_ratio(t_gyr, events, early=(0.25, 0.75), late=(10.0, 12.0)):
    """Mean rates [1/yr] in an early and a late time window, and their ratio."""
    r_early = pm.compute_avg_event_rate(t_gyr, events, *early) * 1e-9
    r_late = pm.compute_avg_event_rate(t_gyr, events, *late) * 1e-9
    return r_early, r_late, r_early / r_late


def plot_event_rates(root, ax=None, fs=14):
    """Event rates for every IMF and NSC Sersic index (cells 1 and 15 of the notebook)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    for imf, (color, label) in IMFS.items():
        for n, ls in SERSIC.items():
            pattern = os.path.join(root, f"mbreak2_n{n}", imf, "output_st*")
            t, rate, events = rate_curve(pattern)
            ax.plot(t, rate, c=color, ls=ls, label=label if n == "2" else None)
            e, l, ratio = early_late_ratio(t, events)
            print(f"{imf:8s} n={n}: early {e:.3e}/yr, late {l:.3e}/yr, ratio {ratio:.2f}")
    for n, ls in SERSIC.items():
        pattern = os.path.join(root, f"mbreak2_n{n}", "kroupa", "output_si*")
        t, rate, _ = rate_curve(pattern, multimass=False)
        ax.plot(t, rate, c="k", ls=ls, lw=3, label="Monochr." if n == "2" else None)
    ax.axvspan(0.25, 0.75, fc="k", alpha=0.1)
    ax.axvspan(10, 12, fc="k", alpha=0.1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Time [Gyr]", fontsize=fs)
    ax.set_ylabel(r"Event rates [yr$^{-1}$]", fontsize=fs)
    ax.legend(fontsize=fs - 2, ncol=2)
    ax.grid(ls=":")
    return ax


def plot_density_evolution(pattern, i_snap, nbins=100, m_split=2.0, ax=None, fs=14):
    """Density of MS stars, BHs and all objects at two times (cell 8 of the notebook).

    Parameters
    ----------
    pattern : str
        Glob pattern of a multi-mass run.
    i_snap : int
        Index of the intermediate snapshot to show, e.g. the rate peak.
    m_split : float
        Initial mass [Msun] separating "main sequence" from "BH" families.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    run = pm.find_snapshots(pattern)
    _, line_params = pm.read_log_file(run.logname)
    mstar = pm.family_table(line_params)["mstar"].values
    m_ini = pm.initial_mass_bins(nbins)
    ms = run.family_list[m_ini <= m_split]
    bh = run.family_list[(m_ini >= m_split) & (mstar >= m_split)]

    for i, color, label in [(i_snap, "b", r"$t=t_{\rm peak}$"), (-1, "r", r"$t=t_{\rm end}$")]:
        ts = run.time_list[i]
        rho, r = pm.tot_density(run.basename, ts, ms)
        ax.plot(r, rho, c=color, lw=2, label=label + ", main seq.")
        print(f"{label}: MS slope in 2e-4..2e-3 pc = {pm.log_slope(r, rho, 2e-4, 2e-3):.2f}")
        rho, r = pm.tot_density(run.basename, ts, bh)
        ax.plot(r, rho, c=color, lw=2, ls=":", label=label + ", BHs")
        rho, r = pm.tot_density(run.basename, ts, run.family_list)
        ax.fill_between(r, 0 * rho, rho, color=color, alpha=0.2, label=label + ", total")
        sel = m_ini < m_split
        _, fluxint, _ = pm.get_flux(run.basename, ts, run.family_list[sel], mstar[sel])
        ax.axvline(pm.peak_radius(r, fluxint), c=color, lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 50)
    ax.set_ylim(1, 1e12)
    ax.set_xlabel(r"$r$ [pc]", fontsize=fs)
    ax.set_ylabel(r"$\rho(r)$ [M$_\odot$ pc$^{-3}$]", fontsize=fs)
    ax.legend(fontsize=fs - 3)
    ax.grid(ls=":")
    return ax


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("root", help="directory containing the mbreak2_n* run folders")
    p.add_argument("--outdir", default=".", help="where to save the PDFs")
    p.add_argument("--peak-snapshot", type=int, default=36,
                   help="snapshot index for the 'peak' density profile")
    args = p.parse_args()

    ax = plot_event_rates(args.root)
    ax.figure.savefig(os.path.join(args.outdir, "event_rates.pdf"), bbox_inches="tight")
    ax = plot_density_evolution(os.path.join(args.root, "mbreak2_n2", "kroupa", "output_st*"),
                                args.peak_snapshot)
    ax.figure.savefig(os.path.join(args.outdir, "density_evolution.pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
