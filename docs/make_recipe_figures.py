"""Make the figures of the analysis recipes (App. C.3 of docs/methods.tex).

Runs the code of the recipes on a multi-mass run and on its single-mass
comparison run, and saves ``docs/figures/recipe_*.pdf``. The code blocks below
are the ones printed in the document; keep them in sync.

The figures of the document were made with a star cluster with an
intermediate-mass black hole (Dehnen gamma = 1, 2.13e8 Msun, scale radius
2.41 pc, Mbh(0) = 100 Msun, 11 families, mBreak = 3, 260 Myr)::

    phaseflow-multimass-ic --mbhMass 100 --eta-ryu --mBreak 3 \\
        --mass-edges 0.08 0.2 0.5 1 3 8.7 20 25 45 60 80 100 \\
        --density Dehnen --density-params gamma=1 scaleRadius=2.408577712688 \\
        --total-mass 2.13e8 --coulomb-log 15.8 --tTotal 0.2593 --tOutput 0.02593 \\
        --eps-integration 0.01 --gridSizeDF 500 -i cluster -o cluster --single-mass

Usage (from the repository root)::

    python docs/make_recipe_figures.py --run "runs/cluster_standard_*" \\
        --single "runs/cluster_single*"
"""

import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import phaseflow_multimass as pm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help="glob pattern of the multi-mass run")
    parser.add_argument("--single", required=True, help="glob pattern of the single-mass run")
    parser.add_argument("--nskip", type=int, default=20, help="use one log row out of nskip")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    os.makedirs(OUT, exist_ok=True)
    nskip = args.nskip

    # ---- Recipe 1: open a run ------------------------------------------------
    run = pm.find_snapshots(args.run)
    fam = pm.read_mass_families(pm.outputs.find_families_file(run.logname))
    print(fam[["i", "m_lo", "m_hi", "Mstar", "kind", "mass_frac"]].to_string(index=False))
    log, params = pm.read_log_file(run.logname)
    print(run.family_list, run.time_list)

    # ---- Recipe 2: TDE rate, total and per mass bin ---------------------------
    is_tde = ((fam.kind == "MS") & (fam.capt_exp < 0.5)).to_numpy()
    tde_ids = run.family_list[is_tde]
    t_gyr, rate = pm.event_rate_vs_time(run, nskip=nskip)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.loglog(t_gyr * 1e3, rate, "k", lw=2, label="all TDEs")
    for f, m in zip(tde_ids, fam.Mstar[is_tde]):
        t_f, rate_f = pm.event_rate_vs_time(run, family_list=f, nskip=nskip)
        ax.loglog(t_f * 1e3, rate_f, lw=1, label=rf"$m_\star = {m:.2f}\,M_\odot$")
    ax.axvspan(t_gyr[1] * 1e3, 10, color="0.9", zorder=0)
    ax.set(xlabel="t [Myr]", ylabel="TDE rate [yr$^{-1}$]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "recipe_tde_rate.pdf"))

    # ---- Recipe 3: compact objects and growth of the MBH ----------------------
    _, rate_bh = pm.event_rate_vs_time(run, tde=False, capture=True,
                                       capture_ns=False, capture_bd=False, nskip=nskip)
    _, rate_ns = pm.event_rate_vs_time(run, tde=False, capture=True,
                                       capture_bh=False, capture_bd=False, nskip=nskip)
    _, rate_wd = pm.event_rate_vs_time(run, tde=False, capture=True,
                                       capture_bh=False, capture_ns=False, capture_bd=True,
                                       nskip=nskip)
    t_log = log["Time"].to_numpy() * pm.T0_GYR
    mbh = log["Mbh"].to_numpy()

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for y, lab in ((rate, "TDEs"), (rate_bh, "stellar BHs"), (rate_ns, "NSs"),
                   (rate_wd, "WDs and MS swallowed whole")):
        ax[0].semilogy(t_gyr * 1e3, np.where(y > 0, y, np.nan), label=lab)
    ax[0].set(xlabel="t [Myr]", ylabel="event rate [yr$^{-1}$]", ylim=(1e-11, 1e-3))
    ax[0].legend(fontsize=8)
    ax[1].semilogy(t_log * 1e3, mbh)
    ax[1].set(xlabel="t [Myr]", ylabel=r"$M_{\rm bh}$ [$M_\odot$]")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "recipe_captures.pdf"))

    # ---- Recipe 4: mean rates and comparison with the single-mass run ---------
    t, n = pm.get_total_event_rate(run.logname, run.family_list, nskip=nskip)
    t_gyr_n = t * pm.T0_GYR
    late = pm.compute_avg_event_rate(t_gyr_n, n, 0.13, 0.26) * 1e-9
    print(f"mean TDE rate 130-260 Myr: {late:.3g} /yr")
    single = pm.find_snapshots(args.single)
    ts, rs = pm.event_rate_vs_time(single, families=None)
    tg, r_multi = pm.get_noncumul_rate(t_gyr_n, n)
    ratio = r_multi / pm.log_interpolator(ts, rs)(tg)      # get_noncumul_rate: per year

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].loglog(tg * 1e3, r_multi, label="multi-mass (TDEs)")
    ax[0].loglog(ts * 1e3, rs, label=r"single mass ($1\,M_\odot$)")
    ax[0].set(xlabel="t [Myr]", ylabel="TDE rate [yr$^{-1}$]")
    ax[0].legend(fontsize=8)
    ax[1].semilogx(tg * 1e3, ratio)
    ax[1].axhline(1, color="0.6", lw=0.8)
    ax[1].set(xlabel="t [Myr]", ylabel="multi-mass / single-mass", yscale="log")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "recipe_single_mass.pdf"))

    # ---- Recipe 5: density profiles and mass segregation ----------------------
    groups = {k: run.family_list[(fam.kind == k).to_numpy()] for k in ("MS", "WD", "NS", "BH")}
    t_first, t_last = run.time_list[0], run.time_list[-1]

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, ids in groups.items():
        rho0, r = pm.tot_density(run.basename, t_first, ids)
        rho1, r1 = pm.tot_density(run.basename, t_last, ids)
        line, = ax[0].loglog(r1, rho1, label=k)
        ax[0].loglog(r, rho0, ":", color=line.get_color())
        r10 = []                     # radius containing 10 per cent of the mass of the group
        for ts_ in run.time_list:
            m, r = pm.tot_mass(run.basename, ts_, ids)
            r10.append(np.interp(0.1, m / m[-1], r))
        ax[1].plot(run.time_list.astype(float) * pm.T0_GYR * 1e3, r10, "o-", ms=3, label=k)
    rho_bh, r = pm.tot_density(run.basename, t_last, groups["BH"])
    print("BH density slope 1e-3 - 1e-2 pc:", pm.log_slope(r, rho_bh, 1e-3, 1e-2))
    ax[0].set(xlabel="r [pc]", ylabel=r"$\rho$ [$M_\odot\,$pc$^{-3}$]", xlim=(1e-3, 30), ylim=(1, 1e10))
    ax[0].legend(fontsize=8)
    ax[1].set(xlabel="t [Myr]", ylabel=r"10 per cent Lagrangian radius [pc]", yscale="log")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "recipe_profiles.pdf"))

    # ---- Recipe 6: where the TDEs come from ------------------------------------
    ts_ = run.time_list[-1]
    r = pm.read_family_snapshot(run.basename, ts_, tde_ids[0])["r"].to_numpy()
    _, flux, _ = pm.get_flux(run.basename, ts_, tde_ids, fam.Mstar[is_tde].to_numpy())
    r_peak = pm.peak_radius(r, flux)
    D = pm.obtain_diff_coeff(run.basename, run.logname, ts_, run.family_list)
    q = pm.obtain_q(run.basename, run.logname, ts_, run.family_list, tde_ids[-1], D=D)
    print(f"flux peaks at r = {r_peak:.3g} pc, q there = {q[r.searchsorted(r_peak)]:.3g}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].loglog(r, flux / flux.max())
    ax[0].axvline(r_peak, color="0.6", ls="--")
    ax[0].set(xlabel="r [pc]", ylabel=r"TDE flux per $\ln h$ (normalised)", xlim=(1e-3, 30), ylim=(1e-4, 2))
    ax[1].loglog(r, q)
    ax[1].axhline(1, color="0.6", lw=0.8)
    ax[1].axvline(r_peak, color="0.6", ls="--")
    ax[1].set(xlabel="r [pc]", ylabel=r"$q$ of the heaviest TDE family", xlim=(1e-3, 30), ylim=(1e-2, 1e7))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "recipe_losscone.pdf"))
    print("figures saved in", OUT)


if __name__ == "__main__":
    main()
