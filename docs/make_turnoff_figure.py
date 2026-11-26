"""Make docs/figures/turnoff_mass.pdf: turn-off mass against age for several lifetime prescriptions.

Compares the default lifetime fit of ``stellar_evolution.ms_lifetime_gyr``, the
``10 Gyr m^-2.5`` power law of Bortolas (2022), the Raiteri, Villata & Navarro
(1996, eq. 3) fit and the PARSEC tracks as tabulated in SEVN, at Z = 0.02 and
Z = 0.002. The PARSEC lifetimes are the start of the remnant phase (column 6 of
``phase.dat``).

Usage (from the repository root)::

    python docs/make_turnoff_figure.py --sevn-dir ~/sevn/tables/SEVNtracks_parsec_ov05_AGB
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phaseflow_multimass.stellar_evolution import turnoff_mass


def raiteri_lifetime_gyr(m, z):
    """Raiteri, Villata & Navarro (1996), eq. 3; valid for 0.6-120 Msun."""
    lz = np.log10(z)
    a0 = 10.13 + 0.07547 * lz - 0.008084 * lz ** 2
    a1 = -4.424 - 0.7939 * lz - 0.1187 * lz ** 2
    a2 = 1.262 + 0.3385 * lz + 0.05417 * lz ** 2
    lm = np.log10(m)
    return 10 ** (a0 + a1 * lm + a2 * lm ** 2) / 1e9


def sevn_lifetime_gyr(sevn_dir, zdir):
    """Initial masses and start of the remnant phase [Gyr] from SEVN's PARSEC tables."""
    d = os.path.join(os.path.expanduser(sevn_dir), zdir)
    with open(os.path.join(d, "mass.dat")) as f:
        mass = np.array([float(line.split()[0]) for line in f])
    phases = np.loadtxt(os.path.join(d, "phase.dat"))
    return mass, phases[:, 12] / 1e3


def invert(m, t, ages):
    """Turn-off mass at each age, from a monotonic lifetime table t(m)."""
    o = np.argsort(t)
    return 10 ** np.interp(np.log10(ages), np.log10(t[o]), np.log10(m[o]),
                           left=np.nan, right=np.nan)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sevn-dir", required=True,
                   help="directory with the SEVN PARSEC tables (subdirectories 002, 0002)")
    p.add_argument("-o", "--output", default=os.path.join(os.path.dirname(__file__),
                                                         "figures", "turnoff_mass.pdf"))
    args = p.parse_args()

    ages = np.logspace(-3, np.log10(14), 400)
    m = np.logspace(np.log10(0.6), np.log10(120), 2000)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for zdir, z, ls in [("002", 0.02, "-"), ("0002", 0.002, "--")]:
        mp, tp = sevn_lifetime_gyr(args.sevn_dir, zdir)
        ax.plot(ages, invert(mp, tp, ages), c="C3", ls=ls, lw=1.5,
                label=f"PARSEC (SEVN), Z = {z}")
        ax.plot(ages, invert(m, raiteri_lifetime_gyr(m, z), ages), c="C0", ls=ls, lw=1.5,
                label=f"Raiteri et al. (1996), Z = {z}")
    ax.plot(ages, turnoff_mass(ages, "powerlaw"), c="0.4", ls=":", lw=2,
            label=r"$10\,{\rm Gyr}\,m^{-2.5}$ (Bortolas 2022)")
    ax.plot(ages, turnoff_mass(ages), c="k", lw=2.5, alpha=0.8, label="this work (default)")
    ax.set(xscale="log", yscale="log", xlabel="age [Gyr]",
           ylabel=r"turn-off mass $m_{\rm br}$ [M$_\odot$]", ylim=(0.7, 200), xlim=(1e-3, 14))
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
