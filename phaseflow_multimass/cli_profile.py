"""Command-line tool: write a total enclosed-mass profile (``encmass_total.ic``).

The output is the input of ``phaseflow-multimass-ic --mass-profile``. Two models:

``plummer-cusp``
    A Plummer star cluster with a ``r^-gamma`` cusp around a central
    intermediate-mass BH. This is the model of ``piero_ic.py`` and
    ``piero_ic_fullMF.py``. Give either the cluster mass (``--mcluster``) or
    the log10 core density (``--log-rho-core``).

``milky-way``
    Sersic bulge plus Sersic nuclear star cluster (needs ``agama``).

Examples::

    phaseflow-mass-profile plummer-cusp --mcluster 2e6 --mbh 2e3
    phaseflow-mass-profile plummer-cusp --log-rho-core 5.5 --mbh 1e3
    phaseflow-mass-profile milky-way --nsc-sersic 3
"""

import argparse

import numpy as np

from .profiles import (agama_density_function, enclosed_mass, milky_way_density,
                       plummer_cusp_density, save_mass_profile)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("-o", "--output", default="encmass_total.ic", help="output file")
    p.add_argument("--rmin", type=float, default=1e-8, help="innermost radius [pc]")
    p.add_argument("--rmax", type=float, default=1e2, help="outermost radius [pc]")
    p.add_argument("--npoints", type=int, default=500, help="number of radial points")
    sub = p.add_subparsers(dest="model", required=True)

    pc = sub.add_parser("plummer-cusp", help="Plummer cluster with a central cusp",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    grp = pc.add_mutually_exclusive_group(required=True)
    grp.add_argument("--mcluster", type=float, help="cluster mass [Msun]")
    grp.add_argument("--log-rho-core", type=float, help="log10 core density [Msun/pc^3]")
    pc.add_argument("--mbh", type=float, required=True, help="BH mass [Msun]")
    pc.add_argument("--gamma", type=float, default=1.75, help="cusp slope")

    mw = sub.add_parser("milky-way", help="Sersic bulge + Sersic NSC (needs agama)",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    mw.add_argument("--nsc-sersic", type=float, default=None, help="NSC Sersic index (default 2)")
    mw.add_argument("--no-bulge", action="store_true", help="omit the bulge")
    mw.add_argument("--no-nsc", action="store_true", help="omit the NSC")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    r = np.logspace(np.log10(args.rmin), np.log10(args.rmax), args.npoints)

    if args.model == "plummer-cusp":
        rho_c = None if args.log_rho_core is None else 10.0 ** args.log_rho_core
        dens, mcl = plummer_cusp_density(args.mcluster, args.mbh, gamma=args.gamma, rho_c=rho_c)
        header = "Mclus = %e, Mbh = %e" % (mcl, args.mbh)
        if rho_c is not None:
            header = "Mclus = %e, log10(rho_c) = %e, Mbh = %e" % (mcl, args.log_rho_core, args.mbh)
    else:
        dens = agama_density_function(milky_way_density(
            args.nsc_sersic, include_bulge=not args.no_bulge, include_nsc=not args.no_nsc))
        header = "Milky Way: bulge=%s, NSC=%s (n=%s)" % (not args.no_bulge, not args.no_nsc,
                                                          args.nsc_sersic)

    m = enclosed_mass(dens, r)
    save_mass_profile(args.output, r, m, header=header)
    print(f"Wrote {args.output}: {header}; M(<{args.rmax:g} pc) = {m[-1]:.4e} Msun")


if __name__ == "__main__":
    main()
