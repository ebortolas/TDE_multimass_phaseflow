"""Command-line tool: write a total enclosed-mass profile (``encmass_total.ic``).

The output is the input of ``phaseflow-multimass-ic --density``. Two models:

``plummer-cusp``
    A Plummer star cluster with a ``r^-gamma`` cusp around a central
    intermediate-mass BH. This is the model of ``piero_ic.py`` and
    ``piero_ic_fullMF.py``. Give either the cluster mass (``--mcluster``) or
    the log10 core density (``--log-rho-core``).

``milky-way``
    Sersic bulge plus Sersic nuclear star cluster (agama if installed, else the
    local Sersic models of ``densities``), the model
    of Bortolas (2022). By default the radial grid is the one used in that
    paper (and by ``phaseflow-multimass-ic --milky-way``): 400 points from
    ``4 G M_bh / c^2`` (``M_bh = 4e6`` Msun) to 10 kpc.

Examples::

    phaseflow-mass-profile plummer-cusp --mcluster 2e6 --mbh 2e3
    phaseflow-mass-profile plummer-cusp --log-rho-core 5.5 --mbh 1e3
    phaseflow-mass-profile milky-way --nsc-sersic 3
"""

import argparse
import os
import sys

import numpy as np

if __package__ in (None, ""):
    # run as a script (python phaseflow_multimass/make_mass_profile.py): make the package importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "phaseflow_multimass"

from .cmdline import print_citation, write_command_file
from .profiles import (agama_density_function, enclosed_mass, milky_way_density,
                       plummer_cusp_density, save_mass_profile)
from .units import gravitational_radius_pc


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("-o", "--output", default="encmass_total.ic", help="output file")
    p.add_argument("--rmin", type=float, default=None,
                   help="innermost radius [pc] (default: 1e-8 for plummer-cusp; "
                        "NRG G MBH / c^2 for milky-way)")
    p.add_argument("--rmax", type=float, default=None,
                   help="outermost radius [pc] (default: 100 for plummer-cusp, 1e4 for milky-way)")
    p.add_argument("--npoints", type=int, default=None,
                   help="number of radial points (default: 500 for plummer-cusp, 400 for milky-way)")
    sub = p.add_subparsers(dest="model", required=True)

    pc = sub.add_parser("plummer-cusp", help="Plummer cluster with a central cusp",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    grp = pc.add_mutually_exclusive_group(required=True)
    grp.add_argument("--mcluster", type=float, help="cluster mass [Msun]")
    grp.add_argument("--log-rho-core", type=float, help="log10 core density [Msun/pc^3]")
    pc.add_argument("--mbh", type=float, required=True, help="BH mass [Msun]")
    pc.add_argument("--gamma", type=float, default=1.75, help="cusp slope")

    mw = sub.add_parser("milky-way", help="Sersic bulge + Sersic NSC",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    mw.add_argument("--nsc-sersic", type=float, default=None, help="NSC Sersic index (default 2)")
    mw.add_argument("--no-bulge", action="store_true", help="omit the bulge")
    mw.add_argument("--no-nsc", action="store_true", help="omit the NSC")
    mw.add_argument("--density-backend", choices=("auto", "agama", "local"), default="auto",
                    help="deproject the Sersic profiles with agama, with the local models of "
                         "phaseflow_multimass.densities (enclosed mass within 1e-3 of agama), "
                         "or with agama if installed")
    mw.add_argument("--mbh", type=float, default=4e6,
                    help="BH mass [Msun]; only sets the default --rmin")
    mw.add_argument("--nrg", type=float, default=4.0,
                    help="direct-capture radius in G MBH / c^2; only sets the default --rmin")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.model == "milky-way":
        # the radial grid of `phaseflow-multimass-ic --milky-way` (Bortolas 2022): from the
        # smallest capture radius (the direct-capture radius) to 10 kpc, with gridSizeDF = 400
        defaults = (args.nrg * gravitational_radius_pc(args.mbh), 1e4, 400)
    else:
        defaults = (1e-8, 1e2, 500)
    rmin, rmax, npoints = (d if v is None else v for v, d in
                           zip((args.rmin, args.rmax, args.npoints), defaults))
    r = np.logspace(np.log10(rmin), np.log10(rmax), npoints)

    if args.model == "plummer-cusp":
        rho_c = None if args.log_rho_core is None else 10.0 ** args.log_rho_core
        dens, mcl = plummer_cusp_density(args.mcluster, args.mbh, gamma=args.gamma, rho_c=rho_c)
        header = "Mclus = %e, Mbh = %e" % (mcl, args.mbh)
        if rho_c is not None:
            header = "Mclus = %e, log10(rho_c) = %e, Mbh = %e" % (mcl, args.log_rho_core, args.mbh)
    else:
        dens = agama_density_function(milky_way_density(
            args.nsc_sersic, include_bulge=not args.no_bulge, include_nsc=not args.no_nsc,
            backend=args.density_backend))
        header = "Milky Way: bulge=%s, NSC=%s (n=%s)" % (not args.no_bulge, not args.no_nsc,
                                                          args.nsc_sersic)

    m = enclosed_mass(dens, r)
    save_mass_profile(args.output, r, m, header=header)
    print(f"Wrote {args.output}: {header}; M(<{rmax:g} pc) = {m[-1]:.4e} Msun")
    cmd_file = write_command_file(os.path.splitext(args.output)[0]
                                  + "_cmdline_arguments_make_mass_profile.sh",
                                  "phaseflow-mass-profile", __file__, argv)
    print(f"Wrote {cmd_file}")
    print_citation()


if __name__ == "__main__":
    main()
