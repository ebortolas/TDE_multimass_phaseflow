"""Command-line tool: write multi-mass initial conditions for Phaseflow.

Run ``phaseflow-multimass-ic --help`` (or ``python -m phaseflow_multimass.cli_ic --help``).

What it does
------------
1. Builds the IMF (Kroupa, or a top-heavy variant) and splits it into
   ``--nbins`` logarithmic bins in initial mass.
2. Evolves every bin to the age at which the turn-off mass is ``--mBreak``,
   turning stars into white dwarfs, neutron stars or black holes, and sets the
   tidal or direct-capture radius of each family around a BH of mass
   ``--mbhMass``.
3. Takes the total enclosed-mass profile, either from ``--mass-profile``
   (default ``encmass_total.ic``) or built for the Milky Way (``--milky-way``),
   and writes one scaled copy per family to ``encmass_<i>.ic``.
4. Writes ``<ini>_standard.ini`` for the multi-mass run and, unless
   ``--no-single-mass`` is given, ``<ini>_singleM1.00R1.00.ini``: a run where
   every star has 1 Msun and 1 Rsun, for comparison.

Run Phaseflow on the result with, for example::

    for ini in *.ini; do phaseflow.exe $ini; done
"""

import argparse
import sys

import numpy as np

from .imf import BrokenPowerLawIMF
from .inifile import PhaseflowSettings, write_phaseflow_section, write_species
from .populations import assign_capture_radii, generate_families
from .profiles import (agama_density_function, enclosed_mass, load_mass_profile,
                       milky_way_density, save_mass_profile, split_mass_profile)
from .stellar_evolution import (BressanRadius, RemnantMassTable, ms_radius_powerlaw,
                                remnant_mass_madau)
from .tidal import tidal_radius_pc
from .units import CodeUnits, gravitational_radius_pc


def build_parser():
    p = argparse.ArgumentParser(
        description="Generate multi-mass initial conditions (.ini + density files) for Phaseflow.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g = p.add_argument_group("black hole and loss cone")
    g.add_argument("--mbhMass", type=float, default=4.0e6, help="initial BH mass [Msun]")
    g.add_argument("--nrg", type=float, default=4.0,
                   help="direct-capture radius in gravitational radii G M_bh / c^2")
    g.add_argument("--eta-ryu", dest="eta_ryu", action="store_true",
                   help="use the Ryu et al. (2020) form factor eta(m, M_bh) in the tidal radius")

    g = p.add_argument_group("stellar population")
    g.add_argument("--nbins", type=int, default=100, help="number of mass families (IMF bins)")
    g.add_argument("--mMin", type=float, default=0.07, help="minimum IMF mass [Msun]")
    g.add_argument("--mMax", type=float, default=150.0, help="maximum IMF mass [Msun]")
    g.add_argument("--mBreak", type=float, default=1.25,
                   help="main-sequence turn-off mass [Msun]; sets the age of the population")
    g.add_argument("--top-heavy", dest="top_heavy", type=float, default=None, metavar="SLOPE",
                   help="use a top-heavy IMF with this slope above --top-heavy-m-change "
                        "(default: Kroupa, slope 2.3)")
    g.add_argument("--top-heavy-m-change", dest="top_heavy_mass_change", type=float,
                   default=0.5, help="mass [Msun] where the IMF changes slope")
    g.add_argument("--radius-bressan", dest="bressan_dir", default=None, metavar="DIR",
                   help="use main-sequence radii from the Bressan/PARSEC tracks in DIR "
                        "(default: broken power law)")
    g.add_argument("--remnant-table", default="delayed",
                   help="NS/BH remnant mass table: delayed, rapid, startrack, or a file path")
    g.add_argument("--madau-mf", "--madau_mf", dest="madau_mf", action="store_true",
                   help="use P. Madau's remnant mass prescription instead of the table")
    g.add_argument("--bh-fraction", dest="f_bh", type=float, default=1.0,
                   help="retained fraction of BHs with remnant mass >= 10 Msun")
    g.add_argument("--low-mass-remn-fraction", dest="f_low_mass_remnant", type=float,
                   default=1.0, help="retained fraction of NSs/BHs with remnant mass < 10 Msun")
    g.add_argument("--fixed-nob-mass", dest="reference_mbreak", type=float, default=None,
                   metavar="MBREAK_REF",
                   help="normalise the total mass so that the population has the same number "
                        "of objects as one with turn-off mass MBREAK_REF (so models of "
                        "different age can be compared); by default the total mass is that "
                        "of the profile")

    g = p.add_argument_group("density profile")
    g.add_argument("--mass-profile", default="encmass_total.ic",
                   help="file with the total enclosed-mass profile r [pc], M(<r) [Msun]")
    g.add_argument("--milky-way", action="store_true",
                   help="ignore --mass-profile and build a Milky Way Sersic bulge + NSC profile "
                        "(requires agama); it is also saved to encmass_total.ic")
    g.add_argument("--nsc-sersic", "--compact-nsc", dest="nsc_sersic", type=float, default=None,
                   help="Sersic index of the Milky Way NSC (default 2)")

    g = p.add_argument_group("Phaseflow run")
    g.add_argument("--tTotal", type=float, default=14.0, help="total integration time [Gyr]")
    g.add_argument("--tOutput", type=float, default=0.05, help="time between snapshots [Gyr]")
    g.add_argument("--eps-integration", dest="eps", type=float, default=1e-4,
                   help="Phaseflow accuracy parameter (sets how well energy is conserved)")
    g.add_argument("--gridSizeDF", type=int, default=400,
                   help="number of grid points of the distribution function in energy")
    g.add_argument("--l0", type=float, default=1.0, help="code length unit [pc] (G = 1)")
    g.add_argument("--m0", type=float, default=1.0, help="code mass unit [Msun] (G = 1)")

    g = p.add_argument_group("output")
    g.add_argument("-i", dest="ini_file", default="phaseflow",
                   help="prefix of the .ini files")
    g.add_argument("-o", dest="out_file", default="output",
                   help="prefix of the Phaseflow output files")
    g.add_argument("--no-single-mass", action="store_true",
                   help="do not write the single-mass (1 Msun, 1 Rsun) comparison run")
    g.add_argument("--no-output", action="store_true", help="do not write any file")
    g.add_argument("--make-plot", action="store_true",
                   help="save diagnostic plots of the initial conditions as ic_*.png")
    return p


def _print_header(args, units):
    print("  > Command line call:\n       " + " ".join(sys.argv))
    print("  > Units:")
    print("     . m0 = %e Msun" % units.mass_msun)
    print("     . l0 = %e pc" % units.length_pc)
    print("     . G  = 1")
    print("     . lightspeed = %e [code units]" % units.speed_of_light)
    print("     . t0_Gyr = %e" % units.time_gyr)
    print("     . v0_kms = %e" % units.velocity_kms)
    print("  > Parsed args:")
    for k, v in vars(args).items():
        print(f"     . {k} = {v}")


def _print_families(fam, fractions):
    print("  > Mass families:")
    print("     %4s %10s %10s %6s %11s %11s %11s %6s %5s"
          % ("i", "m_ini", "m", "kind", "N", "mass frac", "r_capt[pc]", "beta", "fm"))
    for i in range(len(fam)):
        print("     %4d %10.4f %10.4f %6s %11.4e %11.4e %11.4e %6.3f %5.2f"
              % (i, fam.m_initial[i], fam.mass[i], fam.kind[i], fam.number[i], fractions[i],
                 fam.capture_radius_pc[i], fam.capture_radius_exponent[i],
                 fam.capture_mass_fraction[i]))


def main(argv=None):
    args = build_parser().parse_args(argv)
    units = CodeUnits(args.l0, args.m0)
    _print_header(args, units)

    # --- population ---------------------------------------------------------
    if args.top_heavy is not None:
        imf = BrokenPowerLawIMF.top_heavy(args.top_heavy, args.top_heavy_mass_change,
                                          args.mMin, args.mMax)
    else:
        imf = BrokenPowerLawIMF.kroupa(args.mMin, args.mMax)
    print(f"     . IMF: {imf}")
    ms_radius = BressanRadius(args.bressan_dir) if args.bressan_dir else ms_radius_powerlaw
    remnant = remnant_mass_madau if args.madau_mf else RemnantMassTable(args.remnant_table)

    def make(mbreak):
        return generate_families(imf, args.nbins, mbreak, ms_radius=ms_radius,
                                 remnant_mass=remnant, f_bh=args.f_bh,
                                 f_low_mass_remnant=args.f_low_mass_remnant)

    mbh = args.mbhMass
    fam = assign_capture_radii(make(args.mBreak), mbh, n_rg=args.nrg, use_eta_ryu=args.eta_ryu)
    reference = make(args.reference_mbreak) if args.reference_mbreak else None
    fractions = fam.mass_fractions(reference)
    if reference is not None:
        print("     . mass adjusted to %.2f%% of the profile mass" % (100 * fractions.sum()))
    coulomb_log = fam.coulomb_logarithm(mbh)
    print("     . mean mass = %f Msun" % fam.mean_mass)
    print("     . coulomb logarithm = %f" % coulomb_log)
    _print_families(fam, fractions)

    # --- total mass profile (pc, Msun) ----------------------------------------
    if args.milky_way:
        dens = agama_density_function(milky_way_density(args.nsc_sersic))
        r_pc = np.logspace(np.log10(fam.capture_radius_pc.min()), 4.0, args.gridSizeDF)
        m_enc = enclosed_mass(dens, r_pc)
    else:
        r_pc, m_enc = load_mass_profile(args.mass_profile)

    # --- write files ------------------------------------------------------------
    if not args.no_output:
        r_code, m_code = r_pc / units.length_pc, m_enc / units.mass_msun
        if args.milky_way:
            save_mass_profile("encmass_total.ic", r_code, m_code,
                              header="Milky Way bulge + NSC (n_NSC = %s)" % args.nsc_sersic)
        density_files = split_mass_profile(r_code, m_code, fractions)

        common = dict(eps=args.eps, grid_size_df=args.gridSizeDF,
                      time_total=float(units.gyr_to_code(args.tTotal)),
                      time_out=float(units.gyr_to_code(args.tOutput)))

        tag = "_standard"
        ini = args.ini_file + tag + ".ini"
        write_species(ini, mstar=fam.mass / units.mass_msun,
                      capture_radius=fam.capture_radius_pc / units.length_pc,
                      capture_exponent=fam.capture_radius_exponent,
                      capture_mass_fraction=fam.capture_mass_fraction,
                      density_files=density_files)
        write_phaseflow_section(ini, PhaseflowSettings(
            mbh=mbh / units.mass_msun, coulomb_log=coulomb_log,
            file_out=args.out_file + tag + "_", **common))
        print(f"  > Wrote {ini} and {len(density_files)} density files")

        if not args.no_single_mass:
            # single-mass comparison run: m = 1 Msun, R = R_MS(1 Msun), eta = 1
            m1 = 1.0
            rt1 = tidal_radius_pc(m1, ms_radius(np.array([m1]))[0], mbh)
            tag = "_singleM%.2fR%.2f" % (m1, 1.0)
            ini = args.ini_file + tag + ".ini"
            write_species(ini, mstar=[m1 / units.mass_msun],
                          capture_radius=[rt1 / units.length_pc], capture_exponent=[1.0 / 3.0],
                          capture_mass_fraction=[0.3],
                          density_files=["encmass_total.ic"])
            write_phaseflow_section(ini, PhaseflowSettings(
                mbh=mbh / units.mass_msun, coulomb_log=float(np.log(0.4 * mbh / m1)),
                file_out=args.out_file + tag + "_", **common))
            print(f"  > Wrote {ini}")

    if args.make_plot:
        from .plotting import plot_ic_diagnostics
        figs = plot_ic_diagnostics(fam, imf, mbh, r_pc, m_enc, ms_radius=ms_radius,
                                   remnant_mass=remnant, use_eta_ryu=args.eta_ryu,
                                   n_rg=args.nrg, mbreak=args.mBreak)
        for name, fig in figs.items():
            fig.savefig(f"ic_{name}.png", bbox_inches="tight")
        print("  > Saved plots: " + ", ".join(f"ic_{n}.png" for n in figs))


if __name__ == "__main__":
    main()
