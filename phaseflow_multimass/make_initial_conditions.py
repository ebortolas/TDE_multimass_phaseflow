"""Command-line tool: write multi-mass initial conditions for Phaseflow.

Run ``phaseflow-multimass-ic --help`` (or ``python -m phaseflow_multimass.make_initial_conditions --help``).

What it does
------------
1. Builds the IMF (Kroupa, or a top-heavy variant) and splits it into
   ``--nbins`` logarithmic bins in initial mass, or into the bins given by
   ``--mass-edges`` (with edges added where the kind of object changes).
2. Evolves every bin to the age at which the turn-off mass is ``--mBreak``
   (or to the age ``--age`` in Myr, converted with ``--lifetimes``),
   turning stars into white dwarfs, neutron stars or black holes, and sets the
   tidal or direct-capture radius of each family around a BH of mass
   ``--mbhMass``.
3. Sets the initial density of every family (initially unsegregated: all
   families have the same profile shape) in one of two ways:

   * ``--density FILE`` (default ``encmass_total.ic``): a table of
     ``r [pc]  M(<r) [Msun]`` for the whole population. One scaled copy per
     family is written to ``encmass_<i>.ic``, and the ``.ini`` file contains
     ``density=encmass_<i>.ic``. ``--milky-way`` builds this table for a Milky
     Way bulge plus NSC.
   * ``--density NAME --density-params KEY=VALUE ... --total-mass M``: an
     analytic profile known to Agama/Phaseflow, e.g.
     ``--density Dehnen --density-params gamma=1.5 scaleRadius=10 --total-mass 1e8``.
     Each family section then contains ``density=Dehnen``, the parameters, and
     ``mass=`` (its share of M). No ``encmass`` files are written. The name
     and parameters are checked before writing, with agama if it is installed
     and otherwise with the local models of ``densities`` (Dehnen, Plummer,
     Spheroid, Sersic; other models are then written unchecked).
4. Writes ``<ini>_standard.ini`` for the multi-mass run and, if
   ``--single-mass`` is given, ``<ini>_singleM1.00R1.00.ini``: a run where
   every star has 1 Msun and 1 Rsun, for comparison. It also writes
   ``<ini>_standard_families.dat``, a table of the families (bin edges,
   masses, kinds, fractions) for the post-processing.

Run Phaseflow on the result with, for example::

    for ini in *.ini; do phaseflow.exe $ini; done
"""

import argparse
import os
import sys

import numpy as np

if __package__ in (None, ""):
    # run as a script (python phaseflow_multimass/make_initial_conditions.py): make the package importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "phaseflow_multimass"

from . import __citation__
from .cmdline import print_citation, write_command_file
from .imf import BrokenPowerLawIMF
from .inifile import PhaseflowSettings, density_spec, write_phaseflow_section, write_species
from .populations import (assign_capture_radii, complete_mass_edges, generate_families,
                          save_families)
from .profiles import (agama_density_function, analytic_density, enclosed_mass,
                       load_mass_profile, milky_way_density, parse_density_params,
                       save_mass_profile, split_mass_profile)
from .stellar_evolution import (BressanRadius, RemnantMassTable, ms_lifetime_gyr,
                                ms_radius_powerlaw, remnant_mass_madau, turnoff_mass)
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
    g.add_argument("--tde-accreted-fraction", dest="tde_accreted_fraction", type=float,
                   default=0.3, metavar="F",
                   help="fraction of the mass of a tidally disrupted star (MS or WD) accreted by "
                        "the BH (captureMassFraction; also in the single-mass run); direct "
                        "captures always accrete 1")

    g = p.add_argument_group("stellar population")
    g.add_argument("--nbins", type=int, default=100,
                   help="number of logarithmic mass bins (families) between --mMin and --mMax; "
                        "each bin takes the kind of object of its centre, so a transition "
                        "(--mBreak, --m-wd-max) is resolved to within one bin")
    g.add_argument("--mMin", type=float, default=0.07, help="minimum IMF mass [Msun]")
    g.add_argument("--mMax", type=float, default=150.0, help="maximum IMF mass [Msun]")
    g.add_argument("--mass-edges", dest="mass_edges", type=float, nargs="+", default=None,
                   metavar="M",
                   help="bin edges in initial mass [Msun], instead of --nbins log bins between "
                        "--mMin and --mMax (the first and last edge set the IMF range). An edge "
                        "is required wherever the kind of object changes: at --mBreak, and at "
                        "--m-wd-max (WD/NS) if --mBreak is below it; missing ones are added, "
                        "with a warning (edges are added only in this mode, never to the "
                        "--nbins log bins)")
    g.add_argument("--m-wd-max", dest="m_wd_max", type=float, default=8.7,
                   help="largest initial mass [Msun] that forms a white dwarf; heavier stars "
                        "become neutron stars or black holes (must be below 9)")
    age = g.add_mutually_exclusive_group()
    age.add_argument("--mBreak", type=float, default=None,
                     help="main-sequence turn-off mass [Msun]; sets the age of the population "
                          "(default 1.25 if neither --mBreak nor --age is given)")
    age.add_argument("--age", type=float, default=None, metavar="MYR",
                     help="age of the population [Myr], instead of --mBreak: the turn-off mass "
                          "is computed from it with the lifetimes of --lifetimes")
    g.add_argument("--lifetimes", choices=("fit", "powerlaw"), default="fit",
                   help="stellar lifetimes used to convert --age into a turn-off mass, and to "
                        "report the age of --mBreak: 'fit' (Raiteri+96 / PARSEC fit) or "
                        "'powerlaw' (10 Gyr m^-2.5, Bortolas 2022)")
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
                   help="fraction of black holes with remnant mass >= 10 Msun that stay in the "
                        "system (the rest are assumed lost, e.g. to natal kicks); scales the "
                        "number of objects of those families")
    g.add_argument("--low-mass-remn-fraction", dest="f_low_mass_remnant", type=float,
                   default=1.0,
                   help="same as --bh-fraction, for neutron stars and black holes with remnant "
                        "mass < 10 Msun (which receive larger kicks)")
    g.add_argument("--fixed-nob-mass", dest="reference_mbreak", type=float, default=None,
                   metavar="MBREAK_REF",
                   help="normalise the families to a reference population with turn-off mass "
                        "MBREAK_REF (same IMF and bins) instead of to the profile mass: the "
                        "profile mass then corresponds to the reference population, and an older "
                        "population (smaller --mBreak) has the same number of objects but less "
                        "mass, because of stellar mass loss. Used to compare ages in "
                        "Bortolas (2022). By default the families add up to the profile mass")

    g = p.add_argument_group(
        "density profile",
        "The initial density is given in one of two ways. (1) --density FILE: a file with "
        "columns r [pc] and M(<r) [Msun] for the whole population; each family gets a scaled "
        "copy, encmass_<i>.ic. (2) --density NAME: a density profile known to Agama/Phaseflow "
        "(Dehnen, Plummer, Sersic, Spheroid, Nuker, ...), with its parameters in "
        "--density-params and the total mass in --total-mass; each family section then "
        "contains density=NAME, the parameters, and its own mass.")
    g.add_argument("--density", "--mass-profile", dest="density", default="encmass_total.ic",
                   metavar="FILE_OR_NAME",
                   help="enclosed-mass file, or name of an analytic density profile")
    g.add_argument("--density-params", nargs="+", default=[], metavar="KEY=VALUE",
                   help="parameters of the analytic profile in code units, e.g. "
                        "gamma=1.5 scaleRadius=10; written as given into every family section")
    g.add_argument("--total-mass", type=float, default=None,
                   help="total stellar mass [Msun] of the analytic profile")
    g.add_argument("--milky-way", action="store_true",
                   help="ignore --density and build the Milky Way Sersic bulge + NSC profile of "
                        "Bortolas (2022); it is saved to encmass_total.ic. "
                        "Same as running 'phaseflow-mass-profile milky-way' first (identical "
                        "with the default --mbhMass, --nrg and --gridSizeDF)")
    g.add_argument("--nsc-sersic", "--compact-nsc", dest="nsc_sersic", type=float, default=None,
                   help="Sersic index of the Milky Way NSC (default 2)")
    g.add_argument("--density-backend", choices=("auto", "agama", "local"), default="auto",
                   help="how the density models are computed: with agama, with the local models "
                        "of phaseflow_multimass.densities (Dehnen, Plummer, Spheroid, Sersic; "
                        "enclosed masses agree with agama to <1e-3), or agama if installed")

    g = p.add_argument_group("Phaseflow run")
    g.add_argument("--tTotal", type=float, default=14.0, help="total integration time [Gyr]")
    g.add_argument("--tOutput", type=float, default=0.05, help="time between snapshots [Gyr]")
    g.add_argument("--eps-integration", dest="eps", type=float, default=1e-4,
                   help="Phaseflow accuracy parameter (sets how well energy is conserved)")
    g.add_argument("--gridSizeDF", type=int, default=400,
                   help="number of grid points of the distribution function in energy")
    g.add_argument("--coulomb-log", dest="coulomb_log", type=float, default=None,
                   metavar="LNLAMBDA",
                   help="Coulomb logarithm written to the .ini files (both runs). By default it "
                        "is ln(0.4 M_bh / <m>), appropriate inside the influence radius of a "
                        "dominant massive BH; for star clusters where the BH is not dominant "
                        "use e.g. ln(gamma N) with gamma ~ 0.02 for a multi-mass population")
    g.add_argument("--l0", type=float, default=1.0, help="code length unit [pc] (G = 1)")
    g.add_argument("--m0", type=float, default=1.0, help="code mass unit [Msun] (G = 1)")

    g = p.add_argument_group("output")
    g.add_argument("-i", dest="ini_file", default="phaseflow",
                   help="prefix of the .ini files")
    g.add_argument("-o", dest="out_file", default="output",
                   help="prefix of the Phaseflow output files")
    g.add_argument("--single-mass", action="store_true",
                   help="also write a single-mass comparison run (every star 1 Msun, 1 Rsun)")
    g.add_argument("--no-single-mass", action="store_true", help=argparse.SUPPRESS)  # old default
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


def _density_mode(parser, args, units):
    """Work out how the initial density is given.

    Returns ``(spec, agama_density)``. ``spec`` is None for an enclosed-mass
    file, or the ``density=...`` lines of an analytic profile.
    ``agama_density`` is the profile in code units (an ``agama.Density`` or a
    local density; None if it is a file or if the model needs agama, which is
    missing).
    """
    if args.milky_way or os.path.isfile(args.density):
        if args.density_params or args.total_mass is not None:
            parser.error("--density-params and --total-mass are only for an analytic --density "
                         f"profile, but {args.density!r} is a file"
                         + (" (or --milky-way is set)" if args.milky_way else ""))
        return None, None

    if any(c in args.density for c in "/\\") or args.density.endswith((".ic", ".txt", ".dat")):
        parser.error(f"density file {args.density!r} not found")
    if args.total_mass is None:
        parser.error(f"--density {args.density} is an analytic profile: give --total-mass")
    try:
        params = parse_density_params(args.density_params)
        spec = density_spec(args.density, params)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        dens = analytic_density(args.density, args.total_mass / units.mass_msun, params,
                                backend=args.density_backend)
        print("     . density profile checked with "
              + ("agama" if type(dens).__module__.startswith("agama") else "the local models"))
    except ImportError as exc:
        if args.density_backend == "agama":
            parser.error(f"--density-backend agama: {exc}")
        print(f"     . WARNING: {exc}; the density profile cannot be checked")
        dens = None
    except ValueError as exc:
        parser.error(str(exc))
    return spec, dens


DEFAULT_MBREAK = 1.25


def _check_tde_fraction(parser, args):
    if not 0.0 <= args.tde_accreted_fraction <= 1.0:
        parser.error("--tde-accreted-fraction must be between 0 and 1")


def _resolve_age(parser, args):
    """Set ``args.mBreak`` from ``--age`` (or the default), and ``args.age`` from ``--mBreak``.

    With ``--age`` younger than the lifetime of the most massive star
    (``--mMax``, or the last ``--mass-edges``) no star has evolved yet, and
    ``mBreak`` is set to that mass: all families are main-sequence stars.
    """
    if args.age is None:
        if args.mBreak is None:
            args.mBreak = DEFAULT_MBREAK
        if not args.mBreak > 0:
            parser.error("--mBreak must be positive")
        args.age = float(ms_lifetime_gyr(args.mBreak, prescription=args.lifetimes)) * 1e3
        return
    if not args.age > 0:
        parser.error("--age must be positive")
    m_top = args.mass_edges[-1] if args.mass_edges else args.mMax
    m_to = float(turnoff_mass(args.age * 1e-3, prescription=args.lifetimes))
    if m_to >= m_top:
        print("     . age %g Myr: no star has evolved yet (turn-off mass %s > %g Msun); "
              "mBreak set to %g Msun, all families are main-sequence stars"
              % (args.age, "inf" if not np.isfinite(m_to) else "%.4g" % m_to, m_top, m_top))
        m_to = float(m_top)
    args.mBreak = m_to


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    units = CodeUnits(args.l0, args.m0)
    _check_tde_fraction(parser, args)
    _resolve_age(parser, args)
    _print_header(args, units)
    spec, analytic = _density_mode(parser, args, units)

    # --- population ---------------------------------------------------------
    if not 0 < args.m_wd_max < 9.0:
        parser.error("--m-wd-max must be below 9 Msun (end of the WD initial-final mass relation)")
    ms_radius = BressanRadius(args.bressan_dir) if args.bressan_dir else ms_radius_powerlaw
    remnant = remnant_mass_madau if args.madau_mf else RemnantMassTable(args.remnant_table)
    edges, added_edges = None, []
    if args.mass_edges is not None:
        mbreaks = [args.mBreak] + ([args.reference_mbreak] if args.reference_mbreak else [])
        try:
            edges, added_edges = complete_mass_edges(args.mass_edges, mbreaks, args.m_wd_max)
        except ValueError as exc:
            parser.error(f"--mass-edges: {exc}")
        args.mMin, args.mMax = float(edges[0]), float(edges[-1])
        print("     . mass bins from --mass-edges (--nbins ignored); IMF range [%g, %g]"
              % (args.mMin, args.mMax))
        if added_edges:
            print("     . WARNING: --mass-edges lacked edges where the kind of object changes "
                  "(MS/remnant at mBreak, WD/NS at --m-wd-max); added: "
                  + ", ".join("%.6g" % m for m in added_edges))
        print("     . mass edges: " + " ".join("%.6g" % m for m in edges))

    if args.top_heavy is not None:
        imf = BrokenPowerLawIMF.top_heavy(args.top_heavy, args.top_heavy_mass_change,
                                          args.mMin, args.mMax)
    else:
        imf = BrokenPowerLawIMF.kroupa(args.mMin, args.mMax)
    print(f"     . IMF: {imf}")

    def make(mbreak):
        return generate_families(imf, args.nbins, mbreak, ms_radius=ms_radius,
                                 remnant_mass=remnant, f_bh=args.f_bh,
                                 f_low_mass_remnant=args.f_low_mass_remnant,
                                 m_wd_max=args.m_wd_max, edges=edges,
                                 tde_mass_fraction=args.tde_accreted_fraction)

    mbh = args.mbhMass
    fam = assign_capture_radii(make(args.mBreak), mbh, n_rg=args.nrg, use_eta_ryu=args.eta_ryu)
    reference = make(args.reference_mbreak) if args.reference_mbreak else None
    fractions = fam.mass_fractions(reference)
    if reference is not None:
        print("     . mass adjusted to %.2f%% of the profile mass" % (100 * fractions.sum()))
    coulomb_log = fam.coulomb_logarithm(mbh)
    coulomb_log_single = float(np.log(0.4 * mbh / 1.0))     # single-mass run, m = 1 Msun
    if args.coulomb_log is not None:
        print("     . coulomb logarithm set by --coulomb-log (default would be %f)" % coulomb_log)
        coulomb_log = coulomb_log_single = args.coulomb_log
    print("     . mean mass = %f Msun" % fam.mean_mass)
    print("     . coulomb logarithm = %f" % coulomb_log)
    _print_families(fam, fractions)

    # --- total mass profile (pc, Msun), used for the files and the plots ------
    r_pc = m_enc = None
    if args.milky_way:
        try:
            mw = milky_way_density(args.nsc_sersic, backend=args.density_backend)
        except ImportError as exc:
            parser.error(f"--density-backend agama: {exc}")
        dens = agama_density_function(mw)
        r_pc = np.logspace(np.log10(fam.capture_radius_pc.min()), 4.0, args.gridSizeDF)
        m_enc = enclosed_mass(dens, r_pc)
    elif spec is None:
        r_pc, m_enc = load_mass_profile(args.density)
    elif analytic is not None:
        r_pc = np.logspace(np.log10(fam.capture_radius_pc.min()), 4.0, args.gridSizeDF)
        m_enc = analytic.enclosedMass(r_pc / units.length_pc) * units.mass_msun
        print("     . analytic profile: total mass %.4e Msun, M(<10 kpc) = %.4e Msun"
              % (analytic.totalMass() * units.mass_msun, m_enc[-1]))

    # --- write files ------------------------------------------------------------
    if not args.no_output:
        if spec is None:
            # one scaled enclosed-mass file per family
            r_code, m_code = r_pc / units.length_pc, m_enc / units.mass_msun
            total_file = args.density
            if args.milky_way:
                total_file = "encmass_total.ic"
                save_mass_profile(total_file, r_code, m_code,
                                  header="Milky Way bulge + NSC (n_NSC = %s)" % args.nsc_sersic)
            density_files = split_mass_profile(r_code, m_code, fractions)
            family_density = dict(density_files=density_files)
            single_density = dict(density_files=[total_file])
            what = f"{len(density_files)} density files"
        else:
            # analytic profile: same shape for all families, each with its own mass
            m_tot = args.total_mass / units.mass_msun
            family_density = dict(density_spec=spec, masses=fractions * m_tot)
            single_density = dict(density_spec=spec, masses=[m_tot])
            what = f"analytic density {args.density}"

        common = dict(eps=args.eps, grid_size_df=args.gridSizeDF,
                      time_total=float(units.gyr_to_code(args.tTotal)),
                      time_out=float(units.gyr_to_code(args.tOutput)))

        tag = "_standard"
        ini = args.ini_file + tag + ".ini"
        write_species(ini, mstar=fam.mass / units.mass_msun,
                      capture_radius=fam.capture_radius_pc / units.length_pc,
                      capture_exponent=fam.capture_radius_exponent,
                      capture_mass_fraction=fam.capture_mass_fraction,
                      **family_density)
        write_phaseflow_section(ini, PhaseflowSettings(
            mbh=mbh / units.mass_msun, coulomb_log=coulomb_log,
            file_out=args.out_file + tag + "_", **common))
        print(f"  > Wrote {ini} ({what})")

        fam_file = args.ini_file + tag + "_families.dat"
        save_families(fam_file, fam, fractions, header_lines=[
            "mass families of " + ini + " (one row per .ini section, same order)",
            "fileOut = " + args.out_file + tag + "_",
            "please cite " + __citation__,
            "written by phaseflow-multimass-ic: " + " ".join(sys.argv[1:] if argv is None
                                                               else argv),
            "IMF: %s" % imf,
            "mBreak = %g Msun (age %g Myr, lifetimes %s); m_wd_max = %g Msun; mbh = %g Msun; "
            "bins: %s" % (
                args.mBreak, args.age, args.lifetimes, args.m_wd_max, mbh,
                "--mass-edges" if edges is not None else "%d log bins" % args.nbins),
            "edges added because the kind of object changes there: %s" % (
                " ".join("%.6g" % m for m in added_edges) or "none"),
            "m_lo, m_hi, m_ini (= sqrt(m_lo m_hi)) are initial masses; Mstar is the evolved "
            "mass [Msun]; r_capt_pc in pc",
        ])
        print(f"  > Wrote {fam_file}")

        cmd_file = write_command_file(args.ini_file + "_cmdline_arguments_make_initial_conditions.sh",
                                      "phaseflow-multimass-ic", __file__, argv)
        print(f"  > Wrote {cmd_file}")

        if args.single_mass:
            # single-mass comparison run: m = 1 Msun, R = R_MS(1 Msun), eta = 1
            m1 = 1.0
            rt1 = tidal_radius_pc(m1, ms_radius(np.array([m1]))[0], mbh)
            tag = "_singleM%.2fR%.2f" % (m1, 1.0)
            ini = args.ini_file + tag + ".ini"
            write_species(ini, mstar=[m1 / units.mass_msun],
                          capture_radius=[rt1 / units.length_pc], capture_exponent=[1.0 / 3.0],
                          capture_mass_fraction=[args.tde_accreted_fraction], **single_density)
            write_phaseflow_section(ini, PhaseflowSettings(
                mbh=mbh / units.mass_msun, coulomb_log=coulomb_log_single,
                file_out=args.out_file + tag + "_", **common))
            print(f"  > Wrote {ini}")

    if args.make_plot:
        if r_pc is None:
            print("  > No mass profile to plot (model not available without agama); "
                  "skipping the mass_profile plot")
            r_pc = m_enc = np.array([])
        from .plotting import plot_ic_diagnostics
        figs = plot_ic_diagnostics(fam, imf, mbh, r_pc, m_enc, ms_radius=ms_radius,
                                   remnant_mass=remnant, use_eta_ryu=args.eta_ryu,
                                   n_rg=args.nrg, mbreak=args.mBreak, m_wd_max=args.m_wd_max)
        for name, fig in figs.items():
            fig.savefig(f"ic_{name}.png", bbox_inches="tight")
        print("  > Saved plots: " + ", ".join(f"ic_{n}.png" for n in figs))
    print_citation()


if __name__ == "__main__":
    main()
