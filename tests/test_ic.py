"""Tests for the initial-condition side of the package."""

import numpy as np
import pytest
from scipy import integrate

from phaseflow_multimass import make_initial_conditions, make_mass_profile
from phaseflow_multimass.imf import BrokenPowerLawIMF
from phaseflow_multimass.populations import (COMPACT_REMNANT, MAIN_SEQUENCE, WHITE_DWARF,
                                             assign_capture_radii, complete_mass_edges,
                                             generate_families, required_mass_edges)
from phaseflow_multimass.outputs import read_mass_families
from phaseflow_multimass.stellar_evolution import (RemnantMassTable, remnant_mass_madau,
                                                   turnoff_mass, ms_lifetime_gyr, wd_mass)
from phaseflow_multimass.units import T0_GYR, gravitational_radius_pc


# --- reference implementation of the original IMF (tdefuncs.py) --------------
def _orig_normalization(alpha, mch):
    norm = lambda a, lo, hi: (hi ** (1. - a) - lo ** (1. - a)) / (1. - a)
    n = 0.
    for i in range(len(alpha))[::-1]:
        n += norm(alpha[i], mch[i], mch[i + 1])
        if i > 0:
            n *= mch[i] ** (alpha[i] - alpha[i - 1])
    return 1. / n


def _orig_mass_function(m, alpha, mch):
    for i in range(len(alpha)):
        if mch[i] <= m < mch[i + 1]:
            r = m ** -alpha[i]
            for j in range(i):
                r *= mch[j + 1] ** (alpha[j + 1] - alpha[j])
            return r * _orig_normalization(alpha, mch)
    return 0.0


@pytest.mark.parametrize("slopes,limits", [([1.3, 2.3], [0.07, 0.5, 150.]),
                                           ([1.3, 1.7], [0.07, 1.0, 100.]),
                                           ([0.3, 1.3, 2.3], [0.01, 0.08, 0.5, 150.]),
                                           ([1.5, 2.5], [0.1, 1.0, 10.])])
def test_imf_matches_original(slopes, limits):
    imf = BrokenPowerLawIMF(slopes, limits)
    m = np.logspace(np.log10(limits[0]), np.log10(limits[-1]) - 1e-9, 57)
    ref = np.array([_orig_mass_function(x, slopes, limits) for x in m])
    np.testing.assert_allclose(imf(m), ref, rtol=1e-12)
    assert imf.number_between(imf.mmin, imf.mmax) == pytest.approx(1.0, rel=1e-12)
    a, b = 0.3, 7.0
    quad = integrate.quad(lambda x: _orig_mass_function(x, slopes, limits), a, b,
                          epsrel=1e-12, epsabs=0, limit=200, points=limits[1:-1])[0]
    assert imf.number_between(a, b) == pytest.approx(quad, rel=1e-9)
    quad_m = integrate.quad(lambda x: x * _orig_mass_function(x, slopes, limits), a, b,
                            epsrel=1e-12, epsabs=0, limit=200, points=limits[1:-1])[0]
    assert imf.mass_between(a, b) == pytest.approx(quad_m, rel=1e-9)


def test_imf_slope_one():
    # the original normalisation divided by zero for a slope of exactly 1
    imf = BrokenPowerLawIMF([1.0, 2.0], [0.1, 1.0, 10.])
    assert imf.number_between(0.1, 10.) == pytest.approx(1.0)
    quad = integrate.quad(imf, 0.2, 5.0, points=[1.0])[0]
    assert imf.number_between(0.2, 5.0) == pytest.approx(quad, rel=1e-9)


def test_imf_outside_range_is_zero():
    imf = BrokenPowerLawIMF.kroupa()
    assert imf(0.01) == 0 and imf(200.) == 0 and imf(imf.mmax) > 0


def test_stellar_evolution_values():
    assert wd_mass(1.0) == pytest.approx(0.0873 + 0.476)
    assert wd_mass(0.5) == 0.5
    assert np.isnan(wd_mass(10.0))
    assert turnoff_mass(ms_lifetime_gyr(1.7)) == pytest.approx(1.7)
    assert turnoff_mass(ms_lifetime_gyr(1.7, "powerlaw"), "powerlaw") == pytest.approx(1.7)


def test_lifetime_prescriptions():
    m = np.array([0.6, 0.8, 1.0, 2.0, 5.0, 20.0, 100.0, 150.0])
    np.testing.assert_allclose(turnoff_mass(ms_lifetime_gyr(m)), m, rtol=1e-10)
    # power law of Bortolas (2022)
    np.testing.assert_allclose(ms_lifetime_gyr(m, "powerlaw"), 10 * m ** -2.5)
    # fit: ~10 Gyr at 1 Msun, Raiteri et al. (1996) at low mass, ~3 Myr floor for massive stars
    t = ms_lifetime_gyr(m)
    assert t[2] == pytest.approx(9.85, rel=0.01)
    assert 2.8e-3 < t[-1] < 3.2e-3 and np.all(np.diff(t) < 0)
    assert turnoff_mass(1.0) == pytest.approx(2.11, rel=0.01)
    assert np.isinf(turnoff_mass(0.0)) and np.isinf(turnoff_mass(2e-3))
    assert np.isinf(turnoff_mass(0.0, "powerlaw"))
    with pytest.raises(ValueError):
        ms_lifetime_gyr(1.0, "raiteri")
    assert remnant_mass_madau(10.) == 1.4
    rem = RemnantMassTable("delayed")
    assert 1.0 < rem(10.0) < 2.5 and rem(40.0) > 5.0


def test_time_unit():
    assert T0_GYR == pytest.approx(14.0 / 938.356904, rel=1e-6)


def test_families_classification_and_retention():
    imf = BrokenPowerLawIMF.kroupa()
    fam = generate_families(imf, 100, mbreak=1.25)
    assert np.all(fam.kind[fam.m_initial <= 1.25] == MAIN_SEQUENCE)
    assert np.all(fam.kind[(fam.m_initial > 1.25) & (fam.m_initial <= 8.7)] == WHITE_DWARF)
    assert np.all(fam.kind[fam.m_initial > 8.7] == COMPACT_REMNANT)
    assert np.sum(fam.number) == pytest.approx(1.0)
    assert fam.mass_fractions().sum() == pytest.approx(1.0)

    fam2 = generate_families(imf, 100, mbreak=1.25, f_bh=0.0, f_low_mass_remnant=0.5)
    heavy = (fam2.kind == COMPACT_REMNANT) & (fam2.mass >= 10)
    light = (fam2.kind == COMPACT_REMNANT) & (fam2.mass < 10)
    assert np.all(fam2.number[heavy] == 0)
    np.testing.assert_allclose(fam2.number[light], 0.5 * fam.number[light])


def test_capture_radii():
    fam = generate_families(BrokenPowerLawIMF.kroupa(), 50, mbreak=1.0)
    mbh = 4e6
    fam = assign_capture_radii(fam, mbh, n_rg=4.0)
    rdir = 4.0 * gravitational_radius_pc(mbh)
    rem = fam.kind != MAIN_SEQUENCE
    # every WD/NS/BH is a direct capture for a 4e6 Msun BH
    np.testing.assert_allclose(fam.capture_radius_pc[rem], rdir)
    assert np.all(fam.capture_mass_fraction[rem] == 1.0)
    assert np.all(fam.capture_radius_exponent[rem] == 1.0)
    ms = ~rem
    assert np.all(fam.capture_radius_pc[ms] > rdir)
    np.testing.assert_allclose(fam.capture_radius_exponent[ms], 1 / 3)


def test_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_mass_profile.main(["--npoints", "60", "plummer-cusp", "--mcluster", "1e6", "--mbh", "1e3"])
    make_initial_conditions.main(["--mbhMass", "1e3", "--nbins", "20", "--eta-ryu", "--top-heavy", "1.7",
                 "--single-mass"])
    ini = (tmp_path / "phaseflow_standard.ini").read_text()
    assert ini.count("density=encmass_") == 20
    assert "[PhaseFlow]" in ini and "fileOut=output_standard_" in ini
    assert (tmp_path / "phaseflow_singleM1.00R1.00.ini").exists()
    # the family profiles add up to the total profile
    r, mtot = np.loadtxt(tmp_path / "encmass_total.ic", unpack=True)
    msum = sum(np.loadtxt(tmp_path / f"encmass_{i}.ic")[:, 1] for i in range(20))
    np.testing.assert_allclose(msum, mtot, rtol=1e-10)
    # the command lines are saved as scripts that repeat them
    for name, cmd in (("phaseflow_cmdline_arguments_make_initial_conditions.sh", "phaseflow-multimass-ic --mbhMass 1e3"),
                      ("encmass_total_cmdline_arguments_make_mass_profile.sh",
                       "phaseflow-mass-profile --npoints 60 plummer-cusp")):
        lines = (tmp_path / name).read_text().splitlines()
        assert lines[0] == "#!/bin/sh" and lines[3] == "cd " + str(tmp_path)
        assert lines[4].startswith(cmd)


def test_cli_analytic_density(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_initial_conditions.main(["--mbhMass", "1e6", "--nbins", "15", "--density", "Dehnen",
                 "--density-params", "gamma=1.5", "scaleRadius=10", "--total-mass", "1e8",
                 "--single-mass"])
    ini = (tmp_path / "phaseflow_standard.ini").read_text()
    sections = ini.split("[PhaseFlow]")[0].split("\n\n")
    sections = [s for s in sections if s.strip()]
    assert len(sections) == 15
    for s in sections:
        assert "density=Dehnen\ngamma=1.5\nscaleRadius=10\nmass=" in s
    masses = [float(line.split("=")[1]) for line in ini.splitlines() if line.startswith("mass=")]
    assert sum(masses) == pytest.approx(1e8, rel=1e-12)
    assert not list(tmp_path.glob("encmass_*.ic"))
    single = (tmp_path / "phaseflow_singleM1.00R1.00.ini").read_text()
    assert "density=Dehnen" in single and "mass=1.00000000000000e+08" in single


@pytest.mark.parametrize("argv", [
    ["--density", "Dehnen", "--density-params", "gamma=1.5"],            # no total mass
    ["--density", "Dehnen", "--density-params", "mass=1", "--total-mass", "1"],
    ["--density", "Dehnen", "--density-params", "gamma", "--total-mass", "1"],
    ["--density", "missing_file.ic"],
])
def test_cli_density_errors(tmp_path, monkeypatch, argv):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        make_initial_conditions.main(argv + ["--no-output"])


def test_cli_density_rejected_by_agama(tmp_path, monkeypatch):
    pytest.importorskip("agama")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        make_initial_conditions.main(["--density", "Dehnen", "--density-params", "gama=1.5",
                     "--total-mass", "1", "--no-output"])


def test_cli_coulomb_log(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ["--mbhMass", "100", "--nbins", "10", "--density", "Dehnen",
            "--density-params", "gamma=1", "scaleRadius=2", "--total-mass", "1e6"]
    make_initial_conditions.main(args)
    default = (tmp_path / "phaseflow_standard.ini").read_text()
    lnl = float(default.split("coulombLog=")[1].split()[0])
    assert lnl == pytest.approx(np.log(0.4 * 100 / 0.5), abs=0.5)      # ln(0.4 Mbh/<m>)
    assert not (tmp_path / "phaseflow_singleM1.00R1.00.ini").exists()   # opt-in only
    make_initial_conditions.main(args + ["--coulomb-log", "12.5", "--single-mass"])
    for name in ["phaseflow_standard.ini", "phaseflow_singleM1.00R1.00.ini"]:
        assert "coulombLog=1.25000000000000e+01" in (tmp_path / name).read_text()


def test_required_mass_edges():
    assert required_mass_edges(1.0, 0.08, 100) == pytest.approx([1.0, 8.7])
    assert required_mass_edges(12.0, 0.08, 100) == pytest.approx([12.0])      # no WDs
    assert required_mass_edges(1.0, 0.08, 100, m_wd_max=8.0) == pytest.approx([1.0, 8.0])
    edges, added = complete_mass_edges([0.05, 1, 5, 20, 100], 1.0)
    assert added == pytest.approx([8.7])                                     # no NS/BH edge
    np.testing.assert_allclose(edges, [0.05, 1, 5, 8.7, 20, 100])
    assert complete_mass_edges(edges, 1.0)[1] == []                          # idempotent
    assert complete_mass_edges([0.05, 1, 5, 20, 100], 1.0, m_wd_max=7.5)[1] == pytest.approx([7.5])
    with pytest.raises(ValueError):
        complete_mass_edges([1, 0.5, 10], 1.0)


def test_families_with_custom_edges():
    imf = BrokenPowerLawIMF.kroupa(0.05, 100.)
    with pytest.raises(ValueError):                  # the 8.7 edge is missing
        generate_families(imf, 0, 1.0, edges=[0.05, 1, 5, 20, 100])
    edges, _ = complete_mass_edges([0.05, 1, 5, 20, 100], 1.0)
    fam = generate_families(imf, 0, 1.0, edges=edges)
    assert list(fam.kind) == ["MS", "WD", "WD", "NS/BH", "NS/BH"]
    assert np.sum(fam.number) == pytest.approx(1.0)
    np.testing.assert_allclose(fam.m_initial, np.sqrt(edges[:-1] * edges[1:]))
    # a different WD/NS transition
    fam2 = generate_families(imf, 0, 1.0, m_wd_max=7.5, edges=[0.05, 1, 5, 7.5, 20, 100])
    assert list(fam2.kind) == ["MS", "WD", "WD", "NS/BH", "NS/BH"]
    with pytest.raises(ValueError):
        generate_families(imf, 10, 1.0, m_wd_max=10.0)


def test_white_dwarf_capture_exponent():
    # WDs tidally disrupted around a light BH scale like MS stars (r_t ∝ M_bh^1/3);
    # around a massive BH they are swallowed whole (exponent 1)
    fam = generate_families(BrokenPowerLawIMF.kroupa(), 40, mbreak=1.0)
    wd = fam.kind == WHITE_DWARF
    light = assign_capture_radii(fam, 1e3)
    np.testing.assert_allclose(light.capture_radius_exponent[wd], 1 / 3)
    np.testing.assert_allclose(light.capture_mass_fraction[wd], 0.3)
    heavy = assign_capture_radii(fam, 1e8)
    np.testing.assert_allclose(heavy.capture_radius_exponent[wd], 1.0)
    np.testing.assert_allclose(heavy.capture_mass_fraction[wd], 1.0)


def test_cli_mass_edges(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_initial_conditions.main(["--mbhMass", "1e6", "--mBreak", "1", "--mass-edges", "0.05", "1", "5", "20", "100",
                 "--density", "Dehnen", "--density-params", "gamma=1.5", "scaleRadius=10",
                 "--total-mass", "1e8"])
    ini = (tmp_path / "phaseflow_standard.ini").read_text()
    fam = read_mass_families(tmp_path / "phaseflow_standard_families.dat")
    assert ini.count("density=Dehnen") == len(fam) == 5
    np.testing.assert_allclose(fam["m_lo"][1:], fam["m_hi"][:-1])
    assert 8.7 in list(fam["m_lo"]) and list(fam["kind"]) == ["MS", "WD", "WD", "NS", "BH"]
    assert fam["mass_frac"].sum() == pytest.approx(1.0, rel=1e-5)   # 6 significant digits in the file
    # the default log binning writes the families file too
    make_initial_conditions.main(["--mbhMass", "1e6", "--nbins", "12", "--density", "Dehnen", "--density-params",
                 "gamma=1.5", "scaleRadius=10", "--total-mass", "1e8", "-i", "log"])
    assert len(read_mass_families(tmp_path / "log_standard_families.dat")) == 12
    # WD/NS transition set on the command line
    make_initial_conditions.main(["--mbhMass", "1e6", "--mBreak", "1", "--m-wd-max", "8", "--mass-edges", "0.05", "1",
                 "20", "100", "--density", "Dehnen", "--density-params", "gamma=1.5",
                 "scaleRadius=10", "--total-mass", "1e8", "-i", "wd8"])
    fam = read_mass_families(tmp_path / "wd8_standard_families.dat")
    assert list(fam["m_hi"]) == [1, 8, 20, 100] and list(fam["kind"]) == ["MS", "WD", "NS", "BH"]
    with pytest.raises(SystemExit):
        make_initial_conditions.main(["--m-wd-max", "9.5", "--no-output"])


def test_milky_way_profile_matches_ic_tool(tmp_path, monkeypatch):
    # phaseflow-mass-profile milky-way reproduces the grid of phaseflow-multimass-ic --milky-way
    pytest.importorskip("agama")
    monkeypatch.chdir(tmp_path)
    make_initial_conditions.main(["--milky-way", "--nsc-sersic", "3", "--mBreak", "2", "--nbins", "20"])
    make_mass_profile.main(["-o", "prof.ic", "milky-way", "--nsc-sersic", "3"])
    np.testing.assert_allclose(np.loadtxt("prof.ic"), np.loadtxt("encmass_total.ic"), rtol=1e-12)


def test_cli_tde_accreted_fraction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_initial_conditions.main(["--density", "Dehnen", "--density-params", "gamma=1", "scaleRadius=2",
                 "--total-mass", "1e6", "--mbhMass", "100", "--mass-edges", "0.08", "1", "3",
                 "8.7", "20", "100", "--mBreak", "3", "--tde-accreted-fraction", "0.5",
                 "--single-mass"])
    fam = read_mass_families(tmp_path / "phaseflow_standard_families.dat")
    tde = fam.capt_exp < 0.5                           # MS and WD tidal disruptions
    assert tde.sum() == 3 and (fam.capt_frac[tde] == 0.5).all()
    assert (fam.capt_frac[~tde] == 1).all()            # direct captures
    assert "captureMassFraction=5.00000000000000e-01" in (tmp_path / "phaseflow_singleM1.00R1.00.ini").read_text()
    with pytest.raises(SystemExit):
        make_initial_conditions.main(["--tde-accreted-fraction", "1.5", "--no-output"])


def test_cli_age_or_mbreak(tmp_path, monkeypatch, capsys):
    from phaseflow_multimass.stellar_evolution import ms_lifetime_gyr
    monkeypatch.chdir(tmp_path)
    base = ["--mbhMass", "100", "--nbins", "12", "--density", "Dehnen",
            "--density-params", "gamma=1", "scaleRadius=2", "--total-mass", "1e6"]
    # --age equivalent to --mBreak (same lifetimes)
    age = ms_lifetime_gyr(3.0) * 1e3
    make_initial_conditions.main(base + ["--mBreak", "3", "-i", "mb"])
    make_initial_conditions.main(base + ["--age", repr(age), "-i", "age"])
    ini = lambda f: [l for l in (tmp_path / f).read_text().splitlines() if "fileOut" not in l]
    assert ini("mb_standard.ini") == ini("age_standard.ini")
    fam = read_mass_families(tmp_path / "age_standard_families.dat")
    header = (tmp_path / "age_standard_families.dat").read_text()
    assert "mBreak = 3 Msun (age %g Myr, lifetimes fit)" % age in header
    # mutually exclusive
    with pytest.raises(SystemExit):
        make_initial_conditions.main(base + ["--mBreak", "3", "--age", "100", "--no-output"])
    # default: mBreak = 1.25
    make_initial_conditions.main(base + ["-i", "default"])
    assert "mBreak = 1.25 Msun" in (tmp_path / "default_standard_families.dat").read_text()
    # younger than the most massive star: nothing has evolved
    make_initial_conditions.main(base + ["--age", "1", "-i", "young"])
    assert set(read_mass_families(tmp_path / "young_standard_families.dat").kind) == {"MS"}
    # power-law lifetimes: 10 Gyr m^-2.5 -> 1 Gyr gives 10^(1/2.5) Msun
    make_initial_conditions.main(base + ["--age", "1000", "--lifetimes", "powerlaw", "-i", "pl"])
    assert "mBreak = %g Msun" % 10 ** 0.4 in (tmp_path / "pl_standard_families.dat").read_text()
    with pytest.raises(SystemExit):
        make_initial_conditions.main(base + ["--age", "-5", "--no-output"])
