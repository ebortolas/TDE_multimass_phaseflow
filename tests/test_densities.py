"""Local density models (phaseflow_multimass.densities) against agama and without agama."""
import sys

import numpy as np
import pytest
from scipy import integrate

from phaseflow_multimass import make_initial_conditions, make_mass_profile
from phaseflow_multimass.densities import CompositeDensity, Sersic, local_density
from phaseflow_multimass.profiles import (MW_BULGE, MW_NSC, agama_density_function,
                                          analytic_density, enclosed_mass, milky_way_density)


@pytest.fixture
def no_agama(monkeypatch):
    """Make ``import agama`` fail, as on a machine without agama."""
    monkeypatch.setitem(sys.modules, "agama", None)


CASES = [("Dehnen", dict(gamma=1.5, scaleRadius=10)),
         ("Dehnen", dict(gamma=0, rscale=2)),
         ("Plummer", dict(scaleRadius=3)),
         ("Spheroid", dict(gamma=1, beta=4, alpha=1, scaleRadius=2)),
         ("Spheroid", dict(gamma=0.5, beta=3, alpha=2, scaleRadius=2,
                           outerCutoffRadius=50, cutoffStrength=1.5)),
         ("Sersic", dict(scaleRadius=6, sersicIndex=2)),
         ("Sersic", dict(scaleRadius=1040, sersicIndex=1.3))]


@pytest.mark.parametrize("name,params", CASES)
def test_local_matches_agama(name, params):
    agama = pytest.importorskip("agama")
    mass = 1e6
    loc = local_density(name, mass, **params)
    ref = agama.Density(type=name, mass=mass, **params)
    re = params.get("scaleRadius", params.get("rscale"))
    r = re * np.logspace(-2, 0.7, 40)      # where Agama's Sersic interpolation is accurate
    pts = np.c_[r, 0 * r, 0 * r]
    # Agama interpolates the deprojected Sersic profile on 32 points (errors up to ~2e-3);
    # the local profile is checked against the Abel integral below
    tol_rho, tol_m = (3e-3, 5e-4) if name == "Sersic" else (1e-10, 1e-5)
    np.testing.assert_allclose(loc.density(pts), ref.density(pts), rtol=tol_rho)
    np.testing.assert_allclose(loc.enclosedMass(r), ref.enclosedMass(r), rtol=tol_m)
    assert loc.totalMass() == pytest.approx(mass, rel=1e-12)


@pytest.mark.parametrize("n", [0.7, 1.3, 2, 5])
def test_sersic_is_abel_deprojection(n):
    # rho(r) = -1/pi ∫_r^inf dΣ/dR / sqrt(R² - r²) dR, with R = r cosh u
    s = Sersic(1.0, scaleRadius=2.0, sersicIndex=n)
    for r in (1e-6, 1e-2, 0.5, 2.0, 10.0):
        def dsigma(R):
            return -s.sigma0 * s.b / (n * s.re) * (R / s.re) ** (1 / n - 1) * np.exp(-s.b * (R / s.re) ** (1 / n))
        ref = -integrate.quad(lambda u: dsigma(r * np.cosh(u)), 0, 60, limit=500, epsrel=1e-12)[0] / np.pi
        assert s.rho(r) == pytest.approx(ref, rel=1e-6)
    # half of the projected mass inside Re, total 3D mass = 1
    assert s.enclosedMass(1e5)[0] == pytest.approx(1.0, rel=1e-6)


def test_local_parameter_checks():
    with pytest.raises(ValueError, match="Unknown parameter"):
        local_density("Dehnen", 1.0, gama=1.5)
    with pytest.raises(ValueError, match="gamma"):
        local_density("Dehnen", 1.0, gamma=2.5)
    with pytest.raises(ValueError, match="spherical"):
        local_density("Dehnen", 1.0, axisRatioZ=0.5)
    with pytest.raises(ValueError, match="infinite mass"):
        local_density("Spheroid", 1.0, beta=3)
    with pytest.raises(NotImplementedError):
        local_density("King", 1.0, W0=7)
    assert local_density("dehnen", 1.0, GAMMA="1.5", rscale="2").gamma == 1.5   # agama-like


def test_milky_way_local_vs_agama():
    pytest.importorskip("agama")
    r = np.logspace(np.log10(4 * 4e6 * 4.78e-14), 4, 120)
    for n in (2, 5):
        ma = enclosed_mass(agama_density_function(milky_way_density(n, backend="agama")), r)
        ml = enclosed_mass(agama_density_function(milky_way_density(n, backend="local")), r)
        np.testing.assert_allclose(ml, ma, rtol=1e-3)


def test_without_agama(no_agama, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert isinstance(milky_way_density(), CompositeDensity)
    with pytest.raises(ImportError):
        milky_way_density(backend="agama")
    assert analytic_density("Plummer", 1.0, {"scaleRadius": "2"}).totalMass() == 1.0
    with pytest.raises(ImportError):                       # King needs agama
        analytic_density("King", 1.0, {"W0": "7"})
    # the CLIs work: Milky Way table, analytic profile checked locally, typo rejected
    make_mass_profile.main(["-o", "prof.ic", "--npoints", "50", "milky-way"])
    assert np.loadtxt("prof.ic").shape == (50, 2)
    make_initial_conditions.main(["--density", "Dehnen", "--density-params", "gamma=1", "scaleRadius=2",
                 "--total-mass", "1e6", "--nbins", "10"])
    with pytest.raises(SystemExit):
        make_initial_conditions.main(["--density", "Dehnen", "--density-params", "gama=1",
                     "--total-mass", "1", "--no-output"])
    make_initial_conditions.main(["--density", "King", "--density-params", "W0=7", "--total-mass", "1e6",
                 "--nbins", "10", "-i", "king"])           # written unchecked, with a warning
    assert "density=King" in (tmp_path / "king_standard.ini").read_text()
