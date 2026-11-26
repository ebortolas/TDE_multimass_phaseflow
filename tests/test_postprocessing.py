"""Tests for reading and analysing Phaseflow outputs, on small synthetic runs."""

import numpy as np
import pytest

import phaseflow_multimass as pm
from phaseflow_multimass.analysis import get_event_rate, log_slope, peak_radius
from phaseflow_multimass.outputs import family_index, snapshot_filename

SNAP_COLS = ["r", "M(r)", "E=Phi(r)", "rho(r)", "f(E)", "M(E)", "h(E)", "Trad(E)", "rcirc(E)",
             "Lcirc(E)", "VelDispersion", "VelDispProj", "SurfaceDensity", "DeltaE^2",
             "MassFlux", "EnergyFlux", "D_RR/R(0)", "Aux"]


def _header(mstars, exps):
    fams = " ".join(f"density=encmass_{i}.ic Mstar={m} captureRadius=1e-6 "
                    f"captureRadiusScalingExp={e} captureMassFraction=0.3"
                    for i, (m, e) in enumerate(zip(mstars, exps)))
    return f"#phaseflow {fams} Mbh=1000 coulombLog=7.5\n"


def make_run(path, naming, mstars=(0.5, 10.0), exps=(0.333, 1.0), times=("0", "10.5", "21")):
    """Write a fake Phaseflow run. ``naming`` is "num", "letter" or "single"."""
    n = len(mstars)
    base = str(path / "output_test_")
    t = np.linspace(0, 21, 50)
    cols = (["Time", "Phi_star(0)", "Etotal", "Ekin", "Esource", "Esink", "Mbh"]
            + ([f"Mass{i}" for i in range(n)] + [f"Msource{i}" for i in range(n)]
               + [f"Msink{i}" for i in range(n)] if n > 1 else ["Mass", "Msource", "Msink"]))
    data = np.zeros((len(t), len(cols)))
    data[:, 0] = t
    for i, m in enumerate(mstars):
        data[:, 7 + i] = 1e4 * (i + 1)                # family mass
        data[:, 7 + 2 * n + i] = -m * (i + 1) * t     # Msink: (i+1) events per time unit
    with open(base + ".log", "w") as f:
        f.write(_header(mstars, exps))
        f.write("#" + "\t".join(cols) + "\n")
        np.savetxt(f, data)
    r = np.logspace(-4, 1, 40)
    fams = {"num": [str(i) for i in range(n)], "letter": "abcdefgh"[:n], "single": [""]}[naming]
    for ts in times:
        for i, fam in enumerate(fams):
            snap = np.ones((len(r), len(SNAP_COLS)))
            snap[:, 0] = r
            snap[:, 3] = (i + 1) * r ** -1.5           # rho
            snap[:, 1] = (i + 1) * r ** 1.5            # M(r)
            snap[:, 6] = np.logspace(-3, 3, len(r))    # h(E), log-spaced
            snap[:, 4] = np.exp(-np.log(r / 1e-2) ** 2)  # f(E) peaked at r = 0.01
            with open(snapshot_filename(base, ts, fam), "w") as f:
                f.write(_header(mstars, exps))
                f.write("#" + "\t".join(SNAP_COLS) + "\n")
                f.write("#0        Mbh = 1000.0\t-INFINITY\n")
                np.savetxt(f, snap)
    return base


@pytest.mark.parametrize("naming", ["num", "letter"])
def test_find_and_read(tmp_path, naming):
    make_run(tmp_path, naming)
    run = pm.find_snapshots(str(tmp_path / "output_te*"))
    assert list(run.time_list) == ["0", "10.5", "21"]
    assert list(run.family_list) == (["0", "1"] if naming == "num" else ["a", "b"])
    basename, logname, times, fams = run                 # tuple unpacking still works
    df, mbh, params = pm.read_family_snapshot(basename, times[1], fams[1],
                                              return_mbh=True, return_params=True)
    assert mbh == 1000.0 and params.mstar == 10.0 and params.capture_exponent == 1.0
    rho, r = pm.tot_density(basename, times[0], fams)
    np.testing.assert_allclose(rho, 3 * r ** -1.5)
    assert log_slope(r, rho, 1e-3, 1e-1) == pytest.approx(-1.5)


@pytest.mark.filterwarnings("ignore:no families file")
def test_single_family(tmp_path):
    make_run(tmp_path, "single", mstars=(1.0,), exps=(0.333,))
    run = pm.find_snapshots(str(tmp_path / "output_te*"))
    assert list(run.family_list) == [""]
    t, ev = pm.get_total_event_rate(run.logname, run.family_list)
    np.testing.assert_allclose(ev, t)


@pytest.mark.filterwarnings("ignore:no families file")
def test_event_rates(tmp_path):
    make_run(tmp_path, "num")
    run = pm.find_snapshots(str(tmp_path / "output_te*"))
    dflog, lp = pm.read_log_file(run.logname)
    t = np.asarray(dflog["Time"])
    # family 0 is a MS family (1 event per unit time), family 1 a BH family (2 per unit time)
    np.testing.assert_allclose(get_event_rate("0", None, dflog, lp)[1], t)
    np.testing.assert_allclose(get_event_rate("1", None, dflog, lp)[1], 0)
    np.testing.assert_allclose(get_event_rate("1", None, dflog, lp, tde=False, capture=True)[1], 2 * t)
    assert not get_event_rate("1", None, dflog, lp, tde=False, capture=True, capture_bh=False)[1].any()
    # the MS-lifetime correction freezes the counts once the turn-off mass drops below 0.5 Msun
    t2m = lambda tc: np.where(tc < 10.0, 1.0, 0.4)
    ev = get_event_rate("0", None, dflog, lp, masstimecorrection=True, t_to_m=t2m)[1]
    assert ev.max() == pytest.approx(t[t >= 10][0])
    # total and differential rates
    tt, tot = pm.get_total_event_rate(run.logname, run.family_list, tde=True, capture=True)
    np.testing.assert_allclose(tot, 3 * t)
    tg, rate = pm.get_noncumul_rate(tt, tot, normalize=1.0)
    np.testing.assert_allclose(rate, 3.0)
    assert pm.compute_avg_event_rate(tt, tot, 2, 15) == pytest.approx(3.0)
    # nskip thins the log once
    tt2, _ = pm.get_total_event_rate(run.logname, run.family_list, nskip=5)
    assert len(tt2) == 10


def test_families_file_for_early_correction(tmp_path):
    make_run(tmp_path, "num")
    run = pm.find_snapshots(str(tmp_path / "output_te*"))
    dflog, lp = pm.read_log_file(run.logname)
    fname = tmp_path / "phaseflow_standard_families.dat"
    fname.write_text("# test\ni m_lo m_hi m_ini Mstar kind number mass_frac r_capt_pc capt_exp "
                     "capt_frac\n0 0.1 1 0.5 0.5 MS 0.9 0.5 1e-6 0.333 0.3\n"
                     "1 20 50 30 10 BH 0.1 0.5 1e-6 1 1\n")
    fam = pm.read_mass_families(fname)
    assert list(fam["kind"]) == ["MS", "BH"] and list(fam["m_lo"]) == [0.1, 20]
    t2m = lambda tc: np.where(tc < 10.0, 50.0, 1.0)     # progenitors alive until t = 10
    kw = dict(masstimecorrection=True, t_to_m=t2m)
    ev_arr = get_event_rate("1", None, dflog, lp, earlymasstimecorrection=[0.5, 30.0], **kw)[1]
    ev_file = get_event_rate("1", None, dflog, lp, earlymasstimecorrection=str(fname), **kw)[1]
    np.testing.assert_allclose(ev_file, ev_arr)
    assert ev_file.max() > 0


def test_classification_with_families_file(tmp_path):
    # new-style run: a tidally disrupted WD family has the same exponent (1/3) as MS stars
    make_run(tmp_path, "num", mstars=(0.5, 0.6, 10.0), exps=(0.333, 0.333, 1.0))
    run = pm.find_snapshots(str(tmp_path / "output_te*"))
    t = np.asarray(pm.read_log_file(run.logname)[0]["Time"])
    rows = ["0 0.1 1 0.5 0.5 MS 0.8 0.4 1e-6 0.333 0.3",
            "1 1 8.7 3 0.6 WD 0.1 0.3 1e-8 0.333 0.3",
            "2 20 100 40 10 BH 0.01 0.3 1e-9 1 1"]
    (tmp_path / "phaseflow_standard_families.dat").write_text(
        "# test\n# fileOut = output_test_\ni m_lo m_hi m_ini Mstar kind number mass_frac "
        "r_capt_pc capt_exp capt_frac\n" + "\n".join(rows) + "\n")
    assert pm.outputs.find_families_file(run.logname).endswith("phaseflow_standard_families.dat")
    # found automatically: only family 0 counts as TDEs (1 per unit time)
    _, tde = pm.get_total_event_rate(run.logname, run.family_list)
    np.testing.assert_allclose(tde, t)
    # the WD is a light compact object (2 per unit time), the BH 3 per unit time
    _, wd = pm.get_total_event_rate(run.logname, run.family_list, tde=False, capture=True,
                                    capture_bd=True, capture_bh=False)
    np.testing.assert_allclose(wd, 2 * t)
    _, bh = pm.get_total_event_rate(run.logname, run.family_list, tde=False, capture=True)
    np.testing.assert_allclose(bh, 3 * t)
    # without the file, the exponent rule would count the WD as a TDE family
    _, old = pm.get_total_event_rate(run.logname, run.family_list, families=None)
    np.testing.assert_allclose(old, 3 * t)          # MS + WD counted as TDEs
    # earlymasstimecorrection=True takes m_ini from the families file
    t2m = lambda tc: np.where(tc < 10.0, 50.0, 0.4)
    ev = pm.get_event_rate("2", run.logname, masstimecorrection=True, t_to_m=t2m,
                           earlymasstimecorrection=True)[1]
    assert ev.max() > 0


def test_flux_and_peak(tmp_path):
    make_run(tmp_path, "num")
    run = pm.find_snapshots(str(tmp_path / "output_te*"))
    r = np.asarray(pm.read_family_snapshot(run.basename, "0", "0")["r"])
    df = pm.read_family_snapshot(run.basename, "0", "0")
    flux, fluxint, fluxtot = pm.get_flux(run.basename, "0", run.family_list, [0.5, 10.0])
    np.testing.assert_allclose(flux, np.asarray(df["f(E)"]) * (1 / 0.5 + 1 / 10.0))
    h = np.asarray(df["h(E)"])
    np.testing.assert_allclose(fluxint, flux * h * np.log(h[1] / h[0]))
    np.testing.assert_allclose(fluxtot, np.cumsum(fluxint))
    # peak_radius refines the maximum of a function sampled on a coarse grid
    assert peak_radius(r, np.exp(-np.log(r / 3e-3) ** 2)) == pytest.approx(3e-3, rel=0.01)


def test_family_index():
    assert family_index("c") == 2 and family_index("12") == 12 and family_index("") == 0
