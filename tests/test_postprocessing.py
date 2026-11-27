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


def test_early_correction_reference_and_retention(tmp_path):
    # mBreak = 1: the WD family (m_ini = 1.5) must not be the reference, the MS one (0.5) is;
    # half of the BHs were ejected (retained = 0.5), but all their progenitors were stars
    make_run(tmp_path, "num", mstars=(0.5, 0.6, 10.0), exps=(0.333, 0.333, 1.0))
    run = pm.find_snapshots(str(tmp_path / "output_te*"))
    t = np.asarray(pm.read_log_file(run.logname)[0]["Time"])
    rows = ["0 0.1 1 0.5 0.5 MS 0.8 0.4 1e-6 0.333 0.3 1",
            "1 1 2 1.5 0.6 WD 0.1 0.3 1e-8 0.333 0.3 1",
            "2 20 100 40 10 BH 0.01 0.3 1e-9 1 1 0.5"]
    (tmp_path / "phaseflow_standard_families.dat").write_text(
        "# test\n# fileOut = output_test_\ni m_lo m_hi m_ini Mstar kind number mass_frac "
        "r_capt_pc capt_exp capt_frac retained\n" + "\n".join(rows) + "\n")
    t2m = lambda tc: np.where(tc < 10.0, 50.0, 0.4)
    ev = pm.get_event_rate("2", run.logname, t_to_m=t2m, earlymasstimecorrection=True)[1]
    # reference: 1 TDE per unit time from 1e4/0.5 stars; BH progenitors: 3e4/10/0.5 = 6000
    early = t < 10
    np.testing.assert_allclose(ev[early], t[early] * 6000 / 2e4)
    assert np.all(ev[~early] == ev[~early][0])
    # m_ref=2 reproduces the old choice (last family with m_ini <= 2, here the WD)
    ev_old = pm.get_event_rate("2", run.logname, t_to_m=t2m, earlymasstimecorrection=True,
                               m_ref=2.0)[1]
    # (WD events counted with its initial mass: 0.6 * 2 / 1.5 per unit time)
    np.testing.assert_allclose(ev_old[early], 0.8 * t[early] * 6000 / (2e4 / 1.5))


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


def test_diffusion_coefficient_normalisation(tmp_path):
    # Phaseflow writes D_RR/R(0) = M_i mu_i / (m_i lnL), with M_i the current family mass
    make_run(tmp_path, "num")
    run = pm.find_snapshots(str(tmp_path / "output_te*"))
    for i in range(2):   # current masses: half of the initial ones (1e4, 2e4) in the log
        fn = snapshot_filename(run.basename, "21", str(i))
        head = open(fn).readlines()[:3]
        snap = np.loadtxt(fn)
        snap[:, 5] = np.linspace(0, 0.5e4 * (i + 1), len(snap))   # M(E)
        snap[:, 16] = 0.5e4 * (i + 1) * (i + 1)                    # D_RR/R(0) = M_i * mu_i/(m lnL)
        with open(fn, "w") as f:
            f.writelines(head)
            np.savetxt(f, snap)
    D = pm.obtain_diff_coeff(run.basename, run.logname, "21", run.family_list)
    np.testing.assert_allclose(D, 7.5 * (0.5 * 1 + 10.0 * 2))
    D0 = pm.obtain_diff_coeff(run.basename, run.logname, "21", run.family_list, "initial")
    np.testing.assert_allclose(D0, D / 2)
    q = pm.obtain_q(run.basename, run.logname, "21", run.family_list, "0")
    np.testing.assert_allclose(q, D * 1.0 / (2 * 1000 * 1e-6 / 1.0))


def test_family_index():
    assert family_index("c") == 2 and family_index("12") == 12 and family_index("") == 0


@pytest.mark.filterwarnings("ignore:no families file")
def test_single_family_id_accepted(tmp_path):
    # 11 families, so that the id "10" would be split into "1" and "0" if iterated over
    make_run(tmp_path, "num", mstars=(0.5,) * 11, exps=(0.333,) * 11)
    run = pm.find_snapshots(str(tmp_path / "output_te*"))
    b, log, t = run.basename, run.logname, run.time_list[0]
    for fam in ("10", 10):
        np.testing.assert_allclose(pm.tot_mass(b, t, fam)[0], pm.tot_mass(b, t, ["10"])[0])
        np.testing.assert_allclose(pm.tot_density(b, t, fam)[0], 11 * pm.tot_density(b, t, ["0"])[0])
        np.testing.assert_allclose(pm.get_total_event_rate(log, fam)[1],
                                   pm.get_total_event_rate(log, ["10"])[1])
    m_rho = pm.get_global_properties(b, "10", t)
    np.testing.assert_allclose(m_rho[0], pm.tot_mass(b, t, ["10"])[0])
    np.testing.assert_allclose(pm.event_rate_vs_time(run, "10")[1],
                               pm.event_rate_vs_time(run, ["10"])[1])


@pytest.mark.filterwarnings("ignore:no families file")
def test_lettered_run_ids_and_exponent_times(tmp_path):
    # Phaseflow writes times with %g, so with 5+ families "1e+03e" is time 1e+03, family "e"
    make_run(tmp_path, "letter", mstars=(0.5,) * 6, exps=(0.333,) * 6,
             times=("0", "1e-05", "3.5", "1e+03"))
    run = pm.find_snapshots(str(tmp_path / "output_te*"))
    assert list(run.time_list) == ["0", "1e-05", "3.5", "1e+03"]
    assert list(run.family_list) == list("abcdef")
    old = pm.find_snapshots(str(tmp_path / "output_te*"), notalphaname=True)  # old keyword
    assert list(old.family_list) == list(run.family_list)
    b, t = run.basename, "1e+03"
    ref = pm.tot_mass(b, t, "e")[0]
    for fam in (4, "4", ["e"], [4]):
        np.testing.assert_allclose(pm.tot_mass(b, t, fam)[0], ref)
    np.testing.assert_allclose(ref, 5 * pm.tot_mass(b, t, "a")[0])
    assert pm.read_family_snapshot(b, t, 4, return_params=True)[1].mstar == 0.5
    np.testing.assert_allclose(pm.get_total_event_rate(run.logname, 4)[1],
                               pm.get_total_event_rate(run.logname, "e")[1])


def test_snapshot_filename_forms(tmp_path):
    base = str(tmp_path / "out_")
    for name in ("out_2c", "out_2_30", "out_5"):
        (tmp_path / name).write_text("")
    assert snapshot_filename(base, "2", 2).endswith("out_2c")
    assert snapshot_filename(base, "2", "c").endswith("out_2c")
    assert snapshot_filename(base, "2", "30").endswith("out_2_30")
    assert snapshot_filename(base, "5", 0).endswith("out_5")          # single family
    assert snapshot_filename(base, "9", 3).endswith("out_9_3")        # missing: numbered form
