# CLAUDE.md

Guidance for working in this repository.

## What this is

`phaseflow_multimass` is a Python package that does two things for **Phaseflow**,
E. Vasiliev's Fokker-Planck code in the Agama library:
1. **Initial conditions.** It builds an evolved multi-mass stellar population (main-sequence
   stars, white dwarfs, neutron stars and black holes) as Phaseflow mass families, each with
   its own tidal or capture radius, and writes the `.ini` and `encmass_<i>.ic` files.
2. **Post-processing.** It reads Phaseflow outputs and computes TDE and capture rates, density
   profiles, the diffusion coefficient, the loss-cone parameter `q`, and fluxes.

It is a cleaned-up port of the author's older scripts (see *Provenance*). The README is the
user-facing documentation and lists every behaviour change from the originals.

## Commands

```bash
python -m pytest                       # 17 tests; pyproject sets pythonpath, so no install needed
pip install -e ".[test]"               # installs the CLI entry points below
phaseflow-mass-profile plummer-cusp --mcluster 2e6 --mbh 2e3   # writes encmass_total.ic
phaseflow-mass-profile milky-way --nsc-sersic 3                # needs agama
phaseflow-multimass-ic --mbhMass 4e6 --mBreak 2 --eta-ryu --make-plot
python -m phaseflow_multimass.cli_ic --help                    # works without installing
```

The package is **not** installed in the user's conda base env. Use `PYTHONPATH=.` or
`python -m` from the repo root. Don't `pip install` into base without asking.
The environment already has numpy, scipy, pandas (2.2), matplotlib, agama and pytest.

## Layout

| module | role |
|---|---|
| `units.py` | constants, `CodeUnits` (G=1, pc, Msun), `T0_GYR` ≈ 0.014920 Gyr, `gravitational_radius_pc` |
| `imf.py` | `BrokenPowerLawIMF` (`.kroupa()`, `.top_heavy()`), analytic `number_between` / `mass_between` |
| `stellar_evolution.py` | MS radius (power law, `BressanRadius`), `wd_mass`, `wd_radius`, `RemnantMassTable`, `remnant_mass_madau`, `turnoff_mass`, `ms_lifetime_gyr` |
| `tidal.py` | `eta_ryu2020`, `tidal_radius_pc`, `capture_radius_pc` |
| `populations.py` | `generate_families` → `MassFamilies` dataclass, `assign_capture_radii`, `initial_mass_bins` (the old global `mcen`) |
| `profiles.py` | `milky_way_density` (agama, lazy import), `plummer_cusp_density`, `enclosed_mass`, `split_mass_profile`, `stone2018_density` |
| `inifile.py` | `write_species`, `write_phaseflow_section`, `PhaseflowSettings` |
| `outputs.py` | `find_snapshots` → `RunFiles` NamedTuple, `read_log_file`, `read_family_snapshot`, `read_param_values`, `parse_params`, `family_table` |
| `analysis.py` | `get_event_rate`, `get_total_event_rate`, `event_rate_vs_time`, `get_noncumul_rate`, `compute_avg_event_rate`, `tot_density`, `tot_mass`, `obtain_diff_coeff`, `obtain_q`, `get_flux`, `peak_radius`, `log_slope`, `log_interpolator` |
| `plotting.py` | `plot_ic_diagnostics` (saved as `ic_*.png` by `--make-plot`) |
| `cli_ic.py`, `cli_profile.py` | the CLIs (entry points in `pyproject.toml`) |
| `data/` | remnant tables `tfin_mzams_mfin_mrem_{delayed,rapid,startrack}.dat` (columns: t_final, m_ZAMS, m_final, m_rem) |
| `examples/paper_plots.py` | ports the main figures of `paper_plots.ipynb` (rates vs time, density evolution) |
| `tests/` | `test_ic.py` (IMF vs the original formula, populations, CLI end-to-end), `test_postprocessing.py` (synthetic Phaseflow runs) |

## Domain conventions (important)

- **Units:** physics is done in pc, Msun and Rsun, and converted to code units only when files are written. `RSUN_PC = 2.2567e-8`.
- **Families:** the IMF is split into `nbins` log bins between `mMin`=0.07 and `mMax`=150 Msun; the bin centres are `sqrt(a*b)`.
  - `m ≤ mBreak`: MS star, `captureMassFraction=0.3`, `captureRadiusScalingExp=1/3`.
  - `mBreak < m ≤ 8.7`: WD, `0.3`, exponent `1`.
  - `m > max(mBreak, 8.7)`: NS/BH, `1`, exponent `1`, always a direct capture at `nrg` (default 4) gravitational radii.
  - Any object with `r_t ≤ nrg·r_g` becomes a direct capture (fraction 1, exponent 1).
- **The post-processing relies on that exponent:** `< 0.5` means an MS TDE family, `> 0.5` a compact-object family. WDs therefore always count as compact objects.
- **Phaseflow outputs:** the log is `<base>.log`, where line 1 is `#phaseflow key=value ...` and line 2 holds the columns `Time ... Mbh Mass<i> Msource<i> Msink<i>`. In single-family runs these columns have no index, so `_family_column` picks them by position. Snapshot names come in three forms: `<base><t>_<i>` (numbered), `<base><t><letter>` (lettered), `<base><t>` (single). Line 3 of a snapshot is `#0 Mbh = ...`.
- **Events:** `N(t) = -Msink/Mstar` (cumulative). `masstimecorrection` freezes MS families after their turn-off. `earlymasstimecorrection` (an array of initial masses) estimates TDEs from the progenitors of remnant families, using the last family with m_ini ≤ 2 as reference.
- **Time:** the notebooks used `1.5e-2` Gyr per code unit, while the code uses the exact `T0_GYR`. Pass `t0_gyr=1.5e-2` to reproduce the paper exactly.
- **`.ini` number formats** match the originals exactly (e.g. `Mstar=%.14f`, `captureRadiusScalingExp=%.5f`). Keep them byte-compatible.

## Provenance and regression references

The original code lives in the user's Dropbox; it is reference material and must not be edited:
- `~/Dropbox/Postdoc/TDE_complete_MF/` holds `phaseflow_ic_file.py`, `tdefuncs.py` and `postprocfuncs.py`, the main reference.
- `~/Dropbox/Postdoc/TDE_bh_cusp/` is the older version used for the paper runs: the Milky Way profile, `--fixed-nob-mass`, `run_multiple.py`, star-formation scripts, and `Postprocessing_notebooks/paper_plots.ipynb`.
- `~/Dropbox/Postdoc/madau_test/piero_ic*.py` generates the Plummer+cusp profile.

Local Phaseflow runs useful for testing:
- `~/runs_piero/mclus6.3/` has 30 numbered families plus a `singleM1.00R1.00` run.
- `~/mwNSC_phflow/` has 2 lettered families.

Regression status (2026-11-25):
- The new IC files match the originals to < 2e-9, both for `TDE_complete_MF` with several option sets and for the `TDE_bh_cusp` Milky Way paper config.
- The post-processing is identical on the runs above.
- The originals ran from a scratchpad after patching `os.chdir` and the table paths.

To re-check after changes, run the original scripts with the same arguments and compare the outputs numerically. Intentional differences are listed in README → "Changes in behaviour". The main one is the Coulomb log, which now uses the true mean mass and differs only with retention fractions below 1.

## Open items (waiting on the user)

- No LICENSE yet; ask which one before publishing.
- `remnant_mass_madau`: the original `0.17*m - 0.882` branch was unreachable (`m < 16` is caught first). It was dropped and the behaviour kept; its intended interval is unknown.
- Check the docstring citations: Cummings et al. 2018 for the WD initial-final mass relation, and Fryer et al. 2012 for the delayed/rapid tables.
- Possibly treat WDs that are tidally disrupted around small BHs as TDEs (they currently get exponent 1).
- Not ported: the star-formation setup and restart scripts (`write_species` already supports `sourceRate`/`sourceRadius`), and `--fixed-luminosity` / `--fixed-nobj-tot`.
- Git: on `master`, default branch `main`, nothing committed yet. Commit only when asked.

## Style

numpy-style docstrings, vectorised numpy functions (no `np.vectorize` on scalar `if` chains), no hard-coded paths, and optional dependencies such as agama are imported lazily. Keep the public names compatible with the original functions so the user's notebooks keep working.
