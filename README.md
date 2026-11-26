# phaseflow-multimass

Multi-mass initial conditions and post-processing for **Phaseflow**, the
Fokker-Planck code by Eugene Vasiliev that is part of the
[Agama](https://github.com/GalacticDynamics-Oxford/Agama) library.

Phaseflow evolves a spherical stellar system, here assuming also the presence of a central massive black
hole and including captures into the loss cone (i.e. tidal disruption events -- TDEs, and/or EMRIs). This package allows to generate the Phaseflow initialization file
with a **realistic, evolved stellar population**. The initial mass function
is split into a selected number (potentially many, 100-200) mass families, each containing main-sequence stars, white
dwarfs, neutron stars, stellar black holes. Each family gets its own mass,
tidal-disruption or plunge radius, and loss-cone parameters. The
package then reads the Phaseflow outputs to compute tidal disruption event
(TDE) and capture rates, density profiles and loss-cone related quantities.
There is the possibility to set the initial profile of the stellar system, the mass of the central MBH, the age of the stellar population and the number of stellar mass families, among the others.

## Installation

```bash
git clone https://github.com/ebortolas/TDE_multimass_phaseflow.git
cd TDE_multimass_phaseflow
pip install -e .            # or: pip install -e ".[test]" to also get pytest
```

Requirements: `numpy`, `scipy`, `pandas` and `matplotlib`. `agama` is needed
only to build the Milky Way density profile and to check analytic density
profiles before they are written. Phaseflow itself
(`phaseflow.exe`) comes with Agama.

## Workflow

```
 1. total mass profile        2. multi-mass ICs                 3. run            4. analysis
 phaseflow-mass-profile  ──▶  phaseflow-multimass-ic       ──▶  phaseflow.exe ──▶ phaseflow_multimass
  encmass_total.ic             encmass_<i>.ic, *.ini             output_*          (rates, profiles, q, ...)
  (only if the density is
   given as a file)
```

### 1. Total mass profile (only for a tabulated density)

Skip this step if you use an analytic profile such as Dehnen (see
[Initial density](#initial-density-file-or-analytic-profile) below).

Write the total enclosed-mass profile `r [pc]  M(<r) [Msun]` to
`encmass_total.ic`. Any file in this format works. Two models are built in:

```bash
# Plummer cluster with a gamma=1.75 cusp around an IMBH (the model of piero_ic*.py)
phaseflow-mass-profile plummer-cusp --mcluster 2e6 --mbh 2e3
phaseflow-mass-profile plummer-cusp --log-rho-core 5.5 --mbh 1e3

# Milky Way: Sersic bulge + Sersic nuclear star cluster (needs agama)
phaseflow-mass-profile milky-way --nsc-sersic 3
```

### 2. Multi-mass initial conditions

```bash
phaseflow-multimass-ic --mbhMass 4e6 --mBreak 2 --eta-ryu --top-heavy 1.7 --make-plot
```

This writes:

* `encmass_<i>.ic`: the initial profile of family *i*, the total profile scaled by
  the family's mass fraction (so the initial conditions are unsegregated);
  only when the density is given as a file;
* `phaseflow_standard.ini`: the multi-mass run, with output prefix `output_standard_`;
* `phaseflow_singleM1.00R1.00.ini`: a comparison run where every star has 1 Msun
  and 1 Rsun (skip it with `--no-single-mass`);
* `ic_*.png`: diagnostic plots, with `--make-plot`.

#### Initial density: file or analytic profile

`--density` says how the initial density of the stellar system is given. In
both cases every family starts with the same profile shape, scaled by its mass
fraction.

1. **A file** with columns `r [pc]` and `M(<r) [Msun]` for the whole population
   (default `--density encmass_total.ic`). Each family gets a scaled copy, and
   its section in the `.ini` file reads:

   ```ini
   [0]
   density=encmass_0.ic
   Mstar=...
   ```

2. **The name of a density profile known to Phaseflow/Agama**: `Dehnen`,
   `Plummer`, `Sersic`, `Spheroid`, `Nuker`, `NFW`, ... Each model takes its
   own parameters. Pass them with `--density-params KEY=VALUE ...`, in code
   units (pc and Msun by default) and with Agama's parameter names, and give
   the total stellar mass with `--total-mass`:

   ```bash
   phaseflow-multimass-ic --density Dehnen --density-params gamma=1.5 scaleRadius=10 \
       --total-mass 1e8 --mbhMass 4e6 --mBreak 2
   ```

   The parameters are written as given into every family section, followed by
   that family's mass (its share of `--total-mass`). No `encmass_*.ic` file is
   written:

   ```ini
   [0]
   density=Dehnen
   gamma=1.5
   scaleRadius=10
   mass=2.60640680760398e+07
   Mstar=...
   ```

   If agama is installed, the profile name and the parameter names are checked
   before anything is written, so a typo such as `gama=1.5` stops with an error.
   `mass` must not be among the parameters.

The Milky Way setup used in the paper builds its profile internally:

```bash
phaseflow-multimass-ic --milky-way --nsc-sersic 3 --eta-ryu --fixed-nob-mass 1.0 \
    --eps-integration 1e-3 --mBreak 2 --top-heavy 1.7 --top-heavy-m-change 0.5
```

Main options (see `phaseflow-multimass-ic --help` for all of them):

| option | meaning | default |
|---|---|---|
| `--density` | enclosed-mass file, or name of an analytic profile (e.g. `Dehnen`) | `encmass_total.ic` |
| `--density-params KEY=VALUE ...` | parameters of the analytic profile (code units) | none |
| `--total-mass` | total stellar mass of the analytic profile [Msun] | required with an analytic profile |
| `--milky-way`, `--nsc-sersic` | build the Milky Way bulge + NSC table instead (needs agama) | off, 2 |
| `--mbhMass` | initial BH mass [Msun] | 4e6 |
| `--nbins` | number of mass families | 100 |
| `--mMin`, `--mMax` | IMF mass range [Msun] | 0.07, 150 |
| `--mBreak` | main-sequence turn-off mass, which sets the population age | 1.25 |
| `--top-heavy SLOPE` | top-heavy IMF slope above `--top-heavy-m-change` | Kroupa (2.3 above 0.5) |
| `--eta-ryu` | Ryu et al. (2020) correction factor for the tidal radius | off |
| `--nrg` | direct-capture radius in units of G M_bh / c² | 4 |
| `--radius-bressan DIR` | MS radii from the Bressan/PARSEC tracks in DIR | power law |
| `--remnant-table` | NS/BH remnant masses: `delayed`, `rapid`, `startrack` or a file | delayed |
| `--madau-mf` | P. Madau's remnant-mass prescription | off |
| `--bh-fraction`, `--low-mass-remn-fraction` | retained fraction of BHs ≥ 10 Msun / of lighter remnants | 1, 1 |
| `--fixed-nob-mass MREF` | keep the number of objects of a population with turn-off mass MREF, instead of the total mass | off |
| `--tTotal`, `--tOutput` | run length and output interval [Gyr] | 14, 0.05 |
| `--eps-integration`, `--gridSizeDF` | Phaseflow accuracy and grid size | 1e-4, 400 |

**How the population is built.** The IMF is split into `nbins` logarithmic
bins between `mMin` and `mMax`. Stars with initial mass `m ≤ mBreak` remain on
the main sequence and are tidally disrupted
(`captureMassFraction = 0.3`, `captureRadiusScalingExp = 1/3`). Stars with
`mBreak < m ≤ 8.7` become white dwarfs. More massive stars become neutron stars
or black holes, which are swallowed whole at `nrg` gravitational radii
(`captureMassFraction = 1`, `captureRadiusScalingExp = 1`). Any object whose
tidal radius is smaller than the direct-capture radius is also treated as a
direct capture. Units are G = 1, 1 pc, 1 Msun, so the time unit is about
14.92 Myr.

### 3. Run Phaseflow

```bash
for ini in *.ini; do phaseflow.exe $ini; done
```

### 4. Analysis

```python
import phaseflow_multimass as pm

run = pm.find_snapshots("mbreak2_n2/kroupa/output_st*")   # (basename, logname, time_list, family_list)

# TDE rate [1/yr] against time [Gyr], with the main-sequence lifetime corrections used in the paper
t_gyr, rate = pm.event_rate_vs_time(run, masstimecorrection=True,
                                    earlymasstimecorrection=pm.initial_mass_bins(100))

# compact-object captures instead
t_gyr, rate_bh = pm.event_rate_vs_time(run, tde=False, capture=True)

# profiles and loss-cone quantities at one snapshot
rho, r = pm.tot_density(run.basename, run.time_list[-1], run.family_list)
q = pm.obtain_q(run.basename, run.logname, run.time_list[-1], run.family_list, run.family_list[0])
```

`examples/paper_plots.py` reproduces the main figures of the paper (event
rates for different IMFs and NSC Sersic indices, and the density evolution)
from a grid of runs, and can serve as a template.

## Package layout

| module | contents |
|---|---|
| `units` | constants, `CodeUnits` (G = 1), `T0_GYR`, gravitational radius |
| `imf` | `BrokenPowerLawIMF` (Kroupa, top-heavy), with analytic bin integrals |
| `stellar_evolution` | MS radii (power law, Bressan tracks), WD mass and radius, NS/BH remnant masses, MS lifetime and turn-off mass |
| `tidal` | Ryu et al. (2020) η, tidal and capture radii |
| `populations` | `generate_families`, `assign_capture_radii`, `MassFamilies` |
| `profiles` | Milky Way and Plummer+cusp models, enclosed-mass tables, analytic Agama profiles (`analytic_density`, `parse_density_params`), Stone et al. (2018) reference profile |
| `inifile` | Phaseflow `.ini` writers (`write_species`, `density_spec`, `write_phaseflow_section`) |
| `outputs` | readers for `.log` files and snapshots, `find_snapshots` |
| `analysis` | event rates, total density and mass, diffusion coefficient, `q`, fluxes, small fitting helpers |
| `plotting` | diagnostic plots of the initial conditions |
| `cli_ic`, `cli_profile` | the two command-line tools |
| `data/` | remnant-mass tables (`tfin_mzams_mfin_mrem_{delayed,rapid,startrack}.dat`) |

## Mapping from the original scripts

| original (`tdefuncs.py`, `postprocfuncs.py`) | here |
|---|---|
| `Normalization`, `mass_function`, `MF_count_minmax` | `BrokenPowerLawIMF(...)`, `imf(m)`, `imf.number_between(a, b)` |
| `get_ms_radius_powerlaw`, `get_ms_radius_bressan` | `ms_radius_powerlaw`, `BressanRadius(dir)` |
| `wd_mass`, `get_wd_radius` | `wd_mass`, `wd_radius` |
| `remnant_mass`, `remnant_mass_madau` | `RemnantMassTable("delayed")`, `remnant_mass_madau` |
| `generate_families` (returned a 7-tuple) | `generate_families` → `MassFamilies` (`.m_initial`, `.m_edges`, `.number`, `.mass`, `.radius_rsun`, ...), then `assign_capture_radii` |
| `phaseflow_input_parameter[_starformation]`, `append_to_inifile` | `write_species`, `write_phaseflow_section` |
| `mcen` (global) | `initial_mass_bins(nbins)` |
| `read_log_file`, `read_family_snapshot`, `read_param_values`, `find_snapshots` | same names; `find_snapshots` no longer needs `notalphaname` |
| `get_event_rate`, `get_total_event_rate`, `get_noncumul_rate`, `compute_avg_event_rate` | same names and arguments |
| `tot_density`, `tot_mass`, `get_global_properties`, `obtain_diff_coeff`, `obtain_q`, `get_flux` | same names |
| repeated notebook snippets | `event_rate_vs_time`, `log_slope`, `peak_radius`, `log_interpolator`, `stone2018_density` |

### Changes in behaviour

The tests compared the new code with the original scripts. The `.ini` and
`encmass_*.ic` files agree to better than 2e-9: the IMF bin integrals are now
analytic instead of `scipy.integrate.quad`. The post-processing results are
identical on existing runs. The deliberate differences are:

* **Coulomb logarithm.** It now uses the true mean mass `Σ N m / Σ N`. The
  original used `Σ N m`, which equals the mean only while every remnant is
  retained. Results change only with `--bh-fraction` or
  `--low-mass-remn-fraction` below 1 (by about 3e-4 in the test case).
* **`get_total_event_rate(nskip=k)`** keeps one log row in `k`; the original
  applied the thinning twice (one row in `k²`).
* **`get_event_rate(capture=True, capture_bh=False)`** now really excludes
  BHs. The original then counted them as neutron stars.
* **Time unit.** The analysis uses the exact `T0_GYR = 0.014920 Gyr`, also in
  the default MS turn-off time. The notebooks used `1.5e-2`; pass
  `t0_gyr=1.5e-2` to reproduce them exactly.
* **Fixed bugs.** `read_log_file` and `read_family_snapshot` returned the
  wrong values for some flag combinations (`~` on Python booleans).
  `get_global_properties` read an undefined global `time_list`.
  `--make-plot` crashed with `--no-output`. Paths were hard-coded and imports
  relied on `os.chdir`.
* **Performance.** The Bressan tracks and the remnant table are read once,
  not at every call.
* `--top-heavy` now requires a slope. Previously, `--top-heavy` without a
  value silently gave Kroupa.
* `--radius-bressan` now takes the directory of the PARSEC tracks.
* `--mass-profile` is now called `--density` (the old name still works), and
  it also accepts an analytic profile name. The single-mass run now uses the
  given profile file; the original always wrote `encmass_total.ic`.
* `captureRadiusScalingExp` is written to the `.ini` files with 14 decimals
  (`0.33333333333333`) instead of 5 (`0.33333`).

Not ported: the `--fixed-luminosity` and `--fixed-nobj-tot` options of the
older script (the first was broken, the second only printed a number), and the
NSC star-formation setup and restart scripts (`phaseflow_add_starformatio.py`,
`phaseflow_starform_restart.py`). `write_species` already supports the
`sourceRate`/`sourceRadius` parameters they need.

## Tests

```bash
pytest
```

The tests check the IMF against the original implementation and against
numerical quadrature, the population and capture-radius logic, an end-to-end
run of the command-line tools, and the output readers and rate calculations
on synthetic Phaseflow runs.
