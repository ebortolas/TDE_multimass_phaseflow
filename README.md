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

## Papers

This package was used for

> E. Bortolas (2022), *Tidal disruption events in post-starburst galaxies: the
> importance of a complete stellar mass function*,
> [MNRAS 511, 2885](https://scixplorer.org/abs/2022MNRAS.511.2885B/abstract),
> [doi:10.1093/mnras/stac262](https://doi.org/10.1093/mnras/stac262),
> [arXiv:2201.08397](https://arxiv.org/abs/2201.08397).

That paper is the main reference for the code and its tests. The regression
checks against the original scripts, the Milky Way nuclear star cluster setup
(`--milky-way`, `--nsc-sersic`, `--fixed-nob-mass`, top-heavy IMFs) and
`examples/paper_plots.py` all follow it.

Some parts come instead from

> V. L. Tang, P. Madau, E. Bortolas, E. W. Peng (2023), *Searching for
> Intermediate Mass Black Holes in Globular Clusters Through Tidal Disruption
> Events*, [arXiv:2312.11887](https://arxiv.org/abs/2312.11887),

which studies IMBHs of 10^3–10^5 Msun in globular clusters: the Plummer
cluster with a central cusp (`phaseflow-mass-profile plummer-cusp`) and
P. Madau's remnant-mass prescription (`--madau-mf`).

## Citing

If you use this code in a publication, please cite
[Bortolas (2022), MNRAS 511, 2885](https://scixplorer.org/abs/2022MNRAS.511.2885B/abstract):

```bibtex
@ARTICLE{2022MNRAS.511.2885B,
       author = {{Bortolas}, Elisa},
        title = "{Tidal disruption events in post-starburst galaxies: the importance of a complete stellar mass function}",
      journal = {\mnras},
         year = 2022,
       volume = {511},
       number = {2},
        pages = {2885-2896},
          doi = {10.1093/mnras/stac262},
       eprint = {2201.08397},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2022MNRAS.511.2885B},
}
```

GitHub shows the same reference under "Cite this repository" (from
`CITATION.cff`), and the command-line tools print it at the end of each run.

Since the runs are made with Phaseflow, please consider citing also Phaseflow
([Vasiliev 2017, ApJ 848, 10](https://ui.adsabs.harvard.edu/abs/2017ApJ...848...10V))
and Agama ([Vasiliev 2019, MNRAS 482, 1525](https://ui.adsabs.harvard.edu/abs/2019MNRAS.482.1525V)).

## Documentation

[`docs/methods.tex`](docs/methods.tex) describes the physics, as the methods
section of a paper, of both parts of the package: the initial conditions (IMF,
binning, stellar evolution, capture radii, density profiles, Phaseflow
parameters) and the analysis of the runs (how Phaseflow treats the loss cone,
event counts and classification, the stellar-evolution corrections, `q`, the
diffusion coefficient and the loss-cone flux, density profiles). The appendices
list the command-line options, worked setups, the output files and analysis
functions, and analysis recipes. The compiled
[`docs/methods.pdf`](docs/methods.pdf) is in the repository; rebuild it with
`latexmk -pdf methods.tex` in `docs/`. Its turn-off-mass figure is made by
`docs/make_turnoff_figure.py` (needs the SEVN PARSEC tables).

## Installation

```bash
git clone https://github.com/ebortolas/TDE_multimass_phaseflow.git
cd TDE_multimass_phaseflow
pip install -e .            # or: pip install -e ".[test]" to also get pytest
```

Installing is optional. It adds the commands `phaseflow-multimass-ic` and
`phaseflow-mass-profile` and makes `import phaseflow_multimass` work from any
directory. Without installing, the tools can be run as scripts from anywhere,
or as modules from the repository directory:

```bash
python phaseflow_multimass/make_initial_conditions.py --help   # = phaseflow-multimass-ic --help
python phaseflow_multimass/make_mass_profile.py --help         # = phaseflow-mass-profile --help
python -m phaseflow_multimass.make_initial_conditions --help   # from the repository directory
```

and the analysis can be imported in scripts or notebooks after adding the
repository to the path (`sys.path.insert(0, "/path/to/TDE_multimass_phaseflow")`
or `PYTHONPATH=/path/to/TDE_multimass_phaseflow`).

Requirements: `numpy`, `scipy`, `pandas` and `matplotlib`. `agama` is
optional: it is used, if installed, to compute the Milky Way density profile
and to check analytic density profiles before they are written. Without it,
the package uses its own versions of the Dehnen, Plummer, Spheroid and Sersic
models (module `densities`), which follow Agama's definitions and checks; the
Milky Way enclosed-mass table then agrees with Agama's to better than 1e-3
(Agama interpolates the deprojected Sersic profile on 32 points, the local
code on 1500, so the local one is the more accurate). Other Agama models
(King, Nuker, NFW, ...) can still be written to the `.ini` file, but are not
checked. `--density-backend {auto,agama,local}` chooses explicitly. Phaseflow
itself (`phaseflow.exe`) comes with Agama.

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
# Plummer cluster with a gamma=1.75 cusp around an IMBH (Tang et al. 2023; piero_ic*.py)
phaseflow-mass-profile plummer-cusp --mcluster 2e6 --mbh 2e3
phaseflow-mass-profile plummer-cusp --log-rho-core 5.5 --mbh 1e3

# Milky Way: Sersic bulge + Sersic nuclear star cluster (agama optional)
phaseflow-mass-profile milky-way --nsc-sersic 3
```

Next to the profile it writes `encmass_total_cmdline_arguments_make_mass_profile.sh`
(output name without extension + `_cmdline_arguments_make_mass_profile.sh`), an
executable script that `cd`s to the directory where the command was run and
repeats it.

The `milky-way` defaults reproduce the profile of Bortolas (2022) exactly: 400
radial points from the direct-capture radius `4 G M_bh / c²` of a `4e6` Msun BH
(`--mbh`, `--nrg`) to 10 kpc. This is the same table that
`phaseflow-multimass-ic --milky-way` builds internally (step 2).

### 2. Multi-mass initial conditions

```bash
phaseflow-multimass-ic --mbhMass 4e6 --mBreak 2 --eta-ryu --top-heavy 1.7 --make-plot
```

This writes:

* `encmass_<i>.ic`: the initial profile of family *i*, the total profile scaled by
  the family's mass fraction (so the initial conditions are unsegregated);
  only when the density is given as a file;
* `phaseflow_standard.ini`: the multi-mass run, with output prefix `output_standard_`;
* `phaseflow_standard_families.dat`: a table of the families, one row per `.ini`
  section (bin edges `m_lo`, `m_hi` and centre `m_ini` in initial mass, `Mstar`,
  kind `MS`/`WD`/`NS`/`BH`, number, mass fraction, capture parameters), read by
  the post-processing (`pm.read_mass_families`);
* `phaseflow_singleM1.00R1.00.ini`, only with `--single-mass`: a comparison run
  where every star has 1 Msun and 1 Rsun;
* `phaseflow_cmdline_arguments_make_initial_conditions.sh`: the command line used (`-i` prefix +
  `_cmdline_arguments_make_initial_conditions.sh`), as an executable script that `cd`s to the
  directory where the command was run and repeats it (`sh <file>`);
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

   The profile name and the parameter names are checked before anything is
   written, so a typo such as `gama=1.5` stops with an error. The check uses
   agama if installed, otherwise the local models (Dehnen, Plummer, Spheroid,
   Sersic); other models are then written unchecked, with a warning.
   `mass` must not be among the parameters.

   **With a central black hole, avoid cored profiles.** Phaseflow builds the
   initial isotropic distribution function by Eddington inversion. A density
   `ρ ∝ r^-γ` inside the black hole's influence radius gives
   `f(E) ∝ |E|^(γ-3/2)`, which is positive only for `γ > 1/2` (Tremaine et
   al. 1994). King, Plummer, and Dehnen or Spheroid models with `γ < 1/2` are
   too flat there and give invalid initial conditions. Use a cusp with
   `γ ≥ 1/2`, e.g. `Dehnen` with `gamma=1` for a star cluster.

The Milky Way setup of Bortolas (2022) builds its profile internally (the same
as running `phaseflow-mass-profile milky-way --nsc-sersic 3` first and passing
`--density encmass_total.ic`):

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
| `--milky-way`, `--nsc-sersic` | build the Milky Way bulge + NSC table instead | off, 2 |
| `--density-backend` | `agama`, `local` (module `densities`) or `auto` (agama if installed) | auto |
| `--mbhMass` | initial BH mass [Msun] | 4e6 |
| `--nbins` | number of logarithmic mass bins (families) | 100 |
| `--mass-edges M0 M1 ... MN` | bin edges in initial mass, instead of `--nbins` log bins (see below) | off |
| `--m-wd-max` | largest initial mass that forms a white dwarf (below 9) | 8.7 |
| `--mMin`, `--mMax` | IMF mass range [Msun] | 0.07, 150 |
| `--mBreak` | main-sequence turn-off mass, which sets the population age | 1.25 |
| `--age MYR` | population age [Myr], instead of `--mBreak` (mutually exclusive); converted to a turn-off mass with `--lifetimes` | off |
| `--lifetimes` | lifetimes for `--age`: `fit` or `powerlaw` (see below) | fit |
| `--top-heavy SLOPE` | top-heavy IMF slope above `--top-heavy-m-change` | Kroupa (2.3 above 0.5) |
| `--eta-ryu` | Ryu et al. (2020) correction factor for the tidal radius | off |
| `--nrg` | direct-capture radius in units of G M_bh / c² | 4 |
| `--tde-accreted-fraction` | `captureMassFraction` of tidal disruptions (MS stars and WDs, also in the single-mass run): fraction of the disrupted mass accreted by the BH. Direct captures always have 1 | 0.3 |
| `--radius-bressan DIR` | MS radii from the Bressan/PARSEC tracks in DIR | power law |
| `--remnant-table` | NS/BH remnant masses: `delayed`, `rapid`, `startrack` or a file | delayed |
| `--madau-mf` | P. Madau's remnant-mass prescription | off |
| `--bh-fraction`, `--low-mass-remn-fraction` | fraction of remnants kept in the system, for BHs ≥ 10 Msun / lighter NSs and BHs (see below) | 1, 1 |
| `--fixed-nob-mass MREF` | normalise to the number of objects of a reference population with turn-off mass MREF (see below) | off |
| `--single-mass` | also write a single-mass comparison run (1 Msun, 1 Rsun) | off |
| `--coulomb-log LNLAMBDA` | Coulomb logarithm written to the `.ini` files (see below) | ln(0.4 M_bh / ⟨m⟩) |
| `--tTotal`, `--tOutput` | run length and output interval [Gyr] | 14, 0.05 |
| `--eps-integration`, `--gridSizeDF` | Phaseflow accuracy and grid size | 1e-4, 400 |

**How the population is built.** The IMF is split into `nbins` logarithmic
bins between `mMin` and `mMax` (or into the bins of `--mass-edges`, below).
Each bin is one family and takes the kind of object of its centre
`sqrt(m_lo m_hi)`:

* `m ≤ mBreak`: main-sequence stars, tidally disrupted at the tidal radius
  (`captureMassFraction = 0.3`, set by `--tde-accreted-fraction`, `captureRadiusScalingExp = 1/3`);
* `mBreak < m ≤ 8.7` (`--m-wd-max`): white dwarfs, also tidally disrupted
  (`0.3`, `1/3`) around light BHs;
* more massive stars: neutron stars and black holes, swallowed whole at `nrg`
  gravitational radii (`captureMassFraction = 1`, `captureRadiusScalingExp = 1`).

Any object whose tidal radius is smaller than the direct-capture radius is a
direct capture too (`1`, `1`). With log bins a transition (`mBreak`,
`--m-wd-max`) usually falls inside a bin, which then takes the kind of its
centre: the transition is resolved to within one bin (a factor ~1.08 in mass
with the default 100 bins). Units are G = 1, 1 pc, 1 Msun, so the time unit is
about 14.92 Myr.

**Remnant retention and fixed number of objects.**
`--bh-fraction` and `--low-mass-remn-fraction` model the loss of compact
remnants, e.g. through natal kicks: they multiply the number of objects of the
families whose remnant mass is ≥ 10 Msun (black holes) or < 10 Msun (neutron
stars and light black holes), by default 1 (all retained). `--fixed-nob-mass
MREF` changes the normalisation: by default the families add up to the mass of
the density profile; with it, the profile mass is that of a reference
population with turn-off mass `MREF` (same IMF and bins), so that an older
population (smaller `--mBreak`) has the same number of objects but less mass,
because of stellar mass loss. Bortolas (2022) used `--fixed-nob-mass 1.0` to
compare ages.

**Custom mass bins.** Instead of `--nbins` logarithmic bins between `--mMin` and
`--mMax`, give the bin edges in initial mass with `--mass-edges`; the first and
last edge set the IMF range. Each bin is one family, classified by its centre
`sqrt(m_lo m_hi)`, whose evolved mass is its `Mstar`.

> **Important:** a bin must never contain two kinds of object, so an edge is
> required wherever the kind changes:
>
> * at `--mBreak` (main-sequence stars below, evolved objects above), always;
> * at `--m-wd-max` (8.7 Msun by default: white dwarfs below, neutron stars and
>   black holes above), if `--mBreak` is below it, i.e. if the population is
>   old enough to have white dwarfs.
>
> Neutron stars and black holes are treated alike (direct captures), so no edge
> is needed between them. Missing edges are added automatically and listed in a
> warning and in the header of the families file. Choose your edges so that the
> added ones do not create very narrow bins. Edges are added **only** with
> `--mass-edges`: the default `--nbins` log bins are never changed.

```bash
phaseflow-multimass-ic --mBreak 1 --mass-edges 0.05 1 5 20 100 ...
#  WARNING: ... added: 8.7  ->  bins 0.05-1-5-8.7-20-100
```

Wide bins are much less accurate than narrow ones: in a test with an evolved
Kroupa population, five wide bins got the BH capture counts wrong by 60-120%
and the BH growth by 10-15%, while 8 log sub-bins per wide bin converged to
~5%. Use wide bins as groups for the analysis (sum the families in each) rather
than as single families when accuracy matters.

**Coulomb logarithm.** Phaseflow uses a single Coulomb logarithm. By default
it is `ln(0.4 M_bh / ⟨m⟩)` (`ln(0.4 M_bh / 1 Msun)` for the single-mass run),
appropriate when a massive black hole dominates the region where the loss cone
is fed, as in galactic nuclei. In star clusters where the black hole is light
compared with the cluster (e.g. an IMBH in a massive cluster), relaxation is set
by the cluster and `ln(γ N)` is more appropriate, with `N` the number of stars
and `γ ≈ 0.11` for equal masses or `γ ≈ 0.02` for a multi-mass population
(Giersz & Heggie 1994, 1996). Set it with `--coulomb-log`, which applies to
both the multi-mass and the single-mass run:

```bash
# cluster of 1e6 Msun (N ≈ 1.7e6 stars with <m> ≈ 0.57 Msun): ln(0.02 N) ≈ 10.5
# Dehnen gamma=1 (half-mass radius ≈ 2.4 pc): a cored King model is not valid with a BH
phaseflow-multimass-ic --mbhMass 5e3 --coulomb-log 10.5 --density Dehnen \
    --density-params gamma=1 scaleRadius=1 --total-mass 1e6 --mMin 0.08 --mMax 100
```

**Stellar lifetimes and turn-off mass.** The population is set either by
its turn-off mass, `--mBreak`, or by its age, `--age` in Myr (mutually
exclusive). With `--age` the turn-off mass is computed with the lifetimes of
`--lifetimes` (`fit` by default, or `powerlaw`); an age shorter than the
lifetime of the most massive star (about 3 Myr with `fit`) gives a population
of main-sequence stars only. Both values are printed and written in the
header of the families file. The age of a turn-off mass, and the turn-off
mass at each time used by the analysis
(`masstimecorrection`, `earlymasstimecorrection`), come from
`stellar_evolution.ms_lifetime_gyr` and `turnoff_mass`. There are two
prescriptions:

* `"fit"` (default): `t = 2.30 Myr + 10^(0.99338 − 3.26633 x + 0.62009 x²)` Gyr,
  with `x = log10(m/Msun)`. It is a fit to solar-metallicity lifetimes from
  Raiteri, Villata & Navarro (1996, A&A 315, 105, eq. 3) for 0.6–2 Msun and
  from the PARSEC tracks (Bressan et al. 2012, as tabulated in SEVN, Iorio et
  al. 2023) for 2–150 Msun. It is accurate to ~10% (20% around 2 Msun, where
  the two sources disagree), gives the ~3 Myr minimum lifetime of massive
  stars, and its turn-off mass has a closed form.
* `"powerlaw"`: `t = 10 Gyr · m^-2.5`, the prescription of the original code,
  **used in Bortolas (2022)**. It agrees with the fit above ~5 Gyr but gives
  turn-off masses 15–25% too high between ~30 Myr and ~3 Gyr (e.g. 2.5
  instead of 2.1 Msun at 1 Gyr), and is wrong for massive stars.

| age | 3 Myr | 10 Myr | 100 Myr | 1 Gyr | 10 Gyr | 13 Gyr |
|---|---|---|---|---|---|---|
| turn-off mass, `"fit"` [Msun] | 137 | 17.6 | 5.11 | 2.11 | 1.00 | 0.92 |
| turn-off mass, `"powerlaw"` [Msun] | 25.7 | 15.8 | 6.31 | 2.51 | 1.00 | 0.90 |

```python
from phaseflow_multimass.stellar_evolution import turnoff_mass
mbreak = turnoff_mass(1.0)                        # 2.11 Msun at 1 Gyr (default fit)
mbreak_paper = turnoff_mass(1.0, "powerlaw")      # 2.51 Msun, as in Bortolas (2022)
```

### 3. Run Phaseflow

```bash
for ini in *.ini; do phaseflow.exe $ini; done
```

### 4. Analysis

```python
import phaseflow_multimass as pm

run = pm.find_snapshots("mbreak2_n2/kroupa/output_st*")   # (basename, logname, time_list, family_list)

# TDE rate [1/yr] against time [Gyr], with the main-sequence lifetime corrections of Bortolas (2022);
# the families file next to the log is found automatically (initial masses and kinds)
t_gyr, rate = pm.event_rate_vs_time(run, masstimecorrection=True, earlymasstimecorrection=True)
fam = pm.read_mass_families("phaseflow_standard_families.dat")   # m_lo, m_hi, m_ini, Mstar, kind, ...

# runs of Bortolas (2022), which have no families file: initial masses of the log bins,
# classification by captureRadiusScalingExp, power-law lifetimes
t2m = lambda t: pm.analysis.default_t_to_m(t, prescription="powerlaw")
t_gyr, rate = pm.event_rate_vs_time(run, masstimecorrection=True, t_to_m=t2m, families=None,
                                    earlymasstimecorrection=pm.initial_mass_bins(100))

# compact-object captures instead
t_gyr, rate_bh = pm.event_rate_vs_time(run, tde=False, capture=True)

# profiles and loss-cone quantities at one snapshot
rho, r = pm.tot_density(run.basename, run.time_list[-1], run.family_list)
q = pm.obtain_q(run.basename, run.logname, run.time_list[-1], run.family_list, run.family_list[0])

# one mass bin, or a subset of bins (also for tot_mass, tot_density and get_flux)
t_gyr, rate_5 = pm.event_rate_vs_time(run, family_list="5")
M, r = pm.tot_mass(run.basename, run.time_list[-1], run.family_list[3:8])
```

**How families are classified.** The post-processing needs to know which
families are main-sequence stars (TDEs) and which are compact objects. It reads
the `kind` column of the families file written with the initial conditions:
`get_total_event_rate` and `event_rate_vs_time` find it automatically in the
directory of the run's `.log` (its header line `fileOut = ...` names the run);
otherwise pass `families="path/to/phaseflow_standard_families.dat"`. An `MS`
family with `captureRadiusScalingExp < 0.5` is a TDE family; WDs, NSs, BHs and
MS stars swallowed whole are compact objects. Runs without a families file
(made before 2026-11-26) are classified by the exponent alone (`< 0.5` = MS
TDEs), which was correct then because WDs had exponent 1; a warning says so.
Pass `families=None` to skip the lookup.

`examples/paper_plots.py` reproduces the main figures of Bortolas (2022) (event
rates for different IMFs and NSC Sersic indices, and the density evolution)
from a grid of runs, and can serve as a template.

## Package layout

| module | contents |
|---|---|
| `units` | constants, `CodeUnits` (G = 1), `T0_GYR`, gravitational radius |
| `imf` | `BrokenPowerLawIMF` (Kroupa, top-heavy), with analytic bin integrals |
| `stellar_evolution` | MS radii (power law, Bressan tracks), WD mass and radius, NS/BH remnant masses, stellar lifetime (fit to Raiteri+96/PARSEC, or the m^-2.5 law of Bortolas 2022) and turn-off mass |
| `tidal` | Ryu et al. (2020) η, tidal and capture radii |
| `populations` | `generate_families` (log bins or custom `edges`), `required_mass_edges`, `complete_mass_edges`, `assign_capture_radii`, `save_families`, `MassFamilies` |
| `profiles` | Milky Way and Plummer+cusp models, enclosed-mass tables, analytic Agama profiles (`analytic_density`, `parse_density_params`), Stone et al. (2018) reference profile |
| `densities` | Dehnen, Plummer, Spheroid and deprojected Sersic models computed without agama, with Agama's parameters and checks (`local_density`) |
| `inifile` | Phaseflow `.ini` writers (`write_species`, `density_spec`, `write_phaseflow_section`) |
| `outputs` | readers for `.log` files and snapshots, `find_snapshots`, `read_mass_families`, `find_families_file` |
| `analysis` | event rates (families classified with `resolve_families`), total density and mass, diffusion coefficient, `q`, fluxes, small fitting helpers |
| `plotting` | diagnostic plots of the initial conditions |
| `make_initial_conditions`, `make_mass_profile` | the two command-line tools (`phaseflow-multimass-ic`, `phaseflow-mass-profile`; called `cli_ic`, `cli_profile` before 2026-11-27) |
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
| `read_log_file`, `read_family_snapshot`, `read_param_values`, `find_snapshots` | same names; `find_snapshots` detects the naming form itself (`notalphaname` is accepted and ignored); family ids may be given as letter, number string or integer on any run |
| `get_event_rate`, `get_total_event_rate`, `get_noncumul_rate`, `compute_avg_event_rate` | same names and arguments |
| `tot_density`, `tot_mass`, `get_global_properties`, `obtain_diff_coeff`, `obtain_q`, `get_flux` | same names |
| repeated notebook snippets | `event_rate_vs_time`, `log_slope`, `peak_radius`, `log_interpolator`, `stone2018_density` |

### Changes in behaviour

The tests compared the new code with the original scripts. With the original
settings, the `.ini` and `encmass_*.ic` files agree to better than 2e-9: the IMF bin integrals are now
analytic instead of `scipy.integrate.quad`. The post-processing results are
identical on existing runs, except for the diffusion coefficient and `q` (see
below). The deliberate differences are:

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
* **Stellar lifetimes.** The default lifetime and turn-off mass now come
  from a fit to Raiteri et al. (1996) and PARSEC lifetimes instead of
  `10 Gyr · m^-2.5` (see "Stellar lifetimes and turn-off mass" above). This
  changes `masstimecorrection` and `earlymasstimecorrection` in the analysis.
  Pass `prescription="powerlaw"` (or `t_to_m` built with it) to reproduce
  Bortolas (2022); `examples/paper_plots.py` does so by default.
* **White dwarfs.** Tidally disrupted WDs now have
  `captureRadiusScalingExp = 1/3` (their tidal radius scales as `M_bh^(1/3)`),
  not 1. The original used 1 so that the post-processing, which classified
  families by the exponent, would count them as compact objects; the
  post-processing now uses the `kind` column of the families file instead
  (see "How families are classified").
* **Diffusion coefficient and `q`.** `obtain_diff_coeff` now divides each
  family's `D_RR/R(0)` column by the family mass *in the same snapshot*, as
  Phaseflow writes it (`M_i mu_i / (m_i lnΛ)`); the original divided by the
  mass at `t = 0`, underestimating the coefficient and `obtain_q` by
  `M_i(t)/M_i(0)`. Checked against the drain time (`Aux`) of real runs: the new
  value matches the one Phaseflow uses to ~1%. The difference was < 1e-3 in a
  Milky Way NSC run, but up to ~35% in a star-cluster run (`mclus6.3`). Pass
  `mass_norm="initial"` for the old value.
* **`earlymasstimecorrection`.** The reference family is now the most massive
  tidally disrupted MS family of the families file (the definition of Bortolas
  2022); the original took the last family with `m_ini <= 2` (`m_ref=2.0`),
  which is a WD family when `mBreak < 2`. Without a families file the old
  choice is kept, and `m_ref=2.0` restores it. The number of progenitors of a
  remnant family now includes the remnants removed by `--bh-fraction` /
  `--low-mass-remn-fraction` (new column `retained` of the families file).
* **Single-mass run.** The comparison run with 1 Msun, 1 Rsun stars is now
  written only with `--single-mass` (the original always wrote it;
  `--no-single-mass` is still accepted and does nothing).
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
* `phaseflow-mass-profile milky-way` uses by default the radial grid of the
  paper (see step 1), so its table is identical to the one of
  `phaseflow-multimass-ic --milky-way`.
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
numerical quadrature, the stellar lifetimes, the population, bin-edge and
capture-radius logic, an end-to-end run of the command-line tools (including
`--mass-edges`, the families file and the Milky Way profile), and the output
readers, the classification of families and the rate calculations on
synthetic Phaseflow runs. The configurations tested and the regression
checks against the original scripts refer mainly to the setup of Bortolas
(2022); the Plummer+cusp profile and the Madau remnant masses are those of
Tang et al. (2023).

## License

MIT (see [LICENSE](LICENSE)). The license does not require a citation, but
please cite Bortolas (2022) if you use the code in a publication (see
[Citing](#citing)).
