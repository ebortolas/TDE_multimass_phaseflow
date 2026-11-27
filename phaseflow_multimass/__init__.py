"""Multi-mass initial conditions and post-processing for the Phaseflow Fokker-Planck code.

Phaseflow (E. Vasiliev, part of the Agama library) evolves spherical star
clusters around a central black hole with a Fokker-Planck equation, including
loss-cone captures. This package

* builds multi-mass initial conditions: an evolved stellar population with
  main-sequence stars, white dwarfs, neutron stars and black holes, split into
  mass families with their own tidal or capture radii
  (:mod:`~phaseflow_multimass.imf`, :mod:`~phaseflow_multimass.stellar_evolution`,
  :mod:`~phaseflow_multimass.populations`, :mod:`~phaseflow_multimass.profiles`,
  :mod:`~phaseflow_multimass.inifile`, and the ``phaseflow-multimass-ic`` tool);
* reads and analyses the outputs: TDE and capture rates, density profiles,
  loss-cone quantities (:mod:`~phaseflow_multimass.outputs`,
  :mod:`~phaseflow_multimass.analysis`).

The most used names can be imported from the top level.
"""

from .analysis import (compute_avg_event_rate, event_rate_vs_time, get_event_rate,
                       get_flux, get_global_properties, get_noncumul_rate,
                       get_total_event_rate, log_interpolator, log_slope, obtain_diff_coeff,
                       obtain_q, peak_radius, tot_density, tot_mass)
from .imf import BrokenPowerLawIMF
from .outputs import (RunFiles, family_table, find_snapshots, parse_params,
                      read_family_snapshot, read_log_file, read_mass_families,
                      read_param_values)
from .populations import (MassFamilies, assign_capture_radii, complete_mass_edges,
                          generate_families, initial_mass_bins, required_mass_edges)
from .units import T0_GYR, CodeUnits

__version__ = "0.1.0"

#: Reference to cite when using this package (printed by the command-line tools).
__citation__ = ("Bortolas E., 2022, MNRAS, 511, 2885, doi:10.1093/mnras/stac262 "
                "(https://scixplorer.org/abs/2022MNRAS.511.2885B/abstract)")
