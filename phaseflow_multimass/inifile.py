"""Writers for Phaseflow ``.ini`` parameter files.

A Phaseflow multi-component ``.ini`` file has one numbered section per mass
family and one ``[PhaseFlow]`` section with the global parameters::

    [0]
    density=encmass_0.ic
    Mstar=0.08803813232474
    captureRadius=9.44233370000513e-08
    captureRadiusScalingExp=0.33333333333333
    captureMassFraction=3.00000000000000e-01

    [1]
    ...

    [PhaseFlow]
    initBH=true
    ...

The number formats are the same as in the original scripts, except
``captureRadiusScalingExp``: it is now written with 14 decimals
(``0.33333333333333``) instead of 5 (``0.33333``).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class PhaseflowSettings:
    """Global ``[PhaseFlow]`` parameters, in code units.

    Attributes
    ----------
    mbh : float
        Initial black hole mass.
    coulomb_log : float
        Coulomb logarithm.
    eps : float
        Accuracy parameter of the time integration (energy conservation).
    grid_size_df : int
        Number of points of the logarithmic grid on which the distribution
        function is sampled.
    time_total : float
        Total integration time.
    time_out : float
        Interval between output snapshots.
    file_out : str
        Prefix of the output files.
    rmax : float, optional
        Outer radius of the grid. Not written if None.
    """

    mbh: float
    coulomb_log: float
    eps: float
    grid_size_df: int
    time_total: float
    time_out: float
    file_out: str
    rmax: float = None


def density_spec(name, params):
    """Build the analytic-density lines of a family section.

    Parameters
    ----------
    name : str
        Name of a density profile known to Agama/Phaseflow, e.g. ``"Dehnen"``.
    params : dict
        Parameters of the profile, e.g. ``{"gamma": "1.5", "scaleRadius": "10"}``,
        in code units. They are written verbatim, in order. ``mass`` must not
        be among them: :func:`write_species` writes each family's mass.

    Returns
    -------
    str
        E.g. ``"density=Dehnen\\ngamma=1.5\\nscaleRadius=10\\n"``.
    """
    if any(k.lower() == "mass" for k in params):
        raise ValueError("'mass' is set per family; give the total mass separately")
    return "density=%s\n" % name + "".join("%s=%s\n" % (k, v) for k, v in params.items())


def write_species(fname, mstar, capture_radius, capture_exponent, capture_mass_fraction,
                  density_files=None, density_spec=None, masses=None,
                  source_rate=None, source_radius=None, first_index=0, append=False):
    """Write the per-family sections of a Phaseflow ``.ini`` file.

    There are two ways to give the initial density of each family:

    * ``density_files``: one ``r M(<r)`` file per family, written as
      ``density=<file>``. This is what the IC script uses.
    * ``density_spec`` and ``masses``: an analytic Agama density
      specification, the same for all families, such as
      ``"density=Sersic\\nsersicIndex=2\\nscaleRadius=6\\n"``, followed by a
      ``mass=`` line with each family's total mass.

    Parameters
    ----------
    fname : str
        Output file.
    mstar, capture_radius, capture_exponent, capture_mass_fraction : array_like
        Per-family ``Mstar``, ``captureRadius``, ``captureRadiusScalingExp``
        and ``captureMassFraction``, in code units.
    density_files : sequence of str, optional
        See above.
    density_spec : str, optional
        See above.
    masses : array_like, optional
        See above.
    source_rate, source_radius : array_like, optional
        Per-family star-formation parameters (``sourceRate``,
        ``sourceRadius``), for runs with a stellar source term.
    first_index : int
        Number of the first section. Use it, together with ``append``, to add
        families to an existing file.
    append : bool
        Append to ``fname`` instead of overwriting it.
    """
    n = len(mstar)
    if (density_files is None) == (density_spec is None):
        raise ValueError("Give exactly one of density_files or density_spec")
    if density_spec is not None and masses is None:
        raise ValueError("density_spec requires masses")
    with_source = source_rate is not None
    with open(fname, "a" if append else "w") as out:
        for i in range(n):
            out.write("[%d]\n" % (first_index + i))
            if density_files is not None:
                out.write("density=%s\n" % density_files[i])
            else:
                out.write(density_spec)
                out.write("mass=%.14e\n" % masses[i])
            out.write("Mstar=%.14f\n" % mstar[i])
            if with_source:
                out.write("sourceRate=%.14e\n" % source_rate[i])
                out.write("sourceRadius=%.14e\n" % source_radius[i])
            out.write("captureRadius=%.14e\n" % capture_radius[i])
            out.write("captureRadiusScalingExp=%.14f\n" % capture_exponent[i])
            out.write("captureMassFraction=%.14e\n\n" % capture_mass_fraction[i])


def write_phaseflow_section(fname, settings):
    """Append the global ``[PhaseFlow]`` section to ``fname``.

    The BH is initialised (``initBH``), the potential is self-consistent and
    updated in time, the loss cone is active, and the Chang-Cooper scheme is
    used (``method=2``).
    """
    s = settings
    with open(fname, "a") as out:
        out.write("\n\n[PhaseFlow]\ninitBH=true\nselfGravity=true\nupdatePotential=true\n"
                  "method=2\nlosscone=true\n")
        out.write("Mbh=%.14e\n" % s.mbh)
        out.write("coulombLog=%.14e\n" % s.coulomb_log)
        out.write("eps=%.14e\n" % s.eps)
        if s.rmax is not None:
            out.write("rmax=%.14e\n" % s.rmax)
        out.write("gridSizeDF=%d\n" % s.grid_size_df)
        out.write("timeTotal=%f\n" % s.time_total)
        out.write("timeOut=%f\n" % s.time_out)
        out.write("fileOut=%s\n" % s.file_out)


def write_ini(fname, families_kwargs, settings):
    """Write a complete ``.ini`` file: the family sections, then ``[PhaseFlow]``.

    ``families_kwargs`` is a dict of keyword arguments for :func:`write_species`.
    """
    write_species(fname, **families_kwargs)
    write_phaseflow_section(fname, settings)
