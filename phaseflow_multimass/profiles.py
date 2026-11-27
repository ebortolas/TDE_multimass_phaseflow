"""Initial density profiles and enclosed-mass tables.

Phaseflow reads the initial density of each family from a two-column text
file ``r  M(<r)``. A multi-mass model is built in two steps:

1. Tabulate the *total* stellar mass profile (:func:`enclosed_mass`) and save
   it, by convention to ``encmass_total.ic`` (:func:`save_mass_profile`).
2. Give each family the same shape, scaled by its mass fraction
   (:func:`split_mass_profile`). This makes the initial conditions unsegregated.

Two analytic models are available. :func:`milky_way_density` gives a Sersic
bulge plus a Sersic nuclear star cluster, the model of Bortolas (2022,
arXiv:2201.08397); it uses ``agama`` if installed and otherwise the local
models of :mod:`phaseflow_multimass.densities`. :func:`plummer_cusp_density`
gives a Plummer cluster with a central cusp around an intermediate-mass
black hole, as in Tang et al. (2023, arXiv:2312.11887).
"""

import numpy as np
from scipy import integrate

# ============================================================================ #
# Generic helpers
# ============================================================================ #


def enclosed_mass(density, r, r_inner=1e-10):
    """Integrate a spherical density to the enclosed mass ``M(<r)``.

    Parameters
    ----------
    density : callable
        ``rho(r)`` for scalar ``r``, in units of mass per unit volume.
    r : array_like
        Radii where ``M(<r)`` is evaluated.
    r_inner : float
        Lower integration limit (avoids the singularity of cuspy models at 0).

    Returns
    -------
    ndarray
        ``M(<r) = ∫ 4 π r'^2 rho(r') dr'`` from ``r_inner`` to ``r``.
    """
    integrand = lambda x: 4.0 * np.pi * x * x * density(x)
    return np.array([integrate.quad(integrand, r_inner, ri)[0] for ri in np.atleast_1d(r)])


def save_mass_profile(fname, r, mass, header=""):
    """Write an ``r  M(<r)`` table that Phaseflow can read as a ``density=`` file."""
    np.savetxt(fname, np.c_[r, mass], header=header)


def load_mass_profile(fname):
    """Read an ``r  M(<r)`` table. Returns ``(r, M)``."""
    r, mass = np.loadtxt(fname, unpack=True)
    return r, mass


def split_mass_profile(r, mass, fractions, prefix="encmass_", suffix=".ic"):
    """Write one scaled copy of the total profile per family.

    Parameters
    ----------
    r, mass : ndarray
        Total enclosed-mass profile.
    fractions : sequence of float
        Mass fraction of each family; see
        :meth:`~phaseflow_multimass.populations.MassFamilies.mass_fractions`.
    prefix, suffix : str
        Family ``i`` is written to ``f"{prefix}{i}{suffix}"``.

    Returns
    -------
    list of str
        The names of the files written, in family order.
    """
    names = []
    for i, frac in enumerate(fractions):
        fname = f"{prefix}{i}{suffix}"
        np.savetxt(fname, np.c_[r, mass * frac])
        names.append(fname)
    return names


# ============================================================================ #
# Analytic profiles known to Agama/Phaseflow
# ============================================================================ #

def parse_density_params(tokens):
    """Turn ``["gamma=1.5", "scaleRadius=10"]`` into ``{"gamma": "1.5", "scaleRadius": "10"}``.

    Values stay strings, so they are written to the ``.ini`` file exactly as given.
    """
    params = {}
    for tok in tokens:
        key, sep, val = tok.partition("=")
        if not sep or not key or not val:
            raise ValueError(f"Density parameter {tok!r} is not of the form KEY=VALUE")
        params[key.strip()] = val.strip()
    return params


def _use_agama(backend):
    """Return True to use agama, False for the local models of :mod:`.densities`."""
    if backend not in ("auto", "agama", "local"):
        raise ValueError(f"backend must be 'auto', 'agama' or 'local', not {backend!r}")
    if backend == "local":
        return False
    try:
        import agama  # noqa: F401
        return True
    except ImportError:
        if backend == "agama":
            raise
        return False


def analytic_density(name, mass, params, backend="auto"):
    """Return the density of an analytic profile, checking name and parameters.

    Parameters
    ----------
    name : str
        Agama density type, e.g. ``"Dehnen"``, ``"Plummer"``, ``"Sersic"``,
        ``"Spheroid"``, ``"Nuker"``.
    mass : float
        Total mass (code units).
    params : dict
        Other parameters (code units), e.g. ``{"gamma": "1.5", "scaleRadius": "10"}``.
    backend : {"auto", "agama", "local"}
        ``"auto"`` uses agama if it is installed and otherwise the local
        models of :mod:`phaseflow_multimass.densities` (Dehnen, Plummer,
        Spheroid, Sersic), which follow Agama's definitions and checks.

    Returns
    -------
    agama.Density or densities.LocalDensity
        Both have ``density(points)``, ``enclosedMass(r)`` and ``totalMass()``.

    Raises
    ------
    ImportError
        If agama is needed (``backend="agama"``, or a model not available
        locally) but not installed.
    ValueError
        If the profile name or one of the parameters is not accepted.
    """
    if _use_agama(backend):
        import agama
        try:
            return agama.Density(type=name, mass=mass, **params)
        except Exception as exc:   # agama raises a generic RuntimeError
            raise ValueError(f"Agama rejected density={name} with {params}: {exc}") from None
    from .densities import local_density
    try:
        return local_density(name, mass, **params)
    except NotImplementedError as exc:
        raise ImportError(f"agama is not installed and {exc}") from None
    except ValueError as exc:
        raise ValueError(f"density={name} with {params} not accepted: {exc}") from None


# ============================================================================ #
# Milky Way: Sersic bulge + Sersic nuclear star cluster
# ============================================================================ #

#: Default Milky Way parameters: mass [Msun], Sersic scale radius [pc], Sersic index.
MW_BULGE = dict(mass=9.1e9, scaleRadius=1040.0, sersicIndex=1.3)
MW_NSC = dict(mass=4.0e7, scaleRadius=6.0, sersicIndex=2.0)


def milky_way_density(nsc_sersic_index=None, bulge=None, nsc=None, include_bulge=True,
                      include_nsc=True, backend="auto"):
    """Return the density of a Milky Way-like bulge plus nuclear star cluster.

    The defaults are a Sersic bulge with ``M = 9.1e9 Msun``,
    ``R_s = 1040 pc`` and ``n = 1.3``, and a Sersic NSC with
    ``M = 4e7 Msun``, ``R_s = 6 pc`` and ``n = 2``.

    Parameters
    ----------
    nsc_sersic_index : float, optional
        Replaces the NSC Sersic index (the ``--compact-nsc`` option of the
        original script). Bortolas (2022) used n = 2, 3 and 5.
    bulge, nsc : dict, optional
        Replace any of the default parameters (``mass``, ``scaleRadius``,
        ``sersicIndex``).
    include_bulge, include_nsc : bool
        Which components to include.
    backend : {"auto", "agama", "local"}
        ``"auto"`` uses agama if installed, otherwise the local deprojected
        Sersic models of :mod:`phaseflow_multimass.densities`. The enclosed
        mass of the two agrees to better than 1e-3 (Agama interpolates the
        deprojected profile on 32 points, the local model on 600).

    Returns
    -------
    agama.Density or densities.CompositeDensity
    """

    bulge_par = {**MW_BULGE, **(bulge or {})}
    nsc_par = {**MW_NSC, **(nsc or {})}
    if nsc_sersic_index is not None:
        nsc_par["sersicIndex"] = nsc_sersic_index
    pars = ([bulge_par] if include_bulge else []) + ([nsc_par] if include_nsc else [])
    if not pars:
        raise ValueError("At least one component must be included")
    if _use_agama(backend):
        import agama  # imported here so the rest of the package works without agama
        comps = [agama.Density(type="Sersic", **p) for p in pars]
        return comps[0] if len(comps) == 1 else agama.Density(*comps)
    from .densities import CompositeDensity, local_density
    comps = [local_density("Sersic", **p) for p in pars]
    return comps[0] if len(comps) == 1 else CompositeDensity(*comps)


def agama_density_function(dens):
    """Turn an ``agama.Density`` (or a local density) into a scalar function ``rho(r)`` along the x axis."""
    if hasattr(dens, "rho"):        # local density (densities.LocalDensity): fast scalar path
        return lambda r: float(dens.rho(float(r)))
    return lambda r: float(dens.density(np.array([[r, 0.0, 0.0]]))[0])


# ============================================================================ #
# Plummer cluster with a central cusp around an IMBH
# ============================================================================ #

def plummer_core_density(mcluster):
    """Core density [Msun/pc^3] of the Plummer cluster: ``rho_c = 1.7e3 (M/1e5)^2``."""
    return 1.7e3 * (mcluster * 1e-5) ** 2


def plummer_mass_from_core_density(rho_c):
    """Cluster mass for a given core density; the inverse of :func:`plummer_core_density`."""
    return np.sqrt(rho_c / 1.7e3) * 1e5


def plummer_radius(mcluster):
    """Plummer scale radius [pc]: ``a = (3 M / (4 π rho_c))^(1/3)``."""
    return (3.0 * mcluster / (4.0 * np.pi * plummer_core_density(mcluster))) ** (1.0 / 3.0)


def cusp_influence_radius(mbh, mcluster, a, gamma):
    """Radius of the BH cusp: ``((3-γ)/(6-γ))^(1/3) (M_bh/M)^(1/3) a``."""
    return ((3.0 - gamma) / (6.0 - gamma)) ** (1.0 / 3.0) * (mbh / mcluster) ** (1.0 / 3.0) * a


def plummer_cusp_density(mcluster, mbh, gamma=1.75, rho_c=None):
    """Plummer sphere plus a ``r^-gamma`` cusp inside the BH influence radius.

    ``rho(r) = rho_c (1 + r²/a²)^(-5/2) + rho_c (R_i/r)^γ exp(-(r/a)²)``

    Parameters
    ----------
    mcluster : float or None
        Cluster mass [Msun]. Ignored if ``rho_c`` is given.
    mbh : float
        Black hole mass [Msun].
    gamma : float
        Logarithmic slope of the cusp. The default 1.75 is the
        Bahcall-Wolf value.
    rho_c : float, optional
        Core density [Msun/pc^3]. If given, the cluster mass follows from
        :func:`plummer_mass_from_core_density`.

    Returns
    -------
    density : callable
        ``rho(r)`` [Msun/pc^3].
    mcluster : float
        The cluster mass that was used.
    """
    if rho_c is None:
        rho_c = plummer_core_density(mcluster)
    else:
        mcluster = plummer_mass_from_core_density(rho_c)
    # NOTE: piero_ic.py used the truncated exponents 0.333333 (here) and 0.3333
    # (in the influence radius) instead of 1/3. The relative change in the
    # profile is below ~1e-3.
    a = (3.0 * mcluster / (rho_c * 4.0 * np.pi)) ** (1.0 / 3.0)
    r_i = cusp_influence_radius(mbh, mcluster, a, gamma)

    def density(r):
        return (rho_c / (1.0 + r ** 2 / a ** 2) ** 2.5
                + rho_c * (r_i / r) ** gamma * np.exp(-(r / a) ** 2))

    return density, mcluster


# ============================================================================ #
# Reference profiles
# ============================================================================ #

def stone2018_density(r, gamma, mbh, r_break=1e-2):
    """Power-law density fit of Stone et al. (2018), used for comparison plots.

    ``rho(r) = rho_0 r^-gamma`` for ``r > r_break`` [pc], flattening to
    ``r^-0.5`` inside it, with
    ``rho_0 = 0.617^gamma 10^6.32 (M_bh/1e6)^(-1.05 + 0.425 gamma)`` [Msun/pc^3].
    """
    r = np.asarray(r, dtype=float)
    rho0 = (0.617 ** gamma) * 10 ** 6.32 * (mbh * 1e-6) ** (-1.05 + 0.425 * gamma)
    inner = rho0 * r_break ** -gamma * (r / r_break) ** -0.5
    return np.where(r > r_break, rho0 * r ** -gamma, inner)
