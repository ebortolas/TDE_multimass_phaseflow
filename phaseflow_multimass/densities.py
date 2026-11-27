"""Spherical density models computed without Agama.

Local versions of the Agama density models used by the package, with the same
definitions, parameter names, defaults and checks as Agama
(``src/potential_spheroid.cpp``, ``potential_dehnen.cpp``,
``potential_factory.cpp``), so that the initial conditions can be built when
agama is not installed:

* ``Dehnen``: ``rho = M (3-γ) a / (4π r^γ (r+a)^(4-γ))`` (Dehnen 1993);
* ``Plummer``: ``rho = 3M / (4π a³) (1 + r²/a²)^(-5/2)``;
* ``Spheroid``: ``rho = rho_0 (r/a)^-γ (1 + (r/a)^α)^((γ-β)/α) exp[-(r/r_cut)^ξ]``;
* ``Sersic``: the spherical deprojection of
  ``Σ(R) = Σ_0 exp[-b (R/R_e)^(1/n)]``, with ``b`` such that ``R_e`` holds
  half of the projected mass.

All models are normalised by their total mass and are spherical (axis ratios
must be 1). Each object has the methods of ``agama.Density`` used by the
package: ``density(points)``, ``enclosedMass(r)`` and ``totalMass()``. Other
Agama models (King, Nuker, NFW, ...) are not available locally.

Agama tabulates the deprojected Sersic profile on 32 points and interpolates
it; here it is computed on a finer grid, so the two agree to ~1e-4 (see
``tests/test_densities.py``).
"""

import math

import numpy as np
from scipy import integrate, interpolate, special

# Parameter names, Agama aliases and defaults of each model (lower case keys).
_ALIASES = {"rscale": "scaleradius", "p": "axisratioy", "q": "axisratioz", "xi": "cutoffstrength"}
_PARAMS = {
    "dehnen": {"scaleradius": 1.0, "gamma": 1.0, "axisratioy": 1.0, "axisratioz": 1.0},
    "plummer": {"scaleradius": 1.0},
    "spheroid": {"scaleradius": 1.0, "alpha": 1.0, "beta": 4.0, "gamma": 1.0,
                 "outercutoffradius": np.inf, "cutoffstrength": 2.0,
                 "axisratioy": 1.0, "axisratioz": 1.0},
    "sersic": {"scaleradius": 1.0, "sersicindex": 4.0, "axisratioy": 1.0, "axisratioz": 1.0},
}
LOCAL_MODELS = ("Dehnen", "Plummer", "Spheroid", "Sersic")


class LocalDensity:
    """Base class: a spherical density ``rho(r)`` with the agama.Density methods used here."""

    def rho(self, r):
        """Density at radius ``r`` (array)."""
        raise NotImplementedError

    def density(self, points):
        """Density at Cartesian points of shape ``(N, 3)`` or ``(3,)``, as ``agama.Density.density``."""
        pts = np.asarray(points, dtype=float)
        r = np.sqrt(np.sum(pts ** 2, axis=-1))
        return self.rho(r)

    def enclosedMass(self, r):       # noqa: N802 (agama name)
        """Mass inside radius ``r`` (array)."""
        r = np.atleast_1d(np.asarray(r, dtype=float))
        out = np.array([integrate.quad(lambda x: 4 * np.pi * x ** 2 * self.rho(x), 0, ri,
                                       limit=200, epsrel=1e-10)[0] if ri > 0 else 0.0
                        for ri in r])
        return out

    def totalMass(self):             # noqa: N802 (agama name)
        """Total mass of the model."""
        return self.mass


class Dehnen(LocalDensity):
    """Dehnen (1993) model; ``0 <= gamma <= 2`` as in Agama."""

    def __init__(self, mass, scaleRadius=1.0, gamma=1.0):          # noqa: N803
        if not scaleRadius > 0:
            raise ValueError("Dehnen potential: scale radius must be positive")
        if gamma < 0 or gamma > 2:
            raise ValueError("Dehnen potential: gamma must lie in the range [0:2]")
        self.mass, self.a, self.gamma = float(mass), float(scaleRadius), float(gamma)

    def rho(self, r):
        r = np.asarray(r, dtype=float)
        g, a = self.gamma, self.a
        return self.mass * (3 - g) * a / (4 * np.pi) * r ** -g * (r + a) ** (g - 4)

    def enclosedMass(self, r):       # noqa: N802
        r = np.asarray(r, dtype=float)
        return self.mass * (r / (r + self.a)) ** (3 - self.gamma)


class Plummer(LocalDensity):
    """Plummer sphere."""

    def __init__(self, mass, scaleRadius=1.0):                     # noqa: N803
        if not scaleRadius > 0:
            raise ValueError("Plummer potential: scale radius must be positive")
        self.mass, self.a = float(mass), float(scaleRadius)

    def rho(self, r):
        r = np.asarray(r, dtype=float)
        return 3 * self.mass / (4 * np.pi * self.a ** 3) * (1 + (r / self.a) ** 2) ** -2.5

    def enclosedMass(self, r):       # noqa: N802
        r = np.asarray(r, dtype=float)
        return self.mass * r ** 3 / (r ** 2 + self.a ** 2) ** 1.5


class Spheroid(LocalDensity):
    """Double power law with an optional exponential cutoff (Agama ``Spheroid``)."""

    def __init__(self, mass, scaleRadius=1.0, alpha=1.0, beta=4.0, gamma=1.0,   # noqa: N803
                 outerCutoffRadius=np.inf, cutoffStrength=2.0):
        if not scaleRadius > 0:
            raise ValueError("Spheroid scale radius must be positive")
        if not outerCutoffRadius > 0:
            raise ValueError("Spheroid outer cutoff radius must be positive (or infinite)")
        if not alpha > 0:
            raise ValueError("Spheroid parameter alpha must be positive")
        if not (beta > 2 or np.isfinite(outerCutoffRadius)):
            raise ValueError("Spheroid outer slope beta must be greater than 2, "
                             "or a cutoff radius must be provided")
        if not gamma < 3:
            raise ValueError("Spheroid inner slope gamma must be less than 3")
        if not gamma <= beta:
            raise ValueError("Spheroid inner slope gamma should not exceed the outer slope beta")
        if not cutoffStrength > 0 and np.isfinite(outerCutoffRadius):
            raise ValueError("Spheroid cutoff strength must be positive")
        self.mass, self.a = float(mass), float(scaleRadius)
        self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)
        self.rcut, self.xi = float(outerCutoffRadius), float(cutoffStrength)
        self.norm = 1.0
        if np.isfinite(self.rcut):
            # 4π a³ ∫ x² rho(x a) dx, integrated in ln x
            m1 = integrate.quad(lambda lx: 4 * np.pi * np.exp(3 * lx) * self.a ** 3
                                * self._shape(np.exp(lx) * self.a), -50, np.log(self.rcut / self.a) + 10,
                                limit=500, epsrel=1e-10)[0]
        elif self.beta <= 3:
            raise ValueError("Spheroid model has infinite mass (provide densityNorm instead)")
        else:
            al, be, ga = self.alpha, self.beta, self.gamma
            m1 = (4 * np.pi * self.a ** 3 * special.gamma((be - 3) / al)
                  * special.gamma((3 - ga) / al) / special.gamma((be - ga) / al) / al)
        self.norm = self.mass / m1

    def _shape(self, r):
        x = np.asarray(r, dtype=float) / self.a
        out = x ** -self.gamma * (1 + x ** self.alpha) ** ((self.gamma - self.beta) / self.alpha)
        if np.isfinite(self.rcut):
            out = out * np.exp(-(np.asarray(r) / self.rcut) ** self.xi)
        return out

    def rho(self, r):
        return self.norm * self._shape(r)


def sersic_b(n):
    """Sersic constant ``b(n)``: ``R_e`` holds half of the projected mass (``γ(2n, b) = Γ(2n)/2``)."""
    return special.gammaincinv(2 * n, 0.5)


class Sersic(LocalDensity):
    """Spherical deprojection of a Sersic profile (Agama ``Sersic``); ``n >= 0.5``.

    ``rho(r) = Σ_0 b / (π n R_e) s^((1-n)/n) ∫_0^∞ (cosh x)^(1/n-1) exp[-b s^(1/n) (cosh x)^(1/n)] dx``
    with ``s = r/R_e``, i.e. the Abel deprojection written as in Agama. The
    integral is tabulated on a fine logarithmic grid (1500 points from
    ``r = R_e e^(-40 n)`` to where ``rho ~ e^-300``) and interpolated with a
    log-log spline, extrapolated as a power law inside and set to 0 outside.
    """

    _MAX_EXP = 100.0

    def __init__(self, mass, scaleRadius=1.0, sersicIndex=4.0):    # noqa: N803
        n = float(sersicIndex)
        b = sersic_b(n) if n > 0 else np.nan
        if not (n >= 0.5) or not np.isfinite(b):
            raise ValueError("Sersic index n should be larger than 0.5")
        if not scaleRadius > 0:
            raise ValueError("Sersic scale radius must be positive")
        self.mass, self.re, self.n, self.b = float(mass), float(scaleRadius), n, b
        self.sigma0 = self.mass / (2 * np.pi * self.re ** 2 * n * special.gamma(2 * n) * b ** (-2 * n))
        # grid in y = ln(r/Re)/n, as in Agama but wider and much finer; it reaches the
        # radius where rho ~ exp(-3 MAX_EXP), beyond which the density is set to 0
        self._y = np.linspace(-40.0, np.log(3 * self._MAX_EXP / b), 1500)
        self._lrho = np.log(self._rho_exact(self.re * np.exp(n * self._y)))
        self._spline = interpolate.CubicSpline(self._y, self._lrho)
        # plain-Python copies for fast scalar evaluation (enclosed_mass calls rho(r) one r at a time)
        self._yl, self._c = self._y.tolist(), self._spline.c.T.tolist()
        self._y0, self._dy = float(self._y[0]), float(self._y[1] - self._y[0])

    def _rho_exact(self, r):
        r = np.atleast_1d(np.asarray(r, dtype=float))
        n, b = self.n, self.b
        k = b * (r / self.re) ** (1 / n)
        # the integrand is negligible once k (cosh x)^(1/n) > MAX_EXP
        lz = n * np.log(self._MAX_EXP / k)          # ln of cosh(xmax)
        xmax = np.where(lz > 20, lz + np.log(2.0),
                        np.arccosh(np.exp(np.clip(lz, 1e-12, 20))))
        if n > 1:   # beyond this the factor (cosh x)^(1/n-1) < exp(-MAX_EXP)
            xmax = np.minimum(xmax, self._MAX_EXP * n / (n - 1))

        def f(t):
            x = t * xmax
            z = np.cosh(x) ** (1 / n)
            return xmax * z / np.cosh(x) * np.exp(-k * z)

        val = integrate.quad_vec(f, 0.0, 1.0, epsrel=1e-11, epsabs=0, limit=400)[0]
        return self.sigma0 * b / (np.pi * n * self.re) * (r / self.re) ** ((1 - n) / n) * val

    def _rho_scalar(self, r):
        if r > 0:
            y = math.log(r / self.re) / self.n
            i = int((y - self._y0) / self._dy)
            if 0 <= i < len(self._c):
                c3, c2, c1, c0 = self._c[i]
                t = y - self._yl[i]
                return math.exp(((c3 * t + c2) * t + c1) * t + c0)
            return float(self.rho(np.array([r]))[0])
        return 0.0

    def rho(self, r):
        if isinstance(r, (float, int)):
            return self._rho_scalar(float(r))
        r = np.asarray(r, dtype=float)
        scalar = r.ndim == 0
        r = np.atleast_1d(r)
        out = np.zeros_like(r)
        y = np.log(np.where(r > 0, r, np.nan) / self.re) / self.n
        inside = (y >= self._y[0]) & (y <= self._y[-1])
        out[inside] = np.exp(self._spline(y[inside]))
        low = y < self._y[0]        # r < Re exp(-40 n): power-law extrapolation
        if np.any(low):
            slope = self._spline(self._y[0], 1)
            out[low] = np.exp(self._lrho[0] + slope * (y[low] - self._y[0]))
        return out[0] if scalar else out

    def enclosedMass(self, r):       # noqa: N802
        # integrate in ln r: the spline is smooth in log space
        r = np.atleast_1d(np.asarray(r, dtype=float))
        f = lambda lr: 4 * math.pi * math.exp(3 * lr) * self._rho_scalar(math.exp(lr))   # noqa: E731
        lo = np.log(self.re) + self.n * self._y[0]
        return np.array([integrate.quad(f, lo, np.log(ri), limit=400, epsrel=1e-10)[0]
                         if ri > 0 else 0.0 for ri in r])


class CompositeDensity(LocalDensity):
    """Sum of several local densities (as ``agama.Density(*components)``)."""

    def __init__(self, *components):
        self.components = components
        self.mass = sum(c.totalMass() for c in components)

    def rho(self, r):
        out = self.components[0].rho(r)
        for c in self.components[1:]:
            out = out + c.rho(r)
        return out

    def enclosedMass(self, r):       # noqa: N802
        return sum(c.enclosedMass(r) for c in self.components)


_CLASSES = {"dehnen": Dehnen, "plummer": Plummer, "spheroid": Spheroid, "sersic": Sersic}
_KWARG = {"scaleradius": "scaleRadius", "gamma": "gamma", "alpha": "alpha", "beta": "beta",
          "outercutoffradius": "outerCutoffRadius", "cutoffstrength": "cutoffStrength",
          "sersicindex": "sersicIndex"}


def local_density(type, mass, **params):                 # noqa: A002 (agama keyword)
    """Build a local density model with Agama's calling convention.

    ``local_density(type="Dehnen", mass=1e8, gamma="1.5", scaleRadius="10")``
    mirrors ``agama.Density(type=..., mass=..., ...)``: parameter names are
    case-insensitive, Agama's aliases (``rscale``, ``p``, ``q``, ``xi``) are
    accepted and values may be strings.

    Raises
    ------
    NotImplementedError
        If the model exists in Agama but not locally (e.g. King, Nuker, NFW).
    ValueError
        If a parameter is unknown, not a number or out of range, or the axis
        ratios differ from 1.
    """
    key = str(type).lower()
    if key not in _PARAMS:
        raise NotImplementedError(
            f"density model {type!r} is not available without agama (local models: "
            + ", ".join(LOCAL_MODELS) + ")")
    allowed = _PARAMS[key]
    values = {}
    for name, val in params.items():
        k = _ALIASES.get(name.lower(), name.lower())
        if k not in allowed:
            raise ValueError(f"Unknown parameter {name}")
        try:
            values[k] = float(val)
        except (TypeError, ValueError):
            raise ValueError(f"parameter {name}={val!r} is not a number") from None
    for k in ("axisratioy", "axisratioz"):
        if values.pop(k, 1.0) != 1.0:
            raise ValueError("only spherical models (axis ratios = 1) are available without agama")
    kwargs = {_KWARG[k]: v for k, v in values.items()}
    return _CLASSES[key](float(mass), **kwargs)
