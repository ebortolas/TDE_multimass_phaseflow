"""Initial mass functions (IMFs).

The IMF is a continuous broken power law,

    dN/dm = A * c_i * m^(-alpha_i)    for  m_i <= m < m_{i+1},

where the coefficients ``c_i`` make the function continuous at the break
masses and ``A`` normalises it to one object between ``m_min`` and ``m_max``.
Bin integrals are computed analytically, so no numerical quadrature is
needed. The original code used ``scipy.integrate.quad``, and the two agree to
about 1e-12.
"""

import numpy as np

#: Default IMF mass limits [Msun] used in the original runs.
MMIN_DEFAULT = 0.07
MMAX_DEFAULT = 150.0


def _power_integral(a, b, p):
    """Return the integral of ``m**p`` from ``a`` to ``b``. ``p = -1`` gives a logarithm."""
    if np.isclose(p, -1.0):
        return np.log(b / a)
    return (b ** (p + 1.0) - a ** (p + 1.0)) / (p + 1.0)


class BrokenPowerLawIMF:
    """Continuous, normalised broken power-law initial mass function.

    Parameters
    ----------
    slopes : sequence of float
        Power-law indices ``alpha_i`` (with ``dN/dm ∝ m^-alpha_i``) of the
        ``n`` segments.
    mass_limits : sequence of float
        The ``n + 1`` masses ``[m_min, m_break_1, ..., m_max]`` (Msun) that
        bound the segments.

    Examples
    --------
    >>> imf = BrokenPowerLawIMF.kroupa()
    >>> round(imf.number_between(imf.mmin, imf.mmax), 12)
    1.0
    """

    def __init__(self, slopes, mass_limits):
        self.slopes = np.atleast_1d(np.asarray(slopes, dtype=float))
        self.mass_limits = np.atleast_1d(np.asarray(mass_limits, dtype=float))
        if len(self.mass_limits) != len(self.slopes) + 1:
            raise ValueError("mass_limits must have len(slopes) + 1 entries")
        if np.any(np.diff(self.mass_limits) <= 0):
            raise ValueError("mass_limits must be strictly increasing")

        # continuity coefficients: c_0 = 1, c_i = c_{i-1} * m_i^(alpha_i - alpha_{i-1})
        coeff = np.ones_like(self.slopes)
        for i in range(1, len(self.slopes)):
            coeff[i] = coeff[i - 1] * self.mass_limits[i] ** (self.slopes[i] - self.slopes[i - 1])
        total = sum(c * _power_integral(lo, hi, -s) for c, s, lo, hi in
                    zip(coeff, self.slopes, self.mass_limits[:-1], self.mass_limits[1:]))
        self._coeff = coeff / total

    # ------------------------------------------------------------------ #
    @classmethod
    def kroupa(cls, mmin=MMIN_DEFAULT, mmax=MMAX_DEFAULT, mbreak=0.5):
        """Kroupa (2001)-like IMF: slope 1.3 below ``mbreak``, 2.3 above it."""
        return cls([1.3, 2.3], [mmin, mbreak, mmax])

    @classmethod
    def top_heavy(cls, slope, mchange=0.5, mmin=MMIN_DEFAULT, mmax=MMAX_DEFAULT):
        """Top-heavy IMF: slope 1.3 below ``mchange`` and ``slope`` above it."""
        return cls([1.3, slope], [mmin, mchange, mmax])

    # ------------------------------------------------------------------ #
    @property
    def mmin(self):
        """Lower mass limit [Msun]."""
        return self.mass_limits[0]

    @property
    def mmax(self):
        """Upper mass limit [Msun]."""
        return self.mass_limits[-1]

    def __repr__(self):
        return (f"BrokenPowerLawIMF(slopes={self.slopes.tolist()}, "
                f"mass_limits={self.mass_limits.tolist()})")

    def __call__(self, m):
        """Return the normalised ``dN/dm`` at mass ``m``. It is zero outside ``[mmin, mmax]``."""
        m = np.asarray(m, dtype=float)
        out = np.zeros_like(m)
        for i, (c, s) in enumerate(zip(self._coeff, self.slopes)):
            lo, hi = self.mass_limits[i], self.mass_limits[i + 1]
            sel = (m >= lo) & ((m < hi) if i < len(self.slopes) - 1 else (m <= hi))
            out[sel] = c * m[sel] ** (-s)
        return out

    def _integral(self, a, b, extra_power):
        a = np.clip(np.asarray(a, dtype=float), self.mmin, self.mmax)
        b = np.clip(np.asarray(b, dtype=float), self.mmin, self.mmax)
        a, b = np.broadcast_arrays(a, b)
        out = np.zeros(a.shape)
        for i, (c, s) in enumerate(zip(self._coeff, self.slopes)):
            lo = np.clip(a, self.mass_limits[i], self.mass_limits[i + 1])
            hi = np.clip(b, self.mass_limits[i], self.mass_limits[i + 1])
            ok = hi > lo
            out[ok] += c * _power_integral(lo[ok], hi[ok], extra_power - s)
        return out if out.ndim else float(out)

    def number_between(self, a, b):
        """Fraction of objects with mass between ``a`` and ``b``.

        This replaces ``MF_count_minmax`` from the original code. Arrays work
        element by element.
        """
        return self._integral(a, b, 0.0)

    def mass_between(self, a, b):
        """Mass (per object of the whole IMF) in stars between ``a`` and ``b``."""
        return self._integral(a, b, 1.0)

    def mean_mass(self):
        """Mean stellar mass of the IMF [Msun]."""
        return self.mass_between(self.mmin, self.mmax)
