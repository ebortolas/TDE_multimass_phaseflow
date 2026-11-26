"""Physical constants and the N-body-like unit system used by Phaseflow.

Phaseflow works in units where the gravitational constant is ``G = 1``. Here
the length and mass units are chosen freely (by default 1 pc and 1 Msun),
and the time and velocity units follow from them. With the defaults,

* time unit     ``t0 ~= 1.492e-2 Gyr`` (about 14.9 Myr),
* velocity unit ``v0 ~= 6.56e-2 km/s``.

All the astrophysical functions in this package work in pc, Msun and solar
radii. Convert to code units with :class:`CodeUnits` only when writing the
Phaseflow input files.
"""

from dataclasses import dataclass

import numpy as np

# --- SI constants (the values used in the original scripts) -----------------
G_SI = 6.67408e-11          #: gravitational constant [m^3 kg^-1 s^-2]
PC_M = 3.0857e16            #: parsec [m]
MSUN_KG = 1.98855e30        #: solar mass [kg]
C_SI = 299792458.0          #: speed of light [m/s]
YR_S = 365.0 * 24.0 * 3600.0  #: year [s] (365-day year, as in the original code)
GYR_S = 1.0e9 * YR_S        #: gigayear [s]

#: Solar radius expressed in parsec.
RSUN_PC = 2.2567e-8

#: Speed of light in units where G = 1, length = 1 pc, mass = 1 Msun.
C_PC_MSUN = C_SI / np.sqrt(G_SI * MSUN_KG / PC_M)


@dataclass(frozen=True)
class CodeUnits:
    """Phaseflow code units (``G = 1``) defined by a length and a mass unit.

    Parameters
    ----------
    length_pc : float
        Length unit in parsec.
    mass_msun : float
        Mass unit in solar masses.
    """

    length_pc: float = 1.0
    mass_msun: float = 1.0

    @property
    def time_s(self):
        """Time unit in seconds, ``sqrt(l0^3 / (G m0))``."""
        l0 = self.length_pc * PC_M
        m0 = self.mass_msun * MSUN_KG
        return np.sqrt(l0 ** 3 / (G_SI * m0))

    @property
    def time_gyr(self):
        """Time unit in Gyr."""
        return self.time_s / GYR_S

    @property
    def velocity_kms(self):
        """Velocity unit in km/s."""
        return np.sqrt(G_SI * self.mass_msun * MSUN_KG / (self.length_pc * PC_M)) * 1e-3

    @property
    def speed_of_light(self):
        """Speed of light in code units."""
        return C_SI * 1e-3 / self.velocity_kms

    def gyr_to_code(self, t_gyr):
        """Convert a time in Gyr to code units."""
        return np.asarray(t_gyr) / self.time_gyr

    def code_to_gyr(self, t_code):
        """Convert a time in code units to Gyr."""
        return np.asarray(t_code) * self.time_gyr


#: Default units: 1 pc, 1 Msun, G = 1.
DEFAULT_UNITS = CodeUnits()

#: Time unit of the default system in Gyr (about 0.01492). The original
#: notebooks used the rounded value 1.5e-2.
T0_GYR = DEFAULT_UNITS.time_gyr


def gravitational_radius_pc(mbh):
    """Gravitational radius ``G M / c^2`` of a black hole, in pc.

    Parameters
    ----------
    mbh : float or array_like
        Black hole mass in Msun.
    """
    return np.asarray(mbh) / C_PC_MSUN ** 2
