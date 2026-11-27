"""Read Phaseflow output files.

A Phaseflow run with output prefix ``<base>`` (``fileOut`` in the ``.ini``
file) writes these files:

* ``<base>.log``: one row per time step. Line 1 is ``#phaseflow`` followed
  by every input parameter as ``key=value`` tokens. Line 2 holds the column
  names::

      Time Phi_star(0) Etotal Ekin Esource Esink Mbh
      Mass0 Mass1 ...  Msource0 Msource1 ...  Msink0 Msink1 ...

  ``MassK`` is the current mass of family K. ``MsinkK`` is the cumulative
  mass that family K has lost into the loss cone; it is negative.

* one snapshot file per output time and per family. Line 1 holds the same
  parameters, line 2 the column names, and line 3 the BH mass at that time
  (``#0  Mbh = ...``)::

      r  M(r)  E=Phi(r)  rho(r)  f(E)  M(E)  h(E)  Trad(E)  rcirc(E)  Lcirc(E)
      VelDispersion  VelDispProj  SurfaceDensity  DeltaE^2  MassFlux
      EnergyFlux  D_RR/R(0)  Aux

Snapshot file names come in three forms, depending on the Phaseflow version
and on the number of families:

====================  ==================================  =================
form                  example                             family id
====================  ==================================  =================
numbered families     ``output_standard_10.0538_3``       ``"3"``
lettered families     ``output_standard_10.0538c``        ``"c"`` (index 2)
single family         ``output_singleM1.00R1.00_10.0538`` ``""``
====================  ==================================  =================

:func:`find_snapshots` detects the form automatically. Every function that
takes a family id accepts any of the three, and also an integer index or
the numbered form for a lettered run (``2`` or ``"2"`` for ``"c"``).
"""

import glob
import os
import re
from typing import NamedTuple

import numpy as np
import pandas as pd

_TIME = r"\d+(?:\.\d*)?(?:[eE][+-]?\d+)?"
_SNAP_RE = re.compile(rf"^(?P<time>{_TIME})(?:_(?P<num>\d+)|(?P<letter>[a-z]))?$")


# ============================================================================ #
# Family identifiers
# ============================================================================ #
def family_index(fam):
    """Convert a family id (``"c"``, ``"3"``, ``3``, ``""`` or ``None``) to a 0-based index."""
    if fam is None or fam == "":
        return 0
    fam = str(fam)
    if fam.isalpha():
        return ord(fam.lower()) - ord("a")
    return int(fam)


def snapshot_filename(basename, timestring, fam):
    """Build the path of the snapshot of family ``fam`` at time ``timestring``.

    Phaseflow names the snapshots by the number of families: no suffix for one
    family, letters ``a``-``z`` for 2 to 26 families, ``_0``, ``_1``, ... for
    more. ``fam`` may be given in any of these forms, or as an integer index:
    if the file in the form of ``fam`` does not exist, the other forms of the
    same index are tried, so that ``1``, ``"1"`` and ``"b"`` all find the
    second family of a lettered run. If no file exists, the path in the form
    of ``fam`` is returned.
    """
    if fam is None or fam == "":
        return basename + timestring
    fam = str(fam)
    idx = family_index(fam)
    stem = basename + timestring
    candidates = [stem + "_" + str(idx)]
    if idx < 26:
        candidates.append(stem + chr(ord("a") + idx))
    if fam.isalpha():
        candidates.reverse()
    if idx == 0:
        candidates.append(stem)          # single-family run
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]


# ============================================================================ #
# Header / parameter parsing
# ============================================================================ #
def _header_tokens(line):
    return line.replace("#", "").split()


def parse_params(line_params):
    """Parse the ``key=value`` tokens of a Phaseflow header line.

    Parameters
    ----------
    line_params : list of str
        Tokens of the first line of a ``.log`` or snapshot file, as returned
        by :func:`read_log_file`.

    Returns
    -------
    dict
        Maps each key to a list of values (as strings) in file order. Per-family
        keys such as ``Mstar`` have one entry per family; global keys such as
        ``Mbh`` or ``coulombLog`` have one entry.
    """
    params = {}
    for tok in line_params:
        if "=" in tok:
            key, val = tok.split("=", 1)
            params.setdefault(key, []).append(val)
    return params


class FamilyParams(NamedTuple):
    """Input parameters of one mass family."""

    mstar: float                 #: object mass ``Mstar``
    capture_radius: float        #: ``captureRadius`` (code units, at t = 0)
    capture_exponent: float      #: ``captureRadiusScalingExp``
    capture_mass_fraction: float  #: ``captureMassFraction``


def read_param_values(line_params, fam):
    """Return the :class:`FamilyParams` of family ``fam`` from a header line.

    The result unpacks like the original tuple:
    ``objMass, capRad, capExp, capMFrac = read_param_values(line_params, fam)``.
    If ``captureRadiusScalingExp`` cannot be parsed, 1/3 is assumed, as in the
    original code.
    """
    idx = family_index(fam)
    p = parse_params(line_params)
    try:
        cap_exp = float(p["captureRadiusScalingExp"][idx])
    except (KeyError, IndexError, ValueError):
        cap_exp = 0.33333
    return FamilyParams(float(p["Mstar"][idx]), float(p["captureRadius"][idx]), cap_exp,
                        float(p["captureMassFraction"][idx]))


def global_param(line_params, key, cast=float):
    """Return a global parameter (for example ``Mbh`` or ``coulombLog``) from a header line."""
    return cast(parse_params(line_params)[key][0])


def family_table(line_params):
    """All per-family parameters as a :class:`pandas.DataFrame`, one row per family."""
    p = parse_params(line_params)
    n = len(p["Mstar"])
    cols = {"Mstar": "mstar", "captureRadius": "capture_radius",
            "captureRadiusScalingExp": "capture_exponent",
            "captureMassFraction": "capture_mass_fraction"}
    data = {new: np.asarray(p[old][:n], dtype=float) for old, new in cols.items() if old in p}
    return pd.DataFrame(data)


# ============================================================================ #
# Readers
# ============================================================================ #
def read_header(fname):
    """Read only the parameter line of a ``.log`` or snapshot file (a list of tokens)."""
    with open(fname) as f:
        return _header_tokens(f.readline())


def read_log_file(logname, nskip=1):
    """Read a Phaseflow ``.log`` file.

    Parameters
    ----------
    logname : str
        Path to the ``.log`` file.
    nskip : int
        Keep only one data row in every ``nskip`` (to thin very long logs).

    Returns
    -------
    df : pandas.DataFrame
        The log table. ``df["Time"]`` is in code units.
    line_params : list of str
        Header tokens; parse them with :func:`parse_params` or
        :func:`read_param_values`.
    """
    with open(logname) as f:
        line_params = _header_tokens(f.readline())
        columns = _header_tokens(f.readline())
        df = pd.read_csv(f, comment="#", sep=r"\s+", header=None, names=columns,
                         skiprows=(lambda i: i % nskip) if nskip > 1 else None)
    return df, line_params


def read_family_snapshot(basename, timestring, fam, return_params=False, return_mbh=False):
    """Read the snapshot of one family at one output time.

    Parameters
    ----------
    basename : str
        Output prefix, i.e. the ``.log`` path without the ``.log`` extension
        (see :func:`find_snapshots`).
    timestring : str
        Time label exactly as it appears in the file name.
    fam : str, int or None
        Family id (see the module docstring).
    return_params : bool
        Also return the :class:`FamilyParams` of this family.
    return_mbh : bool
        Also return the BH mass at this time (``None`` if it is not in the file).

    Returns
    -------
    df : pandas.DataFrame
        The snapshot table, followed by ``mbh`` and/or ``params`` when
        requested, in that order.
    """
    fname = snapshot_filename(basename, timestring, fam)
    with open(fname) as f:
        line_params = _header_tokens(f.readline())
        columns = _header_tokens(f.readline())
        pos = f.tell()
        third = f.readline()
        try:
            mbh = float(third.split("=")[1].split()[0])
        except (IndexError, ValueError):
            mbh = None
            f.seek(pos)
        df = pd.read_csv(f, comment="#", sep=r"\s+", header=None, names=columns)
    out = [df]
    if return_mbh:
        out.append(mbh)
    if return_params:
        out.append(read_param_values(line_params, fam))
    return out[0] if len(out) == 1 else tuple(out)


class RunFiles(NamedTuple):
    """The files of one Phaseflow run, as found by :func:`find_snapshots`."""

    basename: str            #: output prefix (``.log`` path without extension)
    logname: str             #: path to the ``.log`` file
    time_list: np.ndarray    #: time labels (str), sorted by value
    family_list: np.ndarray  #: family ids (str), sorted ("" for single-family runs)


def find_snapshots(pattern, notalphaname=None):
    """Find the log and snapshot files of one Phaseflow run.

    Parameters
    ----------
    pattern : str
        Glob pattern that matches the log and snapshots of exactly one run,
        for example ``"mbreak2_n2/kroupa/output_st*"``.
    notalphaname : bool, optional
        Ignored; kept so that calls written for the original script still
        work. There it told whether the family suffix was numeric (``_3``) or
        a letter (``c``), guessing the run type from ``"standard"``/``"single"``
        in the file name. Here the form is read from the file names: Phaseflow
        uses letters for 2-26 families and ``_<i>`` for more than 26.

    Returns
    -------
    RunFiles
        Unpacks as ``basename, logname, time_list, family_list = find_snapshots(...)``.
        ``time_list`` holds strings, so it can be passed straight to
        :func:`read_family_snapshot`. Convert it with ``time_list.astype(float)``
        to get code units.

    Raises
    ------
    FileNotFoundError
        If the pattern matches no ``.log`` file, or more than one.
    """
    files = glob.glob(pattern)
    logs = [f for f in files if f.endswith(".log")]
    if len(logs) != 1:
        raise FileNotFoundError(
            f"Pattern {pattern!r} matches {len(logs)} .log files; it must match exactly one run.")
    logname = logs[0]
    basename = logname[:-4]
    prefix = os.path.basename(basename)

    times, fams = set(), set()
    for f in files:
        name = os.path.basename(f)
        if f == logname or not name.startswith(prefix):
            continue
        m = _SNAP_RE.match(name[len(prefix):])
        if m is None:
            continue
        times.add(m["time"])
        fams.add(m["num"] or m["letter"] or "")

    time_list = np.array(sorted(times, key=float))
    family_list = np.array(sorted(fams, key=lambda s: (family_index(s), s)))
    return RunFiles(basename, logname, time_list, family_list)


def read_mass_families(fname):
    """Read the table of mass families written by ``phaseflow-multimass-ic``.

    The file (``<ini>_standard_families.dat``) has one row per family, in the
    order of the ``.ini`` sections, and is written by
    :func:`phaseflow_multimass.populations.save_families`.

    Returns
    -------
    pandas.DataFrame
        Columns ``i m_lo m_hi m_ini Mstar kind number mass_frac r_capt_pc
        capt_exp capt_frac retained`` (``retained``, the retained fraction of
        remnants, is missing in files written before 2026-11-27 and is then
        filled with 1). ``m_lo``/``m_hi`` are the bin edges and
        ``m_ini`` the bin centre, in initial mass [Msun]; ``kind`` is ``MS``,
        ``WD``, ``NS`` or ``BH``. Pass ``df["m_ini"].values`` (or the file name
        itself) as ``earlymasstimecorrection`` in the event-rate functions.
    """
    df = pd.read_csv(fname, sep=r"\s+", comment="#")
    if "retained" not in df.columns:
        df["retained"] = 1.0
    float_cols = [c for c in df.columns if c not in ("i", "kind")]
    df[float_cols] = df[float_cols].astype(float)
    return df


def find_families_file(logname):
    """Find the families file of a run, next to its ``.log`` file.

    Looks in the directory of ``logname`` for ``*_families.dat`` files written
    by ``phaseflow-multimass-ic`` whose header line ``fileOut = <prefix>``
    matches the log (``<prefix>.log``). Returns its path, or None if there is
    none (e.g. runs made before 2026-11-26, or files moved elsewhere).
    """
    logname = os.path.abspath(logname)
    prefix = os.path.basename(logname)
    if prefix.endswith(".log"):
        prefix = prefix[:-4]
    for fname in sorted(glob.glob(os.path.join(os.path.dirname(logname), "*_families.dat"))):
        with open(fname) as f:
            for line in f:
                if not line.startswith("#"):
                    break
                key, sep, val = line[1:].partition("=")
                if sep and key.strip() == "fileOut" and val.strip() == prefix:
                    return fname
    return None
