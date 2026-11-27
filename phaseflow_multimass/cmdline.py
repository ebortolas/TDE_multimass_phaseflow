"""Save the command line of a CLI run as a shell script that repeats it."""

import datetime
import os
import shlex
import stat
import sys


def invocation(entry_point, module_file, argv=None):
    """Return the command (list of words) that runs this CLI again with the same arguments.

    Parameters
    ----------
    entry_point : str
        Name of the installed console script, e.g. ``"phaseflow-multimass-ic"``.
    module_file : str
        ``__file__`` of the CLI module.
    argv : list of str or None
        Arguments passed to ``main``; ``None`` means the real command line (``sys.argv``).

    Notes
    -----
    From the real command line: an installed console script is written by its
    name; ``python -m`` and ``python make_initial_conditions.py`` are both written as
    ``python <absolute path of the module>``, which works from any directory.
    When ``main(argv)`` is called from Python (tests, notebooks) the entry point
    name is used.
    """
    if argv is None:
        prog = sys.argv[0]
        argv = sys.argv[1:]
        if prog.endswith(".py"):
            head = ["python", os.path.abspath(module_file)]
        else:
            head = [os.path.basename(prog) or entry_point]
    else:
        head = [entry_point]
    return head + [str(a) for a in argv]


def print_citation():
    """Print the request to cite Bortolas (2022)."""
    from . import __citation__
    print("  > If you use phaseflow_multimass in a publication, please cite:\n       "
          + __citation__)


def write_command_file(path, entry_point, module_file, argv=None):
    """Write ``path``: an executable ``sh`` script that ``cd``s to the current directory and reruns the command.

    Returns the path.
    """
    from . import __version__
    words = invocation(entry_point, module_file, argv)
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(path, "w") as f:
        f.write("#!/bin/sh\n")
        f.write(f"# written by {entry_point} (phaseflow_multimass {__version__}) on {now}\n")
        f.write("# working directory at run time:\n")
        f.write("cd " + shlex.quote(os.getcwd()) + "\n")
        f.write(shlex.join(words) + "\n")
    mode = os.stat(path).st_mode
    os.chmod(path, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path
