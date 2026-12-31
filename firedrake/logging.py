
import logging
from logging import DEBUG, INFO, WARNING, ERROR, CRITICAL
# Ensure that the relevant loggers have been created.
from tsfc.logging import ANSI_BLUE, ANSI_GREEN, ANSI_RED, ANSI_RESET, ColourFormatter
import pyop3.log             # noqa: F401

import pyop3.config
from pyop3.mpi import COMM_WORLD


__all__ = ('set_level', 'set_log_level', 'set_log_handlers',
           'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL',
           'log', 'debug', 'info', 'warning', 'error', 'critical',
           'info_red', 'info_green', 'info_blue',
           "RED", "GREEN", "BLUE")


packages = ("pyop3", "tsfc", "firedrake", "UFL")


logger = logging.getLogger("firedrake")
log = logger.log
debug = logger.debug
info = logger.info
warning = logger.warning
error = logger.error
critical = logger.critical

RED = f"{ANSI_RED}%s{ANSI_RESET}"
BLUE = f"{ANSI_BLUE}%s{ANSI_RESET}"
GREEN = f"{ANSI_GREEN}%s{ANSI_RESET}"


# Mimic dolfin
def info_red(message, *args, **kwargs):
    """Write info message in red.

    Parameters
    ----------
    message : object
        The message to be printed.
    *args
        Positional arguments passed to :meth:`logging.Logger.info`.
    **kwargs
        Keyword arguments passed to :meth:`logging.Logger.info`.
    """
    info(f"{ANSI_RED}{message!s}{ANSI_RESET}", *args, **kwargs)


def info_green(message, *args, **kwargs):
    """Write info message in green.

    Parameters
    ----------
    message : object
        The message to be printed.
    *args
        Positional arguments passed to :meth:`logging.Logger.info`.
    **kwargs
        Keyword arguments passed to :meth:`logging.Logger.info`.
    """
    info(f"{ANSI_GREEN}{message!s}{ANSI_RESET}", *args, **kwargs)


def info_blue(message, *args, **kwargs):
    """Write info message in blue.

    Parameters
    ----------
    message : object
        The message to be printed.
    *args
        Positional arguments passed to :meth:`logging.Logger.info`.
    **kwargs
        Keyword arguments passed to :meth:`logging.Logger.info`.
    """
    info(f"{ANSI_BLUE}{message!s}{ANSI_RESET}", *args, **kwargs)


def set_log_handlers(handlers=None, comm=COMM_WORLD):
    """Set handlers for the log messages of the different Firedrake components.

    Parameters
    ----------
    handlers : dict[str, logging.Handler] | None
        Optional dict of handlers keyed by the name of the logger.
        If not provided, a separate :class:`logging.StreamHandler`
        will be created for each logger.
    comm : mpi4py.MPI.Comm | petsc4py.PETSc.Comm | None
        The communicator the handler should be collective
        over.  If provided, only rank-0 on that communicator will
        write to the handler, other ranks will use a
        :class:`logging.NullHandler`.  If set to ``None``, all ranks
        will use the provided handler.  This could be used, for
        example, if you want to log to one file per rank.
    """
    if handlers is None:
        handlers = {}

    for package in packages:
        logger = logging.getLogger(package)
        # Avoids duplicating messages if someone directly invokes logging.info:
        logger.propagate = False

        for handler in logger.handlers:
            logger.removeHandler(handler)

        handler = handlers.get(package, None)
        if handler is None:
            handler = logging.StreamHandler()
            formatter = ColourFormatter if package == "tsfc" else logging.Formatter
            handler.setFormatter(formatter(fmt="%(name)s:%(levelname)s %(message)s"))

        if comm is not None and comm.rank != 0 and not pyop3.config.spmd_strict:
            handler = logging.NullHandler()

        logger.addHandler(handler)


def set_log_level(level):
    """Set the log level for Firedrake components.

    This controls what level of logging messages are printed to
    stderr.  The higher the level, the fewer the number of messages.

    Parameters
    ----------
    level : int | str
        The level to use.
    """
    for package in packages:
        logger = logging.getLogger(package)
        logger.setLevel(level)


set_level = set_log_level
