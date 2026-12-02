"""Shared utilities (logging setup)."""

import sys
import logging
from pathlib import Path


def setup_logger(logger: logging.Logger, 
                 workdir: Path, 
                 prefix: str,
                 quiet: bool = False) -> None:
    """Attach a log file handler and, unless quiet, a stdout handler to `logger`.

    The log file is `<workdir>/<prefix>.log` (workdir is created if needed). Handlers are
    only added once, so calling this repeatedly does not duplicate log lines.

    Args:
        logger (logging.Logger): logger to configure (level is set to DEBUG).
        workdir (Path): directory of the log file.
        prefix (str): log file name without the .log extension.
        quiet (bool, optional): log to the file only (remove stdout handlers). Defaults to False.
    """
    logger.setLevel(logging.DEBUG) # first filter

    logger_format = logging.Formatter(
        fmt='%(asctime)s:%(levelname)s:%(name)s:%(message)s',
        datefmt='%Y-%m-%d %H:%M',
        )
    
    # console handler
    stdout_stream_handler = logging.StreamHandler(sys.stdout)
    stdout_stream_handler.setLevel(logging.DEBUG)
    stdout_stream_handler.setFormatter(logger_format)

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    # FileHandler is a subclass of StreamHandler, so check it explicitly
    file_handlers = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
    stream_handlers = [h for h in logger.handlers
                       if isinstance(h, logging.StreamHandler)
                       and not isinstance(h, logging.FileHandler)]

    # attach FileHandler if necessary (only create it when needed: it opens the file)
    if not file_handlers:
        logging_file_handler = logging.FileHandler(workdir / f"{prefix}.log")
        logging_file_handler.setLevel(logging.DEBUG)
        logging_file_handler.setFormatter(logger_format)
        logger.addHandler(logging_file_handler)

    if quiet:
        # FileHandler only
        for handler in stream_handlers:
            logger.removeHandler(handler)
    else:
        # FileHandler + StreamHandler
        if not stream_handlers:
            logger.addHandler(stdout_stream_handler)