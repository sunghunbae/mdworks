"""pytest configuration for the mdworks tests.

The older test_*.py files in this folder are example scripts that run a full 2RAP
simulation when imported (and use APIs that no longer exist), so pytest must not
collect them. The CLI tests are in test_cli.py.
"""

import logging

import pytest


@pytest.fixture(autouse=True)
def _fresh_mdworks_loggers():
    """Remove handlers that mdworks loggers attached during the previous test.

    setup_logger() attaches a StreamHandler bound to the sys.stdout of the moment, which
    pytest replaces for every test; a stale handler would write to a closed stream.
    """
    yield
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("mdworks"):
            log = logging.getLogger(name)
            for handler in log.handlers[:]:
                log.removeHandler(handler)
                handler.close()


collect_ignore = [
    "test_build.py",
    "test_equilibrium.py",
    "test_equiprod.py",
    "test_production.py",
    "test_workflow.py",
]
