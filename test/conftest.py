"""pytest configuration for the mdworks tests.

The older test_*.py files in this folder are example scripts that run a full 2RAP
simulation when imported (and use APIs that no longer exist), so pytest must not
collect them. The CLI tests are in test_cli.py.
"""

collect_ignore = [
    "test_build.py",
    "test_equilibrium.py",
    "test_equiprod.py",
    "test_production.py",
    "test_workflow.py",
]
