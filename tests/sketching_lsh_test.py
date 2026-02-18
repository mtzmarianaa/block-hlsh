"""
Legacy entry point used in MPI invocations that previously referenced
`tests/sketching_lsh_test.py`. Re-export to the canonical script.
"""
from tests import sketching_test  # noqa: F401
