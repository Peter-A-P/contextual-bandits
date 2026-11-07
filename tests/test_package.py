import sys

import fairshare


def test_runs_on_the_python_the_plan_names():
    # PLAN.md section 3.1: 3.13, because itx v0.1.0 requires it.
    assert sys.version_info[:2] == (3, 13)
    assert fairshare.__version__
