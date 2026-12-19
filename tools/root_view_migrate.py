"""python tools/root_view_migrate.py <run>: zero.tools.root_view_migrate (docstring below) for the core's own runs.
Each game repo has the same script for its package, running its pinned core."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'python'))
from zero.tools.root_view_migrate import *  # noqa: E402,F401,F403
from zero.tools.root_view_migrate import __doc__, main, migrate  # noqa: E402,F401

if __name__ == '__main__':
    main()
