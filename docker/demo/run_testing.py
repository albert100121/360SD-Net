"""Run upstream testing.py unchanged, with the compatibility shims of compat.py."""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat  # noqa: E402

compat.apply()
sys.argv = ['testing.py'] + sys.argv[1:]
runpy.run_path('testing.py', run_name='__main__')
