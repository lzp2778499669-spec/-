import os
import runpy
import sys

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)
runpy.run_path(os.path.join(PROJ, "server.py"), run_name="__main__")
