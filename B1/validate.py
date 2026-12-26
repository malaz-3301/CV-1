"""Validate B1 camera CSV; paths are relative to B1."""
import os
import sys
from pathlib import Path
import runpy

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.chdir(Path(__file__).resolve().parent)
    runpy.run_module("experiments.B1.validate_live", run_name="__main__")
