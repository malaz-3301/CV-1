"""Run reproducible B1 evaluation with installed fonts, never modifying CV-1."""
import os,runpy,sys
from pathlib import Path
if __name__=='__main__':
    # Private B1 process only: keep BLAS from competing with video tracking.
    # Must precede importing NumPy; no system or core setting is changed.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    sys.dont_write_bytecode=True
    os.chdir(Path(__file__).resolve().parent)
    runpy.run_module('experiments.B1.evaluate_required',run_name='__main__')
