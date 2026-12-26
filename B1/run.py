"""Launch the Arabic bonus in its own process and working directory."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent

if __name__ == "__main__":
    # Private B1 process only: keep BLAS from competing with video tracking.
    # Must precede importing NumPy; no system or core setting is changed.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    if not (CORE / "src" / "T1" / "video_source.py").is_file() or not (CORE / "src" / "T2" / "detection.py").is_file():
        raise SystemExit("Place the B1 folder directly inside the original CV-1 project.")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE))
    os.chdir(HERE)
    from ar_wordsearch.__main__ import main
    main()
