"""Private B1 runtime namespace; unchanged core modules are read from CV-1."""
from pathlib import Path
_core = Path(__file__).resolve().parents[2] / "src"
__path__.append(str(_core))
