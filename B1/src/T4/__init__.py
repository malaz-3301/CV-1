from pathlib import Path as _Path
__path__.append(str(_Path(__file__).resolve().parents[3] / "src" / "T4"))
from .state import TrackingState

__all__ = ["T4StatefulRuntime", "T4IntegratedOutput", "TrackingState"]


def __getattr__(name):
    if name in {"T4StatefulRuntime", "T4IntegratedOutput"}:
        from . import runtime
        return getattr(runtime, name)
    raise AttributeError(name)
