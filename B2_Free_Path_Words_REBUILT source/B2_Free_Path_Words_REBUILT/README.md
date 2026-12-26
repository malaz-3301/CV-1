# B2 Free-Path Words — rebuilt for CV-Stability-New

Independent B2 bonus project. Based **only** on the newly uploaded `CV-Stability-New.rar` branch `task-CV-stability`. The source files copied unchanged from that version are `src/T2/geometry.py`, `src/T3/word_search.py`, `src/T3/fixtures.py`, and `src/T5/projection.py`.

## Commands (PowerShell, from this folder)

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 -m unittest discover -s tests -v
py -3.13 -m b2_engine.viewer
py -3.13 -m b2_engine.benchmark
```

Press **n** to cycle every path and **q** to quit.

## API

```python
from b2_engine.search import search_free_paths
from b2_engine.overlay import render_on_frame
paths = search_free_paths(grid, words)  # {WORD: [tuple[(row,col),...], ...]}
# geometry = verified T2/T5 geometry dictionary from current camera frame
# frame = camera frame (uint8 BGR)
frame_with_path = render_on_frame(frame, geometry, paths['CAR'][0])
```

**Important:** the viewer is an offline demonstration. The `render_on_frame` API uses the NEW T5 `ARProjector` and requires a verified geometry from the running T2/T4 pipeline. It is not yet connected to the real-time camera or the T4 state machine. Do not claim a completed live AR integration. The existing T5 `AROverlayBuilder` enforces straight-line paths and must NOT be used for B2 paths without adaptation. No original project files are modified.

Search handles blank/unread cells and English A–Z using the new project's own normalization. The benchmark is synthetic; print-and-camera tests are still required to verify the assignment's one-frame requirement.
