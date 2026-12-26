# T4 — Tracking and Robustness

Classical computer vision pipeline for the AR Word Search Solver.
T4 integrates the existing T2 geometry and T3 recognition/search modules.

## Integration
Run from the project root, with the existing T3 template bank available.

```python
from src.T4 import T4StatefulRuntime
with T4StatefulRuntime(words) as runtime:
    output = runtime.update(frame)  # BGR NumPy image, 1280 x 720
```

States: SEARCH, LOCK, READ, TRACK, LOST.
Render a solution only when state is TRACK and geometry_valid,
tracking_good, frame_stable and solution_valid are all true.
Use geometry homography_matrix and inverse_homography_matrix for coordinate mapping.
T4 does not publish an unstable or old-session solution. T5 may reuse a cached overlay after a loss only after positive geometric and per-cell image identity verification.

## Mechanisms
LK optical flow, RANSAC homography, quality gating, re-detection,
temporal voting, matrix change detection and conditional word search.

## Tests
`python -m unittest discover -s tests/T4 -p "test_*.py" -v`

## Evidence and limitations
See outputs/T4/metrics and reports/T4/T4_Final_Validation.md.
Physical tilt angle and replacement correctness are not fully verified.
Automatic physical occlusion masking is not fully verified.
T5 owns AR rendering and final integrated application validation.
