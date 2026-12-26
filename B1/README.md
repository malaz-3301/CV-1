# B1 V3.2 Optimized

**Current release:** see `FINAL_HANDOVER_AR.md` for installation, current evidence, and Windows acceptance. The sections below describe historical V1–V3 behavior; their metrics are not claims for V3.2. No core file is distributed.

# B1 Arabic Letters Support — V2 (isolated add-on)

## Installation (Windows)
Close the running application. Rename the OLD `CV-1/B1` to `B1_backup` (or move it outside CV-1). Extract the new `B1` folder directly into `CV-1` next to `src`, `ar_wordsearch` and the existing core files. Do not overwrite or copy anything into the core folders. Only B1 is distributed. `run.py` launches a private runtime and reads the existing T1–T5 dependencies without changing them. No change to Python, OpenCV, Camo, Windows, or requirements.txt is needed. No font files distributed; existing Pillow dependency is used for Arabic UI and optional offline typography.

From `CV-1` in CMD:

```cmd
py -3.13 B1/run.py --source 1 --camera-backend msmf --width 1280 --height 720 --words data/B1/tests/grid_16/words.txt --debug --metrics outputs/B1/live_grid16_v2.csv
```

No duration limit. `Q` or `ESC` exits and prints metrics; `S` saves the original camera frame in `B1/outputs/B1`. R resets. Repeat for grid_8, grid_10, grid_12 with separate metric filenames. All relative command paths are relative to B1. All four original printed sheets, word files and ground truth are unchanged. Use the same printed 16x16 sheet. Keep the entire outer frame visible and try to fill most of the camera image vertically; 500 pixels across a 16x16 board is about 31 pixels per cell. Smaller or blurry cells may lose dots; no algorithm can recover information that is not present. The video stays 1280x720.

A new arbitrary puzzle may have any square size 8–16 with an outer frame, clearly isolated Arabic letters and no internal lines. Create a UTF-8 text file of target words (28-letter alphabet only) in B1/data and pass it with --words. The solver does not read truth.json or assume predefined words/positions. Words are reported only from recognition and exact eight-direction search; no guesses are forced to match a target. Uncertain candidates are retained for diagnostics but tolerant search is not implemented in this revision.

## V2 changes
- 896 generated glyph templates (8 font/weight variants, four sampling/blur conditions per letter), 24x24 body/dot/full-glyph descriptors. No trained model. Body grouping, component count/side and full shape consistency; local illumination correction.
- Chunked OpenCV matrix operations; OCR remains one asynchronous worker. Reduced re-read frequency; ROI-based forward/backward Lucas–Kanade with RANSAC; less frequent periodic anchor checks. No change to the 1280x720 capture request.
- Check visual identity between submission and acceptance of asynchronous OCR. Reject stale or changed-paper results. Recovery snapshots are captured only for verified full solutions. On restoration, accept changes in filler recognition only when independent visual identity confirms the same paper, <=10% cells differ and exact paths remain identical. Preserve old safety checks for replacement, occlusion and tracking loss.
- Added capture_ms, display_ms, grid_rows, grid_columns, min_cell_px to CSV. Debug bar shows grid dimensions. Original FPS measurements cover capture, processing, GUI; CSV overhead is included separately in wall throughput. No artificial frame duplication or FPS cap.

## Results and limitations
`outputs/B1/regression_camera_sim.json`: 16 static detection/recognition scenarios; 5 integrated temporal scenarios. 1280x720 simulated frames, not Windows camera. At 500 px straight boards all four sizes find 8/8 words. At 320 px 12x12 and 16x16 find 6/8. Integrated 16x16 static, shift/rotation/tilt, approx 12.4% detected occlusion and restoration end with all eight words. 16->8 replacement creates a new session. Strict minimum 15 FPS fails in several phases; real camera FPS not tested. The occlusion test measures detected ratio and word rendering, not pixel-perfect projection error. `outputs/B1/novel_grid_test.json`: fresh generated puzzles, different target words and held-out font weight (same family as bank), dimensions 9,11,13,14,15,16, rotations 180/270; correct size each time, 6–8 of 8 words depending on size. No absent target was detected in these cases. Not proof of all possible puzzles or perfect OCR. Some cells are still wrong even when every target word is found. Real camera accuracy, strict minimum 15 FPS, same-size replacement and occlusion up to 25% need further verification. No claim of 100% success.

## Reproduce offline tests
From inside B1, use the same Python environment (set PYTHONPATH=. in CMD first), run `py -3.13 -m experiments.B1.regression_camera_sim` or `py -3.13 -m experiments.B1.novel_grid_test --font "path_to_installed_arabic_font.ttf"`. These simulations use reference truth only to evaluate results. The older isolation_smoke.csv is a historical V1 result. Do not confuse it with live V2 metrics.

## Remove/rollback
Delete or rename the new B1 only and restore B1_backup. English CLI and all original project files remain untouched.

## V3 — camera jitter and evidence stability
- Arabic recognition continues with exact paths only. A cell is revoked after three consecutive contradictory consensuses or after 12 unsupported consensuses; new letters still require repeated agreement. The full matrix stability rule remains unchanged. Partial rendering is not a completed TRACK state.
- Recognition cadence: initial 8 frames, partial preview 18 frames, full TRACK 30 frames (minimum submission interval, not guaranteed FPS). One worker; session and identity checks remain active.
- A verified partial result with >=95% known cells can prepare a recovery reference. On lost geometry the overlay is hidden. Restore only after independent per-cell visual verification. Changed/revoked paths invalidate the recovery reference. No reference truth is used at runtime.
- `experiments/B1/v3_replay.py` replays CSV recognition readings, not actual video. `experiments/B1/v3_shake_sim.py` tests synthetic jitter, brief loss and different-size replacement. Results in `outputs/B1/v3_*.json`. This is not a guarantee of camera performance, full rotation, or no FPS dips. V3 does not alter the original CV-1 files.
- From CV-1 root: `py -3.13 B1/run.py --source 1 --camera-backend msmf --width 1280 --height 720 --words data/B1/tests/grid_16/words.txt --debug --metrics outputs/B1/live_grid16_v3.csv`
