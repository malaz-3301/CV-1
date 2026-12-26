# B1 only — AI assistance

AI-assisted changes: Arabic templates/body-dot recognition, Unicode word support, Arabic detection and cached status labels, TRACK recognition throttling, FPS instrumentation and test assets. Accepted as experimental only; live camera validation and strict FPS/recognition acceptance are pending. Synthetic sequence results are not physical camera measurements.

Isolation: B1-local copies of changed modules are resolved only in the B1 process; T1/T2 and unchanged helpers are reused read-only from the core. No original file is replaced.

## V2 (camera failure follow-up)
AI-assisted source inspection, classical template and illumination improvements, private tracker ROI optimization, async identity verification, cautious same-paper AR correction, telemetry, and simulated regression scripts. Accepted after offline simulation, not certified on a physical camera. Rejected forcing target words, weakening matrix completeness or hiding slow frames. Shared font family/weight coverage is intentional; novel-grid evaluation uses a held-out font weight and different puzzles/words. No changes to the core project or Windows configuration.

V3: analyzed live_grid16_v2.csv; replayed the 400 recorded OCR matrices, adjusted bounded temporal evidence retention, throttled recognition submissions, enabled independently verified partial recovery with path invalidation, ran synthetic static/jitter/loss/return/replacement test. No claims of successful real handheld testing; original CV-1 unchanged. Replay is development evidence on the same data, not held-out validation.


## V3.2
AI-assisted: profiled template matrix products; selected an equivalent faster backend automatically with local process BLAS thread control; skipped redundant diagnostic dot-core computation in live ranking; added recognition cooldown and in-place alpha blend. Accepted after paired recognition, regression tests, and simulated replacement. Rejected lowering confidence/completeness thresholds, guessing letters, or claiming live FPS from simulation. Human Windows acceptance pending.
