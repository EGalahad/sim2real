## Summary

<!-- Briefly describe the change or new policy submission. -->

## Leaderboard Submission Checklist (if adding/updating a leaderboard entry)

- [ ] **Evaluation protocol**: Evaluated all 4 frozen MotionDecode splits (`locomotion`, `manipulation`, `ground`, `dance`) with `--robot g1`, `onnx-cpu`, `seed 0`, `initial_pause_s=0.0`.
- [ ] **Training GPU Hours**: Disclosed training compute (GPU model × GPU count × wall-clock hours = total GPU hours) in this PR description, and recorded it in `assets/mimic_lite_cross_codebase_tracking_eval.csv` and `docs/src/data/gpu_hours_provenance.json` (this PR itself counts as an authoritative source with `"kind": "pr_submission"` — no need to wait for a published paper).
  - GPU model & count:
  - Wall-clock time & total GPU hours:
- [ ] **Reproducible bundle**: Provided a downloadable inference bundle (`policy.yaml` + ONNX), SHA-256 checksums, and reproduction command.
- [ ] **Leaderboard snapshot & tests**: Regenerated `docs/src/data/leaderboard.json` via `scripts/tracking_experiment/build_leaderboard_data.py` and verified relevant unit tests pass.
