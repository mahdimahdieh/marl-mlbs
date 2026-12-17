# Legacy archive

This directory curates the important artifacts from the thesis-v1 prototype and
earlier MLBS-related projects on this machine. It is part of the frozen legacy
repository; the revised configuration-agnostic implementation lives in the
separate `config-agnostic-marl` repository.

Layout:

- `thesis-v1/animations/` — final MARL and baseline placement animations,
  their generation scripts, configuration snapshots, and animation summaries.
  The duplicate `result_vs_baselines.zip` bundle and Python caches are excluded.
- `thesis-v1/presentation/` — final thesis defense and seminar slides, source,
  preview image, and planning notes.
- `thesis-v1/report/report.zip` — archived build bundle of the thesis report.
- `prior-projects/coverage-ppo/` — selected source, result plots/JSON, and
  final checkpoints from the earlier coverage-PPO study.
- `prior-projects/mlbs-dqn/` — small standalone DQN environment prototype.
- `prior-projects/presentation-marl/` — final presentation and source from the
  separate presentation repository.
- `literature/pdfs/` — local-only published PDFs (ignored; do not commit).

`MANIFEST.sha256` records SHA-256 checksums for the tracked archive files.
The old `mlbs-marl (Copy)` and `mlbs-marl-clean` directories were not duplicated:
their commits are already part of this repository's Git history.

## Prior-project provenance

### coverage-ppo

- Original path: `/media/code/coverage-ppo` (Git remote `fbs-vbs-simulation`,
  branch `master`, HEAD `13fef10`).
- Source snapshot: working tree as of 2026-12-17; the original worktree had
  uncommitted edits. The 8.3 GB `gym/` environment and `python312/` runtime are
  intentionally not copied.
- Included: Python source, sample map, final result plots and JSON, training
  progress CSV, a coverage demo animation (`coverage_demo.mp4`), and three
  selected final checkpoints.
- Excluded: raw TensorBoard event files, 36 duplicate intermediate checkpoints,
  intermediate animation frames in `result/`, caches, and environments.
- Final test summary in `results/test_results.json`: average coverage 0.314
  over 5 episodes (checkpoint timestamp 2025-12-06).

### mlbs-dqn

- Original path: `/media/code/mlbs-dqn` (no Git repository).
- Included in full: prototype source, map/point JSON, and environment wheels.

### presentation-marl

- Original path: `/media/code/presentation-marl` (branch `main`, HEAD `6c9c806`).
- Included: final presentation PDF/TeX, cover image, and build source/assets.
- Excluded: LaTeX build intermediates and rendered slide frames.

### thesis-v1

- Repository state: tag `thesis-v1-final`, commit `7947eba`; working-tree
  artifacts archived here were untracked at the time of the split.
- The report source, simulation configs, results matrix, and code remain at the
  legacy repository root.
