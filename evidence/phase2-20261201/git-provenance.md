# Phase 2 source provenance

Captured from /data/hep/panhe/xr1_posttrain on 2026-12-03 09:45:34 +08.

- HEAD: 54915a968a9fd7d30bdd04919b8a8141da1c2221
- Commit message: copy of senior's xr1 code (baseline, unmodified)
- Working tree: dirty.
- Summary: 120 files changed, 1024 insertions(+), 69198 deletions(-).
- Training-relevant modified files include:
  - mibot/models/VLA/xr1.py
  - mibot/data/datasets/json_dataset.py
  - mibot/data/datamodule/base_datamodule.py
  - mibot/data/collate/custom_collate.py
  - mibot/utils/io.py
  - mibot/models/runner/base_runner.py
  - tools/train.py
- The captured status also includes many unrelated deletions and untracked files.

The evidence archive did not contain the full git diff or hashes for the exact modified source files. Therefore the baseline commit SHA does not uniquely identify the code used for training. Before claiming full reproducibility, capture the exact diffs or file hashes for all training-critical modules and store them alongside the resolved config and metrics.
