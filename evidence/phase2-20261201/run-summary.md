# Phase 2 Run Summary — 2026-12-01

## Provenance

- Evidence archive: phase2_audit_20261203-094533.tar.gz
- Export time: 2026-12-03 09:45:34 +08
- Run directory: /data/hep/panhe/output/project_xr1-4090-posttrain/m5-posttrain-phase2-kto
- Training log: external_logs/__data__hep__panhe__output__logs__phase2.log
- Metrics: metrics.csv
- Resolved config: config excerpt in resolved-config-excerpt.yaml; full source file was 62,698 bytes in the uploaded audit archive.

## Completion

- Command requested max_steps=1000, save_interval=500.
- Successful run began at 2026-12-01 14:36:08 +08.
- Trainer ended with max_steps=1000 reached.
- Runtime: approximately 1 h 11 min.
- Checkpoints: epoch0-step500.ckpt, epoch0-step1000.ckpt; last.ckpt symlink resolves to epoch0-step1000.ckpt.
- Checkpoint directory size reported: approximately 21 GB.
- Checkpoint binaries were not included in this evidence package.

## Runtime

- 4 × RTX 4090, DDP/NCCL, BF16 mixed.
- Per-rank batch 4; gradient accumulation 4; nominal global optimizer batch 64.
- training_repeat=4 inside the model.
- 705 JSON files; finite epoch 125,783 samples.
- Total parameters 5,526,361,600; trainable 24,182,784.
- VLM LoRA 11,796,480; DiT LoRA 12,386,304.
- kto_weight=0.2; kto_beta=2.0.
- LR schedule: warmup 100, max 1e-5, min 1e-6.

## Startup history

Two earlier launch attempts failed on all four ranks because the Phase 1 merged checkpoint path did not exist. Diagnostic timestamps: 2026-12-01 14:24:01 +08 and 14:31:16 +08. The successful run began at 14:36:01/14:36:08 +08 after the path was resolved.

## Metrics interpretation

- metrics.csv contains 20 records, at optimizer steps 49, 99, ..., 999.
- train/loss_kto is nonzero at steps 299, 349, and 799 only in the recorded rank-local metrics.
- These records are not global DDP KTO metrics: training_step logs without sync_dist aggregation, and local ranks with no negative sample return a zero-connected loss.
- Do not interpret zero rows as proof that no other rank had negative samples.
- Do not interpret the three nonzero rows as evidence of successful suppression; their raw values are close to 0.5 and the sample is sparse.

## Provenance limitations

The captured Git HEAD was 54915a968a9fd7d30bdd04919b8a8141da1c2221, but the working tree was dirty. Key training files were modified and the full git diff was not captured. The commit SHA alone does not uniquely identify the code that produced this run.

No Phase 1 vs Phase 2 holdout evaluation, merged deployment artifact, or real-robot A/B result was present in the uploaded evidence.
