#!/usr/bin/env python3
"""Install only the reviewed Phase 2.1 overlay into an existing XR1 worktree.

The installer refuses to overwrite a dirty/different training source. It
checks the original Git blob IDs for every modified file, backs them up, adds
new files, compiles the changed Python modules, and rolls back on compile
failure. It never touches checkpoints or datasets.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "xr1-posttrain"

MODIFIED = {
    "mibot/models/VLA/xr1.py": "e5af475cb2271336d0be2c1a2dbc938015893beb",
    "mibot/models/runner/base_runner.py": "afb1bdf2fceba054396a81cb67dec0531cbed21f",
    "mibot/data/__init__.py": "15d38e5728e31a24ce980b15048061bdefa7f706",
}
ADDED = [
    "mibot/utils/phase21_loss.py",
    "mibot/data/datamodule/phase21_datamodule.py",
    "configs/data/posttrain_m5_phase21.yaml",
    "configs/model/posttrain_m5_phase21_lora.yaml",
    "tests/test_phase21_sampler.py",
    "tests/test_phase21_distributed_loss.py",
    "tests/test_phase21_teleop_split.py",
]
ROOT_ADDED = [
    "data-preparation/prepare_teleop_fail_data.py",
]


def git_blob_sha(data: bytes) -> str:
    header = b"blob " + str(len(data)).encode("ascii") + b"\0"
    return hashlib.sha1(header + data).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-root",
        required=True,
        help="Existing XR1 training worktree, e.g. /data/hep/panhe/xr1_posttrain",
    )
    args = parser.parse_args()
    target_root = Path(args.target_root).expanduser().resolve()
    if not target_root.is_dir():
        raise SystemExit(f"target training worktree does not exist: {target_root}")

    manifest_path = target_root / "phase21_overlay_applied.json"
    if manifest_path.exists():
        raise SystemExit(
            f"Phase 2.1 overlay manifest already exists: {manifest_path}; "
            "inspect the existing installation before retrying"
        )

    mismatches = []
    for relative, expected in MODIFIED.items():
        source = SOURCE_ROOT / relative
        target = target_root / relative
        if not source.is_file():
            mismatches.append(f"missing overlay source: {source}")
        elif not target.is_file():
            mismatches.append(f"missing target source: {target}")
        else:
            actual = git_blob_sha(target.read_bytes())
            if actual != expected:
                mismatches.append(
                    f"target differs from reviewed base: {relative}\n"
                    f"  expected blob {expected}\n"
                    f"  actual blob   {actual}"
                )

    for relative in ADDED:
        source = SOURCE_ROOT / relative
        target = target_root / relative
        if not source.is_file():
            mismatches.append(f"missing overlay source: {source}")
        if target.exists():
            mismatches.append(f"refusing to overwrite existing target: {target}")
    for relative in ROOT_ADDED:
        source = REPO_ROOT / relative
        target = target_root / relative
        if not source.is_file():
            mismatches.append(f"missing overlay source: {source}")
        if target.exists():
            mismatches.append(f"refusing to overwrite existing target: {target}")

    if mismatches:
        print("BLOCKED: no files were changed.", file=sys.stderr)
        print("\n".join(mismatches), file=sys.stderr)
        print(
            "\nThe live XR1 worktree is not byte-identical to the reviewed "
            "repository snapshot. Send the mismatching files for a safe rebase.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_root = target_root / ".phase21_backups" / stamp
    copied_existing = []
    copied_new = []
    try:
        for relative in MODIFIED:
            source = SOURCE_ROOT / relative
            target = target_root / relative
            backup = backup_root / relative
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup)
            shutil.copy2(source, target)
            copied_existing.append(relative)

        for relative in ADDED:
            source = SOURCE_ROOT / relative
            target = target_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied_new.append(relative)
        for relative in ROOT_ADDED:
            source = REPO_ROOT / relative
            target = target_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied_new.append(relative)

        import py_compile

        for relative in [
            "mibot/models/VLA/xr1.py",
            "mibot/models/runner/base_runner.py",
            "mibot/data/__init__.py",
            "mibot/utils/phase21_loss.py",
            "mibot/data/datamodule/phase21_datamodule.py",
            "data-preparation/prepare_teleop_fail_data.py",
        ]:
            py_compile.compile(str(target_root / relative), doraise=True)

    except Exception:
        for relative in copied_existing:
            shutil.copy2(backup_root / relative, target_root / relative)
        for relative in copied_new:
            (target_root / relative).unlink(missing_ok=True)
        raise

    manifest = {
        "applied_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_repository": "kayn6554-creator/nero-xr1-feedback-posttraining",
        "source_branch": "phase2.1-teleop-failure-feedback-20261203",
        "target_root": str(target_root),
        "backup_root": str(backup_root),
        "modified_files": {
            relative: {
                "expected_base_blob": expected,
                "applied_sha256": sha256(target_root / relative),
            }
            for relative, expected in MODIFIED.items()
        },
        "added_files": {
            relative: sha256(target_root / relative)
            for relative in (ADDED + ROOT_ADDED)
        },
        "checkpoints_or_datasets_modified": False,
        "training_started": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print("\nOverlay installed and Python syntax compilation passed. No training was started.")


if __name__ == "__main__":
    main()
