#!/usr/bin/env bash
set -euo pipefail

SRC="${SRC:-/data/panhe/xr1_posttrain_phase21_teleop_fail}"
DEST="${1:-hep@ubuntugml98:/data/hep/panhe/datasets/xr1_posttrain_phase21_teleop_fail}"

if [[ ! -d "$SRC/data/teleop_fail_negative" ]]; then
  echo "Missing converted source: $SRC/data/teleop_fail_negative" >&2
  echo "Run prepare_teleop_fail_data.py --write first." >&2
  exit 2
fi
if [[ ! -f "$SRC/manifest_teleop_fail.json" ]]; then
  echo "Missing manifest: $SRC/manifest_teleop_fail.json" >&2
  exit 2
fi

echo "Source:      $SRC/"
echo "Destination: $DEST/"
echo "No destination files will be deleted."
rsync -av --partial --append-verify --info=progress2 "$SRC/" "$DEST/"
echo "Transfer command completed. Verify file counts and media paths on 113."
