#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: $0 /absolute/102/archive user@113-host /absolute/113/staging-dir" >&2
    exit 2
fi
archive=${1%/}
target=$2
destination=${3%/}
[[ -f "$archive/episodes.csv" ]] || { echo "Missing $archive/episodes.csv" >&2; exit 1; }
[[ "$target" =~ ^[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+$ && "$destination" =~ ^/[A-Za-z0-9_./-]+$ ]] ||
    { echo "Use user@host and an absolute destination without spaces." >&2; exit 2; }

filters=(--include='/episodes.csv' --include='/nero_tasks.json' --include='/GITHUB-SUMMARY.md')
filters+=(--include='/_labels/***')
filters+=(--exclude='/nero_weigh_fail_nero_button/***' --exclude='/nero_*_fail_v1/***' --exclude='/nero_wind_fail_xr/***')
filters+=(--include='/nero_*_fail_*/' --include='/nero_*_fail_*/meta/***' --include='/nero_*_fail_*/data/***')
filters+=(--include='/nero_*_fail_*/videos/' --include='/nero_*_fail_*/videos/observation.images.front/***')
filters+=(--include='/nero_*_fail_*/videos/observation.images.wrist/***' --exclude='*')
ssh "$target" "mkdir -p -- '$destination' && df -h -- '$destination'"
rsync -rt --partial-dir=.rsync-partial --info=progress2 "${filters[@]}" "$archive/" "$target:$destination/"
changes=$(rsync -rctni "${filters[@]}" "$archive/" "$target:$destination/")
if [[ -n "$changes" ]]; then
    printf 'Checksum verification reported pending differences:\n%s\n' "$changes" >&2
    exit 1
fi
printf 'Verified RGB training inputs: %s:%s\n' "$target" "$destination"
