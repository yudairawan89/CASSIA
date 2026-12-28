#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
dir=$(mktemp -d)
echo "Temporary replay location $dir"
cp -R transfer compiled "$dir/"
root=$PWD
(
 cd "$dir/transfer"
 source threads.sh
 for f in design selection lock; do sha256sum --quiet -c "$f.sha256";done
 python report.py
 python verify_value.py
 for f in pooled summary accounting intervals8;do cmp "$f.csv" "$root/transfer/$f.csv";done
)
(
 cd "$dir/compiled";source threads.sh
 sha256sum --quiet -c LOCK.sha256
 mkdir regenerated
 python fast_audit.py trial native_run regenerated
 python interval.py regenerated
 for f in blocks.csv fast_summary.csv fast_cycles.csv.gz;do cmp "regenerated/$f" "out/$f";done
 bash build.sh
 python compare.py regenerated
)
unzip -q previous/CASSIA_Zenodo.zip -d "$dir/previous"
bash "$dir/previous/verify.sh" "$@"
python review9.py "$dir/audit9"
for f in effects counts intervals;do cmp "audit9/$f.csv" "$dir/audit9/$f.csv";done
echo "R9 log replay, secondary analyses and compiled policy checks passed."
