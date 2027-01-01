#!/usr/bin/env bash
# Run from a checkout with the worker's Python dependencies. No GPU jobs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
tmp=$(mktemp -d)
echo "Replay directory: $tmp"
(cd "$here" && sha256sum -c SHA256SUMS)
python next/package.py "$tmp"
tar --no-same-owner -xzf "$tmp/ACL-next.tar.gz" -C "$tmp"
tar --no-same-owner -xzf "$here/run-export.tar.gz" -C "$tmp"
cp "$here/verify.py" "$tmp/"
cd "$tmp/ACL-next"
sha256sum --quiet -c SHA256SUMS
PYTHONPATH=. python "$tmp/verify.py" | tee "$tmp/replay.txt"
for report in pilot full replay; do
    diff -u "$here/$report.txt" "$tmp/$report.txt"
done
