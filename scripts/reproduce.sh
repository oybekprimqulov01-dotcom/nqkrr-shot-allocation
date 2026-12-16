#!/usr/bin/env bash
# Regenerate every result file, table and figure (about 2.5 hours on two CPU cores).
set -euo pipefail
cd "$(dirname "$0")/../code"
mkdir -p ../results
for e in e0 e1 e2 e3 e4 e4b e5; do
  if [ "$e" = e0 ]; then python exp.py e0 airfoil; else python exp.py "$e"; fi
done
for e in e1c e4i e6 e7 spread; do python exp_rev.py "$e"; done
python make_tables.py > /dev/null
python make_figs.py
echo "done: results/, tables/, figs/"
