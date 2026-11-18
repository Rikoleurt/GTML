#!/bin/bash
# Progress report for the TOGL reproduction on the cluster.
#   bash ~/TOGL/repro/status.sh          (safe on the login node: read-only, no compute)
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-$HOME/mamba/envs/togl/bin/python}

echo "== Results per table/dataset (done / expected)"
"$PY" - <<'EOF' 2>/dev/null
import os, sys
sys.path.insert(0, 'repro')
import experiments as e
from collections import defaultdict
tot, done = defaultdict(int), defaultdict(int)
for r in e.build_runs():
    k = (r['group'], r['dataset'])
    tot[k] += 1
    done[k] += os.path.exists(r['args']['results_file'])
for k in sorted(tot):
    bar = '#' * int(20 * done[k] / tot[k])
    print(f'  {k[0]:7s} {k[1]:14s} {done[k]:4d}/{tot[k]:<4d} {bar:20s}{"  ✓" if done[k] == tot[k] else ""}')
print(f'  {"TOTAL":22s} {sum(done.values()):4d}/{sum(tot.values())}')
EOF

echo
echo "== SLURM jobs ($USER)"
squeue -u "$USER" -h -t R -o "%P" | sort | uniq -c | awk '{printf "  running on %-4s %s\n", $2, $1}'
echo "  pending: $(squeue -u "$USER" -h -t PD -r | wc -l)"
squeue -u "$USER" -h -t R -o "%N" | sort | uniq -c | awk '{printf "    %s jobs on %s\n", $1, $2}'

echo
echo "== Failed runs (last ${DAYS:-3} days) that still have no result"
# A failed job is ignored once a later attempt of the same run has written its results JSON.
QUEUED=$(squeue -u "$USER" -h -r -o "%i")
n=0
for j in $(sacct -u "$USER" -n -X -S now-${DAYS:-3}days --format=JobID%20,State | awk '$2 ~ /FAILED|TIMEOUT|OUT_OF_ME|NODE_FAIL/ {print $1}'); do
  log=repro/logs/slurm_${j}.log
  rf=$(head -1 "$log" 2>/dev/null | grep -oE 'results_file [^ ]+' | cut -d' ' -f2)
  [ -z "$rf" ] || [ -f "$rf" ] || [[ $rf == *_test* ]] && continue
  n=$((n + 1))
  [ $n -le 10 ] && echo "  $j  ${rf#repro/results/}  :: $(grep -v -i warn "$log" | grep -E 'Error|error' | tail -1 | cut -c1-110)"
done
[ $n -eq 0 ] && echo "  none" || echo "  $n run(s) — retries already queued show up here until they finish"
echo
echo "Live curves: https://wandb.ai/olivialecomte33/togl-repro"
