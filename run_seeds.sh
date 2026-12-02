#!/bin/bash
# Trains 3 seeds of each setup, two at a time (one per CPU core).
cd "$(dirname "$0")"
for s in 0 1 2; do
  python3 scripts/train.py --run nominal_s$s --seed $s --steps 1500000 > logs_nominal_s$s.log 2>&1 &
  python3 scripts/train.py --run dr_s$s --domain-rand --seed $s --steps 1500000 > logs_dr_s$s.log 2>&1 &
  wait
done
echo ALLDONE
