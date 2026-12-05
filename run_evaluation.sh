#!/bin/bash
# Reproduce the results of the report from the trained checkpoints: the TNP against G-DIF,
# the three planner seeds against pure and tuned greedy on the simulated test maps and the 2015 map,
# and the random, nearest-ward and maximum-uncertainty plans. Run bash get_data.sh first.
set -e
CK=results/gorkha/train
SEEDS="run1/u0440.pt run2/u0450.pt run3/u0440.pt"

python src/compare_gdif.py

for s in $SEEDS; do
  run=${s%%/*}
  python src/evaluate_planner.py --set test --policy $CK/$s --out results/test/$run
  python src/evaluate_real_map.py --policy $CK/$s --out results/test_real/$run
done
python src/evaluate_planner.py --set test --policy $CK/run1/u0440.pt --rule tunedpure --out results/test/tuned
python src/evaluate_real_map.py --policy $CK/run1/u0440.pt --rule tunedpure --out results/test_real/tuned

python src/evaluate_plans.py --plans random,nearby,maxvar --out results/plans/test
python src/evaluate_plans.py --plans random,nearby,maxvar --real --out results/plans/real
echo "results in results/"
