#!/bin/bash
# Train everything again on one machine: the TNP, the tuned greedy rule and three planner seeds.
# The planner seeds took about 17 hours each with several rollout pods (see pods/). On one machine
# they take much longer. Run bash get_data.sh first.
set -e
python src/map_model.py train
python src/tune_greedy.py tune --teams 11
python src/tune_greedy.py tune --teams 5
for seed in 1 2 3; do
  python src/train_planner.py --tag run$seed --seed $seed --updates 450 --roll-port 0
done
echo "checkpoints in results/gorkha/train/"
