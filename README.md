# GORKHA (CS230)

Code for the CS230 report on planning post-earthquake damage surveys, using the 2015 Gorkha earthquake in Nepal.
A transformer neural process (TNP) estimates the damage map from field surveys. A planner trained with PPO
decides where each survey team goes next. The TNP is compared with G-DIF, and the planner with greedy rules.

## Setup

Python 3.11 or later.

```
pip install -r requirements.txt
bash get_data.sh
```

`get_data.sh` downloads `gorkha-cs230-data.zip` (113 MB) from the v1.0 release of this repository and unpacks it
into `data/` and `results/`. The zip holds the processed inputs (ward features, travel and road-state tables,
simulated damage maps, unsafe-share maps), the 2015 ward damage from the housing survey, and the trained
checkpoints (the TNP and the three planner seeds). The raw ShakeMap, Landsat and OpenStreetMap data and the
scripts that processed them are not included.

All commands run from the repository root. Set `CUDA_VISIBLE_DEVICES=-1` to run on the CPU.

## Quick start

```
bash run_evaluation.sh   # reproduce the results of the report from the trained checkpoints
bash run_training.sh     # train the TNP, the tuned greedy rule and the three planner seeds again
```

The sections below give the single commands that these two scripts run.

## Map model

Train the TNP (24,000 steps, about 30 minutes on one GPU). The checkpoint goes to `data/processed/tnp_map.pt`.

```
python src/map_model.py train
```

Compare the TNP with G-DIF on 300 fresh simulated maps and on the 2015 damage map:

```
python src/compare_gdif.py
```

## Greedy rules

Pure greedy needs no tuning. Tune the greedy rule on the 36 validation campaigns:

```
python src/tune_greedy.py tune --teams 11
python src/tune_greedy.py tune --teams 5
```

## Planner

Train one seed on one machine, with the rollouts in the same process:

```
python src/train_planner.py --tag run1 --seed 1 --updates 450 --roll-port 0
```

The report used three seeds, each with one learner pod and several rollout pods. See `pods/`.

## Evaluation

The validation and test campaigns against pure greedy and tuned greedy:

```
python src/evaluate_planner.py --set validation --policy results/gorkha/train/run1/u0440.pt
python src/evaluate_planner.py --set test --policy results/gorkha/train/run1/u0440.pt --out results/test/run1
python src/evaluate_planner.py --set test --policy results/gorkha/train/run1/u0440.pt --rule tunedpure --out results/test/tuned
```

The same test campaigns with the 2015 damage map as the hidden truth:

```
python src/evaluate_real_map.py --policy results/gorkha/train/run1/u0440.pt --out results/test_real/run1
python src/evaluate_real_map.py --policy results/gorkha/train/run1/u0440.pt --rule tunedpure --out results/test_real/tuned
```

The random, nearest-ward and maximum-uncertainty plans:

```
python src/evaluate_plans.py --plans random,nearby,maxvar --out results/plans/test
python src/evaluate_plans.py --plans random,nearby,maxvar --real --out results/plans/real
```

The selected checkpoints are `run1/u0440.pt`, `run2/u0450.pt` and `run3/u0440.pt`.

## Layout

- `src/` the code. The `*_base` modules hold shared parts of the campaign (roads, travel, score, setup).
- `config.yaml`, `methods/`, `worlds/` the paths and the settings of the campaign world and the planner.
- `pods/` scripts for training with rollout workers on several pods.

## Authors

Angshuman Deb, with Claude (Anthropic) as a coding assistant.
