#!/bin/bash
# Start the rollout worker of one seed on this pod. Usage: bash pods/start_worker.sh SEED PROCESSES
set -e
SEED=$1
PROCS=$2
PORT=$((5580 + SEED))
mkdir -p logs
nohup /root/venv/bin/python src/world2_roll.py --connect 127.0.0.1:$PORT --key /root/roll_$SEED.key \
  --procs $PROCS --tag pod$SEED --log-dir logs/roll$SEED > logs/roll$SEED.log 2>&1 < /dev/null &
echo "worker of seed $SEED started with $PROCS processes"
