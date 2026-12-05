#!/bin/bash
# Start the learner of one seed. Usage: bash pods/start_learner.sh SEED [LOCAL_ROLLOUT_PROCESSES]
set -e
SEED=$1
LOCAL=${2:-1}
PORT=$((5580 + SEED))
KEY=/root/roll_$SEED.key
test -f $KEY || head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > $KEY
mkdir -p logs
nohup /root/venv/bin/python src/train_planner.py --tag run$SEED --seed $SEED --updates 450 --device gpu --threads 2 \
  --roll-port $PORT --roll-key $KEY --roll-local $LOCAL --roll-device gpu > logs/run$SEED.log 2>&1 < /dev/null &
echo "learner of seed $SEED on port $PORT, log logs/run$SEED.log"
