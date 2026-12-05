# Training on pods

Each seed used one learner pod (GPU) and three or four rollout pods (CPU or GPU). The learner runs PPO and
serves rollout shares on a port. Each rollout pod connects through an ssh reverse tunnel, plays its share of the
192 campaigns of an update and returns the decisions.

1. On every pod, clone this repository into `/root/gorkha-cs230` and run `bash pods/setup_pod.sh`.
2. On the learner pod: `bash pods/start_learner.sh 1` (seed 1, port 5581).
3. On the learner pod, open a tunnel to each rollout pod and copy the key:
   ```
   scp -P PORT /root/roll_1.key root@IP:/root/roll_1.key
   ssh -p PORT -f -N -R 5581:127.0.0.1:5581 root@IP
   ```
4. On each rollout pod: `bash pods/start_worker.sh 1 8` (seed 1, 8 processes).

Rollout pods can join or leave at any update. Logs go to `logs/`.
