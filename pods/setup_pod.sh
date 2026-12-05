#!/bin/bash
# Install the packages and the data on a fresh pod. Run from the repository root.
set -e
python3 -m venv --system-site-packages /root/venv
/root/venv/bin/pip install -q -r requirements.txt
PATH=/root/venv/bin:$PATH bash get_data.sh
mkdir -p logs
/root/venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
