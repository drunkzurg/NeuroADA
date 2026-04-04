#!/bin/bash
set -euo pipefail

# Intended use: run inside an interactive GPU allocation.
# Example:
#   srun -p gpuq --gpus=1 -c16 --mem=250G --time=01:00:00 --pty /bin/bash
#   cd <repo>
#   bash magnolia-hpc/smoke_test.sh

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_DIR"

module purge
module load cuda12.8/toolkit/12.8.1
module load python312

VENV="$REPO_DIR/magnolia-hpc/.venv"
if [ ! -d "$VENV" ]; then
  echo "Creating venv at magnolia-hpc/.venv (with --system-site-packages)"
  python -m venv --system-site-packages "$VENV"
fi

source "$VENV/bin/activate"

pip install -r magnolia-hpc/requirements.txt

# Optional mgplvm install (uncomment one):
# pip install -r magnolia-hpc/requirements-mgplvm.txt
# git clone https://github.com/tachukao/mgplvm-pytorch && (cd mgplvm-pytorch && pip install .)

python - <<'PY'
import sys
print('python:', sys.version.split()[0])
try:
    import torch
    print('torch:', getattr(torch, '__version__', None))
    print('cuda available:', torch.cuda.is_available(), 'count:', torch.cuda.device_count())
except Exception as e:
    print('torch import failed:', repr(e))

try:
    import mgplvm as mgp
    print('mgplvm import: OK', getattr(mgp, '__version__', None))
except Exception as e:
    print('mgplvm import failed:', repr(e))
    print('To install mgplvm on MAGNOLIA, use ONE of:')
    print('  pip install -r magnolia-hpc/requirements-mgplvm.txt')
    print('  git clone https://github.com/tachukao/mgplvm-pytorch')
    print('  cd mgplvm-pytorch && pip install .')
PY

echo "Smoke test done. Optional: run a tiny guided job:"
echo "  python magnolia-hpc/guidedBgpfa-hpc.py --max-steps 20 --trial-min 50 --trial-max 55 --run-id smoke"
