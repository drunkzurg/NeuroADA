#!/bin/bash
#SBATCH --job-name=guided_bgpfa
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=250G
#SBATCH --time=24:00:00
#SBATCH --output=magnolia-hpc/logs/%x.%j.out
#SBATCH --error=magnolia-hpc/logs/%x.%j.err
#SBATCH --mail-user=bpaudel2@go.olemiss.edu
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail

# Ensure we are at repo root regardless of submission directory.
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_DIR"

mkdir -p magnolia-hpc/logs

module purge
module load cuda12.8/toolkit/12.8.1
module load python312

# If MAGNOLIA provides a PyTorch module, prefer it (uncomment and set version).
# module load pytorch/<ver>

# Virtualenv (recommended: create with --system-site-packages so it can see module-provided torch)
VENV="$REPO_DIR/magnolia-hpc/.venv"
if [ ! -d "$VENV" ]; then
  echo "ERROR: venv not found at $VENV"
  echo "Create it first (interactive on a compute node):"
  echo "  python -m venv --system-site-packages magnolia-hpc/.venv"
  echo "  source magnolia-hpc/.venv/bin/activate"
  echo "  pip install -r magnolia-hpc/requirements.txt"
  exit 2
fi

source "$VENV/bin/activate"

echo "--- module list ---" > "magnolia-hpc/logs/modules.$SLURM_JOB_ID.txt"
module list 2>> "magnolia-hpc/logs/modules.$SLURM_JOB_ID.txt" || true

echo "--- python ---"
python -c "import sys; print(sys.version)"

python - <<'PY'
try:
  import mgplvm  # noqa: F401
  print('mgplvm import: OK')
except Exception as e:
  print('mgplvm import failed:', repr(e))
  print('Install mgplvm before submitting:')
  print('  pip install -r magnolia-hpc/requirements-mgplvm.txt')
  print('  # or clone + pip install .')
  raise SystemExit(2)
PY

export OMP_NUM_THREADS=4
export NCCL_DEBUG=INFO

# Run: outputs land under magnolia-hpc/runs/<SLURM_JOB_ID>/ by default.
python magnolia-hpc/guidedBgpfa-hpc.py \
  --run-id "$SLURM_JOB_ID" \
  --runs-dir "$REPO_DIR/magnolia-hpc/runs" \
  --mode decode_press
