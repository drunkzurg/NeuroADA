# Magnolia HPC (MAGNOLIA / Slurm `gpuq`) runner

This folder is the standalone entrypoint for running **guided bGPFA** on MAGNOLIA GPU nodes.

## What goes where

- `magnolia-hpc/guidedBgpfa-hpc.py`: the program you run on MAGNOLIA.
- `magnolia-hpc/logs/`: Slurm stdout/err + module list (ignored by git).
- `magnolia-hpc/runs/<run_id>/`: all run artifacts (ignored by git):
  - `guidedBgpfalogs.txt` (append-only per run)
  - `run_metadata.json` and `pip_freeze.txt`
  - exported checkpoint under `checkpoints/`
  - `*_latents.npz`
  - `latentDL/<stem>/` (per-property training AUC plots + final mean±SEM and sliding-window AUC plots)

## Interactive GPU session (recommended for setup)

From the login node:

```bash
tmux new -s mag
srun -p gpuq --gpus=1 -c16 --mem=250G --time=01:00:00 --pty /bin/bash
```

Then on the allocated node:

```bash
module purge
module load cuda12.8/toolkit/12.8.1
module load python312
nvidia-smi
```

## Create the virtualenv + install deps

Recommended (lets your venv reuse a module-provided PyTorch if present):

```bash
cd <repo-root>
python -m venv --system-site-packages magnolia-hpc/.venv
source magnolia-hpc/.venv/bin/activate
pip install -r magnolia-hpc/requirements.txt
```

Install mgplvm (recommended on HPC):

```bash
git clone https://github.com/tachukao/mgplvm-pytorch
cd mgplvm-pytorch
pip install .
```

Alternative (VCS install via pip):

```bash
pip install -r magnolia-hpc/requirements-mgplvm.txt
```

If MAGNOLIA provides a `pytorch/<ver>` module, load it before creating/using the venv.

## Smoke test

```bash
cd <repo-root>
bash magnolia-hpc/smoke_test.sh
```

## Batch submission (production)

Submit from the repo root:

```bash
sbatch magnolia-hpc/guidedBgpfa.sbatch
```

Monitor:

```bash
squeue -u $USER
scontrol show job <JOBID>
```

Outputs:
- Slurm logs: `magnolia-hpc/logs/`
- Run artifacts: `magnolia-hpc/runs/<JOBID>/`

## Running manually

```bash
python magnolia-hpc/guidedBgpfa-hpc.py PFC_con_6.csv --rat-id 1 --tmin 0.5 --tmax 3.5
```

Optional knobs:

```bash
python magnolia-hpc/guidedBgpfa-hpc.py PFC_con_6.csv --rat-id 1 --max-steps 2000 --steps-per-eval 40
python magnolia-hpc/guidedBgpfa-hpc.py PFC_con_6.csv --rat-id 1 --guidance-full-decoder
```

To control where artifacts go:

```bash
python magnolia-hpc/guidedBgpfa-hpc.py PFC_con_6.csv \
  --runs-dir magnolia-hpc/runs \
  --run-id mytest
```
