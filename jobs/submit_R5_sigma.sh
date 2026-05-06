#!/bin/bash
# Submit R5 maxsmooth runs with varying heater sigma (sx=sy) on huce_cascade.
# Usage: bash submit_R5_sigma.sh [partition]
set -euo pipefail

REPO=/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe
LOGDIR=$REPO/jobs/logs
mkdir -p "$LOGDIR"

PARTITION="${1:-huce_cascade}"

SIGMAS=(0.5 1.0)

for sigma in "${SIGMAS[@]}"; do
  label="R5_maxsmooth_sigma${sigma}"
  jobfile="$LOGDIR/${label}.slurm"
  cat > "$jobfile" <<EOF
#!/bin/bash
#SBATCH --job-name=${label}
#SBATCH --partition=${PARTITION}
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=${LOGDIR}/${label}.out
#SBATCH --error=${LOGDIR}/${label}.err

set -uo pipefail
cd ${REPO}
# Slurm batch is bash; ~/.bashrc only conda-init's, so activate the env explicitly.
source /n/sw/Mambaforge-23.11.0-0/etc/profile.d/conda.sh
source /n/sw/Mambaforge-23.11.0-0/etc/profile.d/mamba.sh
mamba activate neuralgcm
echo "PYTHON: \$(which python)"
python -V
python jobs/run_exp3_long.py R5 ${sigma}
EOF
  echo "submitting ${label}  (partition=${PARTITION}, sigma=${sigma})"
  sbatch "$jobfile"
done
