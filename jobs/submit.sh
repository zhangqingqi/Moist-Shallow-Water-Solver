#!/bin/bash
# Submit one sbatch job per mitigation experiment.
# Usage: bash submit.sh
set -euo pipefail

REPO=/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe
LOGDIR=$REPO/jobs/logs
mkdir -p "$LOGDIR"

# Partition can be overridden: bash submit.sh huce_cascade
PARTITION="${1:-test}"

# Each entry: LABEL "k=v k=v ..."
EXPS=(
  "R0_baseline      ::"
  "R1_lockyc        :: lock_yc=true"
  "R2_qfloor        :: q_floor=true"
  "R3_nuq           :: nu_q=0.01"
  "R4_all           :: lock_yc=true q_floor=true nu_q=0.01"
  "R5_maxsmooth     :: tracker=max_smooth band_y=2.0 sigma=1.0"
  "R6_maxsmooth_all :: tracker=max_smooth band_y=2.0 sigma=1.0 q_floor=true nu_q=0.01"
)

for entry in "${EXPS[@]}"; do
  label="${entry%%::*}"; label="${label// /}"
  args="${entry#*::}"
  jobfile="$LOGDIR/${label}.slurm"
  cat > "$jobfile" <<EOF
#!/bin/bash
#SBATCH --job-name=${label}
#SBATCH --partition=${PARTITION}
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=${LOGDIR}/${label}.out
#SBATCH --error=${LOGDIR}/${label}.err

set -uo pipefail
cd ${REPO}
# The user's interactive shell is zsh and ~/.zshrc activates the
# neuralgcm env; ~/.bashrc only does conda init. Source conda explicitly
# and activate the env so 'python' has numpy/xarray/scipy available.
source /n/sw/Mambaforge-23.11.0-0/etc/profile.d/conda.sh
source /n/sw/Mambaforge-23.11.0-0/etc/profile.d/mamba.sh
mamba activate neuralgcm
echo "PYTHON: \$(which python)"
python -V
python jobs/run_one.py ${label} ${args}
EOF
  echo "submitting ${label}"
  sbatch "$jobfile"
done
