#!/bin/bash
# Submit the R5 max-smooth parameter sweep used for speed-scaling plots.
#
# Usage:
#   bash jobs/submit_R5_param_sweep.sh [partition]
#
# Physical baseline follows exp3_long_R5_maxsmooth:
#   T_end=200, tau_c=1, Cmag=2, gamma=0.8, r_m=0.1, max_smooth tracker.
# This sweep adds:
#   1) sigma = 2, 3 at baseline gamma/r_m
#   2) sigma = 1 with GAMMAS x DRAGS.
set -euo pipefail

REPO=/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe
LOGDIR=$REPO/jobs/logs
mkdir -p "$LOGDIR"

PARTITION="${1:-huce_cascade}"
MANIFEST="$REPO/jobs/R5_param_sweep_manifest.csv"
JOB_IDS=()

WIDTH_SIGMAS=(2 3)
GAMMAS=(0.4 0.6 0.8 1.0 1.2)
DRAGS=(0.05 0.10)

tag_num() {
  local s="$1"
  s="${s//./p}"
  s="${s//-/m}"
  echo "$s"
}

submit_case() {
  local label="$1"
  local kind="$2"
  local sigma="$3"
  local gamma="$4"
  local r_m="$5"
  local jobfile="$LOGDIR/${label}.slurm"

  cat >> "$MANIFEST" <<EOF
${label},${kind},${sigma},${gamma},${r_m},output/${label}.nc
EOF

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
source /n/sw/Mambaforge-23.11.0-0/etc/profile.d/conda.sh
source /n/sw/Mambaforge-23.11.0-0/etc/profile.d/mamba.sh
mamba activate neuralgcm
echo "PYTHON: \$(which python)"
python -V
python jobs/run_exp3_long.py R5 \\
  name=${label} \\
  sigma=${sigma} \\
  gamma=${gamma} \\
  r_m=${r_m} \\
  output_every=1.0 \\
  save_figures=false \\
  debug_symmetry=false \\
  make_gif=true \\
  gif_stride=2 \\
  gif_fps=8
EOF

  echo "submitting ${label}  sigma=${sigma} gamma=${gamma} r_m=${r_m}"
  jid="$(sbatch --parsable "$jobfile")"
  JOB_IDS+=("$jid")
  echo "  job_id=${jid}"
}

echo "name,kind,sigma,gamma,r_m,nc" > "$MANIFEST"

for sigma in "${WIDTH_SIGMAS[@]}"; do
  label="exp3_long_R5_maxsmooth_sigma$(tag_num "$sigma")"
  submit_case "$label" "sigma" "$sigma" "0.8" "0.10"
done

for gamma in "${GAMMAS[@]}"; do
  for r_m in "${DRAGS[@]}"; do
    label="exp3_long_R5_maxsmooth_sigma1_gamma$(tag_num "$gamma")_r$(tag_num "$r_m")"
    submit_case "$label" "gamma_r" "1.0" "$gamma" "$r_m"
  done
done

dep="$(IFS=:; echo "${JOB_IDS[*]}")"
post_label="R5_param_sweep_postprocess"
post_jobfile="$LOGDIR/${post_label}.slurm"
cat > "$post_jobfile" <<EOF
#!/bin/bash
#SBATCH --job-name=${post_label}
#SBATCH --partition=${PARTITION}
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --dependency=afterany:${dep}
#SBATCH --output=${LOGDIR}/${post_label}.out
#SBATCH --error=${LOGDIR}/${post_label}.err

set -uo pipefail
cd ${REPO}
source /n/sw/Mambaforge-23.11.0-0/etc/profile.d/conda.sh
source /n/sw/Mambaforge-23.11.0-0/etc/profile.d/mamba.sh
mamba activate neuralgcm
echo "PYTHON: \$(which python)"
python -V
python scripts/analyze_R5_param_sweep.py \\
  --manifest ${MANIFEST} \\
  --outdir ${REPO}/figures/R5_param_sweep \\
  --tlo 40 \\
  --thi 100
EOF

post_jid="$(sbatch --parsable "$post_jobfile")"

echo "manifest: $MANIFEST"
echo "postprocess job_id=${post_jid} dependency=afterany:${dep}"
