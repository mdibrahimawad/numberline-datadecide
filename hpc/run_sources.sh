#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=15:00:00
#SBATCH --output=source-%j.log
#SBATCH --no-requeue
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside an allocated Slurm GPU job only}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
case "$(hostname -s)" in lo-01|lo-02|login*) echo "Refusing login node"; exit 1;; esac
test -f hpc/run_sources.sh || { echo "Submit from acl-sources directory"; exit 1; }
umask 077
# Count environment installation, data and weights against the same clock.
now=$(date +%s)
end=$((now+53700))
if [[ -n ${SLURM_JOB_END_TIME:-} ]] && (( SLURM_JOB_END_TIME-180 < end )); then
  end=$((SLURM_JOB_END_TIME-180))
fi
(( end > now+300 )) || { echo "Allocation too short"; exit 1; }
export TRIAL_DEADLINE=$end
exec timeout --kill-after=30 "$((end-now))" bash hpc/worker.sh
