#!/bin/bash
# dtests.sh — the deterministic test suite (examples/sound.jl, gaussian.jl, shearwave_decay.jl, shearwave_scan.jl) of the one scheme
# (the n-scheme, docs/focus_plan.tex), side by side on one node, one thread each.  Figures (Agg) and logs in $OUT/.
# (Until 2026-11-28 it ran three Hamiltonians and volumes, SPH_HAMILTONIAN/SPH_VOLUME, and the 1D tests: the tag pre-prune.)
#   R=$HOME/stochastic-sph-run; cd $SCRATCH/sph
#   sbatch -A m3722 -q debug -C cpu -N 1 -t 00:30:00 --export=ALL,SR_REPO=$R $R/nersc/dtests.sh [out]
#SBATCH -J sph_dtests
#SBATCH -o slurm/%x-%j.out
set -uo pipefail
R=${SR_REPO:?set SR_REPO}
OUT=${1:-$SCRATCH/sph/number_tests}
module load julia/release python >/dev/null 2>&1
export JULIA_DEPOT_PATH=${JULIA_DEPOT_PATH:-/global/common/software/m3722/$USER/julia_depot}
PROJ=${SR_PLOTPROJECT:-$HOME/stochastic-sph}          # an environment with PyPlot
cd "$R"
echo "dtests.sh: $(git -C $R rev-parse --short HEAD) on $(hostname), $(date)"
run() {   # name "script [args]" [env...]
    local name=$1 script=$2;  shift 2
    mkdir -p "$OUT"
    ( t0=$(date +%s)
      env SR_FIGDIR="$OUT" "$@" srun --exact -n1 -c 2 --cpu-bind=cores \
          julia -t 1 --startup-file=no --project="$PROJ" examples/$script > "$OUT/$name.log" 2>&1
      echo "$name exit $? $(( $(date +%s) - t0 )) s" >> "$OUT/status.txt" ) &
}
# sound.jl and gaussian.jl (they replaced testsound*.jl and testgaussian.jl on 2026-11-28;
# testdiffuse.jl and testshearwave.jl were retired then too, examples/legacy):
# the old parameters, the outputs in $OUT
run sound "sound.jl 1.0 1.5 2 1 1 sound_ideal" SR_ETABYS=0 SR_H=0.1 SR_OUTDIR="$OUT"
run sound_viscous "sound.jl 1.0 2.0 2 1 1 sound_viscous" SR_H=0.03 SR_OUTDIR="$OUT"
run gaussian "gaussian.jl 1.0 2.0 2.2" SR_H=0.015 SR_OUTDIR="$OUT"
run decay shearwave_decay.jl
run decay_eta0.002 shearwave_decay.jl SW_ETA=0.002 SW_OUT=shearwave_decay_eta0.002.png
run scan shearwave_scan.jl SC_KERNELS=C2,C6 SC_HA=2,3
wait
echo "dtests.sh: done $(date)"
