#!/usr/bin/env bash
# =============================================================================
# Barrido de escalabilidad fuerte: mismo problema, número creciente de procesos.
#
# Uso (desde cualquier carpeta):
#   STUDY=strong_q2_beam scripts/strong_scaling.sh
#   STUDY=prueba NPROCS="1 2 4" CELLS="96 8 8" scripts/strong_scaling.sh     # prueba rápida
#   STUDY=strong_q1_beam ORDER=1 CELLS="288 24 24" TAGS="solo-P" scripts/strong_scaling.sh
#   MPIEXEC=mpiexec BIND="--bind-to core" scripts/strong_scaling.sh          # MPI del sistema (OpenMPI)
#
# Cada caso se lanza en un mpiexec independiente; run.jl hace primero un calentamiento
# (compilación JIT) y después la ejecución medida, que escribe su propio registro en
# data/runs/<run_id>/ (ver src/Runs.jl). Todas las ejecuciones del barrido comparten
# `study` (el nombre que se da aquí) y `sweep` (fecha y hora del barrido). Al terminar se
# regenera el índice y scripts/scaling_report.jl deja la tabla y la figura en data/figures/.
#
# La información que antes iba en el nombre de la carpeta (orden, malla, núcleos E, ...) está
# en el registro de cada ejecución: parámetros, entorno y CPU/tipo de núcleo de cada rank.
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."                      # carpeta del caso

# --- Parámetros (se pueden sobrescribir con variables de entorno) ------------
STUDY=${STUDY:-strong_scaling}               # nombre del estudio: agrupa barridos comparables
NPROCS=${NPROCS:-"1 2 3 4 6 8 12"}           # secuencia de nº de procesos
CELLS=${CELLS:-"144 12 12"}                  # malla fija (144 divisible por todos los p); 540k DOFs, ~14 GB con p=1
ORDER=${ORDER:-2}
NULLSPACE=${NULLSPACE:-1}                    # 1 = pasar modos de sólido rígido a GAMG
TAGS=${TAGS:-""}                             # etiquetas libres separadas por espacios
MPIEXEC=${MPIEXEC:-./mpiexecjl}              # en el clúster: mpiexec con -f hostfile, ...
BIND=${BIND:-"-bind-to core"}                # sintaxis de MPICH (Hydra); "" para no fijar
DATA=${MPISIM_DATA:-$(cd .. && pwd)/data}    # misma carpeta que Runs.default_datadir()
SWEEP=$(date +%Y%m%d-%H%M%S)

# Un hilo por proceso: el paralelismo lo pone MPI. Evita que BLAS/Julia abran
# hilos extra que compitan por los mismos núcleos.
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPISIM_DATA=$DATA

EXTRA=(--study "$STUDY" --sweep "$SWEEP")
[[ "$NULLSPACE" == 1 ]] && EXTRA+=(--nullspace)
for t in $TAGS; do EXTRA+=(--tag "$t"); done

echo "Estudio $STUDY, barrido $SWEEP → $DATA/runs/"
read -r NX NY NZ <<< "$CELLS"

# --- Barrido -----------------------------------------------------------------
for p in $NPROCS; do
  if (( NX % p != 0 )); then
    echo "AVISO: nx=$NX no es divisible por p=$p (subdominios desiguales)"
  fi
  RUN_ID="$(date +%Y%m%d-%H%M%S)-$(tr -dc a-z0-9 < /dev/urandom | head -c4 || true)"
  DIR="$DATA/runs/$RUN_ID"
  mkdir -p "$DIR"
  export MPISIM_LAUNCH="$MPIEXEC -n $p $BIND"   # queda en run.toml (env.launch)
  echo -n "p = $p ($RUN_ID) ... "
  start=$(date +%s)
  # shellcheck disable=SC2086  # BIND se separa en palabras a propósito
  if $MPIEXEC -n "$p" $BIND --project=. julia -t 1 scripts/run.jl \
       --cells $CELLS --order "$ORDER" --parts "$p" 1 1 --run-id "$RUN_ID" "${EXTRA[@]}" \
       > "$DIR/stdout.log" 2>&1; then
    echo "ok ($(( $(date +%s) - start )) s)"
  else
    echo "FALLO (ver $DIR/stdout.log)"
  fi
done

echo
julia --project=. scripts/scaling_report.jl "$STUDY" "$SWEEP"
