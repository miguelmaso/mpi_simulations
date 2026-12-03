#!/usr/bin/env bash
# =============================================================================
# Barrido de escalabilidad fuerte: mismo problema, número creciente de procesos.
#
# Uso (desde cualquier carpeta):
#   scripts/strong_scaling.sh
#   NPROCS="1 2 4" CELLS="96 8 8" scripts/strong_scaling.sh            # prueba rápida
#   NULLSPACE=0 scripts/strong_scaling.sh                               # sin modos rígidos
#   MPIEXEC=mpiexec BIND="--bind-to core" scripts/strong_scaling.sh     # MPI del sistema (OpenMPI)
#
# Cada caso se lanza en un mpiexec independiente; run.jl hace primero un
# calentamiento (compilación JIT) y después la ejecución medida.
# Resultado en results/scaling/strong_<fecha>/:
#   timings.csv   una fila por nprocs, tiempos = máximo entre ranks
#   logs/npN.log  salida completa de cada lanzamiento
#   info.txt      máquina, versiones y parámetros (para reproducir)
#   summary.txt   speedup y eficiencia por fase
#   scaling.png   tiempos apilados y eficiencias (scripts/plot_scaling.jl)
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."                      # carpeta del proyecto

# --- Parámetros (se pueden sobrescribir con variables de entorno) ------------
NPROCS=${NPROCS:-"1 2 3 4 6 8 12"}           # secuencia de nº de procesos
CELLS=${CELLS:-"144 12 12"}                  # malla fija (144 divisible por todos los p); 540k DOFs, ~14 GB con p=1
ORDER=${ORDER:-2}
NULLSPACE=${NULLSPACE:-1}                    # 1 = pasar modos de sólido rígido a GAMG
MPIEXEC=${MPIEXEC:-./mpiexecjl}              # en el clúster: mpiexec, srun, ...
BIND=${BIND:-"-bind-to core"}                # sintaxis de MPICH (Hydra); "" para no fijar
OUT=${OUT:-results/scaling/strong_$(date +%Y%m%d_%H%M%S)}

# Un hilo por proceso: el paralelismo lo pone MPI. Evita que BLAS/Julia abran
# hilos extra que compitan por los mismos núcleos.
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

mkdir -p "$OUT/logs"
CSV="$OUT/timings.csv"
EXTRA=()
[[ "$NULLSPACE" == 1 ]] && EXTRA+=(--nullspace)

# --- Metadatos ---------------------------------------------------------------
{
  echo "date:      $(date -Iseconds)"
  echo "host:      $(hostname)"
  echo "commit:    $(git rev-parse --short HEAD 2>/dev/null || echo '?')$(git diff --quiet 2>/dev/null || echo ' (con cambios sin commit)')"
  echo "julia:     $(julia --version)"
  echo "NPROCS:    $NPROCS"
  echo "CELLS:     $CELLS   ORDER: $ORDER   NULLSPACE: $NULLSPACE"
  echo "MPIEXEC:   $MPIEXEC $BIND"
  echo
  lscpu | grep -E "Model name|Nombre del modelo|^CPU\(s\)|Socket|L3" || true
  lscpu -e=CPU,MAXMHZ 2>/dev/null || true
} > "$OUT/info.txt"

echo "Resultados en $OUT"
read -r NX NY NZ <<< "$CELLS"

# --- Barrido -----------------------------------------------------------------
for p in $NPROCS; do
  if (( NX % p != 0 )); then
    echo "AVISO: nx=$NX no es divisible por p=$p (subdominios desiguales)"
  fi
  echo -n "p = $p ... "
  start=$(date +%s)
  # shellcheck disable=SC2086  # BIND se separa en palabras a propósito
  if $MPIEXEC -n "$p" $BIND --project=. julia -t 1 scripts/run.jl \
       --cells $CELLS --order "$ORDER" --parts "$p" 1 1 \
       --csv "$CSV" "${EXTRA[@]}" \
       > "$OUT/logs/np$p.log" 2>&1; then
    echo "ok ($(( $(date +%s) - start )) s)"
  else
    echo "FALLO (ver $OUT/logs/np$p.log)"
  fi
done

echo
julia --project=. scripts/summarize_scaling.jl "$CSV" | tee "$OUT/summary.txt"
julia --project=. scripts/plot_scaling.jl "$OUT"
