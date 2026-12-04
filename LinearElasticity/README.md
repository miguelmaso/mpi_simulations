# Elasticidad lineal con Gridap + MPI

Primer paso hacia HyperFEM con MPI: un problema de elasticidad lineal resuelto
con **Gridap puro** en paralelo, siguiendo los tutoriales de Gridap
(*Linear elasticity* y *Distributed computing with Gridap / GridapPETSc*).

## Problema

Viga en voladizo 3D `L × B × H = 10 × 1 × 1` (mm), acero (`E = 210 GPa`, `ν = 0.3`),
empotrada en `x = 0` y con tracción uniforme `q = 1 MPa` en `-z` sobre la cara `x = L`.
Como validación se compara la flecha media de la punta con la de Timoshenko.

Paquetes: `Gridap`, `GridapDistributed` (modelo y espacios FE distribuidos),
`PartitionedArrays` (back-end MPI / debug), `GridapPETSc` (solver CG + GAMG), `MPI`.

## Estructura

```
src/LinearElasticityMPI.jl   # modelo, formulación, solver, post-proceso
src/KrylovSolvers.jl         # near-null space y block size para GAMG
src/Runs.jl                  # registro de ejecuciones e índice (solo stdlib, sin MPI)
scripts/run.jl               # punto de entrada con mpiexec (+ argumentos CLI)
scripts/debug.jl             # 1 proceso emulando 4 subdominios (sin MPI)
scripts/strong_scaling.sh    # barrido de escalabilidad fuerte
scripts/scaling_report.jl    # tabla y figura de un estudio, desde el índice
scripts/collect_runs.jl      # regenera el índice
../data/                     # registros, índice y figuras (fuera de git)
```

## Instalación (una vez)

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

```bash
julia --project=. -e 'using MPI; MPI.install_mpiexecjl(destdir=".")'
```

`mpiexecjl` lanza el `mpiexec` del MPI que usa MPI.jl (por defecto MPICH_jll,
el mismo con el que está compilado PETSc_jll), así que no hace falta MPI del sistema.

## Ejecución

```bash
./mpiexecjl -n 4 --project=. julia -t 1 scripts/run.jl
```

Opciones: `--cells nx ny nz`, `--parts px py pz` (por defecto `(nprocs,1,1)`),
`--order k`, `--solver petsc|julia`, `--nullspace` (modos de sólido rígido para GAMG),
`--blocksize 3|1`, `--vtk` (escribir los campos), `--study nombre`, `--tag t`, `--no-record`.
Antes de la ejecución medida, `run.jl` resuelve un problema diminuto para que la compilación JIT
no entre en los tiempos. Ejemplo:

```bash
./mpiexecjl -n 4 --project=. julia -t 1 scripts/run.jl --order 2 --cells 80 8 8 --parts 2 2 1
```

Sin MPI (modo debug de PartitionedArrays, útil para desarrollar):

```bash
julia --project=. scripts/debug.jl
```

Con `--vtk`, los campos quedan en `<run>/fields/beam.pvtu` y se abren en ParaView (campo `part` =
subdominio).

## Registro de ejecuciones

Cada ejecución medida escribe su propia carpeta `data/runs/<run_id>/`, en la raíz del repositorio
(o en `$MPISIM_DATA` si está definida, p. ej. un disco local en el clúster):

| Fichero | Contenido |
|---|---|
| `run.toml` | estudio, barrido, etiquetas, parámetros, host, nº de procesos, versiones, commit (y si había cambios) |
| `metrics.toml` | GDL, nnz, partición (GDL propios/fantasma, desequilibrio), tiempos por fase (mín/máx/media), memoria por fase y pico (suma/máx), bytes/GDL, iteraciones, motivo de convergencia, cantidad de interés y su error |
| `ranks.csv` | por rank: CPU, tipo de núcleo (P/E) y frecuencia máxima, dominio L3, GDL, nnz, memoria al final de cada fase |
| `Manifest.toml`, `code.diff` | entorno de Julia y cambios sin commit |
| `stdout.log` | salida completa (la escribe el lanzador) |

El nombre de la carpeta no significa nada: todo está en los ficheros. `scripts/collect_runs.jl`
reúne una fila por ejecución en `data/index/runs.csv`, que se puede borrar y regenerar cuando se
quiera. Para analizar en Julia:

```julia
include("src/Runs.jl"); using .Runs
rows = collect_runs()                       # o read_index()
q2 = filter(r -> r["params.order"] == 2 && r["env.nprocs"] >= 4, rows)
```

La memoria es la residente (`VmRSS`) al final de cada fase y el pico (`VmHWM`) del proceso.
Cada proceso parte de ~1,4 GB (Julia, paquetes y código compilado), así que con muchos procesos
esa base pesa: `memory.bytes_per_dof_above_start` la descuenta. Más detalle en
[docs/medidas_y_datos.md](../docs/medidas_y_datos.md).

## Resultados de referencia (este ordenador)

| Caso | GDL | Flecha FEM | Timoshenko | Error |
|---|---|---|---|---|
| orden 1, 40×4×4, 4 procs | 3 000 | 0.018378 | 0.019196 | 4.3 % (bloqueo por flexión de Q1) |
| orden 2, 40×4×4, 4 procs | 19 440 | 0.019051 | 0.019196 | 0.76 % |

La solución con 1 proceso (solver directo) y 4 procesos (PETSc, partición 2×2×1)
coincide hasta ~1e-10. Los tiempos que imprime `PTimer` están dominados por la
compilación JIT de Julia en estas mallas pequeñas.

## Escalabilidad fuerte

```bash
scripts/strong_scaling.sh
```

Lanza la malla Q2 de 144×12×12 (540k DOFs, unos 14 GB de pico con p = 1) con
p = 1, 2, 3, 4, 6, 8, 12. Cada ejecución deja su registro, con el mismo `study` y el mismo
`sweep` (fecha del barrido). Al terminar, `scripts/scaling_report.jl` imprime la tabla y guarda
en `data/figures/<estudio>__<barrido>.png` cuatro paneles: tiempo por fase, eficiencias (también
la del tiempo por iteración, porque las iteraciones de GAMG cambian con la partición), iteraciones
y memoria. Bajo cada p se indican los núcleos usados (`P5.0×1 P4.9×3 E4.0×2`). Los parámetros se
cambian con variables de entorno:

```bash
STUDY=prueba NPROCS="1 2 4" CELLS="96 8 8" scripts/strong_scaling.sh
```

Para rehacer el informe de un estudio sin volver a ejecutar:

```bash
julia --project=. scripts/scaling_report.jl strong_scaling        # último barrido
```

```bash
julia --project=. scripts/scaling_report.jl strong_scaling all    # todos los barridos
```

## Hacia el servidor de cálculo

En un clúster conviene usar el MPI del sistema (el de la red de interconexión):

```bash
julia --project=. -e 'using MPIPreferences; MPIPreferences.use_system_binary()'
```

Esto crea `LocalPreferences.toml` (ignorado en git, es específico de cada máquina).
Ojo: PETSc_jll está compilado contra MPICH_jll; con MPI del sistema habrá que
apuntar GridapPETSc a una instalación de PETSc del sistema (`JULIA_PETSC_LIBRARY`
y `] build GridapPETSc`). Después se lanza con el `mpiexec`/`srun` del clúster:

```bash
srun -n 64 julia -t 1 --project=. scripts/run.jl --cells 200 20 20 --parts 4 4 4
```

## Siguientes pasos posibles

- Mallas no estructuradas distribuidas (GridapGmsh + particionado).
- Sustituir el modelo constitutivo por los de HyperFEM (no lineal, Newton distribuido).
