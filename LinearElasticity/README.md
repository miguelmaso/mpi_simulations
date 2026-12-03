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
scripts/run.jl               # punto de entrada con mpiexec (+ argumentos CLI)
scripts/debug.jl             # 1 proceso emulando 4 subdominios (sin MPI)
results/                     # salida VTK (beam.pvtu + piezas por rank)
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
`--csv fichero` (añadir una fila de tiempos). Antes de la ejecución medida, `run.jl`
resuelve un problema diminuto para que la compilación JIT no entre en los tiempos. Ejemplo:

```bash
./mpiexecjl -n 4 --project=. julia -t 1 scripts/run.jl --order 2 --cells 80 8 8 --parts 2 2 1
```

Sin MPI (modo debug de PartitionedArrays, útil para desarrollar):

```bash
julia --project=. scripts/debug.jl
```

Los resultados se abren en ParaView con `results/beam.pvtu` (campo `part` = subdominio).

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
p = 1, 2, 3, 4, 6, 8, 12 y deja en
`results/scaling/strong_<fecha>/` el CSV de tiempos, los logs y un resumen con speedup y
eficiencia (`scripts/summarize_scaling.jl`). Los parámetros se cambian con variables de
entorno, por ejemplo `NPROCS="1 2 4" CELLS="96 8 8" scripts/strong_scaling.sh`.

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
