# Elasticidad lineal con Gridap + MPI

Viga en voladizo 3D (10 × 1 × 1 mm, acero, tracción en la punta) con Gridap, GridapDistributed y
GridapPETSc (CG + GAMG). Se valida con la flecha de Timoshenko. Cada ejecución deja su registro en
`../data/runs/` (ver el [README del repositorio](../README.md)).

## Instalación

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

```bash
julia --project=. -e 'using MPI; MPI.install_mpiexecjl(destdir=".")'
```

## Uso

```bash
./mpiexecjl -n 4 --project=. julia -t 1 scripts/run.jl --order 2 --cells 80 8 8 --nullspace
```

Opciones: `--cells`, `--parts`, `--order`, `--solver petsc|julia`, `--nullspace`, `--blocksize`,
`--vtk`, `--study`, `--tag`, `--no-record`. Sin MPI: `julia --project=. scripts/debug.jl`.

Barrido de escalado fuerte e informe (tabla y figura en `../data/figures/`):

```bash
STUDY=prueba NPROCS="1 2 4" CELLS="96 8 8" scripts/strong_scaling.sh
```

```bash
julia --project=. scripts/scaling_report.jl prueba
```
