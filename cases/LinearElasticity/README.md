# Elasticidad lineal

Viga en voladizo 3D (10 × 1 × 1 mm, acero, tracción en la punta) con Gridap, GridapDistributed y
GridapPETSc (CG + GAMG). Se valida con la flecha de Timoshenko. Usa `HyperFEMDistributed` para el
registro y el solver. El operador se ensambla con Gridap o con
[HyperFEMKernels](https://github.com/MultiSimOLab/HyperFEMKernels.jl), repartido entre ranks por
[HyperFEMKernelsGridapDistributedExt](../../packages/HyperFEMKernelsGridapDistributedExt/README.md).
Los barridos se lanzan desde `tools/` (ver el [README del repositorio](../../README.md)).

Una ejecución suelta (desde esta carpeta):

```bash
../../tools/mpiexecjl -n 4 --project=. julia -t 1 run.jl --order 2 --cells 80 8 8 --nullspace --assembler kernels
```

El caso es un paquete con una carga de precompilación: el código compilado queda en `~/.julia/compiled` y los
procesos lo comparten en lugar de compilarlo cada uno (ver [docs/memoria_por_proceso.md](../../docs/memoria_por_proceso.md)).
Después de cambiar `src/`, precompila antes de lanzar `mpiexec` (unos 50 s; `tools/sweep.jl` ya lo hace):

```bash
julia --project=. -e 'using Pkg; Pkg.precompile()'
```

Opciones: `--cells`, `--parts`, `--order`, `--assembler gridap|kernels` (por defecto `gridap`), `--nullspace`,
`--blocksize`, `--vtk`, `--study`, `--tag`, `--no-record`.
