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

Opciones: `--cells`, `--parts`, `--order`, `--assembler gridap|kernels` (por defecto `gridap`), `--nullspace`,
`--blocksize`, `--vtk`, `--study`, `--tag`, `--no-record`.
