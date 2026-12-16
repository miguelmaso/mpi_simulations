# Elasticidad lineal con HyperFEMKernels

La misma viga que [LinearElasticity](../LinearElasticity/README.md), con la misma malla, espacios y solver.
Solo cambia el ensamblaje: kernels compilados de
[HyperFEMKernels](https://github.com/MultiSimOLab/HyperFEMKernels.jl), repartidos entre ranks por
[HyperFEMKernelsGridapDistributedExt](../../packages/HyperFEMKernelsGridapDistributedExt/README.md), cuyos tests
comparan la matriz y el vector con los de Gridap.

Una ejecución suelta (desde esta carpeta):

```bash
../../tools/mpiexecjl -n 4 --project=. julia -t 1 run.jl --order 2 --cells 80 8 8 --nullspace
```

Opciones: las de LinearElasticity salvo `--solver`, más `--general-cells` (ensambla sin los atajos para
celdas iguales o afines: el coste de una malla distorsionada).
