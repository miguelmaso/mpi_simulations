# Elasticidad lineal con HyperFEMKernels

La misma viga que [LinearElasticity](../LinearElasticity/README.md), con la misma malla, espacios y solver.
Solo cambia el ensamblaje: kernels compilados de
[HyperFEMKernels](https://github.com/MultiSimOLab/HyperFEMKernels.jl), que es de memoria compartida. Cada
rank ensambla sus celdas propias y fantasma y se queda con sus filas (`src/KernelAssembly.jl`).

Una ejecución suelta (desde esta carpeta):

```bash
../../tools/mpiexecjl -n 4 --project=. julia -t 1 run.jl --order 2 --cells 80 8 8 --nullspace
```

Comprobación de la matriz y el vector frente a Gridap, sin MPI:

```bash
julia --project=. check.jl
```

Opciones: las de LinearElasticity salvo `--solver`, más `--general-cells` (ensambla sin los atajos para
celdas iguales o afines: el coste de una malla distorsionada).
