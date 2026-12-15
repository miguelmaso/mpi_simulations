# mpi_simulations

Aprendizaje progresivo de simulación distribuida con Gridap + MPI, camino de HyperFEM en el
clúster MultiSimO. Plan en [PLAN.md](PLAN.md); catálogo de métricas en
[docs/medidas_y_datos.md](docs/medidas_y_datos.md).

## Estructura

Principio: **el nombre de carpeta no significa nada; el significado está en los metadatos, y se
consulta en lugar de navegar.**

```
mpi_simulations/
├── PLAN.md
├── docs/                         # notas, informes de cada fase (con las figuras que citan)
├── packages/
│   └── HyperFEMDistributed/      # código que importan los casos (paquete, extensiones: por decidir)
│       └── src/
│           ├── Runs.jl           #   registro de ejecuciones
│           ├── KrylovSolvers.jl  #   near-null space y block size para GAMG
│           └── PetscDiagnostics.jl  # ksp_view, log de PETSc, residuos
├── cases/                        # qué se calcula: una carpeta con su Project.toml por caso
│   ├── LinearElasticity/
│   │   ├── src/                  #   formulación, solver
│   │   ├── run.jl                #   punto de entrada: params → registro
│   │   └── debug.jl              #   sin MPI (PartitionedArrays en modo debug)
│   ├── LinearElasticityKernels/  # la misma viga, ensamblada con HyperFEMKernels
│   │   ├── src/                  #   KernelAssembly.jl: reparto entre ranks
│   │   ├── run.jl
│   │   └── check.jl              #   compara matriz y vector con los de Gridap
│   └── Stream/                   # ancho de banda de memoria de la máquina (Copy, Triad)
│       ├── src/
│       └── run.jl
├── studies/                      # definiciones de estudios (en git): qué se barre y por qué
│   ├── strong_q2_beam.toml       #   parámetros fijos + barridos + hipótesis
│   ├── strong_q2_beam_kernels.toml
│   ├── strong_q2_beam_kernels_general.toml
│   └── stream_laptop.toml
├── tools/                        # programas que no son de un caso; entorno propio (Plots)
│   ├── sweep.jl                  #   lanzador de estudios
│   ├── report.jl                 #   tabla y figura de un barrido
│   ├── plots/
│   │   ├── axes.jl               #   eje de procesos y colores, comunes a todos los gráficos
│   │   └── panels.jl             #   una función por gráfico
│   └── mpiexecjl                 #   lanzador de MPI.jl (fuera de git)
└── data/                         # fuera de git; $MPISIM_DATA para cambiarla (disco local en el clúster)
    ├── runs/
    │   └── 20261203-134458-a3f9/ # run_id = fecha + sufijo aleatorio; sin significado
    │       ├── run.toml          #   parámetros + entorno + máquina
    │       ├── metrics.toml      #   resultados agregados
    │       ├── ranks.csv         #   métricas por rank
    │       ├── cpus.csv          #   por CPU lógica: tipo, frecuencia, L3, NUMA, núcleo físico
    │       ├── residuals.csv
    │       ├── petsc_log.txt     #   -log_view (etapa "measured")
    │       ├── ksp_view.txt      #   -ksp_view (jerarquía de GAMG)
    │       ├── stdout.log
    │       └── fields/           #   VTK solo si se pide
    └── figures/
```

`packages/` es código que se importa con `using`; `tools/` son programas que se ejecutan.

## Instalación (una vez)

```bash
julia --project=cases/LinearElasticity -e 'using Pkg; Pkg.instantiate()'
```

```bash
julia --project=cases/LinearElasticityKernels -e 'using Pkg; Pkg.instantiate()'
```

```bash
julia --project=cases/Stream -e 'using Pkg; Pkg.instantiate()'
```

```bash
julia --project=tools -e 'using Pkg; Pkg.instantiate(); using MPI; MPI.install_mpiexecjl(destdir="tools")'
```

## Uso

```bash
julia --project=tools tools/sweep.jl studies/strong_q2_beam.toml     # lanza
```

```bash
julia --project=tools tools/report.jl studies/strong_q2_beam.toml    # tabla y figura del último barrido
```

Ancho de banda de la máquina (una vez por máquina, con el mismo perfil de energía que los demás
estudios):

```bash
julia --project=tools tools/sweep.jl studies/stream_laptop.toml
```

Prueba rápida de un estudio: añadir a `sweep.jl` `--set nprocs=[1,2] --set cells=[48,6,6] --study prueba`.
Para el informe de un barrido concreto, añadir a `report.jl` el identificador que imprime `sweep.jl`.

## Flujo

1. **Estudio:** un TOML declara los parámetros fijos, los que se barren y la hipótesis. El lanzador
   (`tools/sweep.jl`) genera una ejecución por combinación y le pone `study = "strong_q2_beam"`.
2. **Ejecución:** `run.jl` recibe los parámetros, ejecuta y escribe *su* carpeta `data/runs/<run_id>/`.
   Solo escribe el rank 0, con las métricas por rank reunidas por MPI. Nunca escribe fuera de su
   carpeta.
3. **Informe:** `tools/report.jl` lee `data/runs/*/`, se queda con las ejecuciones de un barrido y
   dibuja los gráficos que pide el estudio.

Para buscar carpetas a mano: `grep -l 'study = "strong_q2_beam"' data/runs/*/run.toml`.

## Pregunta → gráfico

| Pregunta | Gráfico |
|---|---|
| ¿Escala y qué fase falla? | Tiempo por fase, eficiencia (también por iteración) e iteraciones frente a p |
| ¿Escala en débil? | Tiempo e iteraciones frente a p con GDL/rank fijos |
| ¿Importa la partición? | Interfaz y desequilibrio frente a tiempo de ensamblado y solve |
| ¿En qué se va la memoria? | bytes/GDL por fase y orden, con la línea de 15 kB/GDL |
| ¿Hasta qué tamaño cabe? | Pico frente a GDL, con capacidad del portátil, el nodo y el clúster |
| ¿Está limitado por memoria? | Ancho de banda efectivo del solve, junto al informe de STREAM; roofline |
| ¿Qué discretización conviene? | Error frente a GDL, memoria y tiempo, con el frente de Pareto |
| ¿Qué necesito para un error dado? | Memoria y tiempo para err = 1e-2…1e-4, por orden |
| ¿El solver es robusto? | Residuo, iteraciones frente a GDL y orden, complejidad de operador |
| ¿Hilos o varios nodos? | Tiempo y memoria frente a ranks × hilos y frente a nº de nodos |
