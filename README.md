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
│   └── HyperFEMParallel/         # el paquete futuro (nombre por decidir)
│       └── src/Runs/             #   registro de ejecuciones, medidores de tiempo y memoria
├── cases/                        # un problema = una carpeta con su Project.toml
│   └── LinearElasticity/
│       ├── src/                  #   formulación, solver (lo actual)
│       └── run.jl                #   punto de entrada: params → registro
├── studies/                      # definiciones de estudios (en git): qué se barre y por qué
│   ├── strong_q2_beam.toml       #   parámetros fijos + barridos + hipótesis
│   └── memory_error_mms.toml
├── tools/                        # lanzador de estudios, STREAM, ping-pong MPI, collect, plots
└── data/                         # fuera de git (en el clúster, en GlusterFS o en disco local)
    ├── runs/
    │   └── 20261203-134458-a3f9/ # run_id = fecha + sufijo aleatorio; sin significado
    │       ├── run.toml          #   parámetros + entorno
    │       ├── metrics.toml      #   resultados agregados
    │       ├── ranks.csv         #   métricas por rank
    │       ├── residuals.csv
    │       ├── petsc_log.txt     #   -log_view (etapa "measured")
    │       ├── ksp_view.txt      #   -ksp_view (jerarquía de GAMG)
    │       ├── stdout.log
    │       └── fields/           #   VTK solo si se pide
    ├── machines/                 # registros de STREAM, red, topología por máquina
    └── index/runs.csv            # índice derivado: una fila por ejecución (se regenera)
```

## Flujo

1. **Estudio:** un TOML declara los parámetros fijos, los que se barren y la hipótesis. El lanzador
   (`tools/sweep.jl`) genera una ejecución por combinación y le pone `study = "strong_q2_beam"`.
2. **Ejecución:** `run.jl` recibe los parámetros, ejecuta y escribe *su* carpeta `data/runs/<run_id>/`.
   Solo escribe el rank 0, con las métricas por rank reunidas por MPI. Nunca escribe fuera de su
   carpeta.
3. **Índice:** `collect` recorre `data/runs/*/` y construye una tabla con una fila por ejecución y
   las columnas aplanadas. Un campo nuevo es una columna más; las ejecuciones antiguas quedan con
   la celda vacía, no rompen nada.
4. **Análisis:** los gráficos son funciones de esa tabla con filtros (`study == ...`,
   `order in (2,3)`, `host == ...`) y se guardan junto al informe que los cita.

## Pregunta → gráfico

| Pregunta | Gráfico |
|---|---|
| ¿Escala y qué fase falla? | Tiempo por fase, eficiencia (también por iteración) e iteraciones frente a p |
| ¿Escala en débil? | Tiempo e iteraciones frente a p con GDL/rank fijos |
| ¿Importa la partición? | Interfaz y desequilibrio frente a tiempo de ensamblado y solve |
| ¿En qué se va la memoria? | bytes/GDL por fase y orden, con la línea de 15 kB/GDL |
| ¿Hasta qué tamaño cabe? | Pico frente a GDL, con capacidad del portátil, el nodo y el clúster |
| ¿Está limitado por memoria? | Ancho de banda efectivo del solve frente a STREAM; roofline |
| ¿Qué discretización conviene? | Error frente a GDL, memoria y tiempo, con el frente de Pareto |
| ¿Qué necesito para un error dado? | Memoria y tiempo para err = 1e-2…1e-4, por orden |
| ¿El solver es robusto? | Residuo, iteraciones frente a GDL y orden, complejidad de operador |
| ¿Hilos o varios nodos? | Tiempo y memoria frente a ranks × hilos y frente a nº de nodos |
