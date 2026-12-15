# STREAM

Ancho de banda de memoria de la máquina (Copy y Triad) con varios procesos a la vez. No resuelve un
problema físico: es la referencia con la que se compara el solve de los demás casos.

Una ejecución suelta (desde esta carpeta):

```bash
../../tools/mpiexecjl -n 4 -bind-to core --project=. julia -t 1 run.jl
```

Opciones: `--n`, `--ntimes`, `--study`, `--tag`, `--no-record`.
