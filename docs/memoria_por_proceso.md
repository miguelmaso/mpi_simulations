# Memoria fija de cada proceso de Julia

17-dic-2026. Viga Q2 del caso `LinearElasticityKernels` (versión del commit e69db0b, copiada fuera del repositorio), 4
procesos, 1 hilo, portátil. Memoria leída de `/proc/self/smaps`. **PSS** reparte las páginas compartidas entre los
procesos que las usan: es lo que cuesta de verdad cada proceso.

## Dónde está la memoria
Media por proceso, en MiB:

| Momento | RSS | PSS | Privada | Compartida |
|---|---|---|---|---|
| Tras cargar los paquetes | 659 | 451 | 398 | 261 |
| Tras el calentamiento (`warmup_mpi`) | 1 606 | 1 383 | 1 324 | 281 |

- **El calentamiento añade unos 920 MiB privados.** No es código: el código JIT ocupa 14 MiB y, tras un GC, solo quedan
  159 MiB vivos. Es memoria que usó el compilador y que Julia no devuelve al sistema (`malloc_trim` recupera 50 MiB).
- **Ya se comparte lo que viene de ficheros:** imagen de sistema, paquetes precompilados y bibliotecas se mapean desde
  disco y comparten sus páginas. Aun así, cada proceso tiene unos 250 MiB privados de esos ficheros, páginas modificadas
  al cargarlos.
- El caso se carga con `include`, así que su código y las especializaciones de Gridap que genera se compilan en cada
  ejecución.

## Opciones probadas
| Opción | Pico, rank mayor | Pico, suma | Tiempo de pared | Viga: ensamblaje / GAMG |
|---|---|---|---|---|
| Actual (`include` + `warmup_mpi`) | 5,59 GiB | 21,2 GiB | 75 s | 2,36 / 7,7 s |
| `--heap-size-hint=400M` | 4,30 GiB | – | 97 s | 4,3 / 9,1 s |
| `--heap-size-hint=4G` | 4,95 GiB | – | 76 s | 2,33 / 8,0 s |
| **Caso como paquete con carga de precompilación** | **4,15 GiB** | **15,7 GiB** | **22 s** | 2,0 / 7,8 s |

Una ejecución por opción. Las dos de `--heap-size-hint` con 400M y la actual se repitieron dos veces, con diferencias por
debajo del 2 %.

### Caso como paquete con `PrecompileTools` (recomendado)
El caso pasa a ser un paquete (nombre y uuid en `Project.toml`; `run.jl` hace `using`) con una carga de trabajo:

```julia
using PrecompileTools
@compile_workload begin
  redirect_stdout(devnull) do
    warmup_mpi(; order=2, nullspace=true)     # MPI con un solo proceso, malla diminuta
  end
end
```

- Precompilar tarda 49 s y deja una caché de 125 MiB en `~/.julia/compiled`. Esa caché es el «lugar compartido»: un
  fichero que todos los procesos mapean.
- Por proceso, tras el calentamiento: **815 MiB de RSS y 573 de PSS, frente a 1 606 y 1 383.**
- El calentamiento pasa de 54 s a 0,6 s y deja 1 MiB de código JIT: la carga de trabajo con un solo proceso cubre
  también los caminos de 4. Con otras opciones (Q1, sin `nullspace`) quedaría algo por compilar.
- Mismos resultados: flecha idéntica en 12 cifras.

### `--heap-size-hint`
Hace que el GC sea más agresivo al acercarse a ese tamaño.

- **Sin precompilación:** con 400M ahorra 1,3 GiB por proceso, pero el ensamblaje tarda casi el doble. Con un valor
  cercano a la memoria disponible por proceso (4G) ahorra 0,6 GiB sin coste apreciable.
- **Con el caso precompilado:** no aporta nada, porque ya no queda basura del compilador.

### Imagen de sistema (PackageCompiler)
No terminó: tras casi dos horas compilando en un solo hilo, la paré. Además, no ganaría memoria frente a la caché de
precompilación: también es un fichero mapeado, y sus páginas modificadas al cargar son privadas (91 MiB por proceso en la
imagen base). Solo acortaría la carga (3 s), a cambio de reconstruirla con cada cambio de versión.

### Lo que no se puede compartir
El heap de Julia, el código JIT y el estado del compilador son de cada proceso: no hay forma de compartirlos entre
procesos MPI. Lo único que reduce ese coste fijo es usar menos procesos con más hilos (MPI × hilos). Los kernels de
ensamblaje usan hilos; PETSc, tal como está compilado, no.

## Qué supone en el clúster
Con 60 procesos por nodo:

| | PSS fija por proceso | Total por nodo (de 512 GB) |
|---|---|---|
| Actual | ~1,4 GiB | ~84 GiB (16 %) |
| Precompilado | ~0,57 GiB | ~34 GiB (7 %) |

Son estimaciones a partir del portátil.

Las cachés dependen de la CPU: hay que precompilar en un nodo del clúster, no copiar las del portátil. Con el depot
local de cada nodo (PLAN.md), se precompila en uno y se sincroniza a los otros, siempre antes de lanzar `mpiexec`, para
que los procesos no compilen a la vez. `tools/sweep.jl` precompila el caso antes de cada barrido.

## Propuesta
1. Hecho: los casos son paquetes y `LinearElasticity` tiene su carga de precompilación (los dos ensambladores).
   `warmup_mpi` se queda en `run.jl` como comprobación barata (menos de 1 s): cubre lo que la carga no compile.
2. No usar `--heap-size-hint` mientras los casos estén precompilados. Si alguna vez hace falta, fijarlo a la memoria
   disponible por proceso.
3. Medir MPI × hilos (fase D.2 del plan) para reducir los 0,57 GiB fijos por proceso.
