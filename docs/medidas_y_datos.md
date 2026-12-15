# Medidas, métricas y organización de los datos

Propuesta del 4-dic-2026, a partir de los cuatro barridos de escalado fuerte del 3-dic y del
[plan de trabajo](../PLAN.md). Responde a tres preguntas:

1. ¿Qué dicen los gráficos actuales y qué les falta?
2. ¿Qué hay que medir y guardar en cada ejecución para monitorizar memoria, ancho de banda, GDL y
   error a lo largo de todo el plan?
3. ¿Cómo organizar carpetas y datos para que el proyecto no se desordene?

---

## 1. Lectura de los gráficos actuales

`scaling.png` tiene dos paneles: tiempo por fase apilado y eficiencia por fase frente a p. Para un
primer barrido está bien. Lo que enseña y lo que esconde:

**Lo que se ve**
- Q2 (540k GDL): el setup de GAMG es la fase dominante y su eficiencia es ≈ 1 hasta p = 4. Pasado
  p = 4, todas las fases caen a ~0,5.
- El caso `_Ecores` (Q1 288×24×24) escala mejor hasta p = 8 (E ≈ 0,72) que el barrido normal
  (E ≈ 0,47 en p = 8). Encaja con la topología del portátil, sacada de `info.txt`: CPU 0–3 son
  P (4,9–5,0 GHz), 4–11 son E (4,0 GHz) y 12–15 son LP-E (3,6 GHz). Con `-bind-to core` y
  p ≥ 5 se mezclan núcleos P y E, y el rank más lento marca el ritmo. La referencia p = 1 corre en
  el núcleo más rápido, lo que infla aún más la caída aparente.

**Lo que esconde o distorsiona**
1. **Las iteraciones cambian con p** (Q2: 39, 43, 47, 38, 27, 24, 28), porque la agregación de
   GAMG depende de la partición. La eficiencia del solve mezcla así un efecto *algorítmico*
   (iteraciones) con uno *paralelo* (tiempo por iteración). Hay que mostrar las iteraciones y la
   eficiencia del **tiempo por iteración**.
2. **No hay memoria.** Es justo la magnitud que más limita (ver el presupuesto de ≤ 15 kB/GDL en el
   plan).
3. **No se ve en qué núcleos corrió cada rank.** El sufijo `_Ecores` en el nombre de la carpeta
   hace ese papel. Es metadato y debe guardarse como tal (lista de CPUs por rank y su tipo).
4. **Área apilada con p no equiespaciado** (1, 2, 3, 4, 6, 8, 12): la interpolación lineal entre
   puntos sugiere datos que no existen. Mejor barras apiladas, o líneas en escala log-log con la
   recta ideal 1/p.
5. **El "error" que se registra no sirve para convergencia.** `delta_fem` frente a Timoshenko
   (0,69 % en Q2) mide sobre todo la diferencia entre elasticidad 3D y teoría de vigas, no el error
   de discretización. Para las curvas error–memoria hacen falta una solución manufacturada o una
   solución de referencia muy refinada (ver §2.G).
6. **Cada gráfica es de un solo barrido.** No se puede comparar Q1 frente a Q2, o P frente a E, sin
   abrir dos PNG. Comparar barridos exige una tabla común de todas las ejecuciones (§3).

Hay un detalle bueno que conviene conservar como comprobación automática: `delta_fem` coincide
entre todos los p hasta ~1e-12. Es una prueba gratuita de que la solución distribuida es correcta.

---

## 2. Qué medir y guardar en cada ejecución

Regla: **cada ejecución produce un registro autocontenido**. Del registro se deriva todo lo demás
(tablas, gráficos, informes), y nada se codifica en nombres de carpeta.

Las métricas por rank se guardan **agregadas** (mín, máx, media, suma) en el registro principal y,
completas, en un fichero aparte por rank. El máximo marca el tiempo, la suma marca la memoria total y
el cociente máx/media es el desequilibrio.

### A. Identidad y reproducibilidad
| Campo | Por qué |
|---|---|
| `run_id`, `study`, `tags`, `timestamp` | Identificar y agrupar sin depender del nombre de carpeta |
| `git_commit`, `git_dirty` y, si hay cambios, el diff en un fichero | Reproducir y saber si había cambios sin commit (hoy solo aparece como texto en `info.txt`) |
| Versiones de Julia y de los paquetes (hash del `Manifest.toml`), MPI, PETSc | Los cambios de versión mueven tiempos y memoria |
| `host`, nodos, `ranks`, `ranks_per_node`, `threads_per_rank` | Imprescindible en el clúster |
| CPU de cada rank y su **tipo/frecuencia máxima** (P/E/LP-E en el portátil; CCD en el Threadripper), binding y mapping | Sustituye a `_Ecores` y explica el escalado |
| Opciones PETSc completas (cadena) | El solver queda definido por esa cadena |
| `warmup` (sí/no) | Saber si el JIT está excluido |

### B. Problema y discretización
`problem`, `geometry`, `mesh_source` (cartesiana / fichero + hash), `cells`, `element`, `order`,
`distortion` (amplitud de la perturbación nodal), `h`, `ncells`, `ndofs`, `nnz` global y `nnz/fila`
(mín/medio/máx).

### C. Calidad de la partición (por rank → agregados)
`partition` (`(px,py,pz)` o `metis`), GDL propios, GDL fantasma, celdas propias, número de vecinos
y **fracción de interfaz** (fantasmas/propios). Derivados: desequilibrio = máx/medio de GDL propios y
volumen de halo total. Son la base del estudio de "mala partición" de la fase B.

### D. Tiempos por fase (máx/mín/medio entre ranks)
Las de ahora (`model`, `fe_spaces`, `assembly`, `solver_setup`, `solve`, `postprocess`), con estas
divisiones:
- `assembly` → `assembly_symbolic` (patrón de dispersión) + `assembly_numeric`. En no lineal solo se
  repite la parte numérica.
- `petsc_convert` (paso de la matriz de Julia a PETSc), separada de `solver_setup` (jerarquía AMG).
- `t_per_iteration = t_solve / iterations`.
- **Rendimiento:** GDL/s por núcleo en ensamblado y en solve, que es comparable entre tamaños y
  máquinas.

### E. Memoria
| Métrica | Cómo obtenerla |
|---|---|
| RSS actual al final de cada fase, por rank | `VmRSS` de `/proc/self/status` (barato; Linux) |
| Pico por rank | `VmHWM` (pico desde el arranque; no se puede reiniciar, así que el desglose por fase sale del RSS) |
| Memoria según PETSc | `PetscMallocGetCurrentUsage` / `-memory_view` |
| Bytes de cada copia de la matriz | `nnz·(8+4) + n·4` para la CSC de Julia y para la AIJ de PETSc, calculado |
| Jerarquía AMG | Niveles, tamaño de cada nivel, **complejidad de operador** (Σ nnz de todos los niveles / nnz fino) y de malla (de `-ksp_view`) |
| Derivados | **bytes/GDL** (pico total / ndofs), sobrecoste paralelo (suma a p ranks frente a p = 1), máx rank / memoria del nodo por rank |

### F. Solver
`ksp_type`, `pc_type`, iteraciones, `converged_reason`, residuo final, `rtol`. La **historia del
residuo** va a un fichero aparte (curvas de convergencia). Guardar también la salida de `-ksp_view`
y de `-log_view` como texto.

### G. Precisión
- **Cantidad de interés** (flecha de la punta) y su referencia, como ahora: sirven de validación
  física.
- **Error de discretización** sobre un problema con **solución manufacturada** (cubo, campo
  trigonométrico y fuerza de volumen exacta): `err_L2_rel`, `err_H1_rel` (o norma energía). Es lo que
  se dibuja frente a memoria y tiempo.
- Cuando no haya solución exacta (mallas reales, no lineal): error frente a una solución de
  referencia en una malla mucho más fina, o un estimador a posteriori. Indicar siempre cuál de los
  tres es (`error_kind`).

### H. Ancho de banda y comunicación
- **De la máquina** (estudio propio, una vez por máquina, nodo y configuración): STREAM Triad
  frente al número de procesos y al reparto; latencia y ancho de banda de MPI punto a punto;
  `Allreduce` frente al número de ranks y de nodos.
- **De cada ejecución:**
  - *Ancho de banda efectivo del solve*, estimado como `iterations × bytes_por_iteración / t_solve`,
    con `bytes_por_iteración` ≈ bytes de la matriz (y de los niveles AMG, ponderados por la
    complejidad de operador) + vectores. Comparado con STREAM, da el **% del techo de memoria**
    (Triad × 4/3, por el *write-allocate*; ver §6): responde a "¿el solve ya está limitado por el ancho de banda?".
  - De `-log_view`: Mflop/s, mensajes y longitud de mensajes de `MatMult` y `PCApply`. Dan la
    intensidad aritmética y el volumen de comunicación, que es el dato para decidir sobre la red del
    clúster.
  - Opcional, más adelante: contadores hardware con LIKWID (`likwid-perfctr -g MEM`) para medir el
    tráfico real de memoria; en Zen 4 está soportado.

---

## 3. Gráficos necesarios, por pregunta

Movido al [README del repositorio](../README.md#pregunta--gráfico). Los gráficos salen siempre de
`data/runs/`, con filtros.

---

## 4. Estructura de carpetas y gestión de ejecuciones

### Diagnóstico
- **El nombre de carpeta hace de base de datos:** `strong_<fecha>` se ha tenido que renombrar a
  mano a `..._order-2_144x12x12` y `..._Ecores`. Cada nuevo parámetro (solver, distorsión, nodos,
  hilos) haría el nombre más largo e inconsistente.
- **Los datos están atados al barrido:** comparar entre barridos exige abrir varios CSV, y el
  esquema ya ha divergido (`blocksize` se añadió después: los CSV antiguos tienen otras columnas).
- **Mezcla de salidas:** `results/beam/` acumula piezas VTK de ejecuciones distintas (`beam_1…4`
  junto a `beam_01…12`), que se sobrescriben en cada barrido (~200 MB por ejecución de 12 ranks)
  aunque para medir no hacen falta.
- **Metadatos en texto libre** (`info.txt`, logs): legibles, pero no se pueden consultar.

### Estructura y flujo

Principio: **el nombre de carpeta no significa nada; el significado está en los metadatos y se
consulta en lugar de navegar.** La estructura de carpetas y el flujo (estudio → ejecución →
informe) están en el [README del repositorio](../README.md#estructura). Todo `data/` queda fuera de
git; el `Manifest.toml` se copia dentro de cada registro.

### ¿Gestor de simulaciones o "base de datos común"?
Las dos cosas a la vez, pero ligeras:
- **No hace falta una base de datos de servidor.** La fuente de verdad son las carpetas
  `runs/`, y leerlas todas es inmediato. Hubo un índice (`data/index/runs.csv`), retirado el 15-dic
  porque ningún programa lo leía.
- **Gestor de simulaciones:** existe DrWatson.jl (`savename`, `tagsave` con commit de git,
  `collect_results` hacia un DataFrame). Resuelve parte del problema, pero codifica parámetros en el
  nombre de fichero, que es justo lo que se quiere evitar, y no sabe nada de MPI. Mi recomendación
  es **un módulo propio pequeño** (~200 líneas) dentro del paquete paralelo: `RunRecord`, medidores
  de tiempo y memoria por fase que reducen entre ranks, `write_run`, `collect_runs`. Se apoya en
  JSON3/TOML y DataFrames/Arrow. Es la primera pieza natural del paquete, porque todos los casos
  del plan la necesitan.
- **Sin gestor de colas:** el clúster no tiene SLURM. El lanzador de estudios hace ese papel en
  versión mínima: secuencial, salta las ejecuciones ya hechas (mismo hash de parámetros y commit) y
  registra los fallos.

### Migración desde lo actual
1. ~~Convertir los 4 barridos existentes a registros (`run.toml` + `metrics.toml`, con los campos que
   se conocen; el resto queda `missing`) mediante un script de una sola vez. Así no se pierden.~~ Descartado: se borraron.
2. ~~Mover `LinearElasticity/` a `cases/LinearElasticity/` cuando haya un segundo caso.~~ Hecho el
   4-dic, sin esperar al segundo caso, para fijar la estructura de una vez.
3. ~~Que `strong_scaling.sh` pase a ser un estudio TOML + el lanzador.~~ Hecho: `tools/sweep.jl` +
   `studies/*.toml`.

---

## 5. Orden de implementación sugerido

Encaja con las tareas 4 y 9 del corto plazo del plan.

1. **Registro mínimo:** `run.toml` + `metrics.toml` con lo que ya se mide (A, B, D, F) + memoria
   por fase (E, solo RSS/HWM) + CPU y tipo por rank. Escritura por el rank 0 en `data/runs/<id>/`.
2. **`collect_runs` + migración** de los 4 barridos. Rehacer `scaling.png` desde el índice, con
   iteraciones, tiempo por iteración y zonas P/E.
3. **Partición (C) y `-log_view`/`-ksp_view` (E, F, H).**
4. **STREAM** como un caso más y gráfico del ancho de banda efectivo frente a STREAM.
5. **Solución manufacturada (G)** y gráficos error–GDL, error–memoria y error–tiempo.
6. Lanzador de estudios con TOML.

---

## 6. Estado (4-dic-2026)

Paso 1 implementado en `LinearElasticity/src/Runs.jl` (registro + índice, solo stdlib). Formato:
`run.toml`, `metrics.toml`, `ranks.csv` e índice `data/index/runs.csv`. Se usó TOML y CSV en vez de
JSON y Arrow para no añadir dependencias al entorno que corre con MPI. Los barridos de escalado
fuerte se lanzan con `STUDY=<nombre> scripts/strong_scaling.sh` y el informe sale del índice
(`scripts/scaling_report.jl`). Los 4 barridos del 3-dic se han borrado sin migrar porque les
faltaba información relevante. Primera observación: cada rank parte de ~1,4 GB de base (Julia +
paquetes), y en el clúster eso son ~80 GB por nodo con 60 ranks.

Paso 3 (4-dic-2026): cada registro guarda `ksp_view.txt`, `petsc_log.txt` y `residuals.csv`
(`LinearElasticity/src/PetscDiagnostics.jl`). La ejecución medida va en una etapa propia del log
de PETSc ("measured"), separada del calentamiento. En `metrics.toml` quedan `solver.pc` (niveles,
filas y nnz por nivel, complejidad de malla y de operador), `memory.petsc_matrices_bytes` y
`petsc.<evento>` (tiempo, cociente máx/mín, flops, mensajes, longitud media y Mflop/s) para los
eventos del solve y del setup de GAMG. La columna de reducciones sale a 0 en esta versión de PETSc.
El desequilibrio de sincronización se ve mejor en `time_ratio` de `VecTDot`/`VecNorm`.

Reorganización (4-dic-2026): la estructura de carpetas es ya la del README del repositorio.
`Runs.jl`, `KrylovSolvers.jl` y `PetscDiagnostics.jl` (más `matrix_stats`, `ksp_setup` y
`ksp_info`) están en `packages/HyperFEMDistributed`. El caso vive en `cases/LinearElasticity`.
`tools/sweep.jl` lanza estudios declarados en `studies/*.toml` y sustituye a `strong_scaling.sh`
(paso 6 de §5). Cada entorno (caso, tools) usa el paquete vía `[sources]` en su `Project.toml`.
Las rutas de los párrafos anteriores son las de antes de la reorganización.

Paso 4 (4-dic-2026, reorganizado el 15-dic): STREAM es un caso más (`cases/Stream`) con su estudio
(`studies/stream_laptop.toml`), y cada número de procesos es una ejecución en `data/runs/`. Todas las
ejecuciones guardan la máquina y el perfil de energía (`[machine]` en `run.toml`, y `cpus.csv`). **El
perfil de energía importa:** en `low-power`, Triad con p = 1 da ~13 GB/s en lugar de ~41. Las cifras
siguientes son del barrido 20261215-123619, en `performance`; coinciden con las del 4-dic.
Cada ejecución con PETSc guarda `bandwidth.matmult_gbs` y `bandwidth.ksp_solve_gbs`:
ancho de banda efectivo estimado a partir de los Mflop/s de PETSc, a 8 B/flop (8 B de valor + 8 B
de índice por cada 2 flops), así que es una cota inferior. El informe del estudio da
esa cifra; para saber si está cerca del límite, se lee junto al informe de STREAM de la misma máquina
en las mismas condiciones. En el portátil, Triad
satura en ~78 GB/s con 4 procesos (P) y llega a 85 GB/s con 16. Los núcleos LP-E (CPU 12–15) no
tienen L3.
STREAM cuenta solo los bytes del programa. En una CPU normal, cada escritura obliga a leer antes la
línea de caché (*write-allocate*), así que el bus mueve 24 B por elemento en Copy (no 16) y 32 B en
Triad (no 24). Con esa corrección los dos kernels difieren menos del 6 %, lo que apoya la hipótesis: ~104
GB/s con p = 4 y ~109 GB/s con p = 12. No está comprobado con contadores hardware.
Lectura de `strong_q2_beam` (barrido 20261204-154254, perfil de energía sin registrar), dividiendo su
MatMult efectivo (cota inferior) entre el Triad del barrido 20261215-123619:

| p | % de Triad | % del bus (Triad × 4/3) |
|---|---|---|
| 1 | 64 | 48 |
| 4 | 92 | 69 |
| 8 | 100 | 75 |
| 12 | 114 | 85 |

El SpMV casi solo lee, por eso puede pasar del 100 % de Triad: no hay error, y Triad sin corregir no
es el techo. El solve se acerca al límite de memoria al crecer p, pero con p = 4 aún queda margen;
la caída de eficiencia a partir de ahí se debe también a los núcleos E, más lentos.

Informes (15-dic-2026): `tools/report.jl` sustituye a `scaling_report.jl` y `stream_report.jl`. Cada
estudio declara sus gráficos (`report = [...]`), que son funciones de `tools/plots/panels.jl`. Todos
comparten el eje de procesos: numérico (log2 con más de 16) y con franjas por tipo de núcleo.
El informe lee directamente `data/runs/`: el índice en CSV del paso 1 ya no existe.
