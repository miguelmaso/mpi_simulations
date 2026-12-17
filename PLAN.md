# Plan de trabajo: simulación distribuida con Gridap / HyperFEM

Redactado el 4-dic-2026. Banco de pruebas: portátil (Core Ultra X7 368H, 16 núcleos híbridos,
60 GB). Destino: el clúster MultiSimO (ver abajo). Objetivo final: simulaciones grandes con
HyperFEM (mecánica orden 2, acústica orden 3, magneto-mecánica) y un paquete aparte que aporte
el *cómo en paralelo* mientras HyperFEM sigue definiendo el *qué*.

### Máquina destino: clúster MultiSimO

3 nodos ThinkStation P8 idénticos, cada uno con 1 Threadripper PRO 7985WX (64 núcleos Zen 4,
8 CCD con 32 MB de L3 cada uno), 512 GB DDR5 en 8 canales y unos 60 núcleos útiles para MPI, sin
hyperthreading. Los nodos se conectan por Ethernet 10 GbE (LACP 2×10G), sin InfiniBand. No hay
gestor de colas y el almacenamiento compartido es GlusterFS. El objetivo declarado son casos de
hasta ~100 M GDL.

Consecuencias que condicionan todo el plan:

1. **Presupuesto de memoria.** 100 M GDL en ~1,5 TB (los 3 nodos, sin margen) son **≤ 15 kB/GDL**,
   y en un solo nodo (512 GB) da para unos 30 M GDL a ese ritmo. Hoy el caso Q2 consume
   ~26 kB/GDL, así que **100 M GDL Q2 no cabrían ni en el clúster entero**. Reducir la memoria por
   GDL (menos copias de la matriz, AMG más ligero, matrix-free en Q3) pasa de curiosidad a
   requisito, y la fase C se vuelve central.
2. **Ancho de banda dentro del nodo.** 8 canales DDR5 dan del orden de 200–300 GB/s para 64
   núcleos, unos 4 GB/s por núcleo. Las operaciones limitadas por memoria (SpMV, suavizadores y
   niveles AMG) dejarán de escalar mucho antes de 60 ranks; el ensamblado de Q2/Q3, que tiene más
   cálculo, escalará mejor. Lo que el portátil enseñe sobre saturación se reproducirá a mayor
   escala, pero hay que medirlo en el nodo.
3. **Red lenta entre nodos.** Ethernet por TCP tiene latencias de decenas de µs, frente a ~1 µs en
   InfiniBand. Además, con LACP un único flujo TCP no pasa de 10 Gb/s. Los intercambios de halo
   con subdominios grandes se toleran bien. Las reducciones globales (productos escalares de CG) y
   los niveles gruesos de AMG, que van limitados por latencia, son los que sufrirán.

   Pero cada nodo trae su propia memoria: con 3 nodos el ancho de banda total se triplica, y por
   la red solo pasa la frontera (halo y reducciones), no la matriz. Por eso repartir entre nodos
   puede **acelerar** un solve limitado por memoria (punto 2), aunque el problema quepa en uno. La
   red pesa más cuanto menos trabajo tiene cada nodo (la superficie baja más despacio que el
   volumen), cuantos más ranks comparten la tarjeta y cuantas más reducciones hace el método.
   Estimación sin medir para 30 M GDL Q2 por nodo: leer la matriz cuesta unos 0,3 s por producto
   y el halo, unos pocos ms.

   Estrategia: **medir 1 nodo frente a 3 con el mismo problema**, separando el tiempo de los
   productos del de las reducciones y los niveles gruesos de AMG, en lugar de suponer que un nodo
   es mejor siempre que quepa. Esas medidas servirán también de argumento para la decisión de red
   (25/100G o InfiniBand) que la propia especificación deja abierta.
4. **Topología L3.** Con 8 CCD, el reparto de ranks por CCD (`--map-by l3cache`, o ver qué
   ofrece Hydra/OpenMPI) y la configuración NPS de la BIOS influyen en el rendimiento. Hay que
   medirlo como en el portátil.

---

## 0. Punto de partida

Lo que ya hay en `cases/LinearElasticity/`: viga en voladizo con Gridap + GridapDistributed + GridapPETSc
(CG + GAMG), barrido de escalado fuerte, calentamiento JIT y near-null space (cambio de
`rigid_body_modes` a `MatNullSpaceCreateRigidBody` + block size 3 todavía sin commit).

Lo que dicen los datos del 3-dic:

| Observación | Lectura probable | Qué hacer |
|---|---|---|
| La eficiencia cae a partir de p = 4 (y p = 6 sale peor que p = 4) | El procesador es híbrido (probablemente 4 P + 8 E + 4 LP-E): pasado p = 4 los ranks caen en núcleos lentos y el rank más lento manda. Además el ancho de banda de memoria se satura. | Medir la topología y el ancho de banda (STREAM) y fijar los ranks a núcleos (pinning). En el portátil, interpretar el escalado solo dentro de núcleos homogéneos. |
| El setup de GAMG es el 55 % del total en Q2 (35 s de 63 s) | En Q2 la matriz es mucho más densa por fila y la jerarquía AMG es cara | `-log_view`, `-ksp_view`, complejidad de operador, ajustar GAMG; probar BoomerAMG y p-multigrid |
| 14 GB de pico para 540k GDL en Q2 (~26 kB/GDL) | Muchas más copias de la matriz de las necesarias: COO de ensamblado, CSC de Julia, copia en PETSc, niveles AMG | Desglosar la memoria por fase. Es la primera pieza de la relación memoria–error. |

Orden de magnitud a tener en cuenta (hexaedros, 3 componentes): un nodo de vértice se acopla con
~3³ nodos en Q1, ~5³ en Q2 y ~7³ en Q3. Eso da ~81, ~375 y ~1000 nnz por fila en el peor caso. **En Q3 la
matriz ensamblada cuesta unas 3 veces más memoria por GDL que en Q2**, y es la razón principal para
estudiar más adelante el matrix-free (HyperFEMKernels ya trae `jacobian = :matrixfree`).

---

## 1. Plan a medio plazo (dic-2026 → feb-2027, ~12 semanas)

Cada fase tiene un **entregable** y un **criterio de salida**. Las semanas son orientativas; las
fases 2 y 3 pueden solaparse.

### Fase A: Medir bien (semanas 1–2) → detalle en §2
- Instrumentación por fase (tiempo y memoria por rank), caracterización del hardware y pinning.
- **Salida:** cualquier ejecución deja tiempos, memoria pico, GDL, nnz, iteraciones y estadísticas
  de partición en un CSV, y sé cuántos ranks satura el ancho de banda del portátil.

### Fase B: Elasticidad lineal con Gridap puro, escalado y particionado (semanas 2–4)
1. **Escalado débil:** GDL por rank fijos (p. ej. 50k y 200k), p = 1…N. Medir iteraciones (con un
   buen AMG deberían quedarse casi constantes), tiempo y eficiencia.
2. **Mala partición:** el mismo problema con particiones `(p,1,1)`, `(px,py,1)` y `(px,py,pz)`, en un
   dominio esbelto y en uno cúbico. Métricas: GDL de interfaz/fantasma por rank, desequilibrio
   (máx/medio de GDL propios), volumen de comunicación. Correlacionarlas con el tiempo de ensamblado y
   de solve.
3. **Mallas desde fichero:** GridapGmsh distribuido (particionado con METIS). Medir la memoria del
   rank 0 al leer, porque si lee y particiona un solo proceso será el cuello de botella con mallas
   grandes. Alternativas a probar: malla gruesa + refinamiento uniforme distribuido (Gridap.Adaptivity)
   y, para hexaedros, GridapP4est.
4. **Límites de memoria:** tamaño máximo resoluble en 60 GB para Q1/Q2/Q3. Extrapolar a 500 GB.
- **Entregable:** informe corto con curvas de escalado fuerte y débil y la tabla de particiones.
- **Salida:** sé explicar *por qué* escala o no escala cada fase (ensamblado, setup, solve).

### Fase C: Solvers iterativos, precondicionadores y relación memoria–error (semanas 4–6)
1. Teoría mínima: CG/GMRES, condicionamiento, por qué AMG necesita el near-null space, qué son la
   complejidad de operador y la de malla, multigrid geométrico frente a algebraico, p-multigrid.
2. Comparativa sobre un problema con **solución manufacturada** (error L2/H1 exacto):
   GAMG (ajustes: threshold, agg_nsmooths, reutilizar la interpolación), Hypre BoomerAMG en modo
   nodal y MUMPS/SuperLU_dist como referencia directa. Con 500 GB el directo es viable hasta tamaños
   respetables, así que interesa encontrar el punto de cruce.
3. **Relación memoria–error:** para cada combinación (h, orden, solver) registrar error relativo,
   memoria pico total, tiempo de solución y energía si se puede. Dibujar el frente de Pareto
   *error frente a memoria* y *error frente a tiempo*, no solo frente a GDL. Repetir con malla
   distorsionada, que es donde Q2 debería ganar claramente.
4. Precondicionadores para orden alto: p-multigrid (GridapSolvers; ver también `HMultigridSolver` de
   HyperFEM) frente a AMG directo sobre Q2/Q3.
- **Entregable:** gráficas memoria–error y una tabla de "solver recomendado por caso".
- **Salida:** para elasticidad Q2 tengo una configuración de solver justificada con números.

### Fase D: Ensamblado con HyperFEMKernels y paquete propio (semanas 6–8)
1. Ensamblar el mismo problema con el `CompiledBackend` y comparar tiempo y memoria de ensamblado
   frente a Gridap lazy, por rank y en escalado. Hecho para la viga lineal, con `AffineKernelOperator`:
   [docs/ensamblaje_kernels.md](docs/ensamblaje_kernels.md).
2. **Híbrido MPI × hilos:** HyperFEMKernels usa hilos. Barrer combinaciones como 16×1, 8×2 y 4×4
   en el portátil y, más adelante, 64×1, 16×4 y 8×8 en la workstation, con atención a NUMA.
3. Matrix-free para Q3: memoria y tiempo por aplicación del operador frente a la matriz ensamblada,
   y qué precondicionador admite (Jacobi/Chebyshev, p-MG).
4. **Paquete propio** (nombre por decidir, p. ej. `HyperFEMParallel.jl`). Se extrae a partir de
   código que ya se ha repetido en dos ejemplos, nunca antes:
   - construcción y partición de modelos distribuidos (cartesianos, Gmsh, refinamiento);
   - presets de solver (opciones PETSc + block size + near-null space);
   - instrumentación (timers por fase, memoria, estadísticas de partición, CSV);
   - utilidades de lanzamiento y barridos de benchmarks;
   - más adelante, el pegamento con los drivers de HyperFEM.
   Decisión de diseño: HyperFEM ya tiene `ext/HyperFEMDistributed.jl` (casi vacío) y
   `HyperFEMPETScExt`. Mi propuesta es que **la extensión de HyperFEM solo contenga los métodos que
   necesitan internals de HyperFEM** y todo lo demás viva en el paquete nuevo, que dependería de
   HyperFEM.
- **Salida:** el caso lineal se ejecuta con el paquete nuevo, con los dos backends de ensamblado.

### Fase E: Elasticidad no lineal y drivers de HyperFEM (semanas 8–10)
1. Hiperelasticidad (neo-Hooke) con Newton distribuido: `PETScNonlinearSolver` (SNES) frente al
   Newton de HyperFEM con solver lineal PETSc. Búsqueda de línea y pasos de carga.
2. Coste por iteración de Newton: ensamblado del jacobiano frente a setup del precondicionador.
   Reutilizar la jerarquía AMG entre iteraciones o pasos (`-pc_gamg_reuse_interpolation`, lagging del
   precondicionador).
3. Pasar de scripts propios a los **drivers de HyperFEM** con modelo distribuido: inventariar qué
   falla, qué supone un modelo serie, qué falta en la extensión. Ese inventario es el backlog del
   paquete.
- **Salida:** un caso no lineal de HyperFEM corre en N ranks con el driver estándar y escala
  razonablemente.

### Fase F: Multifísica, staggered frente a monolítico (semanas 10–12)
1. Magneto-mecánica (o electro-mecánica) **staggered:** un solver por campo, cada uno con su
   precondicionador. Medir coste por paso y número de iteraciones de acoplamiento.
2. **Monolítico:** sistema por bloques con precondicionador fieldsplit (PETSc `PCFIELDSPLIT`,
   bloques triangulares o Schur; GridapSolvers tiene precondicionadores por bloques). HyperFEM ya
   tiene `FieldSplitSolver` y `_setup_fieldsplit!` en la extensión PETSc, así que conviene partir de
   ahí.
3. Acústica orden 3: decidir antes la formulación (ver preguntas abiertas). Helmholtz en frecuencia
   es indefinido y AMG falla a alta frecuencia, por lo que harían falta directo o shifted-Laplace. En
   el dominio del tiempo es más bien un problema de masa y matrix-free.
- **Entregable:** comparación staggered frente a monolítico (robustez, tiempo, memoria) en un
  caso representativo.

### Transversal: clúster MultiSimO

**Acceso previsto: después de Navidad (enero de 2027)**, cuando esté lista la VPN. No depende de
nosotros, así que puede retrasarse. Hasta entonces todo el trabajo se hace en el portátil (fases A–C)
y conviene dejar preparado lo necesario para que el primer día en el clúster sea productivo.

**Antes del acceso (diciembre, en el portátil):**
- Scripts de caracterización listos y probados en local: STREAM Triad con barrido de procesos y
  repartos, ping-pong y `Allreduce` en MPI.jl, todos con salida a CSV.
- Los barridos de escalado fuerte y débil parametrizados por `hostfile`, número de nodos y ranks
  por nodo. Probarlos en el portátil simulando "2 nodos" con un hostfile `localhost`.
- Script de despliegue: clonar o sincronizar el proyecto, `Pkg.instantiate()` y precompilar en el
  depot local de cada nodo.
- Lista de casos de referencia con su tamaño y la memoria estimada, para lanzar en el clúster
  sabiendo de antemano que caben.

**Cuando haya acceso**, y antes de mover nada grande:
1. **Un nodo:** `lstopo` / `numactl -H` (CCD, configuración NPS) y STREAM Triad con 1…64
   procesos, cambiando el reparto (`compact` frente a 1 rank por CCD en rotación). Así se ve dónde
   satura y cuánto importa el mapeo.
2. **Entre nodos:** latencia y ancho de banda punto a punto (OSU micro-benchmarks o un ping-pong
   en MPI.jl) y coste de `MPI_Allreduce` con 2 y 3 nodos. Comprobar si 2 flujos aprovechan los
   2×10G del LACP.
3. **Pila de software:** decidir entre MPICH_jll + PETSc_jll (lo más simple: funciona entre nodos
   con `mpiexec -f hostfile` vía SSH, con Hydra) y MPI + PETSc compilados en el sistema (con MUMPS,
   Hypre y ParMETIS, más control). Recomiendo empezar con los JLL y cambiar solo si las medidas lo
   justifican.
4. **Julia en varios nodos:** misma ruta de proyecto en los 3 nodos y depot de Julia **local** en
   cada uno (sincronizado con rsync), no en GlusterFS, porque la precompilación sobre un sistema de
   ficheros distribuido es lenta y da problemas de bloqueo. SSH sin contraseña entre nodos.
5. **E/S:** el flujo previsto (escritura local y sincronización al final) encaja con `.pvtu`
   (una pieza por rank). Vigilar el número de ficheros pequeños en GlusterFS y considerar HDF5
   (HyperFEM ya tiene `HyperFEMHDF5Ext`) para casos grandes.
6. Repetir los barridos de las fases B y C en 1 nodo y después en 2–3 nodos. Incluir el mismo
   problema, que quepa en un nodo, resuelto en 1 y en 3 nodos (consecuencia 3).

Las GPU FP64 previstas quedan fuera de este plan.

---

## 2. Plan a corto plazo (7-dic → 18-dic-2026)

### Semana 1: medir y entender lo que ya hay

| # | Tarea | Resultado |
|---|---|---|
| 1 | **Cerrar el cambio pendiente** del near-null space (`MatNullSpaceCreateRigidBody` + block size 3). Comparar iteraciones y solución con la versión anterior (Gram–Schmidt). Comprobar la hipótesis de que los 3 GDL de cada nodo son consecutivos en los GDL libres de cada rank: imprimir unas coordenadas o probar un Dirichlet que fije solo una componente, caso en el que el block size 3 deja de ser válido. | Commit + nota sobre cuándo vale el block size 3 |
| 2 | **Topología y ancho de banda:** qué CPU lógica es P, E o LP-E (`lscpu -e`, frecuencias máximas) y STREAM Triad con 1…16 procesos. | Hecho (`cases/Stream`, `studies/stream_laptop.toml`): Triad satura en ~78 GB/s con 4 núcleos P; 85 GB/s con 16 (~104 y ~113 GB/s estimados en el bus, contando el write-allocate) |
| 3 | **Pinning:** lanzar con `mpiexecjl ... -bind-to core` (Hydra/MPICH) o con una lista de CPUs explícita. Repetir el escalado fuerte Q2 con p = 1, 2, 4 solo en núcleos P y luego añadiendo E. | Ver si el bache de p = 6 desaparece o se explica |
| 4 | **Memoria por fase:** muestrear `VmRSS`/`VmHWM` de `/proc/self/status` en cada rank al final de cada fase (modelo, espacios, ensamblado, conversión a PETSc, setup, solve) y reducir máx/suma. Añadir `-memory_view` y `-log_view` de PETSc. Contar nnz y bytes/GDL. | Desglose de los 14 GB del caso Q2 |
| 5 | **Mirar dentro de GAMG:** `-ksp_view` (niveles, tamaños, complejidad de operador) y `-pc_gamg_*` básicos. Una ejecución Q1 y otra Q2. | Saber por qué el setup domina en Q2 |

### Semana 2: escalado débil, partición y primera curva memoria–error

| # | Tarea | Resultado |
|---|---|---|
| 6 | **Escalado débil:** estudio `studies/weak_*.toml` con GDL por rank fijos y la malla creciendo según la partición más cúbica. Q1 y Q2, p = 1, 2, 4 (P) y 8. | CSV + gráfica eficiencia débil e iteraciones |
| 7 | **Experimento de partición:** mismo problema con `(p,1,1)`, `(2,2,1)` y `(2,2,2)`, en dominio esbelto y cúbico. Extraer de PartitionedArrays los GDL propios y fantasma por rank. | Tabla partición → tiempo de ensamblado y solve |
| 8 | **Solución manufacturada** en un cubo (campo trigonométrico con fuerza de volumen exacta) y errores L2/H1 relativos. Convergencia en órdenes 1, 2 y 3, registrando también nnz, memoria pico y tiempo. Repetir con malla distorsionada aleatoriamente. | Primeras gráficas error–GDL **y** error–memoria |
| 9 | **Esqueleto del paquete** con el registro de ejecuciones (un registro por ejecución en `data/runs/<id>/`), los timers por fase y el medidor de memoria. Que lo usen los scripts de las tareas 6–8. Detalle en [docs/medidas_y_datos.md](docs/medidas_y_datos.md). | Hecho: `packages/HyperFEMDistributed` |
| 10 | Actualizar el README con las conclusiones y anotar las preguntas que hayan salido. | Cuaderno de aprendizaje al día |

**Criterio de éxito de las dos semanas:** saber cuánta memoria cuesta cada GDL Q1/Q2/Q3 y en qué se
va, comparada con el presupuesto de ≤ 15 kB/GDL del clúster; hasta cuántos ranks merece la pena ir
en el portátil y por qué; y tener la primera gráfica error–memoria.

No habrá acceso al clúster en estas dos semanas. Si sobra tiempo, adelantar la preparación de la
sección transversal ("Antes del acceso"), empezando por el script de STREAM, que ya sirve para la
tarea 2.

---

## 3. Preguntas abiertas (conviene resolverlas pronto)

1. **Clúster** (acceso previsto en enero de 2027, tras la VPN): ¿qué configuración NPS tiene la
   BIOS? ¿Puedo tener un nodo para medidas sin otras cargas?
2. **Acústica:** ¿frecuencia (Helmholtz, qué rango de números de onda) o tiempo? Cambia por
   completo la estrategia de solver.
3. **Tamaño objetivo:** la especificación dice ~100 M GDL. ¿Para qué física y qué orden? Con Q2
   ensamblado no cabe salvo bajando mucho de 15 kB/GDL; en Q3 casi seguro hará falta matrix-free.
4. **Nombre y ubicación del paquete** y relación con `ext/HyperFEMDistributed.jl` de HyperFEM.
5. **Mallas reales:** ¿de qué generador vienen (Gmsh u otro), qué tamaño tienen y con qué
   elementos (tetraedros, hexaedros)?
