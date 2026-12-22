# Diseño del ensamblador distribuido

16-dic-2026, actualizado el 22-dic. Para discutir con MultiSimOLab. Parte del prototipo
[HyperFEMKernelsGridapDistributedExt](../packages/HyperFEMKernelsGridapDistributedExt/README.md), que ya aplica el punto 1.
Salvo que se indique, las medidas son de un segundo prototipo, fuera del repositorio, con HyperFEMKernels 0.3.1 sin
modificar y GridapDistributed 0.4.18.

## Resumen
| Decisión | Propuesta | Dónde se cambia |
|---|---|---|
| 1. Filas compartidas | Integrar solo celdas propias y **enviar filas** | extensión (**hecho**) |
| 2. Tipo del operador | Supertipos abstractos en el núcleo | HyperFEMKernels y HyperFEM ([issue 128](https://github.com/MultiSimOLab/HyperFEMKernels.jl/issues/128)) |
| 3. Integrales vacías | Ignorarlas al capturar la forma | HyperFEMKernels (**hecho**, PR 118, versión 0.3.2) |
| 4. Memoria | Escribir directamente en la matriz final con `retarget!` | HyperFEMKernels ([PR 129](https://github.com/MultiSimOLab/HyperFEMKernels.jl/pull/129), cambios de la revisión aplicados) |
| 5. Funciones internas | Esperar a GridapDistributed 0.5 y usar `assemble` de PartitionedArrays 0.5 | extensión |

## 1. Enviar filas en lugar de integrar celdas fantasma

**Recomendación: enviar filas.** Es lo que hace Gridap por defecto (`SubAssembledRows`).
La alternativa sería `dΩ = Measure(Triangulation(GridapDistributed.with_ghost, model), k)`.

### Por qué: una sola medida sirve para todo
Con `dΩ = Measure(Triangulation(model), k)`, la misma que en Gridap:

| | Enviar filas | Celdas fantasma (`with_ghost`) |
|---|---|---|
| Formas | las de Gridap, sin cambios | otras medidas |
| Energías (`KernelFunctional`) | correctas: suma de las partes | **cuentan dos veces las celdas fantasma** (0,142 en vez de 0,081 en la prueba) |
| Integrales de esqueleto (DG) | correctas (error 5·10⁻¹⁶) | imposibles con una sola capa fantasma |
| Variables internas | se guardan y actualizan una vez | repetidas en las celdas fantasma |
| Comunicación por ensamblaje | matriz y vector | ninguna |

Los dos métodos necesitan los valores fantasma de la solución antes de integrar.

### No contradice la filosofía de HyperFEMKernels
La forma débil se evalúa una vez con sondas, para capturarla, y cada parte la compila. Enviar filas actúa después, sobre
los valores de la matriz: no introduce evaluación *lazy* en los puntos de Gauss. Esta solo aparece en el fallback.

### Coste medido
Reensamblar el jacobiano, en ms (mejor de 5, rank más lento, 1 hilo por rank, portátil en perfil `performance`). Las dos
variantes escriben directamente en la matriz final. «Celdas locales/propias» es del rank con más celdas de cada tipo.

| Malla | p | Celdas locales/propias | Hiperelástico: fantasma → enviar | Lineal, celdas iguales: fantasma → enviar | MB enviados (total) |
|---|---|---|---|---|---|
| Viga Q2, rebanadas | 4 | 1,06 | 446 → 422 (−5 %) | 57 → 58 | 6 |
| Cubo Q2 | 4 | 1,17 | 329 → 290 (−12 %) | 36 → 38 | 16 |
| Cubo Q3 | 4 | 1,27 | 710 → 570 (−20 %) | 62 → 65 | 33 |
| Viga Q2, rebanadas | 12 | 1,17 | 258 → 232 (−10 %) | 41 → 44 | 22 |
| Cubo Q2 | 12 | 1,47 | 209 → 156 (−25 %) | 27 → 30 | 32 |
| Cubo Q3 | 12 | 1,65 | 769 → 502 (−35 %) | 76 → 83 | 83 |

- Enviar cuesta 1–12 ms. Gana siempre que integrar una celda cueste algo: más cuanto menos celdas por rank, mayor orden y
  material más caro.
- Solo pierde (2–12 %, unos pocos ms) con material lineal y celdas idénticas, donde integrar es casi gratis.
- Gridap tarda entre 3,4 y 11,3 s en los casos hiperelásticos Q2: los kernels con envío son 21–27 veces más rápidos.

### Entre nodos (estimación, no medida)
En memoria compartida la red no cuenta. Cada cara de interfaz supone unos 14 kB en Q2 y 64 kB en Q3, es decir, 13 y 58 µs
por 10 GbE a 1,1 GB/s. Integrar una celda hiperelástica general cuesta unos 80 y 550 µs, pero lo hacen muchos ranks a la
vez y la red es compartida. Con 60 ranks por nodo, el envío entre nodos saldría **parecido** a integrar las fantasma, no
claramente mejor. Hay que medirlo en el clúster.

### Cómo funciona
1. **Al construir, una vez:** cada parte compila sus celdas propias y envía los índices de sus filas ajenas. Con ellos se
   forma la estructura final. Es imprescindible: el patrón del motor solo cubre las celdas integradas, y a las filas
   propias les faltarían columnas.
2. **En cada ensamblaje:** integrar y `assemble!(A)` de PartitionedArrays, que suma las filas ajenas en su dueño. Los
   buffers se reutilizan.

El resultado es una `PSparseMatrix` con filas fantasma, como la de Gridap. Coincide con ella (error ~10⁻¹⁶ y los mismos no
nulos) en Q1 y Q2, y con dos campos y un bloque nulo.

**Una sola estrategia, sin opción para elegir.** Las medidas `with_ghost` dan error, porque sumarían dos veces.

### Resultado en el paquete
Esta tabla es anterior a `retarget!`: el paquete aún copiaba de una matriz de trabajo (punto 4). Frente a su
versión anterior, con `with_ghost`, en la misma tanda (elasticidad lineal Q2, media de dos ejecuciones):

| Malla | p | Reensamblar, celdas iguales [ms] | Reensamblar, celdas generales [ms] | Primer ensamblaje, celdas iguales [s] |
|---|---|---|---|---|
| Viga | 1 | 254 → 290 | 1498 → 1510 | 5,9 → 6,4 |
| Viga, rebanadas | 4 | 95 → 107 | 484 → 491 | 2,4 → 2,6 |
| Viga, rebanadas | 12 | 81 → 83 | 289 → 266 | 1,9 → 2,1 |
| Cubo (una ejecución) | 12 | 60 → 56 | 208 → 158 | 1,3 → 1,9 |

- La ventaja aparece en particiones compactas. Con pocas celdas repetidas, la copia con posiciones la anula.
- El primer ensamblaje empeora porque hay que construir la estructura final. Ocurre una vez.
- En el caso hiperelástico, reensamblar el jacobiano es 19–24 veces más rápido que con Gridap (0,23 frente a 4,7 s en el
  cubo).

## 2. Tipo del operador
El problema ya existe en HyperFEM. Sus drivers deciden así (`ext/HyperFEMKernelsExt.jl`, `origin/main` 5b0f8cb):

```julia
previous isa KernelOperator ? update(previous, res, jac) : KernelOperator(res, jac, U, V; ...)
```

Con un tipo distribuido sin relación con `KernelOperator`, la condición es falsa y **se recompilaría todo en cada paso de
carga, sin aviso**. `load_vector!` daría directamente un error. Además, un tipo definido dentro de una extensión no es
accesible para HyperFEM.

| Opción | A favor | En contra |
|---|---|---|
| **A. Supertipos abstractos** | cambio pequeño; el operador en serie no cambia | dos nombres nuevos |
| B. Un solo tipo con un campo en serie o distribuido | `isa` sigue valiendo | condicionales por todo el motor |
| C. `previous === nothing` en HyperFEM | no toca el núcleo | no distingue operadores de otra clase |

**Recomendación: A.**

```julia
abstract type AbstractKernelOperator <: NonlinearOperator end      # KernelOperator y el distribuido
abstract type AbstractAffineKernelOperator end                     # AffineKernelOperator y el distribuido
```

- HyperFEM pregunta por el tipo abstracto. Su `_check_pattern` compara `K.colptr`, que una `PSparseMatrix` no tiene: debe
  apoyarse en `same_pattern`.
- El contrato común es `update`, `same_pattern`, `forms`, `work_summary` y, según el operador, `residual!`/`jacobian!` o
  `assemble_*!`. Al ser un `NonlinearOperator`, el distribuido debería servir a los solvers no lineales de Gridap.
- Decisiones colectivas: `same_pattern` debe dar lo mismo en todos los ranks. Si uno reutiliza y otro no, la ejecución
  se bloquea.

## 3. Integrales vacías
En paralelo es normal que una parte no tenga caras cargadas o celdas de un subdominio. Hoy el motor lee el primer elemento
de una lista vacía, captura el `BoundsError` y deja la integral a Gridap. El resultado es correcto, pero:

- avisa de un fallback que no existe, en muchos ranks a la vez, y oculta los verdaderos;
- si la integral vacía está en `a`, cualquier fallback desactiva el patrón por bloques y ese rank reserva **todos** los
  bloques entre campos, aunque sean nulos.

Ocurre con volumen, contorno y esqueleto. **Hecho:** `capture` (`src/tree.jl`) salta las triangulaciones sin celdas
(PR 118, en HyperFEMKernels 0.3.2).

## 4. Memoria: escribir en la matriz final
Antes, cada parte ensamblaba en una matriz de trabajo, con la numeración de sus espacios, y copiaba los valores a la
matriz local de la distribuida. Esa matriz local tiene otro orden (filas y columnas propias primero) y más entradas (las
que calculan otras partes).

**Propuesta, ya en un PR ([PR 129](https://github.com/MultiSimOLab/HyperFEMKernels.jl/pull/129)):**

```julia
HyperFEMKernels.retarget!(op, A0, rows, cols)   # el GDL (i, j) va a la entrada (rows[i], cols[j]) de A0
```

- Recibe la numeración, no las posiciones. El motor traduce una vez las posiciones de celdas y caras, y los bucles no
  cambian.
- Lo que ensambla Gridap (fallback) sigue la misma numeración, con un envoltorio de la matriz que traduce `(i, j)`.
- Solo cambia la matriz: residuos, cargas e incógnitas mantienen la numeración de los espacios.
- Vale para todos los operadores que comparten el patrón (`same_pattern`). Si `update` cambia el patrón, se vuelve a la
  numeración de los espacios. En el paquete, si una parte cambia de patrón se reconstruye el operador entero, porque las
  demás guardan entradas que esa parte les enviaba.
- Da un error con `jacobian = :matrixfree` y con `constraints`.

El paquete de este repositorio ya lo usa en la rama `retarget`, que necesita la rama del mismo nombre de HyperFEMKernels.

### Medidas
Viga Q2, 144 × 12 × 12 celdas (540 288 GDL), celdas iguales, 1 hilo por rank, portátil, la misma versión de
HyperFEMKernels en los dos casos. La matriz tiene la misma norma con y sin `retarget!`.

| | p = 4 | p = 12 |
|---|---|---|
| Reensamblar: copia → `retarget!` | 104 → 77 ms | 83 → 57 ms |
| Memoria del operador, la matriz y el vector | 9,4 → 5,6 kB/GDL | 9,8 → 6,0 kB/GDL |
| Construir el operador | 1,5 → 1,9 s | 1,4 → 1,5–1,7 s |

- Reensamblar es un 26–32 % más rápido. El prototipo que modificaba campos internos medía 57 y 41 ms en otra tanda, así
  que no se compara directamente.
- **El pico de un solve lineal no baja.** Con p = 12 sube de 23,8 a 25,2 GiB, por memoria temporal que Julia aún no ha
  liberado. Con un `GC.gc()` tras ensamblar quedan 22,7 y 22,9 GiB. El caso lineal descarta el operador antes del
  solver, así que la memoria ahorrada no está en el pico. Debería notarse en problemas no lineales, donde el operador
  sigue vivo (no medido). Aparte, el `GC.gc()` ahorra 1 GiB en cualquier caso.
- **`nzpos` sigue pesando:** 26 kB por celda en Q2 y 147 kB en Q3, también en celdas fantasma que no se integran.

### Revisión (Jesús, 22-dic)
Aprueba el enfoque y prefiere esta interfaz a construir el patrón con una numeración dada, porque las posiciones habría
que buscarlas igualmente en la matriz distribuida. Pide tres cambios:

1. Un `MatrixFreeJacobian` de un operador ensamblado con fallback renumeraba su propia matriz de fallback, que está en la
   numeración de los espacios.
2. `LaggedAssembled` debe dar un error con un operador con `retarget!`.
3. Precisar la documentación: se acepta una matriz anterior con la misma estructura, y un Newton estándar mezclaría dos
   numeraciones.

Aplicados en la rama `retarget`, con los menores: índices `≤ 0` como ausentes y el error de estructura menciona
`retarget!`. Que un operador ensamblado entero por Gridap pierda la numeración en cada `update` queda documentado y, si
hace falta, para otro PR. El paquete distribuido no cambia.

## 5. Funciones internas de GridapDistributed
| Función | Para qué | Propuesta |
|---|---|---|
| `_setup_prange_impl_` | particiones de filas y columnas, y vecinos | **hecho:** sustituida por funciones públicas de PartitionedArrays |
| `_setup_prange_without_ghosts` | filas sin fantasmas | **hecho:** no hace falta al enviar filas |
| `assemble_coo_with_column_owner!` | enviar los índices con el dueño de cada columna | desaparece en GridapDistributed 0.5 |

El dueño de la columna solo hace falta con esqueletos, donde una parte recibe GDL que no conocía; con integrales de
volumen y de contorno no. GridapDistributed 0.5 (PartitionedArrays 0.5) elimina la función, y
`assemble(A; reuse = true)` y `assemble!` de PartitionedArrays 0.5 hacen lo mismo: el patrón se intercambia una vez y
después solo los valores. Probado en un proceso con la rama de GridapDistributed 0.5: funciona si las filas propias van
primero, y los espacios FE las intercalan con las fantasma. Jordi Manyer propone añadir el orden "propias y luego
fantasma" como opción ([PR 218](https://github.com/gridap/GridapDistributed.jl/pull/218)). Hasta esa versión, la
compatibilidad del paquete ya impide que entre GridapDistributed 0.5.

## Orden propuesto
1. PR a HyperFEMKernels con las integrales vacías. **Hecho** (0.3.2).
2. Acordar los supertipos ([issue 128](https://github.com/MultiSimOLab/HyperFEMKernels.jl/issues/128)) y fusionar
   `retarget!` ([PR 129](https://github.com/MultiSimOLab/HyperFEMKernels.jl/pull/129)).
3. Pasar el paquete al envío de filas, con `AffineKernelOperator` y `KernelOperator`. **Hecho.** La escritura directa
   está en la rama `retarget` y pasará a `main` cuando se publique una versión con `retarget!`.
4. `KernelFunctional` distribuido (suma, mínimo y máximo entre ranks) y variables internas.
5. Medir entre nodos cuando haya acceso al clúster.

## Preguntas para MultiSimOLab
- ¿Hay algún caso previsto en el que convenga `with_ghost`? Si no, una sola estrategia simplifica todo.
- ¿El producto matrix-free distribuido va en la misma extensión? Con celdas propias necesita dos intercambios de vectores
  por producto: traer `x` y sumar `y`.

## Límites
- Las medidas son de un nodo. El prototipo rápido no cubre fallback, variables internas, espacios complejos, H(div) ni
  varios hilos por rank.
- El esqueleto se ha probado en Q1 y Q2, en un proceso y con particiones cartesianas.
- El material hiperelástico es Saint Venant-Kirchhoff, barato: con modelos más caros la ventaja de enviar debería crecer.
