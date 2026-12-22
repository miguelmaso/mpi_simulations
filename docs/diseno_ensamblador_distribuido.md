# Diseño del ensamblador distribuido

16-dic-2026. Para discutir con MultiSimOLab. Parte del prototipo
[HyperFEMKernelsGridapDistributedExt](../packages/HyperFEMKernelsGridapDistributedExt/README.md), que ya aplica el punto 1.
Salvo que se indique, las medidas son de un segundo prototipo, fuera del repositorio, con HyperFEMKernels 0.3.1 sin
modificar y GridapDistributed 0.4.18.

## Resumen
| Decisión | Propuesta | Dónde se cambia |
|---|---|---|
| 1. Filas compartidas | Integrar solo celdas propias y **enviar filas** | extensión (**hecho**) |
| 2. Tipo del operador | Supertipos abstractos en el núcleo | HyperFEMKernels y HyperFEM |
| 3. Integrales vacías | Ignorarlas al capturar la forma | HyperFEMKernels (una línea) |
| 4. Memoria | Escribir directamente en la matriz final | HyperFEMKernels (un punto de entrada) |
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
El paquete envía filas, pero conserva la matriz de trabajo y la copia (punto 4), que el prototipo evitaba. Frente a su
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

Ocurre con volumen, contorno y esqueleto. **Propuesta**, en `capture` (`src/tree.jl`), dentro del bucle:

```julia
for (trian, arr) in dc.dict
    num_cells(trian) == 0 && continue      # nada que integrar en esta parte
```

Probado cambiando la función en memoria, con dos campos: sin fallbacks ni bloques de más (146 004 no nulos, los mismos que
sin la integral vacía, frente a 147 004 hoy), `update` conserva el camino rápido y funciona aunque todas las integrales estén
vacías. No se ha pasado la batería de tests de HyperFEMKernels. Es útil también en serie y puede proponerse ya, como PR
independiente.

## 4. Memoria: escribir en la matriz final
El paquete ensambla en una matriz de trabajo y copia sus valores a la final. La conserva porque escribir en la matriz final
exige tocar campos internos y no cubre el fallback; se quitará cuando exista `retarget!`. En la viga Q2, los valores ocupan unos 200 MB por
rank con p = 4, y los índices otro tanto: por cálculo, la matriz de trabajo cuesta **unos 3 kB/GDL**. El presupuesto para
100 M GDL en el clúster es de 15 kB/GDL.

El motor escribe cada coeficiente en `nzval[nzpos[...]]`: basta con cambiar `nzpos` para que escriba en otra matriz. Las
posiciones 0 se ignoran. El prototipo lo hace modificando campos internos (`op.pattern`, `SkeletonData.nzpos`) y el
resultado es exacto.

| Viga Q2, celdas iguales | p = 4 | p = 12 |
|---|---|---|
| Paquete, con copia (otra medida) | 107 ms | 83 ms |
| Escritura directa | 57 ms | 41 ms |

**Propuesta para el núcleo:** una función que reciba la estructura final y la correspondencia de posiciones, por ejemplo
`retarget!(op, A0, positions)`. La usaría la extensión y serviría para otros formatos.

- **Fallback:** Gridap escribe por índices de GDL, no por `nzpos`. Su ensamblador necesitaría la misma
  correspondencia de filas y columnas (`GenericAssemblyStrategy` la admite). Sin probar.
- **`update`:** si cambia el patrón, hay que rehacer la correspondencia.
- **`nzpos` también pesa:** 26 kB por celda en Q2 y 147 kB en Q3, y se reserva incluso para celdas fantasma que no
  se integran.
- **El pico no bajará solo con esto:** lo marca GAMG, y GridapPETSc hace además su propia copia de la matriz.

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
1. PR a HyperFEMKernels con las integrales vacías.
2. Acordar los supertipos y `retarget!`, que son los cambios del núcleo.
3. Pasar el paquete al envío de filas, con `AffineKernelOperator` y `KernelOperator`. **Hecho.** Falta escribir en la
   matriz final, que depende de `retarget!`.
4. `KernelFunctional` distribuido (suma, mínimo y máximo entre ranks) y variables internas.
5. Medir entre nodos cuando haya acceso al clúster.

## Preguntas para MultiSimOLab
- ¿Hay algún caso previsto en el que convenga `with_ghost`? Si no, una sola estrategia simplifica todo.
- ¿Aceptáis `retarget!` como interfaz, o preferís que el motor construya el patrón con una numeración dada?
- ¿El producto matrix-free distribuido va en la misma extensión? Con celdas propias necesita dos intercambios de vectores
  por producto: traer `x` y sumar `y`.

## Límites
- Las medidas son de un nodo. El prototipo rápido no cubre fallback, variables internas, espacios complejos, H(div) ni
  varios hilos por rank.
- El esqueleto se ha probado en Q1 y Q2, en un proceso y con particiones cartesianas.
- El material hiperelástico es Saint Venant-Kirchhoff, barato: con modelos más caros la ventaja de enviar debería crecer.
