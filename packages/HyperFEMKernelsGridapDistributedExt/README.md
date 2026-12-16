# HyperFEMKernelsGridapDistributedExt

Prototipo de la extensión distribuida de [HyperFEMKernels](https://github.com/MultiSimOLab/HyperFEMKernels.jl), para
discutir la API. Añade métodos a `AffineKernelOperator` para espacios de GridapDistributed. Es piratería de tipos
a propósito: desaparece al mover `src/` a `HyperFEMKernels/ext/`, con GridapDistributed y PartitionedArrays como
`weakdeps`.

```julia
using HyperFEMKernels, HyperFEMKernelsGridapDistributedExt

dΩ = Measure(Triangulation(GridapDistributed.with_ghost, model), 2)     # con celdas fantasma
a(u, v) = ∫(ε(v) ⊙ (σ ∘ ε(u))) * dΩ
l(v) = ∫(v ⋅ f) * dΩ

op = AffineKernelOperator(a, l, U, V)          # U, V distribuidos
A, b = allocate_matrix_and_vector(op)          # PSparseMatrix, PVector
assemble_matrix_and_vector!(A, b, op)          # repetible: sin comunicación
op = HyperFEMKernels.update(op, a2, l2)        # otros coeficientes, mismo patrón
```

También `assemble_matrix!`, `assemble_vector!`, `update(op, l)`, `forms`, `same_pattern` y `work_summary` (uno por
parte).

Tests (en un proceso, unos 5 minutos):

```bash
julia --project=packages/HyperFEMKernelsGridapDistributedExt -e 'using Pkg; Pkg.test()'
```

## Cómo funciona
Cada parte ensambla sus celdas propias y fantasma con el operador en serie y copia las filas de sus GDL, que así
están completas. Las formas se escriben una vez; el operador de cada parte ve solo su contribución.

## Para discutir
1. **Medidas con celdas fantasma.** El usuario debe pedir `with_ghost`; si no, hay un error claro. La alternativa es
   integrar solo las celdas propias y enviar filas entre partes: las formas serían idénticas a las de Gridap y no se
   repetirían celdas, a cambio de comunicar en cada ensamblaje.
2. **Tipo devuelto.** `AffineKernelOperator(a, l, U, V)` devuelve otro tipo, `DistributedAffineKernelOperator`, sin
   supertipo común con el de serie.
3. **Integrales vacías.** Una parte sin caras cargadas hace que el motor avise y recurra a Gridap. Aquí se descartan
   antes de llegar al motor; sería mejor en su núcleo.
4. **Memoria.** Cada parte guarda una matriz de trabajo con las filas fantasma (los índices se comparten, los valores
   no). Se evitaría si el motor escribiera directamente en la matriz final.
5. **Funciones internas de GridapDistributed.** Se usan `_setup_prange_without_ghosts` y `_setup_prange_impl_`.

## Qué falta
- `KernelOperator` (no lineal): la misma copia de filas, más actualizar los valores fantasma de la solución.
- Integrales de esqueleto e interfaz, `a = nothing` y `BlockMultiFieldStyle`: dan un error.
- Sin probar: variables internas, espacios complejos, H(div) y varios hilos por parte.
