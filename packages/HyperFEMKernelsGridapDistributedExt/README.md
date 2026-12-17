# HyperFEMKernelsGridapDistributedExt

Prototipo de la extensión distribuida de [HyperFEMKernels](https://github.com/MultiSimOLab/HyperFEMKernels.jl), para
discutir la API. Añade métodos a `AffineKernelOperator` y `KernelOperator` para espacios de GridapDistributed. Es
piratería de tipos a propósito: desaparece al mover `src/` a `HyperFEMKernels/ext/`, con GridapDistributed y
PartitionedArrays como `weakdeps`.

```julia
using HyperFEMKernels, HyperFEMKernelsGridapDistributedExt

dΩ = Measure(Triangulation(model), 2)          # las medidas de siempre en Gridap
a(u, v) = ∫(ε(v) ⊙ (σ ∘ ε(u))) * dΩ
l(v) = ∫(v ⋅ f) * dΩ

op = AffineKernelOperator(a, l, U, V)          # U, V distribuidos
A, b = allocate_matrix_and_vector(op)          # PSparseMatrix, PVector
assemble_matrix_and_vector!(A, b, op)          # repetible
op = HyperFEMKernels.update(op, a2, l2)        # otros coeficientes, mismo patrón

op = KernelOperator(res, jac, U, V)            # no lineal: un `NonlinearOperator` de Gridap
residual!(b, op, x)
jacobian!(A, op, x)
```

También `assemble_matrix!`, `assemble_vector!`, `update(op, l)`, `forms`, `same_pattern` y `work_summary` (uno por
parte).

Tests (en un proceso, unos 10 minutos):

```bash
julia --project=packages/HyperFEMKernelsGridapDistributedExt -e 'using Pkg; Pkg.test()'
```

## Cómo funciona
Cada parte ensambla solo sus celdas con el operador en serie y envía a sus dueños las filas que no son suyas, que las
suman. Los índices se intercambian una vez, al construir el operador; después solo viajan valores. Una medida con celdas
fantasma (`with_ghost`) da un error, porque sumaría dos veces.

## Para discutir
[Diseño del ensamblador distribuido](../../docs/diseno_ensamblador_distribuido.md): tipo devuelto, integrales vacías,
memoria y funciones internas de GridapDistributed.

## Qué falta
- `a = nothing`, `jacobian = :matrixfree` y `BlockMultiFieldStyle`: dan un error.
- `KernelFunctional` distribuido.
- Sin probar: variables internas, espacios complejos, H(div) y varios hilos por parte.
