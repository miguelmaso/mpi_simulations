# Ensamblaje distribuido de un problema lineal con los kernels compilados de HyperFEMKernels.
#
# HyperFEMKernels trabaja en memoria compartida. Aquí cada rank construye su operador local sobre sus
# celdas propias MÁS la capa fantasma: así las filas de sus GDL propios salen completas y no hay que
# enviar contribuciones entre ranks (estrategia FullyAssembledRows de GridapDistributed). El precio es
# repetir las celdas fantasma. GridapDistributed, por defecto, integra solo las celdas propias y
# envía tripletes (i, j, v) al dueño de cada fila.

"""
    assemble_with_kernels(forms, U, V) -> (A::PSparseMatrix, b::PVector, seconds)

Matriz y vector de `a(u, v) = l(v)` sobre los espacios distribuidos `U`, `V`. `forms` es, por rank, la
tupla `(a, l)` escrita con las medidas locales sobre celdas propias y fantasma. `seconds`, por rank, es
el tiempo de cada paso: `operator` (kernels, tablas y patrón disperso), `allocate` (matriz local), `fill`
(integrales) y `extract` (filas propias en la numeración de PETSc). Al reensamblar solo se repetirían los
dos últimos.
"""
function assemble_with_kernels(forms, U, V)
  gids = partition(get_free_dof_ids(V))
  A, b, rows, cols, seconds = map(forms, local_views(U), local_views(V), gids) do (a, l), Uh, Vh, ids
    t_operator = @elapsed op = AffineKernelOperator(a, l, Uh, Vh)
    w = HyperFEMKernels.work_summary(op.op)
    isempty(w.fallback) || error("HyperFEMKernels deja partes de la forma a Gridap: $(w.fallback)")
    t_allocate = @elapsed Kb = allocate_matrix_and_vector(op)
    K, f = Kb
    t_fill = @elapsed assemble_matrix_and_vector!(K, f, op)
    t_extract = @elapsed (A, b, rows, cols) = own_rows(K, f, ids)
    A, b, rows, cols, (; operator=t_operator, allocate=t_allocate, fill=t_fill, extract=t_extract)
  end |> tuple_of_arrays
  PSparseMatrix(A, rows, cols), PVector(b, rows), seconds
end

"""
Filas propias de la matriz local `K` (y del vector `f`), con las columnas en el orden que pide PETSc:
primero los GDL propios y después los fantasma acoplados con alguna fila propia. `ids` son los
índices de los GDL locales del espacio. Devuelve también los índices de filas (sin fantasmas) y columnas.
"""
function own_rows(K::SparseMatrixCSC{Tv,Ti}, f, ids) where {Tv,Ti}
  row_own = local_to_own(ids)                             # 0 en los GDL fantasma
  own = collect(Int, own_to_local(ids))
  issorted(own) || error("own_rows supone los GDL propios en orden creciente de numeración local")
  rv, nz = rowvals(K), nonzeros(K)
  count_own(j) = count(k -> row_own[rv[k]] != 0, nzrange(K, j))
  ghost = [Int(j) for j in ghost_to_local(ids) if count_own(j) > 0]
  order = [own; ghost]

  colptr = Vector{Ti}(undef, length(order) + 1)
  colptr[1] = 1
  for (c, j) in enumerate(order)
    colptr[c+1] = colptr[c] + count_own(j)
  end
  rowval = Vector{Ti}(undef, colptr[end] - 1)
  nzval = Vector{Tv}(undef, colptr[end] - 1)
  p = 0
  for j in order, k in nzrange(K, j)
    i = row_own[rv[k]]
    i == 0 && continue
    p += 1
    rowval[p], nzval[p] = i, nz[k]
  end

  n = global_length(ids)
  owned = OwnIndices(n, part_id(ids), collect(Int, own_to_global(ids)))
  l2g, l2o = local_to_global(ids), local_to_owner(ids)
  rows = OwnAndGhostIndices(owned, GhostIndices(n, Int[], Int32[]))
  cols = OwnAndGhostIndices(owned, GhostIndices(n, Int[l2g[j] for j in ghost], Int32[l2o[j] for j in ghost]))
  SparseMatrixCSC(length(own), length(order), colptr, rowval, nzval), f[own], rows, cols
end

"""
    use_general_cells(on)

Con `true` desactiva los atajos de HyperFEMKernels para celdas que son copias trasladadas (una sola
matriz elemental para todas) o afines (geometría una vez por celda). Da el mismo resultado con el
coste de ensamblaje de una malla distorsionada. Se lee al construir el operador.
"""
function use_general_cells(on)
  for k in ("HFK_UNIFORM_CELLS", "HFK_AFFINE_GEOMETRY")
    ENV[k] = on ? "0" : "1"
  end
  HyperFEMKernels.read_env_settings!()
end
