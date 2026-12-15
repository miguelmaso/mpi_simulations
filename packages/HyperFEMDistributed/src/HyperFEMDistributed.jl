"""
Cálculo distribuido para HyperFEM: el *cómo en paralelo*, mientras HyperFEM define el *qué*.

Contenido actual (lo que ya se ha repetido o se va a repetir entre casos):
- `Runs`: registro de cada ejecución en `data/runs/<id>/` e índice consultable (solo stdlib).
- `KrylovSolvers.jl`: near-null space y block size para CG + GAMG sobre matrices distribuidas.
- `PetscDiagnostics.jl`: inicialización de PETSc con registro de eventos, `ksp_view.txt`,
  `petsc_log.txt`, historia del residuo y su lectura a métricas.
- `matrix_stats`: tamaño de la matriz y de la partición por rank.

Que acabe siendo un paquete, extensiones de HyperFEM o una combinación está por decidir.
"""
module HyperFEMDistributed

using Gridap
using GridapDistributed
using PartitionedArrays
using GridapPETSc
using GridapPETSc: PETSC, @check_error_code
using MPI
using LinearAlgebra: dot, norm
using SparseArrays: SparseMatrixCSC, nnz, rowvals
using Libdl: dlsym

include("Runs.jl")
using .Runs
export Runs, new_run_id, default_datadir, run_dir, proc_memory, cpu_info, cpu_details, git_info,
       aggregate, core_summary, write_run, write_csv, read_csv, collect_runs, read_index,
       machine_info

include("KrylovSolvers.jl")
export near_nullspace, petsc_nullspace, ksp_setup

include("PetscDiagnostics.jl")
export petsc_init, petsc_stage_push, petsc_stage_pop, ksp_info, write_petsc_diagnostics,
       read_petsc_diagnostics, parse_ksp_view, parse_log_view

export matrix_stats

"""
    matrix_stats(A) -> por rank (owned_dofs, ghost_dofs, nnz_storage, nnz_owned)

Tamaño de la matriz distribuida por rank: filas propias (GDL propios), columnas fantasma, nnz
almacenados en la matriz local y nnz de las filas propias (su suma es el nnz global).
"""
function matrix_stats(A)
  map(partition(A), partition(axes(A, 1)), partition(axes(A, 2))) do lv, rows, cols
    owned = local_to_own(rows)
    nnz_owned = lv isa SparseMatrixCSC ? count(i -> owned[i] != 0, rowvals(lv)) : nnz(lv)
    (; owned_dofs=own_length(rows), ghost_dofs=ghost_length(cols),
       nnz_storage=nnz(lv), nnz_owned)
  end
end

end # module
