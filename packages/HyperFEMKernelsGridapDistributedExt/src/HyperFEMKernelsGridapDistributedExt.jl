"""
Distributed `AffineKernelOperator`: HyperFEMKernels on GridapDistributed spaces.

Prototype of a package extension of HyperFEMKernels (`ext/HyperFEMKernelsGridapDistributedExt.jl`, triggered by
GridapDistributed and PartitionedArrays). Until it is moved there it is type piracy on purpose: it only adds methods
to functions of HyperFEMKernels and Gridap for types of GridapDistributed, and exports nothing.

Every part compiles and assembles its owned cells AND its layer of ghost cells with the shared-memory engine, and
keeps the rows of its own dofs, which are then complete (the `FullyAssembledRows` strategy of GridapDistributed): an
assembly does not communicate. The price is that the ghost cells are integrated more than once. So the measures of the
forms must be built on triangulations with ghost cells, which is checked when the operator is built:

    Ω = Triangulation(GridapDistributed.with_ghost, model)
    Γ = BoundaryTriangulation(GridapDistributed.with_ghost, model; tags="load")
    dΩ, dΓ = Measure(Ω, 2), Measure(Γ, 2)
    op = AffineKernelOperator(a, l, U, V)              # a(u, v), l(v) as for `AffineFEOperator`
    A, b = allocate_matrix_and_vector(op)              # PSparseMatrix, PVector
    assemble_matrix_and_vector!(A, b, op)
"""
module HyperFEMKernelsGridapDistributedExt

using HyperFEMKernels
using HyperFEMKernels: check_arity, forms, same_pattern, sparsity_pattern, update, work_summary
using Gridap
using Gridap.Algebra, Gridap.CellData, Gridap.FESpaces, Gridap.Geometry
using GridapDistributed
using GridapDistributed: DistributedCellField, DistributedFESpace, DistributedMultiFieldFESpace, local_views
using PartitionedArrays
using PartitionedArrays: getany
using SparseArrays

# ---------------------------------------------------------------------------------------------------------------------
# Forms: from the distributed form of the user to the form of one part
# ---------------------------------------------------------------------------------------------------------------------

"""
The bilinear form `a(u, v)` seen by one part: called by the engine with functions of that part (probes, or bases for
what Gridap assembles), it calls the distributed form and returns the contribution of the part. With MPI a process only
holds its own part; in debug mode the other parts are filled with their own bases and their result is discarded.
"""
struct LocalBilinearForm{F,TU,TV}
    form::F
    U::TU
    V::TV
    part::Int
end
(f::LocalBilinearForm)(u, v) =
    local_contribution(f.form(distributed_field(u, f.U, get_trial_fe_basis, f.part), distributed_field(v, f.V, get_fe_basis, f.part)), f.part)

"The linear form `l(v)` seen by one part (see `LocalBilinearForm`)."
struct LocalLinearForm{F,TV}
    form::F
    V::TV
    part::Int
end
(f::LocalLinearForm)(v) = local_contribution(f.form(distributed_field(v, f.V, get_fe_basis, f.part)), f.part)

local_bilinear_form(a, U, V, part) = LocalBilinearForm(a, U, V, part)
local_bilinear_form(::Nothing, U, V, part) = nothing
local_linear_form(l, V, part) = LocalLinearForm(l, V, part)
local_linear_form(::Nothing, V, part) = nothing

"Distributed field equal to `x` on part `part` and to `basis` of the space on the others (a tuple for multi-field spaces)."
distributed_field(x, U::DistributedFESpace, basis, part) =
    DistributedCellField(map((i, Uh) -> i == part ? x : basis(Uh), parts_of(U), local_views(U)), get_triangulation(U))
distributed_field(x, U::DistributedMultiFieldFESpace, basis, part) =
    ntuple(length(U.field_fe_space)) do k
        fields = map((i, Uh) -> i == part ? x[k] : basis(Uh)[k], parts_of(U), local_views(U))
        DistributedCellField(fields, get_triangulation(U.field_fe_space[k]))
    end

parts_of(U) = linear_indices(local_views(U))
background_model(V::DistributedFESpace) = get_background_model(get_triangulation(V))
background_model(V::DistributedMultiFieldFESpace) = background_model(first(V.field_fe_space))

"""
Contribution of one part, without the integrals on triangulations that have no cells in it (a loaded boundary is
usually in a few parts only): the engine cannot compile those and would leave them to Gridap with a warning.
"""
function local_contribution(contribution, part)
    local_one = Ref{DomainContribution}()
    map(linear_indices(local_views(contribution)), local_views(contribution)) do i, c
        i == part && (local_one[] = c)
        nothing
    end
    out = DomainContribution()
    for t in get_domains(local_one[])
        num_cells(t) > 0 && add_contribution!(out, t, get_contribution(local_one[], t))
    end
    out
end

"""
Check, on all the parts together, that the rows of the owned dofs will be complete: every integral must be on cells or
on facets seen from one cell, and a ghost cell must be integrated as many times as it is in the part that owns it.
Without this check a measure on `Triangulation(model)`, which has no ghost cells, gives a wrong matrix silently.
"""
function check_triangulations(a, l, U, V)
    model = background_model(V)
    v = get_fe_basis(V)
    contributions = Any[]
    a === nothing || push!(contributions, a(get_trial_fe_basis(U), v))
    l === nothing || push!(contributions, l(v))
    cells = partition(get_cell_gids(model))
    counts, supported = map(local_views(model), cells, map(local_views, contributions)...) do mh, ids, cs...
        n = zeros(Int, local_length(ids))
        ok = all(c -> all(t -> count_cells!(n, t, mh), get_domains(c)), cs)
        n, ok
    end |> tuple_of_arrays
    on_all_parts(supported) ||
        throw(ArgumentError("HyperFEMKernels: a distributed AffineKernelOperator only takes integrals on cells and on facets seen " *
                            "from one cell, on triangulations of the mesh of the spaces. Skeleton and interface integrals couple cells " *
                            "beyond one layer of ghost cells"))
    owner_counts = PVector(map(copy, counts), cells)
    wait(consistent!(owner_counts))
    on_all_parts(map(==, counts, partition(owner_counts))) ||
        throw(ArgumentError("HyperFEMKernels: the forms of a distributed AffineKernelOperator must be integrated on the owned and " *
                            "the ghost cells: build their measures on Triangulation(GridapDistributed.with_ghost, model) and " *
                            "BoundaryTriangulation(GridapDistributed.with_ghost, model; tags)"))
    nothing
end

"Add to `n` the cells of `t` (the cell of each facet); `false` if `t` is not made of cells, or facets of one cell, of `model`."
function count_cells!(n, t::Triangulation, model)
    get_background_model(t) === model || return false
    glue = get_glue(t, Val(num_cell_dims(model)))
    glue isa FaceToFaceGlue || return false
    for c in glue.tface_to_mface
        n[c] += 1
    end
    true
end

on_all_parts(flags) = getany(reduction(&, flags; init=true, destination=:all))

# ---------------------------------------------------------------------------------------------------------------------
# Rows of the owned dofs
# ---------------------------------------------------------------------------------------------------------------------

"""
What one part needs to take its rows out of the matrix of its local spaces, and their structure. Columns: first the
owned dofs, then the ghost dofs coupled to some owned row (the layout PETSc wants).
"""
struct OwnRows
    own::Vector{Int}                  # owned row -> local test dof
    row_own::Vector{Int}              # local test dof -> owned row (0: ghost)
    cols::Vector{Int}                 # column -> local trial dof
    colptr::Vector{Int}
    rowval::Vector{Int}
end

function OwnRows(K::SparseMatrixCSC, row_ids, col_ids)
    own = collect(Int, own_to_local(row_ids))
    issorted(own) ||
        throw(ArgumentError("HyperFEMKernels: the owned dofs of a part must be numbered in increasing local order"))
    row_own = collect(Int, local_to_own(row_ids))
    rv = rowvals(K)
    count_own(j) = count(k -> @inbounds(row_own[rv[k]]) != 0, nzrange(K, j))
    cols = collect(Int, own_to_local(col_ids))
    append!(cols, Iterators.filter(j -> count_own(j) > 0, ghost_to_local(col_ids)))
    colptr = cumsum([1; map(count_own, cols)])
    rowval = Vector{Int}(undef, colptr[end] - 1)
    copy_own_rows!(rowval, rv, K, row_own, cols, i -> row_own[i])
    OwnRows(own, row_own, cols, colptr, rowval)
end

"`dest` = `f` of the entries of `src` (one per nonzero of `K`) in the owned rows, in the order of the columns `cols`."
function copy_own_rows!(dest, src, K::SparseMatrixCSC, row_own, cols, f=identity)
    rv = rowvals(K)
    p = 0
    @inbounds for j in cols, k in nzrange(K, j)
        row_own[rv[k]] == 0 && continue
        dest[p+=1] = f(src[k])
    end
    dest
end

"Matrix with the structure `r` and zero values. The index arrays are those of `r`, not copies."
allocate_rows(r::OwnRows, ::Type{T}) where {T} =
    SparseMatrixCSC(length(r.own), length(r.cols), r.colptr, r.rowval, zeros(T, length(r.rowval)))

function check_rows(A::SparseMatrixCSC, r::OwnRows)
    cp, rv = SparseArrays.getcolptr(A), rowvals(A)
    size(A) == (length(r.own), length(r.cols)) && (cp === r.colptr || cp == r.colptr) && (rv === r.rowval || rv == r.rowval) ||
        error("HyperFEMKernels: the matrix does not have the sparsity pattern of the distributed operator: allocate it with " *
              "`allocate_matrix_and_vector`")
    nothing
end

"Local matrix of a part, where the engine assembles owned and ghost cells: it shares the index arrays of the pattern."
function work_matrix(op::AffineKernelOperator)
    P = sparsity_pattern(op)
    SparseMatrixCSC(size(P)..., SparseArrays.getcolptr(P), rowvals(P), zeros(eltype(op.x0), nnz(P)))
end

# ---------------------------------------------------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------------------------------------------------

"""
Compiled operator of `a(u, v) = l(v)` on distributed spaces, returned by `AffineKernelOperator(a, l, U, V)`. `ops`: the
`AffineKernelOperator` of each part, on its owned and ghost cells. `K`, `f`: matrix and vector it assembles. `own`: how
the rows of the part are taken out of them. `rows`, `cols`: partitions of the global matrix (`rows` has no ghosts).
"""
struct DistributedAffineKernelOperator{A,L,TU,TV,O,TK,TF,R,IR,IC}
    a::A
    l::L
    U::TU
    V::TV
    ops::O
    K::TK
    f::TF
    own::R
    rows::IR
    cols::IC
end

"""
    AffineKernelOperator(a, l, U::DistributedFESpace, V::DistributedFESpace; kwargs...)

Distributed version, with the same interface: `a(u, v)` and `l(v)` (or `nothing`) are written once, as for Gridap's
`AffineFEOperator`, but on measures with ghost cells (see the module). The keywords are those of the serial operator and
go to the one of each part (`nthreads`: threads per part). Collective, as every function on the operator.

Not supported: skeleton and interface integrals, `a = nothing` and `BlockMultiFieldStyle`.
"""
function HyperFEMKernels.AffineKernelOperator(a, l, U::DistributedFESpace, V::DistributedFESpace; kwargs...)
    check_forms(a, l, U, V)
    ops = map(parts_of(V), local_views(U), local_views(V)) do part, Uh, Vh
        AffineKernelOperator(local_bilinear_form(a, U, V, part), local_linear_form(l, V, part), Uh, Vh; kwargs...)
    end
    K = map(work_matrix, ops)
    f = map(op -> similar(op.x0, size(sparsity_pattern(op), 1)), ops)
    own, rows, cols = own_rows(ops, U, V)
    DistributedAffineKernelOperator(a, l, U, V, ops, K, f, own, rows, cols)
end

function check_forms(a, l, U, V)
    a === nothing &&
        throw(ArgumentError("HyperFEMKernels: a distributed AffineKernelOperator needs a bilinear form (a = nothing is not supported)"))
    get_free_dof_ids(V) isa PRange && get_free_dof_ids(U) isa PRange ||
        throw(ArgumentError("HyperFEMKernels: BlockMultiFieldStyle is not supported by the distributed AffineKernelOperator"))
    check_arity(a, l)
    check_triangulations(a, l, U, V)
end

"Structure of the owned rows of every part and the partitions of the rows and columns of the global matrix."
function own_rows(ops, U, V)
    row_range, col_range = get_free_dof_ids(V), get_free_dof_ids(U)
    col_ids = partition(col_range)
    own = map((op, r, c) -> OwnRows(sparsity_pattern(op), r, c), ops, partition(row_range), col_ids)
    ghost_to_global, ghost_to_owner = map(own, col_ids) do r, c
        ghosts = @view r.cols[own_length(c)+1:end]
        Int64.(local_to_global(c)[ghosts]), Int32.(local_to_owner(c)[ghosts])
    end |> tuple_of_arrays
    rows = GridapDistributed._setup_prange_without_ghosts(row_range)
    cols = GridapDistributed._setup_prange_impl_(length(col_range), col_ids, ghost_to_global, ghost_to_owner)  # finds the neighbours
    own, partition(rows), partition(cols)
end

# The interface of the serial operator

function Algebra.allocate_matrix_and_vector(op::DistributedAffineKernelOperator)
    A = map((r, o) -> allocate_rows(r, eltype(o.x0)), op.own, op.ops)
    b = map((r, o) -> zeros(eltype(o.x0), length(r.own)), op.own, op.ops)
    PSparseMatrix(A, op.rows, op.cols), PVector(b, op.rows)
end

function FESpaces.assemble_matrix_and_vector!(A::PSparseMatrix, b::PVector, op::DistributedAffineKernelOperator)
    map(check_rows, partition(A), op.own)
    map((K, f, o) -> (assemble_matrix_and_vector!(K, f, o); nothing), op.K, op.f, op.ops)
    copy_matrix!(A, op)
    copy_vector!(b, op)
    (A, b)
end

function FESpaces.assemble_matrix!(A::PSparseMatrix, op::DistributedAffineKernelOperator)
    map(check_rows, partition(A), op.own)
    map((K, o) -> (assemble_matrix!(K, o); nothing), op.K, op.ops)
    copy_matrix!(A, op)
end

function FESpaces.assemble_vector!(b::PVector, op::DistributedAffineKernelOperator)
    map((f, o) -> (assemble_vector!(f, o); nothing), op.f, op.ops)
    copy_vector!(b, op)
end

copy_matrix!(A, op) = (map((Ah, K, r) -> (copy_own_rows!(nonzeros(Ah), nonzeros(K), K, r.row_own, r.cols); nothing), partition(A), op.K, op.own); A)
copy_vector!(b, op) = (map((bh, f, r) -> (bh .= view(f, r.own); nothing), own_values(b), op.f, op.own); b)

"New forms: the fast path of every part when they have the structure of the previous ones (see the serial `update`)."
function HyperFEMKernels.update(op::DistributedAffineKernelOperator, a, l)
    check_forms(a, l, op.U, op.V)
    ops = map(parts_of(op.V), op.ops) do part, o
        update(o, local_bilinear_form(a, op.U, op.V, part), local_linear_form(l, op.V, part))
    end
    if on_all_parts(map(same_pattern, ops, op.ops))
        return DistributedAffineKernelOperator(a, l, op.U, op.V, ops, op.K, op.f, op.own, op.rows, op.cols)
    end
    own, rows, cols = own_rows(ops, op.U, op.V)
    DistributedAffineKernelOperator(a, l, op.U, op.V, ops, map(work_matrix, ops), op.f, own, rows, cols)
end

"A new load; the bilinear form is not read again."
function HyperFEMKernels.update(op::DistributedAffineKernelOperator, l)
    check_forms(op.a, l, op.U, op.V)
    ops = map((part, o) -> update(o, local_linear_form(l, op.V, part)), parts_of(op.V), op.ops)
    DistributedAffineKernelOperator(op.a, l, op.U, op.V, ops, op.K, op.f, op.own, op.rows, op.cols)
end

HyperFEMKernels.forms(op::DistributedAffineKernelOperator) = (op.a, op.l)
"One summary per part, of its owned and ghost cells."
HyperFEMKernels.work_summary(op::DistributedAffineKernelOperator) = map(work_summary, op.ops)
"Whether a matrix allocated for `previous` can be reused."
HyperFEMKernels.same_pattern(op::DistributedAffineKernelOperator, previous) =
    previous isa DistributedAffineKernelOperator && op.own === previous.own

Base.show(io::IO, op::DistributedAffineKernelOperator) =
    print(io, "Distributed AffineKernelOperator(", length(op.ops), " parts, ", length(get_free_dof_ids(op.V)), " dofs)")

end # module
