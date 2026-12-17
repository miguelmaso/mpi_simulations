"""
Distributed `KernelOperator` and `AffineKernelOperator`: HyperFEMKernels on GridapDistributed spaces.

Prototype of a package extension of HyperFEMKernels (`ext/HyperFEMKernelsGridapDistributedExt.jl`, triggered by
GridapDistributed and PartitionedArrays). Until it is moved there it is type piracy on purpose: it only adds methods
to functions of HyperFEMKernels and Gridap for types of GridapDistributed, and exports nothing.

The forms are those of Gridap, on the same measures (owned cells only). Every part compiles and assembles its cells with
the shared-memory engine; the rows it computes for dofs of other parts are sent to their owners, which add them (the
`SubAssembledRows` strategy of GridapDistributed). The structure of those rows is exchanged once, when the operator is
built; an assembly only sends values.

    dΩ = Measure(Triangulation(model), 2)
    op = AffineKernelOperator(a, l, U, V)              # a(u, v), l(v) as for `AffineFEOperator`
    A, b = allocate_matrix_and_vector(op)              # PSparseMatrix, PVector
    assemble_matrix_and_vector!(A, b, op)

    op = KernelOperator(res, jac, U, V)                # res(u, v), jac(u, du, v) as for `FEOperator`
    residual!(b, op, x); jacobian!(A, op, x)           # a `NonlinearOperator` of Gridap
"""
module HyperFEMKernelsGridapDistributedExt

using HyperFEMKernels
using HyperFEMKernels: check_arity, forms, same_pattern, sparsity_pattern, update, value_type, work_summary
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
A form of the user seen by one part: called by the engine with functions of that part (probes, or bases for what Gridap
assembles), it calls the distributed form and returns the contribution of the part. With MPI a process only holds its
own part; in debug mode the other parts are filled (`fill`, per argument) and their result is discarded.
"""
struct LocalForm{N,F,S,B}
    form::F
    spaces::S        # distributed space of each argument
    fill::B          # function of the local space of another part, per argument
    part::Int
end
LocalForm(form, spaces::NTuple{N,Any}, fill, part) where {N} =
    LocalForm{N,typeof(form),typeof(spaces),typeof(fill)}(form, spaces, fill, part)
(f::LocalForm{1})(v) = call_local(f, (v,))
(f::LocalForm{2})(u, v) = call_local(f, (u, v))
(f::LocalForm{3})(u, du, v) = call_local(f, (u, du, v))
call_local(f::LocalForm, args) =
    local_contribution(f.form(map((x, W, g) -> distributed_field(x, W, g, f.part), args, f.spaces, f.fill)...), f.part)

linear_form(l, V, part) = LocalForm(l, (V,), (get_fe_basis,), part)
linear_form(::Nothing, V, part) = nothing
bilinear_form(a, U, V, part) = LocalForm(a, (U, V), (get_trial_fe_basis, get_fe_basis), part)
residual_form(res, U, V, part) = LocalForm(res, (U, V), (zero, get_fe_basis), part)
jacobian_form(jac, U, V, part) = LocalForm(jac, (U, U, V), (zero, get_trial_fe_basis, get_fe_basis), part)

"Distributed field equal to `x` on part `part` and to `fill` of the space on the others (a tuple for multi-field spaces)."
distributed_field(x, U::DistributedFESpace, fill, part) =
    DistributedCellField(map((i, Uh) -> i == part ? x : fill(Uh), parts_of(U), local_views(U)), get_triangulation(U))
distributed_field(x, U::DistributedMultiFieldFESpace, fill, part) =
    ntuple(length(U.field_fe_space)) do k
        fields = map((i, Uh) -> i == part ? x[k] : fill(Uh)[k], parts_of(U), local_views(U))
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
Check, on all the parts together, that every cell and facet is integrated by one part only: a measure with ghost cells
would add their integrals twice, silently. A facet between two parts belongs to the part that owns its cell of largest
global number (the rule of GridapDistributed).
"""
function check_triangulations(V, contributions...)
    model = background_model(V)
    supported, owned = map(local_views(model), partition(get_cell_gids(model)), map(local_views, contributions)...) do mh, ids, cs...
        trians = [t for c in cs for t in get_domains(c)]
        ok = all(t -> get_background_model(t) === mh, trians)
        ok, ok && all(t -> integrates_owned(get_glue(t, Val(num_cell_dims(mh))), ids), trians)
    end |> tuple_of_arrays
    on_all_parts(supported) ||
        throw(ArgumentError("HyperFEMKernels: the forms of a distributed operator must be integrated on triangulations of the mesh of the spaces"))
    on_all_parts(owned) ||
        throw(ArgumentError("HyperFEMKernels: the forms of a distributed operator must be integrated on the owned cells only, as in " *
                            "Gridap (`Triangulation(model)`, not `Triangulation(with_ghost, model)`): the integrals on ghost cells " *
                            "would be added twice"))
    nothing
end

integrates_owned(glue::FaceToFaceGlue, ids) = all(c -> local_to_owner(ids)[c] == part_id(ids), glue.tface_to_mface)
function integrates_owned(glue::SkeletonPair, ids)
    owner, gid = local_to_owner(ids), local_to_global(ids)
    all(zip(glue.plus.tface_to_mface, glue.minus.tface_to_mface)) do (p, m)
        owner[gid[p] > gid[m] ? p : m] == part_id(ids)
    end
end

on_all_parts(flags) = getany(reduction(&, flags; init=true, destination=:all))

check_spaces(U, V) =
    get_free_dof_ids(V) isa PRange && get_free_dof_ids(U) isa PRange ||
        throw(ArgumentError("HyperFEMKernels: BlockMultiFieldStyle is not supported by the distributed operators"))

# ---------------------------------------------------------------------------------------------------------------------
# Rows: from the matrix of each part to the distributed matrix
# ---------------------------------------------------------------------------------------------------------------------

"""
The distributed matrix of an operator and how to fill it. `K`, `f`: matrix and vector of each part, where the engine
assembles its cells in the local numbering of the spaces (`f` is permuted to `rows` after it). `pattern`: structure of the local matrices of the distributed one,
with the owned rows and columns first and the ghost ones after them (the layout PETSc wants); an owned row also has the
entries that only other parts compute (`others`, their positions). `nzpos`: position in it of each nonzero of `K`. `row_dof`: local test dof of each row.
"""
struct AssembledRows{TK,TF,P,N,O,D,IR,IC}
    K::TK
    f::TF
    pattern::P
    nzpos::N
    others::O
    row_dof::D
    rows::IR
    cols::IC
end

"Built from the pattern of each part; collective, the only exchange of indices."
function AssembledRows(patterns, ::Type{T}, U, V) where {T}
    test, trial = partition(get_free_dof_ids(V)), partition(get_free_dof_ids(U))
    rows = map(ids -> own_and_ghost(ids, ghost_to_global(ids), ghost_to_owner(ids)), test)
    assembly_neighbors(rows; neighbors=ExchangeGraph(assembly_neighbors(test)...))
    I, J, owner = received_entries(patterns, test, trial, rows)
    cols = map(column_indices, patterns, trial, J, owner)
    pattern, nzpos, others = map(local_structure, patterns, test, trial, rows, cols, I, J) |> tuple_of_arrays
    K = map(P -> with_structure(P, T), patterns)
    f = PVector(map(P -> zeros(T, size(P, 1)), patterns), rows)
    AssembledRows(K, f, pattern, nzpos, others, map(own_then_ghost, test), rows, cols)
end

own_then_ghost(ids) = Int32[own_to_local(ids); ghost_to_local(ids)]
own_and_ghost(ids, ghost_global, ghost_owner) =
    OwnAndGhostIndices(OwnIndices(global_length(ids), part_id(ids), collect(Int, own_to_global(ids))),
                       GhostIndices(global_length(ids), collect(Int, ghost_global), collect(Int32, ghost_owner)))

"""
Entries (global row and column, owner of the column) that the other parts compute in the owned rows. The owner is sent
because the column may be unknown here (with skeleton integrals).
"""
function received_entries(patterns, test, trial, rows)
    I, J, owner = map(patterns, test, trial) do K, r, c
        I, J, owner = Int[], Int[], Int32[]
        for j in axes(K, 2), k in nzrange(K, j)
            i = rowvals(K)[k]
            local_to_owner(r)[i] == part_id(r) && continue
            push!(I, local_to_global(r)[i]); push!(J, local_to_global(c)[j]); push!(owner, local_to_owner(c)[j])
        end
        I, J, owner
    end |> tuple_of_arrays
    sent = map(length, I)
    values = map(n -> zeros(Bool, n), sent)                # not used: the function sends (i, j, v)
    wait(GridapDistributed.assemble_coo_with_column_owner!(I, J, values, rows, owner))      # appends what it receives
    foreach(x -> map((y, n) -> (deleteat!(y, 1:n); nothing), x, sent), (I, J, owner))
    I, J, owner
end

"Columns of a part: its owned dofs, and as ghosts the others in its pattern or among the received entries."
function column_indices(K, ids, J, owner)
    ghosts = Dict{Int,Int32}(g => o for (g, o) in zip(J, owner) if o != part_id(ids))
    for j in ghost_to_local(ids)
        isempty(nzrange(K, j)) || (ghosts[local_to_global(ids)[j]] = local_to_owner(ids)[j])
    end
    gids = sort!(collect(keys(ghosts)))
    own_and_ghost(ids, gids, [ghosts[g] for g in gids])
end

"`pattern`, `nzpos` and `others` of one part (see `AssembledRows`)."
function local_structure(K::SparseMatrixCSC, test, trial, rows, cols, I, J)
    row_of = invperm(own_then_ghost(test))                 # local test dof -> row
    to_row, to_col, from_global = global_to_local(rows), global_to_local(cols), global_to_local(trial)
    received = [Int32[] for _ in 1:local_length(cols)]
    for (i, j) in zip(I, J)
        push!(received[to_col[j]], to_row[i])
    end
    colptr = ones(Int, local_length(cols) + 1)
    rowval = sizehint!(Int[], nnz(K) + length(I))
    nzpos = zeros(Int32, nnz(K))
    rv = rowvals(K)
    column = Int[]
    @inbounds for (c, g) in enumerate(local_to_global(cols))
        j = from_global[g]                                 # 0: a dof this part does not have
        entries = j == 0 ? (1:0) : nzrange(K, j)
        start = length(rowval)
        resize!(column, length(entries))
        for (n, k) in enumerate(entries)
            column[n] = row_of[rv[k]]
        end
        if isempty(received[c]) && issorted(column)        # most columns: the entries of `K`, in their order
            for (n, k) in enumerate(entries)
                nzpos[k] = start + n
            end
        else
            unique!(sort!(append!(column, received[c])))
            for k in entries
                nzpos[k] = start + searchsortedfirst(column, row_of[rv[k]])
            end
        end
        append!(rowval, column)
        colptr[c+1] = length(rowval) + 1
    end
    computed = falses(length(rowval))
    computed[nzpos] .= true
    others = findall(!, computed)
    SparseMatrixCSC(local_length(rows), local_length(cols), colptr, rowval, zeros(Bool, length(rowval))), nzpos, others
end

"Zero matrix with the structure of `P`. The index arrays are those of `P`, not copies."
with_structure(P::SparseMatrixCSC, ::Type{T}) where {T} =
    SparseMatrixCSC(size(P)..., SparseArrays.getcolptr(P), rowvals(P), zeros(T, nnz(P)))

new_matrix(r::AssembledRows) = PSparseMatrix(map((P, f) -> with_structure(P, eltype(f)), r.pattern, partition(r.f)), r.rows, r.cols)
new_vector(r::AssembledRows) = PVector(map(zero, partition(r.f)), r.rows)

function check_structure(A::SparseMatrixCSC, P::SparseMatrixCSC)
    same(x, y) = x === y || x == y
    size(A) == size(P) && same(SparseArrays.getcolptr(A), SparseArrays.getcolptr(P)) && same(rowvals(A), rowvals(P)) ||
        error("HyperFEMKernels: the matrix does not have the sparsity pattern of the distributed operator: allocate it with the operator")
    nothing
end

"`A` = the matrices `K` of the parts, the rows of other parts sent to their owners and added there."
function add_rows!(A::PSparseMatrix, r::AssembledRows)
    map(partition(A), r.K, r.nzpos, r.others) do Ah, K, nzpos, others
        values, source = nonzeros(Ah), nonzeros(K)
        values[others] .= zero(eltype(values))
        @inbounds for k in eachindex(source, nzpos)
            values[nzpos[k]] = source[k]
        end
    end
    wait(assemble!(A))
    A
end

"The same for the vectors `f`. `b` may have other ghost rows than `new_vector` gives: only the owned ones are written."
function add_rows!(b::PVector, r::AssembledRows)
    map((f, dofs) -> (permute_to_rows!(f, dofs); nothing), partition(r.f), r.row_dof)
    wait(assemble!(r.f))
    map((x, y) -> (x .= y; nothing), own_values(b), own_values(r.f))
    b
end
permute_to_rows!(f, dofs) = issorted(dofs) || copyto!(f, f[dofs])

# ---------------------------------------------------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------------------------------------------------

"""
Compiled operator of `a(u, v) = l(v)` on distributed spaces, returned by `AffineKernelOperator(a, l, U, V)`. `ops`: the
`AffineKernelOperator` of each part, on its cells. `rows`: its distributed matrix.
"""
struct DistributedAffineKernelOperator{A,L,TU,TV,O,R}
    a::A
    l::L
    U::TU
    V::TV
    ops::O
    rows::R
end

"""
Compiled nonlinear operator on distributed spaces, returned by `KernelOperator(res, jac, U, V)`. `ops`: the
`KernelOperator` of each part, on its cells. `rows`: its distributed matrix. `x`: the last state, with its ghost values.
"""
struct DistributedKernelOperator{F,J,TU,TV,O,R,X} <: NonlinearOperator
    res::F
    jac::J
    U::TU
    V::TV
    ops::O
    rows::R
    x::X
end

const DistributedOperator = Union{DistributedAffineKernelOperator,DistributedKernelOperator}

"""
    AffineKernelOperator(a, l, U::DistributedFESpace, V::DistributedFESpace; kwargs...)

Distributed version, with the same interface: `a(u, v)` and `l(v)` (or `nothing`) are written as for Gridap's
`AffineFEOperator`, on the same measures. The keywords are those of the serial operator and go to the one of each part
(`nthreads`: threads per part). Collective, as every function on the operator.

Not supported: `a = nothing` and `BlockMultiFieldStyle`.
"""
function HyperFEMKernels.AffineKernelOperator(a, l, U::DistributedFESpace, V::DistributedFESpace; kwargs...)
    check_affine(a, l, U, V)
    ops = map(parts_of(V), local_views(U), local_views(V)) do part, Uh, Vh
        AffineKernelOperator(bilinear_form(a, U, V, part), linear_form(l, V, part), Uh, Vh; kwargs...)
    end
    DistributedAffineKernelOperator(a, l, U, V, ops, assembled_rows(ops, U, V))
end

"""
    KernelOperator(res, jac, U::DistributedFESpace, V::DistributedFESpace; kwargs...)

Distributed version, with the same interface: a `NonlinearOperator` of Gridap, with `res(u, v)` and `jac(u, du, v)` written
as for `FEOperator`. The ghost values of the state `x` are updated at every assembly. Keywords as the serial operator.

Not supported: `jacobian = :matrixfree` and `BlockMultiFieldStyle`.
"""
function HyperFEMKernels.KernelOperator(res, jac, U::DistributedFESpace, V::DistributedFESpace; jacobian::Symbol=:assembled, kwargs...)
    jacobian === :assembled ||
        throw(ArgumentError("HyperFEMKernels: the distributed KernelOperator only has jacobian = :assembled (got :$jacobian)"))
    check_nonlinear(res, jac, U, V)
    ops = map(parts_of(V), local_views(U), local_views(V)) do part, Uh, Vh
        KernelOperator(residual_form(res, U, V, part), jacobian_form(jac, U, V, part), Uh, Vh; kwargs...)
    end
    x = PVector(map(zero_initial_guess, ops), partition(get_free_dof_ids(U)))
    DistributedKernelOperator(res, jac, U, V, ops, assembled_rows(ops, U, V), x)
end

assembled_rows(ops, U, V) = AssembledRows(map(sparsity_pattern, ops), scalar_type(getany(ops)), U, V)
scalar_type(op::KernelOperator) = value_type(op)
scalar_type(op::AffineKernelOperator) = value_type(op.op)

function check_affine(a, l, U, V)
    a === nothing &&
        throw(ArgumentError("HyperFEMKernels: a distributed AffineKernelOperator needs a bilinear form (a = nothing is not supported)"))
    check_spaces(U, V)
    check_arity(a, l)
    v = get_fe_basis(V)
    check_triangulations(V, a(get_trial_fe_basis(U), v), (l === nothing ? () : (l(v),))...)
end

function check_nonlinear(res, jac, U, V)
    check_spaces(U, V)
    u, v = zero(U), get_fe_basis(V)
    check_triangulations(V, res(u, v), jac(u, get_trial_fe_basis(U), v))
end

# The interface of the serial operators

Algebra.allocate_matrix_and_vector(op::DistributedAffineKernelOperator) = (new_matrix(op.rows), new_vector(op.rows))

function FESpaces.assemble_matrix_and_vector!(A::PSparseMatrix, b::PVector, op::DistributedAffineKernelOperator)
    map(check_structure, partition(A), op.rows.pattern)
    map((K, f, o) -> (assemble_matrix_and_vector!(K, f, o); nothing), op.rows.K, partition(op.rows.f), op.ops)
    add_rows!(A, op.rows), add_rows!(b, op.rows)
end

function FESpaces.assemble_matrix!(A::PSparseMatrix, op::DistributedAffineKernelOperator)
    map(check_structure, partition(A), op.rows.pattern)
    map((K, o) -> (assemble_matrix!(K, o); nothing), op.rows.K, op.ops)
    add_rows!(A, op.rows)
end

function FESpaces.assemble_vector!(b::PVector, op::DistributedAffineKernelOperator)
    map((f, o) -> (assemble_vector!(f, o); nothing), partition(op.rows.f), op.ops)
    add_rows!(b, op.rows)
end

Algebra.allocate_residual(op::DistributedKernelOperator, x::AbstractVector) = new_vector(op.rows)
Algebra.allocate_jacobian(op::DistributedKernelOperator, x::AbstractVector) = new_matrix(op.rows)
Algebra.zero_initial_guess(op::DistributedKernelOperator) = PVector(map(zero, partition(op.x)), partition(axes(op.x, 1)))

function Algebra.residual!(b::PVector, op::DistributedKernelOperator, x::PVector)
    set_state!(op, x)
    residual_at_state!(b, op)
end
function Algebra.jacobian!(A::PSparseMatrix, op::DistributedKernelOperator, x::PVector)
    set_state!(op, x)
    jacobian_at_state!(A, op)
end
function Algebra.residual_and_jacobian!(b::PVector, A::PSparseMatrix, op::DistributedKernelOperator, x::PVector)
    set_state!(op, x)
    residual_at_state!(b, op), jacobian_at_state!(A, op)
end

"Copy `x` (whatever its ghost values are) and bring the values of the ghost dofs from their owners."
function set_state!(op::DistributedKernelOperator, x::PVector)
    map((y, z) -> (y .= z; nothing), own_values(op.x), own_values(x))
    wait(consistent!(op.x))
end
function residual_at_state!(b, op)
    map((f, o, x) -> (residual!(f, o, x); nothing), partition(op.rows.f), op.ops, partition(op.x))
    add_rows!(b, op.rows)
end
function jacobian_at_state!(A, op)
    map(check_structure, partition(A), op.rows.pattern)
    map((K, o, x) -> (jacobian!(K, o, x); nothing), op.rows.K, op.ops, partition(op.x))
    add_rows!(A, op.rows)
end

"New forms: the fast path of every part when they have the structure of the previous ones (see the serial `update`)."
function HyperFEMKernels.update(op::DistributedAffineKernelOperator, a, l)
    check_affine(a, l, op.U, op.V)
    ops = map((part, o) -> update(o, bilinear_form(a, op.U, op.V, part), linear_form(l, op.V, part)), parts_of(op.V), op.ops)
    DistributedAffineKernelOperator(a, l, op.U, op.V, ops, updated_rows(ops, op))
end

"A new load; the bilinear form is not read again."
function HyperFEMKernels.update(op::DistributedAffineKernelOperator, l)
    check_affine(op.a, l, op.U, op.V)
    ops = map((part, o) -> update(o, linear_form(l, op.V, part)), parts_of(op.V), op.ops)
    DistributedAffineKernelOperator(op.a, l, op.U, op.V, ops, op.rows)
end

function HyperFEMKernels.update(op::DistributedKernelOperator, res, jac)
    check_nonlinear(res, jac, op.U, op.V)
    ops = map((part, o) -> update(o, residual_form(res, op.U, op.V, part), jacobian_form(jac, op.U, op.V, part)), parts_of(op.V), op.ops)
    DistributedKernelOperator(res, jac, op.U, op.V, ops, updated_rows(ops, op), op.x)
end

"The rows of `op` if no part changed its pattern. All the parts take the same decision: building them is collective."
updated_rows(ops, op) = on_all_parts(map(same_pattern, ops, op.ops)) ? op.rows : assembled_rows(ops, op.U, op.V)

HyperFEMKernels.forms(op::DistributedAffineKernelOperator) = (op.a, op.l)
HyperFEMKernels.forms(op::DistributedKernelOperator) = (op.res, op.jac)
"One summary per part, of its cells."
HyperFEMKernels.work_summary(op::DistributedOperator) = map(work_summary, op.ops)
"Whether a matrix allocated for `previous` can be reused."
HyperFEMKernels.same_pattern(op::DistributedOperator, previous) = previous isa DistributedOperator && op.rows === previous.rows

Base.show(io::IO, op::DistributedOperator) =
    print(io, "Distributed ", op isa DistributedKernelOperator ? "KernelOperator(" : "AffineKernelOperator(", length(op.ops), " parts, ",
          length(get_free_dof_ids(op.V)), " dofs)")

end # module
