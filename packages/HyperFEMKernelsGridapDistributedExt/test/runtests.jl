# Distributed AffineKernelOperator against Gridap's AffineFEOperator, in one process (PartitionedArrays debug mode)
using Test
using HyperFEMKernels, HyperFEMKernelsGridapDistributedExt
using HyperFEMKernels: update, same_pattern, work_summary
using Gridap, Gridap.FESpaces, Gridap.Geometry, Gridap.MultiField, GridapDistributed, PartitionedArrays
using GridapDistributed: with_ghost, no_ghost, local_views
using LinearAlgebra: norm
using SparseArrays: nnz

const TOL = 1e-12
global_matrix(A) = PartitionedArrays.getany(partition(PartitionedArrays.to_trivial_partition(A)))
function global_vector(b)
    g = zeros(length(b))
    map((v, ids) -> (g[own_to_global(ids)] = v[own_to_local(ids)]; nothing), partition(b), partition(axes(b, 1)))
    g
end
"A matrix with one more column: not the pattern of the operator."
similar_wrong(M) = [M M[:, 1:1]]
reldiff(x, y) = norm(x - y) / norm(y)

"The assembled matrix (and its pattern) and vector are those of Gridap."
function same_as_gridap(A, b, opg)
    K, f = global_matrix(get_matrix(opg)), global_vector(get_vector(opg))
    Kk = global_matrix(A)
    reldiff(Kk, K) < TOL && reldiff(global_vector(b), f) < TOL && nnz(Kk) == nnz(K)
end
function assembled(op)
    A, b = allocate_matrix_and_vector(op)
    assemble_matrix_and_vector!(A, b, op)
end

warp(x) = VectorValue(x[1], x[2] + 0.05x[1] * x[2] * x[3], x[3] + 0.03x[1] * x[2])
# UnstructuredDiscreteModel: the faces of a CartesianDiscreteModel with a `map` are not those of its cells (see the guide)
mesh(ranks, parts, cells, map) =
    UnstructuredDiscreteModel(CartesianDiscreteModel(ranks, parts, (0, 2, 0, 1, 0, 1), cells; map))
triangulations(portion, model) = Triangulation(portion, model), BoundaryTriangulation(portion, model; tags="tag_26")

const t0 = VectorValue(0.0, 0.0, -1.0)
elasticity(λ, t, deg) = (Ω, Γ) -> begin
    dΩ, dΓ = Measure(Ω, deg), Measure(Γ, deg)
    σ(ε) = λ * tr(ε) * one(ε) + 2.0 * ε
    (u, v) -> ∫(ε(v) ⊙ (σ ∘ ε(u))) * dΩ, v -> ∫(v ⋅ t) * dΓ
end
function elasticity_spaces(model, order)
    V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, order); dirichlet_tags=["tag_25"])
    TrialFESpace(V, VectorValue(0.1, 0.0, -0.2)), V
end
debug(f, parts) = with_debug(distribute -> f(distribute(LinearIndices((prod(parts),)))))

@testset "distributed AffineKernelOperator" begin

@testset "elasticity, parts $parts, order $order, $name" for (parts, cells) in (((1, 1, 1), (4, 2, 2)), ((2, 2, 1), (4, 4, 2)), ((3, 1, 1), (6, 2, 2))),
    order in (1, 2), (name, map) in (("uniform", identity), ("distorted", warp))

    debug(parts) do ranks
        model = mesh(ranks, parts, cells, map)
        U, V = elasticity_spaces(model, order)
        form = elasticity(2.0, t0, 2order)
        op = AffineKernelOperator(form(triangulations(with_ghost, model)...)..., U, V)
        A, b = assembled(op)
        @test same_as_gridap(A, b, AffineFEOperator(form(triangulations(no_ghost, model)...)..., U, V))
        # the integrals without cells in a part are skipped, not left to Gridap
        @test all(PartitionedArrays.getany(gather(Base.map(s -> isempty(s.fallback), work_summary(op)))))
    end
end

@testset "assembling again, updates and Dirichlet values" begin
    debug((2, 2, 1)) do ranks
        model = mesh(ranks, (2, 2, 1), (4, 4, 2), warp)
        U, V = elasticity_spaces(model, 1)
        ghost, owned = triangulations(with_ghost, model), triangulations(no_ghost, model)
        gridap(form) = AffineFEOperator(form(owned...)..., U, V)
        form1, form2 = elasticity(2.0, t0, 2), elasticity(5.0, 3.0 * t0, 2)
        op = AffineKernelOperator(form1(ghost...)..., U, V)
        A, b = assembled(op)
        ref = global_matrix(A)
        assemble_matrix_and_vector!(A, b, op)
        @test global_matrix(A) == ref
        assemble_matrix!(A, op)
        @test global_matrix(A) == ref
        assemble_vector!(b, op)
        @test reldiff(global_vector(b), global_vector(assemble_vector(form1(owned...)[2], V))) < TOL

        op2 = update(op, form2(ghost...)...)                       # other coefficient and load, same matrix
        @test same_pattern(op2, op)
        assemble_matrix_and_vector!(A, b, op2)
        @test same_as_gridap(A, b, gridap(form2))

        op3 = update(op, form2(ghost...)[2])                       # only the load
        assemble_matrix_and_vector!(A, b, op3)
        opg = AffineFEOperator(form1(owned...)[1], form2(owned...)[2], U, V)
        @test same_as_gridap(A, b, opg)

        map(Uh -> (TrialFESpace!(Uh, VectorValue(0.0, 0.3, 0.1)); nothing), local_views(U))   # Dirichlet values in place
        assemble_matrix_and_vector!(A, b, op3)
        @test same_as_gridap(A, b, AffineFEOperator(form1(owned...)[1], form2(owned...)[2], U, V))
        @test_throws ErrorException assemble_matrix!(PSparseMatrix(map(similar_wrong, partition(A)), partition(axes(A, 1)), partition(axes(A, 2))), op)
    end
end

@testset "two fields" begin
    debug((2, 2, 1)) do ranks
        model = CartesianDiscreteModel(ranks, (2, 2, 1), (0, 1, 0, 1, 0, 1), (4, 4, 2))
        Vu = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, 2); dirichlet_tags=["tag_25"])
        Vp = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1))
        V = MultiFieldFESpace([Vu, Vp])
        U = MultiFieldFESpace([TrialFESpace(Vu, VectorValue(0.1, 0.0, 0.0)), TrialFESpace(Vp)])
        form(Ω) = (dΩ = Measure(Ω, 4);
        (((u, p), (v, q)) -> ∫(ε(v) ⊙ ε(u) + p * (∇ ⋅ v) + q * (∇ ⋅ u) + p * q) * dΩ, ((v, q),) -> ∫(v ⋅ t0 + q) * dΩ))
        op = AffineKernelOperator(form(Triangulation(with_ghost, model))..., U, V)
        A, b = assembled(op)
        @test same_as_gridap(A, b, AffineFEOperator(form(Triangulation(model))..., U, V))
    end
end

@testset "a part of the form assembled by Gridap" begin
    debug((2, 2, 1)) do ranks
        model = CartesianDiscreteModel(ranks, (2, 2, 1), (0, 1, 0, 1, 0, 1), (4, 4, 2))
        V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); dirichlet_tags=["tag_25"])
        U = TrialFESpace(V, 0.3)
        w = interpolate(x -> 1.0 + x[1], V)
        form(Ω) = (dΩ = Measure(Ω, 4); ((u, v) -> ∫(∇(v) ⋅ ∇(u * w)) * dΩ, v -> ∫(1.0 * v) * dΩ))
        op = AffineKernelOperator(form(Triangulation(with_ghost, model))..., U, V)
        @test any(PartitionedArrays.getany(gather(map(s -> !isempty(s.fallback), work_summary(op)))))
        A, b = assembled(op)
        @test same_as_gridap(A, b, AffineFEOperator(form(Triangulation(model))..., U, V))
    end
end

@testset "errors" begin
    debug((2, 2, 1)) do ranks
        model = mesh(ranks, (2, 2, 1), (4, 4, 2), identity)
        U, V = elasticity_spaces(model, 1)
        form = elasticity(2.0, t0, 2)
        (Ω, Γ), (Ωo, Γo) = triangulations(with_ghost, model), triangulations(no_ghost, model)
        a, l = form(Ω, Γ)
        @test_throws "with_ghost" AffineKernelOperator(form(Ωo, Γ)..., U, V)      # no ghost cells
        @test_throws "with_ghost" AffineKernelOperator(form(Ω, Γo)..., U, V)      # no ghost facets
        dΛ = Measure(SkeletonTriangulation(with_ghost, model), 2)
        @test_throws "Skeleton" AffineKernelOperator((u, v) -> a(u, v) + ∫(jump(u) ⋅ jump(v)) * dΛ, l, U, V)
        @test_throws ArgumentError AffineKernelOperator(nothing, l, U, V)
        @test_throws ArgumentError AffineKernelOperator(l, a, U, V)               # swapped forms
        op = AffineKernelOperator(a, nothing, U, V)                               # no load: b is the lift
        _, b = assembled(op)
        _, b2 = assembled(AffineKernelOperator(a, v -> 0.0 * l(v), U, V))
        @test reldiff(global_vector(b), global_vector(b2)) < TOL
    end
end

end
