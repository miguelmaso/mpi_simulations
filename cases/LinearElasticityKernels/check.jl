# Comprueba la matriz y el vector frente a los de Gridap, en un solo proceso que emula varios subdominios:
#   julia --project=. check.jl
include(joinpath(@__DIR__, "src", "LinearElasticityKernels.jl"))
using .LinearElasticityKernels: assemble_with_kernels, use_general_cells
using Gridap, Gridap.Geometry, GridapDistributed, PartitionedArrays
using LinearAlgebra: norm
using SparseArrays: nnz

"Matriz global en un solo proceso, para comparar entradas aunque los fantasmas tengan otro orden."
global_matrix(A) = PartitionedArrays.getany(partition(PartitionedArrays.to_trivial_partition(A)))
function global_vector(b)
  g = zeros(length(b))
  map((v, ids) -> g[own_to_global(ids)] = v[own_to_local(ids)], partition(b), partition(axes(b, 1)))
  g
end

function compare(parts, cells, order; general)
  with_debug() do distribute
    ranks = distribute(LinearIndices((prod(parts),)))
    # malla distorsionada: las celdas no son iguales ni afines
    warp(x) = general ? VectorValue(x[1], x[2] + 0.05x[1] * x[2] * x[3], x[3] + 0.03x[1] * x[2]) : x
    # UnstructuredDiscreteModel: con CartesianDiscreteModel(...; map), Gridap 0.20.12 mide mal las caras
    # del contorno (aquí, 1.0235 en lugar de 1.047)
    model = UnstructuredDiscreteModel(CartesianDiscreteModel(ranks, parts, (0, 2, 0, 1, 0, 1), cells; map=warp))
    V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, order); dirichlet_tags=["tag_25"])
    U = TrialFESpace(V, VectorValue(0.1, 0.0, -0.2))         # no homogénea: comprueba también el vector
    σ(ε) = 2.0 * tr(ε) * one(ε) + 2.0 * ε
    t = VectorValue(0.0, 0.0, -1.0)

    a0(dΩ) = (u, v) -> ∫(ε(v) ⊙ (σ ∘ ε(u))) * dΩ
    l0(dΓ) = v -> ∫(v ⋅ t) * dΓ
    op = AffineFEOperator(a0(Measure(Triangulation(model), 2order)),
                          l0(Measure(BoundaryTriangulation(model; tags="tag_26"), 2order)), U, V)
    forms = map(local_views(Triangulation(GridapDistributed.with_ghost, model)),
                local_views(BoundaryTriangulation(GridapDistributed.with_ghost, model; tags="tag_26"))) do Ω, Γ
      a0(Measure(Ω, 2order)), (num_cells(Γ) == 0 ? nothing : l0(Measure(Γ, 2order)))
    end
    use_general_cells(general)
    A, b, = assemble_with_kernels(forms, U, V)

    K, f = global_matrix(get_matrix(op)), global_vector(get_vector(op))
    K2, f2 = global_matrix(A), global_vector(b)
    eA, eb = norm(K2 - K) / norm(K), norm(f2 - f) / norm(f)
    ok = eA < 1e-12 && eb < 1e-12 && nnz(K2) == nnz(K)
    println(ok ? "ok   " : "FALLO", "  partes $parts  celdas $cells  orden $order  ",
            general ? "distorsionada" : "uniforme", ":  matriz $eA, vector $eb, nnz $(nnz(K2)) / $(nnz(K))")
    ok
  end
end

results = [compare(parts, cells, order; general)
           for (parts, cells) in (((1, 1, 1), (4, 2, 2)), ((2, 2, 1), (4, 4, 2)), ((3, 1, 1), (6, 2, 2)))
           for order in (1, 2) for general in (false, true)]
all(results) || exit(1)
