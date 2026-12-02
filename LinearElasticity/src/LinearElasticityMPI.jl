"""
Elasticidad lineal distribuida con Gridap + GridapDistributed (+ GridapPETSc).

Problema: viga en voladizo 3D (L × B × H) empotrada en x = 0 y con una
tracción uniforme vertical en la cara x = L. Se compara la flecha media en
la punta con la solución de Timoshenko como validación.

Sigue los tutoriales de Gridap:
  - Tutorial 3  (Linear elasticity)
  - Tutorial 16/17 (Distributed computing with Gridap / GridapPETSc)
"""
module LinearElasticityMPI

using Gridap
using GridapDistributed
using PartitionedArrays
using GridapPETSc
using MPI

export main, main_mpi, main_debug

# ---------------------------------------------------------------------------
# Parámetros por defecto (unidades: mm, N, MPa)
# ---------------------------------------------------------------------------
const DEFAULTS = (
  L = 10.0, B = 1.0, H = 1.0,      # geometría de la viga
  cells = (40, 4, 4),              # número de elementos (nx, ny, nz)
  order = 1,                       # orden de interpolación de los elementos
  E = 210.0e3, ν = 0.3,            # acero
  q = 1.0,                         # tracción en la punta [MPa], dirección -z
  solver = :petsc,                 # :petsc (CG + GAMG) o :julia (directo, gather en rank 0)
  petsc_options = "-ksp_type cg -pc_type gamg -ksp_rtol 1.0e-10 -ksp_converged_reason",
  output = joinpath(@__DIR__, "..", "results"),
  write_vtk = true,
)

# Etiquetas de CartesianDiscreteModel en 3D (vértices, aristas, cara)
const TAGS_XMIN = [1, 3, 5, 7, 13, 15, 17, 19, 25]
const TAGS_XMAX = [2, 4, 6, 8, 14, 16, 18, 20, 26]

"""
    main(ranks, parts; kwargs...)

Resuelve el problema sobre los procesos `ranks`, con la malla repartida en
`parts = (px, py, pz)` subdominios (`prod(parts) == length(ranks)`).
"""
function main(ranks, parts; kwargs...)
  p = merge(DEFAULTS, NamedTuple(kwargs))
  t = PTimer(ranks)

  # --- Modelo discreto distribuido --------------------------------------
  tic!(t; barrier=true)
  domain = (0.0, p.L, 0.0, p.B, 0.0, p.H)
  model = CartesianDiscreteModel(ranks, parts, domain, p.cells)
  labels = get_face_labeling(model)
  add_tag_from_tags!(labels, "clamped", TAGS_XMIN)
  add_tag_from_tags!(labels, "tip", TAGS_XMAX)
  toc!(t, "model")

  # --- Espacios FE ------------------------------------------------------
  tic!(t; barrier=true)
  reffe = ReferenceFE(lagrangian, VectorValue{3,Float64}, p.order)
  V = TestFESpace(model, reffe; conformity=:H1, dirichlet_tags=["clamped"])
  U = TrialFESpace(V, VectorValue(0.0, 0.0, 0.0))
  toc!(t, "fe_spaces")

  # --- Formulación débil ------------------------------------------------
  tic!(t; barrier=true)
  λ = p.E * p.ν / ((1 + p.ν) * (1 - 2p.ν))
  μ = p.E / (2 * (1 + p.ν))
  σ(ε) = λ * tr(ε) * one(ε) + 2 * μ * ε

  degree = 2 * p.order
  Ω = Triangulation(model)
  dΩ = Measure(Ω, degree)
  Γtip = BoundaryTriangulation(model; tags="tip")
  dΓtip = Measure(Γtip, degree)

  traction = VectorValue(0.0, 0.0, -p.q)
  a(u, v) = ∫(ε(v) ⊙ (σ ∘ ε(u))) * dΩ
  l(v) = ∫(v ⋅ traction) * dΓtip
  op = AffineFEOperator(a, l, U, V)
  toc!(t, "assembly")

  # --- Resolución -------------------------------------------------------
  tic!(t; barrier=true)
  uh = solve_problem(op, U, p)
  toc!(t, "solve")

  # --- Post-proceso -----------------------------------------------------
  tic!(t; barrier=true)
  ez = VectorValue(0.0, 0.0, 1.0)
  area_tip = sum(∫(1.0) * dΓtip)
  δ_fem = -sum(∫(uh ⋅ ez) * dΓtip) / area_tip

  A = p.B * p.H
  I = p.B * p.H^3 / 12
  P = p.q * A
  δ_eb = P * p.L^3 / (3 * p.E * I)          # Euler–Bernoulli
  δ_tim = δ_eb + P * p.L / ((5 / 6) * μ * A) # + corrección por cortante

  if p.write_vtk
    mkpath(p.output)
    writevtk(Ω, joinpath(p.output, "beam"),
      cellfields=["u" => uh, "epsi" => ε(uh), "sigma" => σ ∘ ε(uh)])
  end
  toc!(t, "postprocess")

  ndofs = num_free_dofs(U)
  map_main(ranks) do _
    println("─"^60)
    println("Procesos MPI        : ", length(ranks), "  partición ", parts)
    println("Elementos           : ", p.cells, "  (orden ", p.order, ")")
    println("Grados de libertad  : ", ndofs)
    println("Solver              : ", p.solver)
    println("Flecha punta (FEM)  : ", δ_fem)
    println("Flecha Timoshenko   : ", δ_tim, "   (E-B: ", δ_eb, ")")
    println("Error relativo      : ", abs(δ_fem - δ_tim) / δ_tim)
    println("─"^60)
  end
  display(t)
  return (; uh, δ_fem, δ_tim, ndofs)
end

function solve_problem(op, U, p)
  if p.solver === :petsc
    # GridapPETSc.with inicializa/finaliza PETSc. Los objetos PETSc se liberan
    # con GridapPETSc.gridap_petsc_gc() al salir.
    uh = nothing
    GridapPETSc.with(args=split(p.petsc_options)) do
      ls = PETScLinearSolver()
      uh = solve(LinearFESolver(ls), op)
      # Copiamos la solución a vectores Julia antes de cerrar PETSc
      uh = FEFunction(U, copy(get_free_dof_values(uh)))
    end
    return uh
  elseif p.solver === :julia
    return solve(op)
  else
    error("solver desconocido: $(p.solver)")
  end
end

"""
    main_mpi(; parts=nothing, kwargs...)

Punto de entrada para ejecutar con `mpiexec`. Si no se da `parts`, la malla
se reparte en la dirección x: `(nprocs, 1, 1)`.
"""
function main_mpi(; parts=nothing, kwargs...)
  with_mpi() do distribute
    nprocs = MPI.Comm_size(MPI.COMM_WORLD)
    parts_ = parts === nothing ? (nprocs, 1, 1) : Tuple(parts)
    @assert prod(parts_) == nprocs "prod(parts)=$(prod(parts_)) ≠ nprocs=$nprocs"
    ranks = distribute(LinearIndices((nprocs,)))
    main(ranks, parts_; kwargs...)
  end
end

"""
    main_debug(parts=(2,1,1); kwargs...)

Ejecuta en un solo proceso emulando `prod(parts)` subdominios (modo depuración
de PartitionedArrays). Útil para desarrollar sin `mpiexec`. Usa el solver Julia.
"""
function main_debug(parts=(2, 1, 1); kwargs...)
  with_debug() do distribute
    ranks = distribute(LinearIndices((prod(parts),)))
    main(ranks, parts; solver=:julia, kwargs...)
  end
end

end # module
