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
using Gridap.Algebra: symbolic_setup, numerical_setup, solve!
using GridapDistributed
using PartitionedArrays
using GridapPETSc
using GridapPETSc: PETSC, @check_error_code
using MPI
using Dates: now
using LinearAlgebra: dot, norm

export main, main_mpi, warmup_mpi, main_debug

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
  # aggressive_coarsening 0: no elevar al cuadrado el grafo en el primer nivel de GAMG;
  # con elementos Q2 3D ese grafo es enorme (más del doble de memoria en el setup)
  petsc_options = "-ksp_type cg -pc_type gamg -pc_gamg_aggressive_coarsening 0 " *
                  "-ksp_rtol 1.0e-10 -ksp_converged_reason",
  nullspace = false,               # pasar los 6 modos de sólido rígido a GAMG
  output = joinpath(@__DIR__, "..", "results"),
  csv = nothing,                   # ruta de un CSV al que añadir una fila de tiempos
)

# Etiquetas de CartesianDiscreteModel en 3D (vértices, aristas, cara)
const TAGS_XMIN = [1, 3, 5, 7, 13, 15, 17, 19, 25]
const TAGS_XMAX = [2, 4, 6, 8, 14, 16, 18, 20, 26]

const CSV_HEADER = "timestamp,nprocs,px,py,pz,nx,ny,nz,order,ndofs,solver,nullspace," *
                   "t_model,t_fe_spaces,t_assembly,t_solver_setup,t_solve,t_postprocess,t_total," *
                   "iterations,delta_fem"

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

  # --- Formulación débil y ensamblaje -----------------------------------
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

  # --- Resolución (setup del solver y solve por separado) ---------------
  uh, iterations = solve_problem(op, U, p, t)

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

  mkpath(p.output)
  writevtk(Ω, joinpath(p.output, "beam"),
    cellfields=["u" => uh, "epsi" => ε(uh), "sigma" => σ ∘ ε(uh)])
  toc!(t, "postprocess")

  # --- Informe ----------------------------------------------------------
  ndofs = num_free_dofs(U)
  stats = statistics(t)                      # tiempos por sección: (min, max, avg) entre ranks
  tmax(name) = haskey(stats, name) ? stats[name].max : 0.0
  sections = ["model", "fe_spaces", "assembly", "solver_setup", "solve", "postprocess"]
  times = map(tmax, sections)
  t_total = sum(times)

  print_affinity(ranks)
  map_main(ranks) do _
    println("─"^60)
    println("Procesos MPI        : ", length(ranks), "  partición ", parts)
    println("Elementos           : ", p.cells, "  (orden ", p.order, ")")
    println("Grados de libertad  : ", ndofs)
    println("Solver              : ", p.solver, p.nullspace ? " + near-null space" : "")
    println("Iteraciones         : ", iterations)
    println("Flecha punta (FEM)  : ", δ_fem)
    println("Flecha Timoshenko   : ", δ_tim, "   (E-B: ", δ_eb, ")")
    println("Error relativo      : ", abs(δ_fem - δ_tim) / δ_tim)
    println("Tiempo total (max)  : ", round(t_total; digits=3), " s")
    println("─"^60)
    if p.csv !== nothing
      write_csv_row(p, length(ranks), parts, ndofs, times, t_total, iterations, δ_fem)
    end
  end
  display(t)
  return (; uh, δ_fem, δ_tim, ndofs, iterations, t_total)
end

function write_csv_row(p, nprocs, parts, ndofs, times, t_total, iterations, δ_fem)
  mkpath(dirname(abspath(p.csv)))
  new = !isfile(p.csv)
  open(p.csv, "a") do io
    new && println(io, CSV_HEADER)
    fields = Any[now(), nprocs, parts..., p.cells..., p.order, ndofs, p.solver,
                 p.nullspace, times..., t_total, iterations, δ_fem]
    println(io, join(string.(fields), ","))
  end
end

# ---------------------------------------------------------------------------
# Resolución del sistema lineal
# ---------------------------------------------------------------------------
function solve_problem(op, U, p, t)
  A = get_matrix(op)
  b = get_vector(op)
  if p.solver === :petsc
    # PETSc se inicializa una sola vez por proceso (no admite reinicializarse) y
    # se finaliza automáticamente al salir de Julia.
    GridapPETSc.Initialized() || GridapPETSc.Init(args=split(p.petsc_options))

    # setup: conversión de la matriz a PETSc + construcción de la jerarquía GAMG
    tic!(t; barrier=true)
    nullspace_vecs = p.nullspace ? rigid_body_modes(U, A) : nothing
    ls = PETScLinearSolver(ksp -> ksp_setup(ksp, nullspace_vecs))
    ns = numerical_setup(symbolic_setup(ls, A), A)
    toc!(t, "solver_setup")

    # solve: iteraciones de CG
    tic!(t; barrier=true)
    x = pzeros(partition(axes(A, 2)))
    solve!(x, ns, b)
    toc!(t, "solve")

    its = Ref{PETSC.PetscInt}()
    @check_error_code PETSC.KSPGetIterationNumber(ns.ksp[], its)
    uh = FEFunction(U, x)
    GridapPETSc.Finalize(ns)               # libera el KSP y la matriz PETSc
    return uh, Int(its[])
  elseif p.solver === :julia
    tic!(t; barrier=true)
    uh = solve(op)
    toc!(t, "solve")
    return uh, 0
  else
    error("solver desconocido: $(p.solver)")
  end
end

"""
Callback que GridapPETSc ejecuta tras `KSPSetOperators` y antes de `KSPSetUp`.
Si se dan vectores, se registran como near-null space de la matriz: GAMG los
usa para construir los espacios gruesos.
"""
function ksp_setup(ksp, nullspace_vecs)
  if nullspace_vecs !== nothing
    Amat = Ref{PETSC.Mat}()
    Pmat = Ref{PETSC.Mat}()
    @check_error_code PETSC.KSPGetOperators(ksp[], Amat, Pmat)
    vecs = [v.vec[] for v in nullspace_vecs]
    comm = nullspace_vecs[1].comm
    nsp = Ref{PETSC.MatNullSpace}()
    @check_error_code PETSC.MatNullSpaceCreate(comm, PETSC.PETSC_FALSE, length(vecs), vecs, nsp)
    @check_error_code PETSC.MatSetNearNullSpace(Pmat[], nsp[])
    @check_error_code PETSC.MatNullSpaceDestroy(nsp)  # la matriz guarda su propia referencia
  end
  @check_error_code PETSC.KSPSetFromOptions(ksp[])
end

"""
    rigid_body_modes(U, A)

Los 6 modos de sólido rígido en 3D (3 traslaciones + 3 rotaciones),
interpolados en el espacio FE, restringidos a los DOFs libres y
ortonormalizados (PETSc exige una base ortonormal).
"""
function rigid_body_modes(U, A)
  xc = VectorValue(5.0, 0.5, 0.5)  # centrar las rotaciones mejora el condicionamiento
  funs = [
    x -> VectorValue(1.0, 0.0, 0.0),
    x -> VectorValue(0.0, 1.0, 0.0),
    x -> VectorValue(0.0, 0.0, 1.0),
    x -> (y = x - xc; VectorValue(-y[2], y[1], 0.0)),   # rotación alrededor de z
    x -> (y = x - xc; VectorValue(-y[3], 0.0, y[1])),   # rotación alrededor de y
    x -> (y = x - xc; VectorValue(0.0, -y[3], y[2])),   # rotación alrededor de x
  ]
  cols = partition(axes(A, 2))
  modes = map(funs) do f
    v = pzeros(cols)
    copy!(v, get_free_dof_values(interpolate(f, U)))
    v
  end
  # Gram–Schmidt modificado con productos escalares distribuidos
  for i in eachindex(modes)
    for j in 1:i-1
      modes[i] .-= dot(modes[j], modes[i]) .* modes[j]
    end
    modes[i] ./= norm(modes[i])
  end
  return [convert(PETScVector, m) for m in modes]
end

# ---------------------------------------------------------------------------
# Puntos de entrada
# ---------------------------------------------------------------------------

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
    warmup_mpi(; parts=nothing, kwargs...)

Igual que `main_mpi`, pero con una malla diminuta (2 elementos por subdominio y
dirección) y sin CSV: compila (JIT) todo el código para que la compilación de
Julia quede fuera de las medidas de la ejecución siguiente.
"""
function warmup_mpi(; parts=nothing, kwargs...)
  with_mpi() do distribute
    nprocs = MPI.Comm_size(MPI.COMM_WORLD)
    parts_ = parts === nothing ? (nprocs, 1, 1) : Tuple(parts)
    ranks = distribute(LinearIndices((nprocs,)))
    map_main(_ -> println("=== Calentamiento (compilación JIT): resultados no válidos ==="), ranks)
    main(ranks, parts_; kwargs..., cells=2 .* parts_, csv=nothing)
    map_main(_ -> println("=== Fin del calentamiento ===\n"), ranks)
  end
end

"""
Cada rank imprime en qué núcleos puede ejecutarse (Linux). Sirve para comprobar
que `-bind-to core` fija cada proceso a un núcleo distinto.
"""
function print_affinity(ranks)
  map(ranks) do r
    line = try
      only(filter(startswith("Cpus_allowed_list"), readlines("/proc/self/status")))
    catch
      "Cpus_allowed_list: ?"
    end
    print("Afinidad CPU -> rank $(r-1): núcleos $(strip(split(line, ':')[2]))\n")  # una sola escritura: no se mezclan líneas
  end
  return nothing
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
