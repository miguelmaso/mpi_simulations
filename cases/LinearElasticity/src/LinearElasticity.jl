"""
Elasticidad lineal distribuida con Gridap, GridapDistributed y GridapPETSc. El operador se ensambla con Gridap
(`AffineFEOperator`) o con los kernels compilados de HyperFEMKernels (`AffineKernelOperator`); el resto es común.

Problema: viga en voladizo 3D (L × B × H) empotrada en x = 0 y con una
tracción uniforme vertical en la cara x = L. Se compara la flecha media en
la punta con la solución de Timoshenko como validación.
"""
module LinearElasticity

using Gridap
using Gridap.Algebra: symbolic_setup, numerical_setup, solve!
using GridapDistributed
using PartitionedArrays
using GridapPETSc
using GridapPETSc: PETSC, @check_error_code
using HyperFEMKernels
using HyperFEMKernelsGridapDistributedExt   # AffineKernelOperator con espacios distribuidos
using MPI
using Dates: now
using PrecompileTools: @compile_workload
using HyperFEMDistributed     # registro de ejecuciones, near-null space, diagnóstico de PETSc

export main, main_mpi, warmup_mpi


# ---------------------------------------------------------------------------
# Parámetros por defecto (unidades: mm, N, MPa)
# ---------------------------------------------------------------------------
const DEFAULTS = (
  L = 10.0, B = 1.0, H = 1.0,      # geometría de la viga
  cells = (40, 4, 4),              # número de elementos (nx, ny, nz)
  order = 1,                       # orden de interpolación de los elementos
  E = 210.0e3, ν = 0.3,            # acero
  q = 1.0,                         # tracción en la punta [MPa], dirección -z
  assembler = AffineFEOperator,    # o AffineKernelOperator
  # aggressive_coarsening 0: no elevar al cuadrado el grafo en el primer nivel de GAMG;
  # con elementos Q2 3D ese grafo es enorme (más del doble de memoria en el setup)
  petsc_options = "-ksp_type cg -pc_type gamg -pc_gamg_aggressive_coarsening 0 " *
                  "-ksp_rtol 1.0e-10 -ksp_converged_reason",
  nullspace = false,               # pasar los 6 modos de sólido rígido a GAMG
  blocksize = 3,                   # 3: nodos completos (modos vía coordenadas); 1: caso general
  # --- registro de la ejecución (ver Runs.jl y docs/medidas_y_datos.md) ---
  record = true,                   # escribir data/runs/<run_id>/
  run_id = nothing,                # lo da el lanzador o main_mpi; igual en todos los ranks
  study = "adhoc",                 # estudio al que pertenece (agrupa ejecuciones)
  sweep = "",                      # barrido concreto dentro del estudio (lo pone el lanzador)
  tags = String[],
  datadir = nothing,               # nothing: Runs.default_datadir()
  vtk = false,                     # escribir los campos en VTK (en <run>/fields/)
  output = joinpath(@__DIR__, "..", "results"),  # carpeta VTK si record = false
)

# Etiquetas de CartesianDiscreteModel en 3D (vértices, aristas, cara)
const TAGS_XMIN = [1, 3, 5, 7, 13, 15, 17, 19, 25]
const TAGS_XMAX = [2, 4, 6, 8, 14, 16, 18, 20, 26]

# Parámetros que describen el problema y la discretización (van a run.toml → [params])
const PARAM_KEYS = (:L, :B, :H, :cells, :order, :E, :ν, :q, :assembler, :petsc_options,
                    :nullspace, :blocksize, :vtk)

"""
    main(ranks, parts; kwargs...)

Resuelve el problema sobre los procesos `ranks`, con la malla repartida en
`parts = (px, py, pz)` subdominios (`prod(parts) == length(ranks)`).
"""
function main(ranks, parts; kwargs...)
  p = merge(DEFAULTS, NamedTuple(kwargs))
  p.record && p.run_id === nothing && error("record = true necesita un run_id común a todos los ranks")
  datadir = something(p.datadir, default_datadir())
  rundir = p.record ? run_dir(p.run_id; datadir) : nothing

  # Cada fase: tiempo (PTimer, con barrera) y memoria residente al terminarla, por rank.
  # La memoria tras "start" es la base: Julia + paquetes cargados, sin problema todavía.
  t = PTimer(ranks)
  mem = Dict{String,Any}("start" => map(_ -> first(proc_memory()), ranks))
  phases = String[]
  start!() = tic!(t; barrier=true)
  stop!(name) = (toc!(t, name); mem[name] = map(_ -> first(proc_memory()), ranks); push!(phases, name))

  # --- Modelo discreto distribuido --------------------------------------
  start!()
  domain = (0.0, p.L, 0.0, p.B, 0.0, p.H)
  model = CartesianDiscreteModel(ranks, parts, domain, p.cells)
  labels = get_face_labeling(model)
  add_tag_from_tags!(labels, "clamped", TAGS_XMIN)
  add_tag_from_tags!(labels, "tip", TAGS_XMAX)
  stop!("model")

  # --- Espacios FE ------------------------------------------------------
  start!()
  reffe = ReferenceFE(lagrangian, VectorValue{3,Float64}, p.order)
  V = TestFESpace(model, reffe; conformity=:H1, dirichlet_tags=["clamped"])
  U = TrialFESpace(V, VectorValue(0.0, 0.0, 0.0))
  stop!("fe_spaces")

  # --- Formulación débil y ensamblaje -----------------------------------
  start!()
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
  A, b, seconds = assemble(p.assembler, a, l, U, V)
  stop!("assembly")
  mstats = matrix_stats(A)

  # --- Resolución (setup del solver y solve por separado) ---------------
  uh, solver_info = solve_problem(A, b, U, p, start!, stop!, rundir)
  iterations = solver_info.iterations

  # --- Post-proceso -----------------------------------------------------
  start!()
  ez = VectorValue(0.0, 0.0, 1.0)
  area_tip = sum(∫(1.0) * dΓtip)
  δ_fem = -sum(∫(uh ⋅ ez) * dΓtip) / area_tip

  area = p.B * p.H
  I = p.B * p.H^3 / 12
  P = p.q * area
  δ_eb = P * p.L^3 / (3 * p.E * I)          # Euler–Bernoulli
  δ_tim = δ_eb + P * p.L / ((5 / 6) * μ * area) # + corrección por cortante

  if p.vtk
    vtkdir = p.record ? joinpath(rundir, "fields") : p.output
    mkpath(vtkdir)
    writevtk(Ω, joinpath(vtkdir, "beam"),
      cellfields=["u" => uh, "epsi" => ε(uh), "sigma" => σ ∘ ε(uh)])
  end
  stop!("postprocess")

  # --- Informe y registro -----------------------------------------------
  ndofs = num_free_dofs(U)
  stats = statistics(t)                      # tiempos por sección: (min, max, avg) entre ranks
  t_total = sum(stats[ph].max for ph in phases)
  qoi_err = abs(δ_fem - δ_tim) / δ_tim

  # Métricas por rank, reunidas en el rank principal como vectores de enteros
  rank_fields = ["cpu", "n_allowed", "core_type", "max_mhz", "l3_id",
                 "owned_dofs", "ghost_dofs", "nnz_storage", "nnz_owned", "hwm",
                 ("rss_" .* ["start"; phases])...]
  per_rank = map(ranks, mstats, (mem[k] for k in ["start"; phases])...) do _, ms, rss...
    c = cpu_info()
    Int[c.cpu, c.n_allowed, c.core_type, c.max_mhz, c.l3_id,
        ms.owned_dofs, ms.ghost_dofs, ms.nnz_storage, ms.nnz_owned, last(proc_memory()), rss...]
  end
  gathered = gather(per_rank)
  steps = keys(seconds)                      # pasos del ensamblaje
  step_seconds = gather(map(_ -> collect(values(seconds)), ranks))

  map_main(gathered, step_seconds) do g, ss
    cols = Dict(f => [g[r][i] for r in 1:length(g)] for (i, f) in enumerate(rank_fields))
    cols["rank"] = collect(0:length(g)-1)
    cores = core_summary(cols["core_type"], cols["max_mhz"])

    println("─"^60)
    println("Procesos MPI        : ", length(g), "  partición ", parts, "  núcleos ", cores)
    println("Elementos           : ", p.cells, "  (orden ", p.order, ")")
    println("Grados de libertad  : ", ndofs)
    println("Ensamblaje          : ", nameof(p.assembler))
    println("Solver              : petsc", p.nullspace ? " + near-null space" : "", ", block size ", p.blocksize)
    println("Iteraciones         : ", iterations)
    println("Flecha punta (FEM)  : ", δ_fem)
    println("Flecha Timoshenko   : ", δ_tim, "   (E-B: ", δ_eb, ")")
    println("Error relativo      : ", qoi_err)
    println("Memoria pico (suma) : ", round(sum(cols["hwm"]) / 2^30; digits=2), " GiB  (",
            round(sum(cols["hwm"]) / ndofs / 1e3; digits=1), " kB/GDL)")
    println("Tiempo total (max)  : ", round(t_total; digits=3), " s")
    println("─"^60)

    p.record || return
    commit, dirty, diff = git_info()
    run = Dict(
      "run" => Dict("id" => p.run_id, "study" => p.study, "sweep" => p.sweep, "tags" => p.tags,
                    "timestamp" => string(now()), "status" => "ok"),
      "case" => Dict("name" => "LinearElasticity", "problem" => "cantilever_beam"),
      "params" => merge(Dict(ascii_key(k) => record_value(getproperty(p, k)) for k in PARAM_KEYS),
                        Dict("parts" => parts)),
      "env" => Dict("host" => gethostname(), "nprocs" => length(g),
                    "threads_per_rank" => Threads.nthreads(),
                    "julia_version" => string(VERSION),
                    "mpi_library" => join(string.(MPI.identify_implementation()), " "),
                    "kernels_version" => string(pkgversion(HyperFEMKernels)),
                    "petsc_version" => string(GridapPETSc.libpetsc_version),
                    "launch" => get(ENV, "MPISIM_LAUNCH", ""),
                    "cmdline" => join([PROGRAM_FILE; ARGS], " "),
                    "warmup" => true),
      "code" => Dict("git_commit" => commit, "git_dirty" => dirty),
    )
    hwm = cols["hwm"]
    metrics = Dict{String,Any}(
      "problem" => Dict("ndofs" => ndofs, "ncells" => prod(p.cells),
                        "nnz" => sum(cols["nnz_owned"]), "nnz_storage" => sum(cols["nnz_storage"]),
                        "nnz_per_row" => sum(cols["nnz_owned"]) / ndofs),
      "partition" => Dict("owned_dofs" => aggregate(cols["owned_dofs"]),
                          "ghost_dofs" => aggregate(cols["ghost_dofs"]),
                          "imbalance" => maximum(cols["owned_dofs"]) / (ndofs / length(g)),
                          "ghost_ratio_max" => maximum(cols["ghost_dofs"] ./ cols["owned_dofs"])),
      "time" => merge(Dict(ph => Dict("min" => stats[ph].min, "max" => stats[ph].max,
                                      "avg" => stats[ph].avg) for ph in phases),
                      Dict("total" => t_total,
                           "assembly_steps" => Dict(string(k) => maximum(s[i] for s in ss) for (i, k) in enumerate(steps)))),
      "memory" => Dict(
        "rss" => Dict(ph => aggregate(cols["rss_"*ph]) for ph in ["start"; phases]),
        "hwm" => aggregate(hwm),
        "bytes_per_dof" => sum(hwm) / ndofs,
        "bytes_per_dof_above_start" => (sum(hwm) - sum(cols["rss_start"])) / ndofs,
        # CSC de Julia con índices Int64: 8 B valor + 8 B fila por nnz + punteros de columna
        "matrix_julia_bytes" => 16 * sum(cols["nnz_storage"]) + 8 * (ndofs + length(g))),
      "solver" => Dict{String,Any}("iterations" => iterations,
                       "converged_reason" => solver_info.converged_reason,
                       "residual_norm" => solver_info.residual_norm,
                       "t_per_iteration" => iterations > 0 ? stats["solve"].max / iterations : 0.0),
      "accuracy" => Dict("error_kind" => "qoi_reference", "qoi_name" => "tip_deflection",
                         "qoi" => δ_fem, "qoi_ref" => δ_tim, "qoi_ref_name" => "timoshenko",
                         "qoi_rel_err" => qoi_err),
      "cpu" => Dict("summary" => cores, "n_core_types" => length(unique(zip(cols["core_type"], cols["max_mhz"])))),
    )
    let d = read_petsc_diagnostics(rundir; residuals=solver_info.residuals)  # ksp_view.txt y petsc_log.txt → métricas
      haskey(d, "pc") && (metrics["solver"]["pc"] = d["pc"])
      haskey(d, "petsc") && (metrics["petsc"] = d["petsc"])
      haskey(d, "bandwidth") && (metrics["bandwidth"] = d["bandwidth"])
      haskey(d, "petsc_matrices_bytes") && (metrics["memory"]["petsc_matrices_bytes"] = d["petsc_matrices_bytes"])
    end
    write_run(rundir; run, metrics, ranks=cols,
              manifest=joinpath(@__DIR__, "..", "Manifest.toml"), diff)
    println("Registro            : ", rundir)
  end
  display(t)
  return (; uh, δ_fem, δ_tim, ndofs, iterations, t_total)
end

"Nombre ASCII de un parámetro para el registro (claves fáciles de escribir): ν → nu."
ascii_key(k::Symbol) = k === :ν ? "nu" : String(k)

"Valor de un parámetro para el registro: los constructores, por su nombre."
record_value(v) = v
record_value(T::Type) = string(nameof(T))

# ---------------------------------------------------------------------------
# Ensamblaje
# ---------------------------------------------------------------------------
"""
    assemble(constructor, a, l, U, V) -> A, b, seconds

Matriz y vector del problema, y segundos de cada paso del ensamblaje en este proceso.
"""
function assemble(::Type{AffineFEOperator}, a, l, U, V)
  t_operator = @elapsed op = AffineFEOperator(a, l, U, V)    # Gridap ensambla al construir
  get_matrix(op), get_vector(op), (; operator=t_operator)
end

"""
Con HyperFEMKernels los pasos son `operator` (kernels y patrón disperso), `allocate` (reservar la matriz) y
`assemble` (integrar y sumar las filas de otros ranks), el único que se repite al reensamblar.
"""
function assemble(::Type{AffineKernelOperator}, a, l, U, V)
  t_operator = @elapsed op = AffineKernelOperator(a, l, U, V)
  map(HyperFEMKernels.work_summary(op)) do w
    isempty(w.fallback) || error("HyperFEMKernels deja partes de la forma a Gridap: $(w.fallback)")
  end
  t_allocate = @elapsed (A, b) = allocate_matrix_and_vector(op)
  t_assemble = @elapsed assemble_matrix_and_vector!(A, b, op)
  A, b, (; operator=t_operator, allocate=t_allocate, assemble=t_assemble)
end

# ---------------------------------------------------------------------------
# Resolución del sistema lineal
# ---------------------------------------------------------------------------
function solve_problem(A, b, U, p, start!, stop!, rundir)
  petsc_init(p.petsc_options)            # una vez por proceso, con registro de eventos
  record = rundir !== nothing
  record && petsc_stage_push()           # la ejecución medida, en su propia etapa del log

  # setup: conversión de la matriz a PETSc + construcción de la jerarquía GAMG
  start!()
  N = p.nullspace ? petsc_nullspace(U, A, p.blocksize) : nothing
  ls = PETScLinearSolver(ksp -> ksp_setup(ksp, p.blocksize, N))
  ns = numerical_setup(symbolic_setup(ls, A), A)
  stop!("solver_setup")

  # solve: iteraciones de CG
  start!()
  x = pzeros(partition(axes(A, 2)))
  solve!(x, ns, b)
  stop!("solve")

  record && petsc_stage_pop()
  info = ksp_info(ns.ksp[])
  record && write_petsc_diagnostics(ns.ksp[], rundir)   # colectiva; escribe el rank 0
  uh = FEFunction(U, x)
  GridapPETSc.Finalize(ns)               # libera el KSP y la matriz PETSc
  return uh, info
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
    kw = Dict{Symbol,Any}(kwargs)
    if get(kw, :record, DEFAULTS.record) && get(kw, :run_id, nothing) === nothing
      kw[:run_id] = MPI.bcast(new_run_id(), MPI.COMM_WORLD; root=0)  # mismo id en todos los ranks
    end
    main(ranks, parts_; kw...)
  end
end

"""
    warmup_mpi(; parts=nothing, kwargs...)

Igual que `main_mpi`, pero con una malla diminuta (2 elementos por subdominio y
dirección) y sin registro: compila (JIT) todo el código para que la compilación de
Julia quede fuera de las medidas de la ejecución siguiente.
"""
function warmup_mpi(; parts=nothing, kwargs...)
  with_mpi() do distribute
    nprocs = MPI.Comm_size(MPI.COMM_WORLD)
    parts_ = parts === nothing ? (nprocs, 1, 1) : Tuple(parts)
    ranks = distribute(LinearIndices((nprocs,)))
    map_main(_ -> println("=== Calentamiento (compilación JIT): resultados no válidos ==="), ranks)
    main(ranks, parts_; kwargs..., cells=2 .* parts_, record=false, vtk=false)
    map_main(_ -> println("=== Fin del calentamiento ===\n"), ranks)
  end
end

# Precompilación: el calentamiento con un proceso, con los dos ensambladores, deja el código
# compilado en la caché del paquete (~/.julia/compiled). Los procesos lo cargan del mismo fichero
# en lugar de compilarlo cada uno, y la memoria del compilador no se queda en cada proceso.
# Ver docs/memoria_por_proceso.md.
@compile_workload begin
  redirect_stdout(devnull) do
    for assembler in (AffineFEOperator, AffineKernelOperator)
      warmup_mpi(; order=2, nullspace=true, assembler)
    end
  end
end

end # module
