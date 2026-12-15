"""
STREAM (Copy y Triad) con MPI: ancho de banda de memoria agregado con p procesos a la vez.

Cada rank reserva y toca (first touch: memoria del nodo NUMA local) 3 vectores de n Float64 y
repite cada kernel `ntimes` veces entre barreras. Como en STREAM, cuenta 16 B por elemento en Copy
(c = a) y 24 B en Triad (a = b + s·c), sin el tráfico extra de write-allocate, y toma el mejor
tiempo descartando la primera repetición (compilación). El tiempo de cada repetición es el máximo
entre ranks, así que el resultado es el ancho de banda con todos leyendo a la vez.
"""
module Stream

using Dates: now
using MPI
using HyperFEMDistributed.Runs     # registro de ejecuciones

export main_mpi

const DEFAULTS = (
  n = 20_000_000,        # elementos por vector y por rank (mucho mayor que la caché)
  ntimes = 10,           # repeticiones de cada kernel
  # --- registro de la ejecución (ver Runs.jl) ---
  record = true,         # escribir data/runs/<run_id>/
  run_id = nothing,      # lo da el lanzador; si no, uno nuevo
  study = "adhoc",
  sweep = "",
  tags = String[],
)

function copy_kernel!(c, a)
  @inbounds @simd for i in eachindex(a, c)
    c[i] = a[i]
  end
end

function triad_kernel!(a, b, c, s)
  @inbounds @simd for i in eachindex(a, b, c)
    a[i] = b[i] + s * c[i]
  end
end

"Mejor tiempo (máximo entre ranks en cada repetición), sin la primera repetición."
function best_time(f, ntimes, comm)
  ts = Float64[]
  for _ in 1:ntimes
    MPI.Barrier(comm)
    t0 = MPI.Wtime()
    f()
    MPI.Barrier(comm)
    push!(ts, MPI.Allreduce(MPI.Wtime() - t0, MPI.MAX, comm))
  end
  minimum(ts[2:end])
end

"Punto de entrada para ejecutar con `mpiexec`."
function main_mpi(; kwargs...)
  p = merge(DEFAULTS, NamedTuple(kwargs))
  p.ntimes >= 2 || error("ntimes debe ser ≥ 2: la primera repetición se descarta")
  MPI.Init()
  comm = MPI.COMM_WORLD
  nprocs = MPI.Comm_size(comm)

  a = Vector{Float64}(undef, p.n); b = similar(a); c = similar(a)
  a .= 1.0; b .= 2.0; c .= 0.0      # first touch en el propio proceso
  t_copy = best_time(() -> copy_kernel!(c, a), p.ntimes, comm)
  t_triad = best_time(() -> triad_kernel!(a, b, c, 3.0), p.ntimes, comm)

  ci = cpu_info()
  fields = ["cpu", "n_allowed", "core_type", "max_mhz", "l3_id", "hwm"]
  local_ = Int[ci.cpu, ci.n_allowed, ci.core_type, ci.max_mhz, ci.l3_id, last(proc_memory())]
  info = MPI.Gather(local_, comm; root=0)
  MPI.Comm_rank(comm) == 0 || return

  g = reshape(info, length(fields), nprocs)
  cols = Dict(f => g[i, :] for (i, f) in enumerate(fields))
  cols["rank"] = collect(0:nprocs-1)
  cores = core_summary(cols["core_type"], cols["max_mhz"])
  copy_gbs = 16 * p.n * nprocs / t_copy / 1e9
  triad_gbs = 24 * p.n * nprocs / t_triad / 1e9
  println("p = $nprocs  Copy $(round(copy_gbs; digits=1))  Triad $(round(triad_gbs; digits=1)) GB/s  ($cores)")

  p.record || return
  commit, dirty, diff = git_info()
  run = Dict(
    "run" => Dict("id" => something(p.run_id, new_run_id()), "study" => p.study, "sweep" => p.sweep,
                  "tags" => p.tags, "timestamp" => string(now()), "status" => "ok"),
    "case" => Dict("name" => "Stream", "problem" => "memory_bandwidth"),
    "params" => Dict("n" => p.n, "ntimes" => p.ntimes),
    "env" => Dict("host" => gethostname(), "nprocs" => nprocs,
                  "threads_per_rank" => Threads.nthreads(),
                  "julia_version" => string(VERSION),
                  "mpi_library" => join(string.(MPI.identify_implementation()), " "),
                  "launch" => get(ENV, "MPISIM_LAUNCH", ""),
                  "cmdline" => join([PROGRAM_FILE; ARGS], " ")),
    "code" => Dict("git_commit" => commit, "git_dirty" => dirty),
  )
  metrics = Dict(
    "stream" => Dict("copy_gbs" => copy_gbs, "triad_gbs" => triad_gbs,
                     "triad_gbs_per_rank" => triad_gbs / nprocs,
                     "l3_domains_used" => length(unique(cols["l3_id"]))),
    "time" => Dict("copy" => t_copy, "triad" => t_triad),
    "memory" => Dict("hwm" => aggregate(cols["hwm"])),
    "cpu" => Dict("summary" => cores,
                  "n_core_types" => length(unique(zip(cols["core_type"], cols["max_mhz"])))),
  )
  dir = write_run(run_dir(run["run"]["id"]); run, metrics, ranks=cols,
                  manifest=joinpath(@__DIR__, "..", "Manifest.toml"), diff)
  println("Registro: ", dir)
end

end # module
