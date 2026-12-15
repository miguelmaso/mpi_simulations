# Lanzador de estudios: ejecuta todas las combinaciones de un estudio declarado en TOML.
#
#   julia --project=tools tools/sweep.jl studies/strong_q2_beam.toml
#   julia --project=tools tools/sweep.jl studies/strong_q2_beam.toml --set nprocs=[1,2] --set cells=[48,6,6] --study prueba
#   julia --project=tools tools/sweep.jl studies/strong_q2_beam.toml --dry-run
#
# `--set clave=valor` sustituye el valor en la sección donde ya está la clave ([sweep] o [fixed]).
#
# Formato del estudio (ver studies/):
#   study, description, hypothesis, report   nombre, qué y por qué, informe al terminar (tools/<report>_report.jl; "" = ninguno)
#   [case]    path, script                    caso a ejecutar (rutas relativas a la raíz del repo)
#   [launch]  mpiexec, args, threads          cómo se lanza cada ejecución
#   [fixed]   parámetros comunes              → opciones del script: clave = valor → --clave valor
#   [sweep]   parámetros que se barren        listas; se ejecuta el producto cartesiano
# `nprocs` va en [fixed] o en [sweep]. Booleanos: true → --clave, false → nada. Listas → varios valores.
#
# Cada ejecución lleva el mismo `study` y el mismo `sweep` (fecha y hora del lanzamiento) y escribe
# su registro en data/runs/<run_id>/ (stdout.log incluido). Las ejecuciones son secuenciales.
using HyperFEMDistributed.Runs
using Dates: now, format
using TOML

const ROOT = normpath(joinpath(@__DIR__, ".."))
abspath_root(p) = isabspath(p) ? p : joinpath(ROOT, p)

# --- Argumentos ---------------------------------------------------------------
length(ARGS) >= 1 || error("uso: tools/sweep.jl <estudio.toml> [--set clave=valor]... [--study nombre] [--dry-run]")
spec = TOML.parsefile(ARGS[1])
dry = false
i = 2
while i <= length(ARGS)
  a = ARGS[i]
  if a == "--set"                              # sustituye un parámetro de [fixed] o [sweep]
    k, v = split(ARGS[i+1], '='; limit=2)
    val = TOML.parse("x = $v")["x"]
    # va a la misma sección donde estaba la clave ([sweep] o [fixed]); si es nueva, a [fixed]
    sec = haskey(get(spec, "sweep", Dict()), k) ? "sweep" : "fixed"
    get!(spec, sec, Dict{String,Any}())[k] = val
    global i += 2
  elseif a == "--study"
    spec["study"] = ARGS[i+1]; global i += 2
  elseif a == "--dry-run"
    global dry = true; global i += 1
  else
    error("argumento desconocido: $a")
  end
end

study = spec["study"]
report = get(spec, "report", "")
report_script = joinpath(@__DIR__, "$(report)_report.jl")
isempty(report) || isfile(report_script) || error("no existe el informe $report_script")
case = abspath_root(spec["case"]["path"])
script = joinpath(case, get(spec["case"], "script", "run.jl"))
launch = get(spec, "launch", Dict())
mpiexec = abspath_root(get(launch, "mpiexec", "tools/mpiexecjl"))
margs = String.(get(launch, "args", String[]))
threads = get(launch, "threads", 1)
fixed = get(spec, "fixed", Dict{String,Any}())
sweep_params = get(spec, "sweep", Dict{String,Any}())

"clave = valor → opciones de línea de órdenes del script."
function cli(params)
  out = String[]
  for k in sort(collect(keys(params)))
    v = params[k]
    flag = "--" * replace(k, '_' => '-')
    v === false && continue
    push!(out, flag)
    v === true || append!(out, string.(v isa Vector ? v : [v]))
  end
  out
end

# --- Combinaciones ------------------------------------------------------------
keys_ = sort(collect(keys(sweep_params)))
combos = isempty(keys_) ? [Dict{String,Any}()] :
  [Dict(zip(keys_, c)) for c in Iterators.product((sweep_params[k] for k in keys_)...)][:]
sweep = format(now(), "yyyymmdd-HHMMSS")
datadir = default_datadir()
println("Estudio $study, barrido $sweep: $(length(combos)) ejecuciones → $datadir/runs/")

failed = 0
for c in combos
  params = merge(fixed, c)
  p = pop!(params, "nprocs")
  id = new_run_id()
  dir = run_dir(id; datadir)
  args = [cli(params); "--run-id"; id; "--study"; study; "--sweep"; sweep]
  cmd = `$mpiexec -n $p $margs --project=$case julia -t $threads $script $args`
  summary = join(("$k=$(c[k])" for k in keys_), " ")
  if dry
    println(cmd)
    continue
  end
  mkpath(dir)
  print("  $summary ($id) ... ")
  t0 = time()
  env = ("JULIA_NUM_THREADS" => string(threads), "OPENBLAS_NUM_THREADS" => "1",
         "OMP_NUM_THREADS" => "1", "MPISIM_DATA" => datadir,
         "MPISIM_LAUNCH" => join([mpiexec; "-n"; string(p); margs], " "))
  ok = open(joinpath(dir, "stdout.log"), "w") do io
    success(pipeline(addenv(cmd, env...); stdout=io, stderr=io))
  end
  println(ok ? "ok ($(round(Int, time() - t0)) s)" : "FALLO (ver $dir/stdout.log)")
  ok || (global failed += 1)
end
dry && exit()
failed > 0 && println("$failed ejecuciones fallidas")

# --- Informe ------------------------------------------------------------------
if isempty(report)
  collect_runs()
else
  run(`$(Base.julia_cmd()) --project=$(@__DIR__) $report_script $study $sweep`)
end
