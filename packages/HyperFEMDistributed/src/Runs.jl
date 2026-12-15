"""
Registro de ejecuciones: cada ejecución escribe su propia carpeta `data/runs/<run_id>/` y un
índice regenerable (`data/index/runs.csv`) reúne una fila por ejecución.

    data/runs/<run_id>/
      run.toml       parámetros y entorno: qué se ejecutó, dónde y con qué código
      metrics.toml   resultados agregados entre ranks (tiempos, memoria, solver, precisión)
      ranks.csv      métricas por rank (CPU, tipo de núcleo, GDL, memoria por fase)
      cpus.csv       máquina, por CPU lógica: tipo de núcleo, frecuencia, L3, nodo NUMA, núcleo físico
      Manifest.toml  copia del entorno de Julia
      code.diff      cambios sin commit (solo si los había)
      stdout.log     salida del proceso (la escribe el lanzador, no este módulo)
      fields/        VTK, solo si se pide

El nombre de la carpeta no significa nada: el significado está en los ficheros y se consulta
con el índice (`collect_runs`, `read_index`). Ver docs/medidas_y_datos.md.

Submódulo autocontenido (solo stdlib) y sin MPI: el código del caso reúne las métricas por rank
y llama a `write_run` desde el rank principal.
"""
module Runs

using Dates: now, format
using Random: randstring
using SHA: sha1
using TOML

export new_run_id, default_datadir, run_dir, proc_memory, cpu_info, cpu_details, git_info,
       aggregate, core_summary, write_run, write_csv, read_csv, collect_runs, read_index,
       machine_info

# ---------------------------------------------------------------------------
# Identificadores y rutas
# ---------------------------------------------------------------------------

"Identificador sin significado: fecha y hora + 4 caracteres aleatorios (`20261204-153012-k3f9`)."
new_run_id() = format(now(), "yyyymmdd-HHMMSS") * "-" * lowercase(randstring(4))

"Raíz del repositorio (este fichero está en `<repo>/packages/HyperFEMDistributed/src/`)."
const REPO_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))

"""
Carpeta de datos: `\$MPISIM_DATA` si está definida (p. ej. disco local en el clúster) o
`<repo>/data` (fuera de git).
"""
default_datadir() = get(ENV, "MPISIM_DATA", joinpath(REPO_ROOT, "data"))

run_dir(run_id; datadir=default_datadir()) = joinpath(datadir, "runs", run_id)

# ---------------------------------------------------------------------------
# Medidas del proceso (Linux)
# ---------------------------------------------------------------------------

"""
    proc_memory() -> (rss, hwm)

Memoria residente actual y pico desde el arranque del proceso, en bytes (`VmRSS`, `VmHWM` de
`/proc/self/status`). El pico no se puede reiniciar: el desglose por fase sale del RSS al final
de cada fase.
"""
function proc_memory()
  rss = hwm = -1
  isfile("/proc/self/status") || return (rss, hwm)
  for line in eachline("/proc/self/status")
    if startswith(line, "VmRSS:")
      rss = 1024 * parse(Int, split(line)[2])
    elseif startswith(line, "VmHWM:")
      hwm = 1024 * parse(Int, split(line)[2])
    end
  end
  return (rss, hwm)
end

"Lista de CPUs de sysfs (`0-3,8,10-11`) → `Vector{Int}`."
function parse_cpulist(s::AbstractString)
  cpus = Int[]
  for part in split(strip(s), ',', keepempty=false)
    r = split(part, '-')
    append!(cpus, length(r) == 1 ? [parse(Int, r[1])] : parse(Int, r[1]):parse(Int, r[2]))
  end
  cpus
end

readstr(path) = isfile(path) ? String(strip(read(path, String))) : ""
readint(path, default=-1) = isfile(path) ? something(tryparse(Int, strip(read(path, String))), default) : default

"""
Códigos de tipo de núcleo (para poder reunirlos entre ranks como enteros):
0 = sin distinguir (CPU no híbrida), 1 = P (`cpu_core`), 2 = E (`cpu_atom`).
"""
const CORE_TYPES = Dict(0 => "core", 1 => "P", 2 => "E")

"""
    cpu_info() -> NamedTuple

Dónde corre este proceso: `cpu` (si está fijado a una sola CPU, esa; si no, la actual),
`n_allowed` (CPUs permitidas: 1 si hay binding), `core_type` (código de `CORE_TYPES`),
`max_mhz` y `l3_id` (dominio de caché L3: CCD en los Threadripper). En CPUs híbridas de Intel,
los E y LP-E son ambos `E` y se distinguen por `max_mhz`.
"""
function cpu_info()
  allowed = Int[]
  cur = -1
  if isfile("/proc/self/status")
    for line in eachline("/proc/self/status")
      startswith(line, "Cpus_allowed_list:") && (allowed = parse_cpulist(split(line, ':')[2]))
    end
  end
  if isfile("/proc/self/stat")  # campo 39: CPU en la que se ejecutó por última vez
    fields = split(split(read("/proc/self/stat", String), ')')[end])
    cur = parse(Int, fields[37])
  end
  cpu = length(allowed) == 1 ? allowed[1] : cur
  d = cpu_details(cpu)
  (; cpu, n_allowed=length(allowed), d.core_type, d.max_mhz, d.l3_id)
end

"""
    cpu_details(cpu) -> NamedTuple

Propiedades de una CPU lógica según sysfs: `core_type` (código de `CORE_TYPES`), `max_mhz`,
`l3_id`, `numa_node`, `package` y `core_id` (núcleo físico; dos CPUs lógicas con el mismo
`(package, core_id)` son hilos SMT del mismo núcleo).
"""
function cpu_details(cpu)
  core_type = 0
  for (code, dev) in ((1, "cpu_core"), (2, "cpu_atom"))
    f = "/sys/devices/$dev/cpus"
    isfile(f) && cpu in parse_cpulist(read(f, String)) && (core_type = code)
  end
  base = "/sys/devices/system/cpu/cpu$cpu"
  numa_node = -1
  for d in (isdir("/sys/devices/system/node") ? readdir("/sys/devices/system/node") : String[])
    m = match(r"^node(\d+)$", d)
    m === nothing && continue
    cpu in parse_cpulist(read("/sys/devices/system/node/$d/cpulist", String)) && (numa_node = parse(Int, m[1]))
  end
  (; core_type, max_mhz=readint("$base/cpufreq/cpuinfo_max_freq") ÷ 1000,
     l3_id=readint("$base/cache/index3/id"), numa_node,
     package=readint("$base/topology/physical_package_id"), core_id=readint("$base/topology/core_id"))
end

"""
Resumen legible de los núcleos usados, agrupando por tipo y frecuencia:
`"P5.0×1 P4.9×3 E4.0×2"`.
"""
function core_summary(core_types, max_mhz)
  groups = Dict{Tuple{Int,Int},Int}()
  for (c, f) in zip(core_types, max_mhz)
    groups[(c, f)] = get(groups, (c, f), 0) + 1
  end
  keys_ = sort(collect(keys(groups)); by=k -> (k[1], -k[2]))
  join(["$(CORE_TYPES[c])$(round(f / 1000; digits=1))×$(groups[(c, f)])" for (c, f) in keys_], " ")
end

# ---------------------------------------------------------------------------
# Código y entorno
# ---------------------------------------------------------------------------

"""
    git_info(dir) -> (commit, dirty, diff)

Commit actual, si hay cambios sin commit en ficheros versionados y el diff correspondiente
(cadena vacía si no hay cambios). Los ficheros sin versionar (p. ej. `data/`) no cuentan.
"""
function git_info(dir=REPO_ROOT)
  try
    commit = readchomp(`git -C $dir rev-parse HEAD`)
    status = readchomp(`git -C $dir status --porcelain --untracked-files=no`)
    diff = isempty(status) ? "" : read(`git -C $dir diff HEAD`, String)
    return (commit, !isempty(status), diff)
  catch
    return ("unknown", false, "")
  end
end

# ---------------------------------------------------------------------------
# Agregados entre ranks
# ---------------------------------------------------------------------------

"Mínimo, máximo, media y suma de los valores de todos los ranks."
function aggregate(v)
  Dict("min" => minimum(v), "max" => maximum(v), "avg" => sum(v) / length(v), "sum" => sum(v))
end

# ---------------------------------------------------------------------------
# Escritura del registro
# ---------------------------------------------------------------------------

"Convierte a tipos que TOML admite: Symbol → String, Tuple → Vector; quita los `nothing`."
tomlify(x::Symbol) = String(x)
tomlify(x::Tuple) = [tomlify(y) for y in x]
tomlify(x::AbstractVector) = [tomlify(y) for y in x]
tomlify(x::AbstractDict) = Dict(String(string(k)) => tomlify(v) for (k, v) in x if v !== nothing)
tomlify(x::NamedTuple) = tomlify(Dict(pairs(x)))
tomlify(x) = x

"""
    write_run(dir; run, metrics, ranks, manifest=nothing, diff="")

Escribe el registro de una ejecución en `dir`:
- `run` y `metrics`: diccionarios anidados (secciones TOML) → `run.toml`, `metrics.toml`;
- `ranks`: tabla por rank, `Dict(columna => vector)` → `ranks.csv`;
- `manifest`: ruta del `Manifest.toml` a copiar (su SHA-1 va a `run.toml` en `code.manifest_sha1`);
- `diff`: cambios sin commit → `code.diff`.

Añade la descripción de la máquina de este proceso (`machine_info`): sección `[machine]` de
`run.toml` y `cpus.csv`.
"""
function write_run(dir; run, metrics, ranks, manifest=nothing, diff="")
  mkpath(dir)
  run = tomlify(run)
  if manifest !== nothing && isfile(manifest)
    cp(manifest, joinpath(dir, "Manifest.toml"); force=true)
    get!(run, "code", Dict{String,Any}())["manifest_sha1"] = bytes2hex(open(sha1, manifest))
  end
  if isfile("/proc/cpuinfo")
    machine, cpus = machine_info()
    run["machine"] = tomlify(machine)
    write_csv(joinpath(dir, "cpus.csv"), cpus; first=["cpu"])
  end
  open(io -> TOML.print(io, run; sorted=true), joinpath(dir, "run.toml"), "w")
  open(io -> TOML.print(io, tomlify(metrics); sorted=true), joinpath(dir, "metrics.toml"), "w")
  isempty(diff) || write(joinpath(dir, "code.diff"), diff)
  write_csv(joinpath(dir, "ranks.csv"), ranks)
  return dir
end

# ---------------------------------------------------------------------------
# Máquina
# ---------------------------------------------------------------------------

"""
    machine_info() -> (machine::Dict, cpus::Dict(columna => vector))

Descripción de la máquina para la sección `[machine]` de `run.toml`: host, modelo de CPU, CPUs lógicas, núcleos
físicos, memoria, nodos NUMA, dominios L3, resumen de núcleos y perfil de energía. Y la tabla por CPU lógica para
`cpus.csv` (tipo, frecuencia máxima, L3, nodo NUMA, núcleo físico).
"""
function machine_info()
  model = ""
  for l in eachline("/proc/cpuinfo")
    startswith(l, "model name") && (model = strip(split(l, ':'; limit=2)[2]); break)
  end
  mem = 0
  for l in eachline("/proc/meminfo")
    startswith(l, "MemTotal:") && (mem = 1024 * parse(Int, split(l)[2]); break)
  end
  ids = parse_cpulist(read("/sys/devices/system/cpu/online", String))
  det = [cpu_details(c) for c in ids]
  cpus = Dict("cpu" => ids, "core_type" => [d.core_type for d in det],
              "max_mhz" => [d.max_mhz for d in det], "l3_id" => [d.l3_id for d in det],
              "numa_node" => [d.numa_node for d in det], "package" => [d.package for d in det],
              "core_id" => [d.core_id for d in det])
  phys = unique(zip(cpus["package"], cpus["core_id"]))
  machine = Dict("host" => gethostname(), "cpu_model" => model, "logical_cpus" => length(ids),
                 "physical_cores" => length(phys), "memory_bytes" => mem,
                 "numa_nodes" => length(unique(cpus["numa_node"])),
                 "l3_domains" => length(unique(cpus["l3_id"])),
                 "cores" => core_summary(cpus["core_type"], cpus["max_mhz"]),
                 # Perfil de energía al medir: "low-power" puede dividir por 3 el ancho de banda
                 "power_profile" => readstr("/sys/firmware/acpi/platform_profile"),
                 "cpu_governor" => readstr("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"))
  machine, cpus
end

# ---------------------------------------------------------------------------
# CSV mínimo (sin dependencias)
# ---------------------------------------------------------------------------

csvfield(x::Missing) = ""
csvfield(x::Nothing) = ""
csvfield(x::AbstractVector) = csvfield(join(string.(x), ";"))
function csvfield(x)
  s = string(x)
  any(c -> c in s, (',', '"', '\n')) ? "\"" * replace(s, "\"" => "\"\"") * "\"" : s
end

"Escribe `cols::Dict(columna => vector)` (columnas ordenadas: primero `first`, luego alfabético)."
function write_csv(path, cols::AbstractDict; first=["rank"])
  names = sort(collect(keys(cols)); by=k -> (k in first ? 0 : 1, k))
  n = length(cols[names[1]])
  open(path, "w") do io
    println(io, join(names, ","))
    for i in 1:n
      println(io, join((csvfield(cols[k][i]) for k in names), ","))
    end
  end
end

"Divide una línea CSV respetando las comillas."
function splitcsv(line)
  fields = String[]
  buf = IOBuffer()
  inq = false
  i = firstindex(line)
  while i <= lastindex(line)
    c = line[i]
    if inq
      if c == '"'
        nxt = nextind(line, i)
        if nxt <= lastindex(line) && line[nxt] == '"'
          write(buf, '"'); i = nxt
        else
          inq = false
        end
      else
        write(buf, c)
      end
    elseif c == '"'
      inq = true
    elseif c == ','
      push!(fields, String(take!(buf)))
    else
      write(buf, c)
    end
    i = nextind(line, i)
  end
  push!(fields, String(take!(buf)))
  fields
end

"Valor de una celda: entero, real, booleano, `missing` (vacía) o cadena."
function parsecell(s)
  isempty(s) && return missing
  s == "true" && return true
  s == "false" && return false
  something(tryparse(Int, s), tryparse(Float64, s), s)
end

"Lee un CSV como vector de filas `Dict(columna => valor)`."
function read_csv(path)
  lines = filter(!isempty, readlines(path))
  header = splitcsv(lines[1])
  [Dict(zip(header, parsecell.(splitcsv(l)))) for l in lines[2:end]]
end

# ---------------------------------------------------------------------------
# Índice
# ---------------------------------------------------------------------------

"Aplana un diccionario anidado: `Dict(\"time\" => Dict(\"solve\" => Dict(\"max\" => 1.0)))` → `\"time.solve.max\" => 1.0`."
function flatten(d::AbstractDict, prefix="", out=Dict{String,Any}())
  for (k, v) in d
    key = isempty(prefix) ? string(k) : "$prefix.$k"
    v isa AbstractDict ? flatten(v, key, out) : (out[key] = v)
  end
  out
end

"""
    collect_runs(datadir=default_datadir(); write=true) -> Vector{Dict}

Lee `run.toml` y `metrics.toml` de cada `datadir/runs/*/` y devuelve una fila aplanada por
ejecución (`params.order`, `time.solve.max`, …), ordenadas por `run.timestamp`. Con
`write=true` guarda el índice en `datadir/index/runs.csv`. Un campo nuevo es una columna más:
las ejecuciones antiguas quedan con la celda vacía. Las carpetas sin `metrics.toml` (ejecución
fallida o en curso) se cuentan pero no entran.
"""
function collect_runs(datadir=default_datadir(); write=true)
  root = joinpath(datadir, "runs")
  rows = Dict{String,Any}[]
  incomplete = String[]
  for id in (isdir(root) ? readdir(root) : String[])
    dir = joinpath(root, id)
    f_run, f_met = joinpath(dir, "run.toml"), joinpath(dir, "metrics.toml")
    if !(isfile(f_run) && isfile(f_met))
      push!(incomplete, id)
      continue
    end
    row = flatten(TOML.parsefile(f_run))
    merge!(row, flatten(TOML.parsefile(f_met)))
    row["path"] = dir
    push!(rows, row)
  end
  sort!(rows; by=r -> string(get(r, "run.timestamp", "")))
  isempty(incomplete) || @info "Ejecuciones sin registro completo (fallidas o en curso): $(join(incomplete, ", "))"
  if write && !isempty(rows)
    cols = sort(unique(Iterators.flatten(keys.(rows))))
    table = Dict(c => [get(r, c, missing) for r in rows] for c in cols)
    mkpath(joinpath(datadir, "index"))
    write_csv(joinpath(datadir, "index", "runs.csv"), table; first=["run.id"])
  end
  rows
end

"Lee el índice (`datadir/index/runs.csv`) como vector de filas `Dict(columna => valor)`."
read_index(datadir=default_datadir()) = read_csv(joinpath(datadir, "index", "runs.csv"))

end # module
