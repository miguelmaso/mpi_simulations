# Informe de un estudio: la tabla y los gráficos que pide su TOML, leídos del índice de ejecuciones.
#
#   julia --project=tools tools/report.jl studies/strong_q2_beam.toml                    # último barrido
#   julia --project=tools tools/report.jl studies/strong_q2_beam.toml 20261204-154254    # uno concreto
#
# Del estudio usa:
#   report = ["time", "memory"]       gráficos (los disponibles, en plots/panels.jl)
#   reference = "stream_laptop"       opcional: estudio de STREAM con el que comparar
#
# Aquí se eligen los datos y se compone; cómo se dibuja cada gráfico está en plots/.
# Guarda data/figures/<estudio>__<barrido>.{png,txt}. No lanza nada: para eso, sweep.jl.
ENV["GKSwstype"] = "100"  # GR sin ventana (también en servidores sin pantalla)
using HyperFEMDistributed.Runs
using Printf
using TOML
include(joinpath(@__DIR__, "plots", "panels.jl"))

# --- Argumentos ---------------------------------------------------------------
1 <= length(ARGS) <= 2 || error("uso: tools/report.jl <estudio.toml> [barrido]")
spec = TOML.parsefile(ARGS[1])
names = get(spec, "report", String[])
isempty(names) && error("el estudio no declara gráficos: report = [...]")
unknown = setdiff(names, keys(PANELS))
isempty(unknown) || error("gráficos desconocidos: $(join(unknown, ", ")). Hay: $(join(sort(collect(keys(PANELS))), ", "))")

# --- Datos --------------------------------------------------------------------
"Último barrido de `rows` (los identificadores son fechas)."
last_sweep(rows) = isempty(rows) ? "" : maximum(string(get(r, "run.sweep", "")) for r in rows)

"Filas de un barrido, una por número de procesos y ordenadas."
sweep_rows(rows, sweep) =
  sort(filter(r -> string(get(r, "run.sweep", "")) == sweep, rows); by=r -> r["env.nprocs"])

"Núcleo del último rank de una ejecución: el que se añade con ese p."
function last_core(r)
  k = last(sort(read_csv(joinpath(r["path"], "ranks.csv")); by=x -> x["rank"]))
  replace(core_summary([k["core_type"]], [k["max_mhz"]]), r"×\d+" => "")
end

index = collect_runs()
of_study(s) = filter(r -> get(r, "run.study", "") == s, index)
sweep = length(ARGS) == 2 ? ARGS[2] : last_sweep(of_study(spec["study"]))
rows = sweep_rows(index, sweep)
isempty(rows) && error("no hay ejecuciones de $(spec["study"])" * (isempty(sweep) ? "" : ", barrido $sweep"))
study = rows[1]["run.study"]
host = rows[1]["env.host"]
ref_study = get(spec, "reference", "")
ref_rows = filter(r -> r["env.host"] == host, of_study(ref_study))
ref_sweep = last_sweep(ref_rows)
reference = sweep_rows(ref_rows, ref_sweep)
d = (; rows, ps=[r["env.nprocs"] for r in rows], last_core=last_core.(rows), reference)

panels = [PANELS[n](d) for n in names]

# --- Tabla --------------------------------------------------------------------
fmt(v) = isnan(v) ? "–" : v == round(v) && abs(v) < 1e6 ? string(Int(v)) : @sprintf("%.*f", abs(v) < 10 ? 2 : 1, v)
title = join(filter(!isempty, [study, sweep, string(host)]), " · ")
haskey(rows[1], "problem.ndofs") && (title *= " · orden $(rows[1]["params.order"]) · " *
  "$(join(rows[1]["params.cells"], "×")) celdas · $(rows[1]["problem.ndofs"]) GDL")
profiles(rs) = unique(string(get(r, "machine.power_profile", "sin registrar")) for r in rs)

io = IOBuffer()
println(io, title)
header = "   p"; lines = [lpad(p, 4) for p in d.ps]
for panel in panels
  global header *= " │"; lines .*= " │"
  for (name, v) in panel.columns
    w = max(length(name), maximum(length.(fmt.(v)))) + 1
    global header *= lpad(name, w); lines .*= lpad.(fmt.(v), w)
  end
end
println(io, header, " │ núcleos\n", "─"^(length(header) + 10))
foreach((l, r) -> println(io, l, " │ ", r["cpu.summary"]), lines, rows)
println(io)
foreach(n -> println(io, n), unique(p.note for p in panels))
println(io, "Perfil de energía: $(join(profiles(rows), ", ")).")
if !isempty(ref_study)
  println(io, isempty(reference) ? "Referencia: no hay ejecuciones de $ref_study en $host." :
    "Referencia: $ref_study, $ref_sweep; perfil de energía: $(join(profiles(reference), ", ")).")
end
report = String(take!(io))
print(report)

# --- Figura -------------------------------------------------------------------
plots_ = Any[p.plot for p in panels]
ncols = min(2, length(plots_))
nrows = cld(length(plots_), ncols)
while length(plots_) < nrows * ncols
  push!(plots_, plot(; framestyle=:none))
end
fig = plot(plots_...; layout=(nrows, ncols), size=(620ncols, 430nrows + 40), margin=5Plots.mm,
           plot_title=title, plot_titlefontsize=ncols == 1 ? 7 : 11)
outdir = joinpath(default_datadir(), "figures")
mkpath(outdir)
name = "$(study)__$(sweep)"
savefig(fig, joinpath(outdir, name * ".png"))
write(joinpath(outdir, name * ".txt"), report)
println("Guardado: ", joinpath(outdir, name * ".png"))
