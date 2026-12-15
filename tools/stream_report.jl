# Informe de un estudio de STREAM: ancho de banda de memoria frente al número de procesos.
#
#   julia --project=tools tools/stream_report.jl <estudio>            # último barrido del estudio
#   julia --project=tools tools/stream_report.jl <estudio> <barrido>  # un barrido concreto
#
# Regenera el índice, imprime la tabla y guarda data/figures/<estudio>__<barrido>.{png,txt}
ENV["GKSwstype"] = "100"  # GR sin ventana (también en servidores sin pantalla)
using HyperFEMDistributed.Runs
using Printf
using Plots
default(mswidth=0, lw=2)

study = ARGS[1]
rows = filter(r -> get(r, "run.study", "") == study, collect_runs())
isempty(rows) && error("no hay ejecuciones del estudio \"$study\"")
sweep = length(ARGS) > 1 ? ARGS[2] : maximum(string(r["run.sweep"]) for r in rows)
filter!(r -> string(r["run.sweep"]) == sweep, rows)
isempty(rows) && error("el estudio \"$study\" no tiene el barrido \"$sweep\"")
sort!(rows; by=r -> r["env.nprocs"])

ps = [r["env.nprocs"] for r in rows]
copyb = [r["stream.copy_gbs"] for r in rows]
triad = [r["stream.triad_gbs"] for r in rows]
perrank = [r["stream.triad_gbs_per_rank"] for r in rows]
cores = [r["cpu.summary"] for r in rows]
# Núcleo del último rank: el que se añade con cada p
last_core = map(rows) do r
  k = last(sort(read_csv(joinpath(r["path"], "ranks.csv")); by=x -> x["rank"]))
  replace(core_summary([k["core_type"]], [k["max_mhz"]]), r"×\d+" => "")
end

# --- Tabla --------------------------------------------------------------------
title = "$study · $sweep · $(rows[1]["env.host"]) · $(rows[1]["machine.cpu_model"])"
io = IOBuffer()
println(io, title)
println(io, @sprintf("%4s │ %10s %10s %12s │ %s", "p", "Copy GB/s", "Triad GB/s", "Triad/rank", "núcleos"))
println(io, "─"^80)
for i in eachindex(ps)
  println(io, @sprintf("%4d │ %10.1f %10.1f %12.1f │ %s", ps[i], copyb[i], triad[i], perrank[i], cores[i]))
end
println(io, "\nPerfil de energía: ", join(unique(string(get(r, "machine.power_profile", "?")) for r in rows), ", "), ".")
println(io, "Bytes contados como en STREAM, sin write-allocate: el bus mueve más (ver docs/medidas_y_datos.md).")
report = String(take!(io))
print(report)

# --- Figura -------------------------------------------------------------------
"Sombrea los tramos de p según el tipo de núcleo que se añade (P, E, LP-E...)."
function shade!(plt)
  i, block = 1, 0
  while i <= length(ps)
    j = i
    while j < length(ps) && last_core[j+1] == last_core[i]
      j += 1
    end
    vspan!(plt, [ps[i] - 0.5, ps[j] + 0.5]; color=:gray, alpha=isodd(block) ? 0.15 : 0.05, label="")
    annotate!(plt, (ps[i] + ps[j]) / 2, 0, text(last_core[i], 8, :bottom))
    i, block = j + 1, block + 1
  end
end

p1 = plot(; xlabel="procesos", ylabel="GB/s", title="Ancho de banda agregado",
  legend=:topleft, ylims=(0, 1.15 * maximum([triad; copyb])), xticks=ps)
shade!(p1)
plot!(p1, ps, triad; marker=:circle, label="Triad")
plot!(p1, ps, copyb; marker=:square, label="Copy", ls=:dash)
p2 = plot(; xlabel="procesos", ylabel="GB/s por proceso", title="Triad por proceso",
  legend=false, ylims=(0, 1.15 * maximum(perrank)), xticks=ps)
shade!(p2)
plot!(p2, ps, perrank; marker=:circle)
fig = plot(p1, p2; layout=(1, 2), size=(1200, 450), margin=5Plots.mm,
  plot_title=title, plot_titlefontsize=11)
outdir = joinpath(default_datadir(), "figures")
mkpath(outdir)
name = "$(study)__$(sweep)"
savefig(fig, joinpath(outdir, name * ".png"))
write(joinpath(outdir, name * ".txt"), report)
println("Guardado: ", joinpath(outdir, name * ".png"))
