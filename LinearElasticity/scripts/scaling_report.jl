# Informe de escalabilidad fuerte de un estudio, leído del índice de ejecuciones.
#
#   julia --project=. scripts/scaling_report.jl <estudio>            # último barrido del estudio
#   julia --project=. scripts/scaling_report.jl <estudio> <barrido>  # un barrido concreto
#   julia --project=. scripts/scaling_report.jl <estudio> all        # todos (última ejecución por p)
#
# Regenera el índice, imprime la tabla y guarda en data/figures/:
#   <estudio>__<barrido>.png   4 paneles: tiempo por fase, eficiencias, iteraciones, memoria
#   <estudio>__<barrido>.txt   la tabla
ENV["GKSwstype"] = "100"  # GR sin ventana (también en servidores sin pantalla)
include(joinpath(@__DIR__, "..", "src", "Runs.jl"))
using .Runs
using Printf
using Plots
default(mswidth=0, lw=2)

study = ARGS[1]
rows = filter(r -> get(r, "run.study", "") == study, collect_runs())
isempty(rows) && error("no hay ejecuciones del estudio \"$study\"")
sweeps = unique(string.(get.(rows, "run.sweep", "")))
sweep = length(ARGS) > 1 ? ARGS[2] : last(sort(sweeps))
sweep == "all" || (rows = filter(r -> string(get(r, "run.sweep", "")) == sweep, rows))
isempty(rows) && error("el estudio \"$study\" no tiene el barrido \"$sweep\" (hay: $(join(sweeps, ", ")))")

# Última ejecución por número de procesos (las filas vienen ordenadas por fecha)
byp = Dict(r["env.nprocs"] => r for r in rows)
ps = sort(collect(keys(byp)))
R = [byp[p] for p in ps]
col(k) = [Float64(coalesce(get(r, k, missing), NaN)) for r in R]
r1 = R[1]

# --- Tabla --------------------------------------------------------------------
phases = ["assembly" => "ensamblaje", "solver_setup" => "setup PC", "solve" => "solve"]
T = Dict(k => col("time.$k.max") for (k, _) in phases)
total = col("time.total")
its = col("solver.iterations")
tit = col("solver.t_per_iteration")
copx = col("solver.pc.operator_complexity")
hwm = col("memory.hwm.sum") ./ 2^30
base = col("memory.rss.start.sum") ./ 2^30
p0 = ps[1]
eff(t) = t[1] * p0 ./ (t .* ps)
cores = [string(get(r, "cpu.summary", "")) for r in R]

ndofs = Int(r1["problem.ndofs"])
fmtvec(x) = x isa AbstractVector ? join(x, "×") : replace(string(x), ";" => "×")  # del índice CSV: "a;b;c"
title = @sprintf("%s · %s · orden %s · %s celdas · %d GDL", study, sweep, r1["params.order"],
                 fmtvec(r1["params.cells"]), ndofs)
io = IOBuffer()
println(io, title)
println(io, @sprintf("%4s %5s %5s │ %8s %8s %8s %8s │ %6s %6s %6s %6s %6s │ %8s %8s │ %s",
  "p", "iters", "C_op", "ensamb", "setup", "solve", "total", "E_ens", "E_set", "E_sol", "E_it", "E_tot",
  "pico GiB", "kB/GDL", "núcleos"))
println(io, "─"^124)
for i in eachindex(ps)
  println(io, @sprintf("%4d %5d %5.2f │ %8.3f %8.3f %8.3f %8.3f │ %6.2f %6.2f %6.2f %6.2f %6.2f │ %8.2f %8.1f │ %s",
    ps[i], its[i], copx[i], T["assembly"][i], T["solver_setup"][i], T["solve"][i], total[i],
    eff(T["assembly"])[i], eff(T["solver_setup"])[i], eff(T["solve"])[i], eff(tit)[i], eff(total)[i],
    hwm[i], col("memory.bytes_per_dof")[i] / 1e3, cores[i]))
end
println(io, "\nTiempos en s (máximo entre ranks). E = eficiencia respecto a p = $p0; E_it = del tiempo por iteración.")
println(io, "C_op = complejidad de operador de GAMG (Σ nnz de todos los niveles / nnz del nivel fino).")
println(io, "Pico = suma entre ranks de VmHWM; incluye la base de Julia + paquetes (≈ $(round(base[1] / p0; digits=2)) GiB por rank).")
report = String(take!(io))
print(report)

# --- Figura -------------------------------------------------------------------
xt = (1:length(ps), ["$p\n$(replace(c, " " => "\n"))" for (p, c) in zip(ps, cores)])
x = 1:length(ps)

# Tiempo por fase: barras apiladas (x categórico: p no equiespaciado)
rest = total .- sum(T[k] for (k, _) in phases)
stack = [T["assembly"], T["solver_setup"], T["solve"], rest]
labels = [last.(phases); "resto"]
colors = [palette(:default)[1:3]; :gray70]            # mismo color por fase en todos los paneles
p_time = plot(; xlabel="procesos / núcleos", ylabel="tiempo [s]", title="Tiempo por fase",
  xticks=xt, legend=:topright)
for k in length(stack):-1:1
  bar!(p_time, x, sum(stack[1:k]); label=labels[k], color=colors[k], bar_width=0.7, lw=0)
end

p_eff = plot(; xlabel="procesos / núcleos", ylabel="eficiencia", title="Eficiencia (ref. p = $p0)",
  xticks=xt, ylims=(0, max(1.2, 1.1 * maximum(maximum(eff(T[k])) for (k, _) in phases))),
  legend=:bottomleft)
for (i, (k, name)) in enumerate(phases)
  plot!(p_eff, x, eff(T[k]); label=name, marker=:circle, color=colors[i])
end
plot!(p_eff, x, eff(tit); label="solve por iteración", marker=:diamond, ls=:dash, color=colors[3])
plot!(p_eff, x, eff(total); label="total", marker=:circle, lw=3, color=:black)
hline!(p_eff, [1.0]; label="", ls=:dot, lw=1, color=:gray)

p_its = plot(x, its; marker=:circle, label="", xticks=xt, ylims=(0, maximum(its) * 1.2),
  xlabel="procesos / núcleos", ylabel="iteraciones", title="Iteraciones del solver")

p_mem = plot(x, hwm; marker=:circle, label="pico total", xticks=xt, ylims=(0, maximum(hwm) * 1.15),
  xlabel="procesos / núcleos", ylabel="memoria [GiB]", title="Memoria (suma entre ranks)",
  legend=:topleft)
plot!(p_mem, x, base; marker=:square, label="base Julia + paquetes", ls=:dash)
plot!(p_mem, x, hwm .- base; marker=:diamond, label="pico − base (problema)")

fig = plot(p_time, p_eff, p_its, p_mem; layout=(2, 2), size=(1300, 900), margin=6Plots.mm,
  plot_title=title, plot_titlefontsize=11)
outdir = joinpath(default_datadir(), "figures")
mkpath(outdir)
name = "$(study)__$(sweep)"
savefig(fig, joinpath(outdir, name * ".png"))
write(joinpath(outdir, name * ".txt"), report)
println("Guardado: ", joinpath(outdir, name * ".png"))
