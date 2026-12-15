# Informe de escalabilidad fuerte de un estudio, leído del índice de ejecuciones.
#
#   julia --project=tools tools/scaling_report.jl <estudio>            # último barrido del estudio
#   julia --project=tools tools/scaling_report.jl <estudio> <barrido>  # un barrido concreto
#   julia --project=tools tools/scaling_report.jl <estudio> all        # todos (última ejecución por p)
#
# Regenera el índice, imprime la tabla y guarda en data/figures/:
#   <estudio>__<barrido>.png   6 paneles: tiempo por fase, eficiencias, iteraciones, memoria, ancho de banda, % de STREAM
#   <estudio>__<barrido>.txt   la tabla
ENV["GKSwstype"] = "100"  # GR sin ventana (también en servidores sin pantalla)
using HyperFEMDistributed.Runs
using Printf
using Plots
default(mswidth=0, lw=2)

study = ARGS[1]
all_rows = collect_runs()
rows = filter(r -> get(r, "run.study", "") == study, all_rows)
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
bw_mat = col("bandwidth.matmult_gbs")
bw_ksp = col("bandwidth.ksp_solve_gbs")
# Último barrido de STREAM en la misma máquina (caso Stream), para comparar
host = string(r1["env.host"])
stream = filter(r -> r["case.name"] == "Stream" && r["env.host"] == host && r["run.sweep"] != "", all_rows)
isempty(stream) || filter!(r -> r["run.sweep"] == maximum(s["run.sweep"] for s in stream), stream)
sort!(stream; by=r -> r["env.nprocs"])
function stream_at(p)
  i = findfirst(r -> r["env.nprocs"] == p, stream)
  i === nothing ? NaN : Float64(stream[i]["stream.triad_gbs"])
end
pct = 100 .* bw_mat ./ stream_at.(ps)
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
println(io, @sprintf("%4s %5s %5s │ %8s %8s %8s %8s │ %6s %6s %6s %6s %6s │ %8s %8s │ %12s %8s │ %s",
  "p", "iters", "C_op", "ensamb", "setup", "solve", "total", "E_ens", "E_set", "E_sol", "E_it", "E_tot",
  "pico GiB", "kB/GDL", "MatMult GB/s", "%STREAM", "núcleos"))
println(io, "─"^150)
for i in eachindex(ps)
  println(io, @sprintf("%4d %5d %5.2f │ %8.3f %8.3f %8.3f %8.3f │ %6.2f %6.2f %6.2f %6.2f %6.2f │ %8.2f %8.1f │ %12.1f %8.0f │ %s",
    ps[i], its[i], copx[i], T["assembly"][i], T["solver_setup"][i], T["solve"][i], total[i],
    eff(T["assembly"])[i], eff(T["solver_setup"])[i], eff(T["solve"])[i], eff(tit)[i], eff(total)[i],
    hwm[i], col("memory.bytes_per_dof")[i] / 1e3, bw_mat[i], pct[i], cores[i]))
end
println(io, "\nTiempos en s (máximo entre ranks). E = eficiencia respecto a p = $p0; E_it = del tiempo por iteración.")
println(io, "C_op = complejidad de operador de GAMG (Σ nnz de todos los niveles / nnz del nivel fino).")
println(io, "Pico = suma entre ranks de VmHWM; incluye la base de Julia + paquetes (≈ $(round(base[1] / p0; digits=2)) GiB por rank).")
println(io, "MatMult GB/s = ancho de banda efectivo estimado del SpMV (cota inferior: valores + índices); ",
        "%STREAM = frente a STREAM Triad con el mismo p ",
        isempty(stream) ? "(no hay STREAM de $host: lanzar un estudio del caso Stream)." :
        "en $host ($(stream[1]["run.study"]), $(stream[1]["run.sweep"])).")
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

# Ancho de banda: p numérico (STREAM tiene sus propios p)
p_bw = plot(; xlabel="procesos", ylabel="GB/s", title="Ancho de banda de memoria", legend=:topleft,
  xticks=ps)
triad = [r["stream.triad_gbs"] for r in stream]
if !isempty(stream)
  plot!(p_bw, [r["env.nprocs"] for r in stream], triad; label="STREAM Triad (máquina)", color=:black, ls=:dash)
end
plot!(p_bw, ps, bw_mat; marker=:circle, label="MatMult (efectivo)", color=colors[3])
plot!(p_bw, ps, bw_ksp; marker=:diamond, label="KSPSolve (efectivo)", color=colors[2])
plot!(p_bw; ylims=(0, 1.15 * maximum(filter(isfinite, [bw_mat; bw_ksp; triad]))))

p_pct = plot(x, pct; marker=:circle, label="", xticks=xt, color=colors[3],
  ylims=(0, max(110, 1.1 * maximum(filter(isfinite, [pct; 0.0])))),
  xlabel="procesos / núcleos", ylabel="% de STREAM Triad", title="MatMult frente al techo de memoria")
hline!(p_pct, [100]; label="", ls=:dot, color=:gray)

fig = plot(p_time, p_eff, p_its, p_mem, p_bw, p_pct; layout=(3, 2), size=(1300, 1300), margin=6Plots.mm,
  plot_title=title, plot_titlefontsize=11)
outdir = joinpath(default_datadir(), "figures")
mkpath(outdir)
name = "$(study)__$(sweep)"
savefig(fig, joinpath(outdir, name * ".png"))
write(joinpath(outdir, name * ".txt"), report)
println("Guardado: ", joinpath(outdir, name * ".png"))
