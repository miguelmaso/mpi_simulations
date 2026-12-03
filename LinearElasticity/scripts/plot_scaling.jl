# Gráfica de escalabilidad fuerte a partir de timings.csv de strong_scaling.sh.
#
#   julia --project=. scripts/plot_scaling.jl results/scaling/strong_<fecha>
#   julia --project=. scripts/plot_scaling.jl results/scaling/strong_<fecha> 1:8
#
# Argumentos: carpeta del barrido y, opcionalmente, rango de procesos a mostrar.
# Guarda <carpeta>/scaling.png con dos paneles:
#   - izquierda: tiempo de cada fase apilado (área) frente al nº de procesos
#   - derecha:   eficiencia de cada fase, E = T(p0)·p0 / (T(p)·p), con p0 el menor p mostrado
ENV["GKSwstype"] = "100"  # GR sin ventana (también en servidores sin pantalla)
using Plots
default(mswidth=0, lw=2)

folder = ARGS[1]
prange = length(ARGS) > 1 ? range(parse.(Int, split(ARGS[2], ':'))...) : 1:typemax(Int)

# --- Lectura del CSV ----------------------------------------------------------
lines = filter(!isempty, readlines(joinpath(folder, "timings.csv")))
header = split(lines[1], ',')
rows = [Dict(zip(header, split(l, ','))) for l in lines[2:end]]
rows = Dict(parse(Int, r["nprocs"]) => r for r in rows)   # última fila por p
ps = sort(filter(in(prange), collect(keys(rows))))
col(name) = [parse(Float64, rows[p][name]) for p in ps]

# --- Tiempos por fase ---------------------------------------------------------
# model, fe_spaces y postprocess son del orden de ms: se agrupan en "resto"
phases = ["ensamblaje" => col("t_assembly"),
          "setup GAMG" => col("t_solver_setup"),
          "solve CG"   => col("t_solve"),
          "resto"      => col("t_model") .+ col("t_fe_spaces") .+ col("t_postprocess")]
total = col("t_total")

p_times = areaplot(ps, reduce(hcat, last.(phases));
  labels=permutedims(first.(phases)), fillalpha=0.8,
  xlabel="procesos", ylabel="tiempo [s]", title="Tiempo por fase",
  xticks=ps, legend=:topright)

# --- Eficiencias ----------------------------------------------------------------
p0 = first(ps)
eff(t) = t[1] * p0 ./ (t .* ps)
p_eff = plot(ps, eff(col("t_assembly")); label="ensamblaje", marker=:circle)
plot!(p_eff, ps, eff(col("t_solver_setup")); label="setup GAMG", marker=:circle)
plot!(p_eff, ps, eff(col("t_solve")); label="solve CG", marker=:circle)
plot!(p_eff, ps, eff(total); label="total", marker=:circle, lw=3, color=:black)
hline!(p_eff, [1.0]; label="ideal", ls=:dash, lw=1, color=:gray)
plot!(p_eff; xlabel="procesos", ylabel="eficiencia", title="Eficiencia (ref. p = $p0)",
  xticks=ps, ylims=(0, 1.1), legend=:bottomleft)

# --- Figura -------------------------------------------------------------------
r = rows[p0]
info = "$(r["nx"])×$(r["ny"])×$(r["nz"]), orden $(r["order"]), $(r["ndofs"]) DOFs"
fig = plot(p_times, p_eff; layout=(1, 2), size=(1200, 450), margin=5Plots.mm,
  plot_title=basename(normpath(folder)) * "  —  " * info, plot_titlefontsize=11)
out = joinpath(folder, "scaling.png")
savefig(fig, out)
println("Guardado: ", out)
