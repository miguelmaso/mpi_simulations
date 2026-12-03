# Resumen de escalabilidad fuerte a partir del CSV de strong_scaling.sh.
#   julia scripts/summarize_scaling.jl results/scaling/strong_<fecha>/timings.csv
# Calcula speedup S = T(p0)/T(p) * p0 y eficiencia E = S/p para cada fase,
# usando como referencia el menor p del barrido (normalmente p0 = 1).
using Printf

function read_csv(path)
  lines = filter(!isempty, readlines(path))
  header = split(lines[1], ',')
  rows = [Dict(zip(header, split(l, ','))) for l in lines[2:end]]
  return rows
end

path = only(ARGS)
rows = read_csv(path)
num(r, k) = parse(Float64, r[k])

phases = ["t_assembly", "t_solver_setup", "t_solve", "t_total"]
ps = sort(unique(parse.(Int, getindex.(rows, "nprocs"))))
# si un p aparece varias veces (relanzamientos), se queda la última fila
best = Dict(parse(Int, r["nprocs"]) => Dict(k => num(r, k) for k in [phases; "iterations"]) for r in rows)
p0 = first(ps)

println("Archivo: ", path)
println("DOFs: ", rows[1]["ndofs"], "   malla: ", rows[1]["nx"], "×", rows[1]["ny"], "×", rows[1]["nz"],
        "   orden: ", rows[1]["order"], "   nullspace: ", rows[1]["nullspace"])
println()
@printf("%4s %6s │ %9s %9s %9s %9s │ %7s %6s │ %7s %6s │ %7s %6s\n",
        "p", "iters", "assembly", "setup", "solve", "total",
        "S_asm", "E_asm", "S_solv", "E_solv", "S_tot", "E_tot")
println("─"^108)
for p in ps
  b = best[p]
  S(k) = best[p0][k] / b[k] * p0
  @printf("%4d %6d │ %9.3f %9.3f %9.3f %9.3f │ %7.2f %6.2f │ %7.2f %6.2f │ %7.2f %6.2f\n",
          p, b["iterations"], b["t_assembly"], b["t_solver_setup"], b["t_solve"], b["t_total"],
          S("t_assembly"), S("t_assembly") / p,
          S("t_solve"), S("t_solve") / p,
          S("t_total"), S("t_total") / p)
end
println("\nTiempos en s (máximo entre ranks). S = speedup, E = eficiencia.")
