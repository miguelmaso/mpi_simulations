# Un gráfico por función. Cada uno recibe los datos de un barrido `d` (ver report.jl) y devuelve
# su figura y las columnas que aporta a la tabla.
#
#   d.rows        ejecuciones, una por p            d.ps         número de procesos
#   d.last_core   núcleo que se añade con cada p
#
# Gráfico nuevo: escribir `panel_x(d) -> (; plot, columns, note)` y añadirlo a PANELS.
include("axes.jl")

"Un campo de todas las ejecuciones como vector de reales (`NaN` donde no hay dato)."
column(rows, k) = [Float64(coalesce(get(r, k, missing), NaN)) for r in rows]
has(rows, k) = any(isfinite, column(rows, k))
peak(vs...) = maximum(filter(isfinite, reduce(vcat, vs)); init=0.0)

const PHASES = ["assembly" => "ensamblaje", "solver_setup" => "setup PC", "solve" => "solve"]
phase_time(d, k) = column(d.rows, "time.$k.max")

"Tiempo por fase (máximo entre ranks), en barras apiladas."
function panel_time(d)
  total = column(d.rows, "time.total")
  T = [phase_time(d, k) for (k, _) in PHASES]
  stack = [T; [total .- sum(T)]]
  names = [first.(PHASES); "rest"]
  labels = [last.(PHASES); "resto"]
  plt = procs_plot(d; ylabel="tiempo [s]", title="Tiempo por fase", ymax=peak(total), legend=:topright)
  for k in length(stack):-1:1
    bar!(plt, d.ps, sum(stack[1:k]); label=labels[k], color=COLORS[names[k]],
         bar_width=bar_widths(d.ps), lw=0)
  end
  (; plot=plt, columns=["ensamb s" => T[1], "setup s" => T[2], "solve s" => T[3], "total s" => total],
     note="Tiempos: máximo entre ranks.")
end

"Pasos del ensamblaje con HyperFEMKernels (máximo entre ranks)."
function panel_assembly_steps(d)
  steps = ["operator" => "operador y patrón", "allocate" => "reservar matriz", "fill" => "integrar", "extract" => "extraer filas"]
  T = [column(d.rows, "time.assembly_steps.$k") for (k, _) in steps]
  plt = procs_plot(d; ylabel="tiempo [s]", title="Pasos del ensamblaje", ymax=peak(sum(T)), legend=:topright)
  for k in length(T):-1:1
    bar!(plt, d.ps, sum(T[1:k]); label=last(steps[k]), bar_width=bar_widths(d.ps), lw=0)
  end
  (; plot=plt, columns=["operador s" => T[1], "reservar s" => T[2], "integrar s" => T[3], "extraer s" => T[4]],
     note="Al reensamblar solo se repiten integrar y extraer.")
end

"Eficiencia del escalado fuerte respecto al menor p."
function panel_efficiency(d)
  eff(t) = t[1] * d.ps[1] ./ (t .* d.ps)
  E = [eff(phase_time(d, k)) for (k, _) in PHASES]
  Eit = eff(column(d.rows, "solver.t_per_iteration"))
  Etot = eff(column(d.rows, "time.total"))
  plt = procs_plot(d; ylabel="eficiencia", title="Eficiencia (ref. p = $(d.ps[1]))",
                   ymax=max(1.0, peak(E..., Eit, Etot)), legend=:bottomleft)
  for (e, (k, name)) in zip(E, PHASES)
    plot!(plt, d.ps, e; label=name, marker=:circle, color=COLORS[k])
  end
  plot!(plt, d.ps, Eit; label="solve por iteración", marker=:diamond, ls=:dash, color=COLORS["solve"])
  plot!(plt, d.ps, Etot; label="total", marker=:circle, lw=3, color=COLORS["total"])
  hline!(plt, [1.0]; label="", ls=:dot, lw=1, color=:gray)
  (; plot=plt, columns=["E_ens" => E[1], "E_set" => E[2], "E_sol" => E[3], "E_it" => Eit, "E_tot" => Etot],
     note="E = eficiencia respecto a p = $(d.ps[1]); E_it = del tiempo por iteración.")
end

"Iteraciones del solver."
function panel_iterations(d)
  its = column(d.rows, "solver.iterations")
  plt = procs_plot(d; ylabel="iteraciones", title="Iteraciones del solver", ymax=peak(its), legend=false)
  plot!(plt, d.ps, its; marker=:circle, color=COLORS["solve"])
  (; plot=plt, columns=["iters" => its, "C_op" => column(d.rows, "solver.pc.operator_complexity")],
     note="C_op = complejidad de operador de GAMG (Σ nnz de todos los niveles / nnz del nivel fino).")
end

"Memoria pico sumada entre ranks, separando la base de Julia."
function panel_memory(d)
  hwm = column(d.rows, "memory.hwm.sum") ./ 2^30
  base = column(d.rows, "memory.rss.start.sum") ./ 2^30
  plt = procs_plot(d; ylabel="memoria [GiB]", title="Memoria (suma entre ranks)", ymax=peak(hwm), legend=:topleft)
  plot!(plt, d.ps, hwm; marker=:circle, label="pico total", color=COLORS["hwm"])
  plot!(plt, d.ps, base; marker=:square, ls=:dash, label="base Julia + paquetes", color=COLORS["base"])
  plot!(plt, d.ps, hwm .- base; marker=:diamond, label="pico − base (problema)", color=COLORS["problem"])
  (; plot=plt, columns=["pico GiB" => hwm, "base GiB" => base,
                        "kB/GDL" => column(d.rows, "memory.bytes_per_dof") ./ 1e3],
     note="Pico = suma entre ranks de VmHWM; incluye la base de Julia + paquetes.")
end

# Magnitudes de ancho de banda: se dibujan las que tenga el caso
const BANDWIDTHS = [
  ("stream.triad_gbs", "Triad", "triad", :circle), ("stream.copy_gbs", "Copy", "copy", :square),
  ("bandwidth.matmult_gbs", "MatMult", "matmult", :circle), ("bandwidth.ksp_solve_gbs", "KSPSolve", "ksp", :diamond)]

function bandwidth_panel(d; per_process)
  scale(v, ps) = per_process ? v ./ ps : v
  series = [(scale(column(d.rows, k), d.ps), name, c, m) for (k, name, c, m) in BANDWIDTHS if has(d.rows, k)]
  isempty(series) && error("el estudio no tiene medidas de ancho de banda")
  plt = procs_plot(d; ylabel=per_process ? "GB/s por proceso" : "GB/s",
                   title="Ancho de banda de memoria" * (per_process ? " por proceso" : ""),
                   ymax=peak(first.(series)...), legend=per_process ? :topright : :bottomright)
  for (v, name, c, m) in series
    plot!(plt, d.ps, v; label=name, marker=m, color=COLORS[c])
  end
  columns = [name * (per_process ? "/p" : " GB/s") => v for (v, name, _, _) in series]
  note = has(d.rows, "bandwidth.matmult_gbs") ?
    "MatMult, KSPSolve = ancho de banda efectivo estimado (cota inferior: valores + índices)." :
    "Bytes contados como en STREAM, sin write-allocate: el bus mueve más (ver docs/medidas_y_datos.md)."
  (; plot=plt, columns, note)
end

"Ancho de banda de memoria agregado."
panel_bandwidth(d) = bandwidth_panel(d; per_process=false)
"Ancho de banda de memoria que le toca a cada proceso."
panel_bandwidth_per_process(d) = bandwidth_panel(d; per_process=true)

# Nombre en los estudios (`report = [...]`) → función
const PANELS = Dict(
  "time" => panel_time,
  "assembly_steps" => panel_assembly_steps,
  "efficiency" => panel_efficiency,
  "iterations" => panel_iterations,
  "memory" => panel_memory,
  "bandwidth" => panel_bandwidth,
  "bandwidth_per_process" => panel_bandwidth_per_process,
)
