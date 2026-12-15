# Convenciones comunes a todos los gráficos: eje de procesos y colores.
using Plots
default(mswidth=0, lw=2)

# Un color por magnitud, el mismo en todos los gráficos
const COLORS = let c = palette(:default)
  Dict("assembly" => c[1], "solver_setup" => c[2], "solve" => c[3], "rest" => :gray70,
       "total" => :black, "problem" => c[3], "base" => c[2], "hwm" => c[1],
       "triad" => c[4], "copy" => c[5], "matmult" => c[3], "ksp" => c[2], "reference" => :black)
end

"""
    procs_plot(d; ylabel, title, kwargs...) -> Plot

Gráfico vacío con el eje de procesos, igual para todos: escala numérica (log2 si hay más de 16
procesos), una marca por cada p medido y franjas según el tipo de núcleo que se añade.
"""
function procs_plot(d; ylabel, title, ymax, kwargs...)
  ps = d.ps
  logx = maximum(ps) > 16
  mid(a, b) = logx ? sqrt(a * b) : (a + b) / 2          # frontera entre dos p consecutivos
  inner = [mid(ps[i], ps[i+1]) for i in 1:length(ps)-1]
  edges = logx ? [ps[1] / 1.4; inner; ps[end] * 1.4] : [ps[1] - 0.5; inner; ps[end] + 0.5]
  plt = plot(; xlabel="procesos", ylabel, title, xticks=(ps, string.(ps)), ylims=(0, 1.15 * ymax),
             xscale=logx ? :log2 : :identity, xlims=(edges[1], edges[end]), kwargs...)
  i, block = 1, 0
  while i <= length(ps)
    j = i
    while j < length(ps) && d.last_core[j+1] == d.last_core[i]
      j += 1
    end
    x0, x1 = edges[i], edges[j+1]
    plot!(plt, [x0, x1, x1, x0], [0, 0, 1.15ymax, 1.15ymax]; seriestype=:shape, lw=0,
          color=:gray, alpha=isodd(block) ? 0.15 : 0.05, label="")
    annotate!(plt, mid(x0, x1), 1.15ymax, text(d.last_core[i], 7, :gray40, :bottom))
    i, block = j + 1, block + 1
  end
  plt
end

"Ancho de las barras para cada p, proporcional a p en escala logarítmica."
bar_widths(ps) = maximum(ps) > 16 ? 0.4 .* ps : fill(0.7, length(ps))
