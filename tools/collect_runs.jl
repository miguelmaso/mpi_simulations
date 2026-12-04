# Regenera el índice de ejecuciones: una fila por carpeta data/runs/<id>/ → data/index/runs.csv
#
#   julia --project=tools tools/collect_runs.jl
#
# La carpeta de datos es $MPISIM_DATA o <repo>/data. El índice se puede borrar y regenerar
# cuando se quiera: la fuente de verdad son las carpetas de runs/.
using HyperFEMDistributed.Runs

rows = collect_runs()
println(length(rows), " ejecuciones → ", joinpath(default_datadir(), "index", "runs.csv"))
