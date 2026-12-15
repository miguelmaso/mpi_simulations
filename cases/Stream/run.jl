# Uso:
#   ../../tools/mpiexecjl -n 4 -bind-to core --project=. julia -t 1 run.jl
#
# Opciones:
#   --n N                elementos por vector y por rank
#   --ntimes k           repeticiones de cada kernel
# Registro: --run-id, --study, --sweep, --tag, --no-record (como en LinearElasticity)
include(joinpath(@__DIR__, "src", "Stream.jl"))
using .Stream

function parse_args(args)
  kw = Dict{Symbol,Any}()
  i = 1
  while i <= length(args)
    a = args[i]
    if a == "--n"
      kw[:n] = parse(Int, args[i+1]); i += 2
    elseif a == "--ntimes"
      kw[:ntimes] = parse(Int, args[i+1]); i += 2
    elseif a == "--run-id"
      kw[:run_id] = args[i+1]; i += 2
    elseif a == "--study"
      kw[:study] = args[i+1]; i += 2
    elseif a == "--sweep"
      kw[:sweep] = args[i+1]; i += 2
    elseif a == "--tag"
      push!(get!(kw, :tags, String[]), args[i+1]); i += 2
    elseif a == "--no-record"
      kw[:record] = false; i += 1
    else
      error("argumento desconocido: $a")
    end
  end
  return kw
end

main_mpi(; parse_args(ARGS)...)
