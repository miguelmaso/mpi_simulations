# Uso:
#   mpiexecjl -n 4 --project=. julia scripts/run.jl
#   mpiexecjl -n 4 --project=. julia scripts/run.jl --cells 80 8 8 --parts 2 2 1 --solver julia
include(joinpath(@__DIR__, "..", "src", "LinearElasticityMPI.jl"))
using .LinearElasticityMPI

function parse_args(args)
  kw = Dict{Symbol,Any}()
  i = 1
  while i <= length(args)
    a = args[i]
    if a == "--cells"
      kw[:cells] = Tuple(parse.(Int, args[i+1:i+3])); i += 4
    elseif a == "--parts"
      kw[:parts] = Tuple(parse.(Int, args[i+1:i+3])); i += 4
    elseif a == "--order"
      kw[:order] = parse(Int, args[i+1]); i += 2
    elseif a == "--solver"
      kw[:solver] = Symbol(args[i+1]); i += 2
    elseif a == "--no-vtk"
      kw[:write_vtk] = false; i += 1
    else
      error("argumento desconocido: $a")
    end
  end
  return kw
end

main_mpi(; parse_args(ARGS)...)
