# Uso:
#   ./mpiexecjl -n 4 --project=. julia -t 1 scripts/run.jl
#   ./mpiexecjl -n 4 --project=. julia -t 1 scripts/run.jl --cells 80 8 8 --parts 2 2 1 --nullspace
#
# -t 1: un solo hilo de Julia, sin el hilo interactivo que Julia ≥ 1.12 crea por
# defecto. Con ese hilo, PETSc provoca un segmentation fault al cerrar el proceso.
#
# Opciones:
#   --cells nx ny nz     número de elementos
#   --parts px py pz     partición (prod = nº de procesos); por defecto (nprocs,1,1)
#   --order k            orden de los elementos
#   --solver petsc|julia
#   --nullspace          pasar los modos de sólido rígido a GAMG
#   --blocksize 3|1      3: nodos completos (por defecto); 1: caso general
#   --csv fichero        añadir una fila con los tiempos a este CSV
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
    elseif a == "--nullspace"
      kw[:nullspace] = true; i += 1
    elseif a == "--blocksize"
      kw[:blocksize] = parse(Int, args[i+1]); i += 2
    elseif a == "--csv"
      kw[:csv] = args[i+1]; i += 2
    else
      error("argumento desconocido: $a")
    end
  end
  return kw
end

args = parse_args(ARGS)
warmup_mpi(; args...)   # compilación JIT fuera de las medidas
main_mpi(; args...)
