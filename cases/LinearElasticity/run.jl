# Uso:
#   ../../tools/mpiexecjl -n 4 --project=. julia -t 1 run.jl
#   ../../tools/mpiexecjl -n 4 --project=. julia -t 1 run.jl --cells 80 8 8 --parts 2 2 1 --nullspace --assembler kernels
#
# -t 1: un solo hilo de Julia, sin el hilo interactivo que Julia ≥ 1.12 crea por
# defecto. Con ese hilo, PETSc provoca un segmentation fault al cerrar el proceso.
#
# Opciones:
#   --cells nx ny nz     número de elementos
#   --parts px py pz     partición (prod = nº de procesos); por defecto (nprocs,1,1)
#   --order k            orden de los elementos
#   --assembler gridap|kernels   ensamblar con Gridap (por defecto) o con HyperFEMKernels
#   --nullspace          pasar los modos de sólido rígido a GAMG
#   --blocksize 3|1      3: nodos completos (por defecto); 1: caso general
#   --vtk                escribir los campos en VTK (en <run>/fields/)
#
# Registro (ver src/Runs.jl): cada ejecución medida escribe data/runs/<run_id>/
#   --run-id id          identificador (por defecto, uno nuevo); lo pone el lanzador de barridos
#   --study nombre       estudio al que pertenece (por defecto "adhoc")
#   --sweep id           barrido dentro del estudio
#   --tag t              etiqueta libre (repetible)
#   --no-record          no escribir registro
include(joinpath(@__DIR__, "src", "LinearElasticity.jl"))
using .LinearElasticity
using Gridap: AffineFEOperator
using HyperFEMKernels: AffineKernelOperator

const ASSEMBLERS = Dict("gridap" => AffineFEOperator, "kernels" => AffineKernelOperator)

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
    elseif a == "--assembler"
      kw[:assembler] = ASSEMBLERS[args[i+1]]; i += 2
    elseif a == "--nullspace"
      kw[:nullspace] = true; i += 1
    elseif a == "--blocksize"
      kw[:blocksize] = parse(Int, args[i+1]); i += 2
    elseif a == "--vtk"
      kw[:vtk] = true; i += 1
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

args = parse_args(ARGS)
warmup_mpi(; args...)   # compilación JIT fuera de las medidas
main_mpi(; args...)
