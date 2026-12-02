# Ejecución en un solo proceso emulando 4 subdominios (sin mpiexec):
#   julia --project=. scripts/debug.jl
include(joinpath(@__DIR__, "..", "src", "LinearElasticityMPI.jl"))
using .LinearElasticityMPI
main_debug((2, 2, 1); write_vtk=false)
