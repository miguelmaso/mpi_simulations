# Near-null space y block size para CG + GAMG sobre matrices distribuidas.
#
# Mismos nombres que HyperFEM (src/Solvers/KrylovSolvers.jl y ext/HyperFEMPETScExt.jl),
# cuya versión es solo serie: near_nullspace, _rigid_modes, _orthonormal,
# _set_nullspace!, _set_blocksize!. Este fichero es la versión distribuida.

"""
Modos de sólido rígido de un campo vectorial de `nc` componentes en `dim` dimensiones, como funciones
de x; las rotaciones son alrededor de `xc`.
"""
function _rigid_modes(nc::Int, dim::Int, xc=zero(VectorValue{dim,Float64}))
  e(c) = VectorValue(ntuple(i -> i == c ? 1.0 : 0.0, nc))
  modes = Any[x -> e(c) for c in 1:nc]                     # traslaciones
  if nc == dim == 2
    push!(modes, x -> (y = x - xc; VectorValue(-y[2], y[1])))   # rotación
  elseif nc == dim == 3
    for (a, b) in ((1, 2), (1, 3), (2, 3))                  # rotaciones en los planos a–b
      push!(modes, x -> (y = x - xc; y[a] * e(b) - y[b] * e(a)))
    end
  end
  modes
end

"""
    near_nullspace(U; nc=3, dim=3) -> Vector{PVector}

Near-null space de la matriz ensamblada sobre el espacio (distribuido) `U`: los modos de sólido
rígido interpolados en `U`, restringidos a los DOFs libres y ortonormalizados. Las componentes
con condición de Dirichlet quedan fuera de los vectores, así que vale para cualquier condición de
contorno (nodos completos o máscaras por componente) y cualquier numeración de DOFs.

Las rotaciones se centran en el centroide de los nodos libres: así ya son casi ortogonales a
las traslaciones y la ortonormalización no cancela cifras.
"""
function near_nullspace(U; nc=3, dim=3)
  interp(f) = get_free_dof_values(interpolate(f, U))
  T = [interp(f) for f in _rigid_modes(nc, dim)[1:nc]]    # traslaciones
  xc = nc == dim ? _centroid(T, interp(identity)) : zero(VectorValue{dim,Float64})
  _orthonormal([T; [interp(f) for f in _rigid_modes(nc, dim, xc)[nc+1:end]]])
end

"""
Centroide de los nodos libres: media de la coordenada c sobre los DOFs libres de la componente c,
`(tc · X) / (tc · tc)` con `tc` la traslación en c y `X` las coordenadas nodales. No depende de la
numeración de los DOFs.
"""
_centroid(T, X) = VectorValue(ntuple(c -> dot(T[c], X) / dot(T[c], T[c]), length(T)))

"""
Base ortonormal de los vectores `B` (Gram–Schmidt modificado con productos escalares distribuidos),
descartando los que se anulan en los DOFs libres (p. ej. una traslación impedida por completo).
"""
function _orthonormal(B)
  Q = eltype(B)[]
  for b in B
    v = copy(b)
    for q in Q
      v .-= dot(q, v) .* q
    end
    nv = norm(v)
    nv > 1e-10 * norm(b) && push!(Q, v ./= nv)
  end
  isempty(Q) && error("near_nullspace: todos los modos se anulan en los DOFs libres")
  Q
end

"Coordenadas (x, y, z consecutivas) de los nodos de los DOFs libres de `U`."
node_coordinates(U) = get_free_dof_values(interpolate(identity, U))

"Copia `v` en la partición de columnas de `A` y lo convierte en vector PETSc con block size `bs`."
function _petsc_vector(v, A, bs=1)
  x = pzeros(partition(axes(A, 2)))
  copy!(x, v)
  X = convert(PETScVector, x)
  bs == 1 || @check_error_code PETSC.VecSetBlockSize(X.vec[], PETSC.PetscInt(bs))
  X
end

"""
    _set_nullspace!(B, N)

Asigna el near-null space a la matriz PETSc `B` (`MatSetNearNullSpace`):
- `N::Vector{PETScVector}`: modos explícitos de [`near_nullspace`](@ref) (caso general).
- `N::PETScVector`: coordenadas nodales con block size 3; PETSc construye y ortonormaliza los 6
  modos (`MatNullSpaceCreateRigidBody`). Solo vale si los 3 DOFs de cada nodo son consecutivos y
  las condiciones de contorno fijan nodos completos.
"""
function _set_nullspace!(B, N::Vector{<:PETScVector})
  nsp = Ref{PETSC.MatNullSpace}()
  @check_error_code PETSC.MatNullSpaceCreate(N[1].comm, PETSC.PETSC_FALSE, length(N), [v.vec[] for v in N], nsp)
  @check_error_code PETSC.MatSetNearNullSpace(B, nsp[])
  @check_error_code PETSC.MatNullSpaceDestroy(nsp)  # la matriz guarda su propia referencia
end

function _set_nullspace!(B, coords::PETScVector)
  nsp = Ref{PETSC.MatNullSpace}()
  @check_error_code PETSC.MatNullSpaceCreateRigidBody(coords.vec[], nsp)
  @check_error_code PETSC.MatSetNearNullSpace(B, nsp[])
  @check_error_code PETSC.MatNullSpaceDestroy(nsp)
end

"""
    _set_blocksize!(B, bs)

Block size de la matriz PETSc `B` (`MatSetBlockSize`): con `bs = 3` GAMG agrega nodos en vez de
DOFs sueltos. Exige nodos completos (sin máscaras de Dirichlet por componente); `1` no hace nada.
"""
_set_blocksize!(B, bs) = bs == 1 || @check_error_code PETSC.MatSetBlockSize(B, PETSC.PetscInt(bs))

"""
    petsc_nullspace(U, A, bs)

Near-null space de `A` en formato PETSc: con `bs = 3`, las coordenadas nodales para
`MatNullSpaceCreateRigidBody`; con `bs = 1`, los modos explícitos de [`near_nullspace`](@ref).
"""
petsc_nullspace(U, A, bs) =
  bs == 3 ? _petsc_vector(node_coordinates(U), A, 3) : [_petsc_vector(m, A) for m in near_nullspace(U)]

"""
    ksp_setup(ksp, bs, N)

Callback que GridapPETSc ejecuta tras `KSPSetOperators` y antes de `KSPSetUp`: block size y
near-null space (`N` de [`petsc_nullspace`](@ref) o `nothing`), historia del residuo y opciones de
la línea de comandos. Uso: `PETScLinearSolver(ksp -> ksp_setup(ksp, bs, N))`.
"""
function ksp_setup(ksp, bs, N)
  Amat = Ref{PETSC.Mat}()
  Pmat = Ref{PETSC.Mat}()
  @check_error_code PETSC.KSPGetOperators(ksp[], Amat, Pmat)
  _set_blocksize!(Pmat[], bs)
  N === nothing || _set_nullspace!(Pmat[], N)
  set_residual_history(ksp[])
  @check_error_code PETSC.KSPSetFromOptions(ksp[])
end
