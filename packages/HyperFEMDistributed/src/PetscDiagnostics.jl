# Diagnóstico de PETSc para el registro de cada ejecución:
#   ksp_view.txt    KSPView: configuración del solver y jerarquía de GAMG (niveles, tamaños, complejidad)
#   petsc_log.txt   PetscLogView: tiempo, flops, mensajes y reducciones por evento
#   residuals.csv   historia del residuo de las iteraciones de Krylov
# y su lectura a métricas (parse_ksp_view, parse_log_view).
#
# El log de PETSc acumula todo el proceso (también el calentamiento JIT). La ejecución medida se
# mete en su propia etapa ("measured") y solo se leen los eventos de esa etapa.
#
# GridapPETSc no envuelve estas funciones: se llaman por su símbolo en la librería cargada.

petsc_fn(name::Symbol) = dlsym(GridapPETSc.libpetsc_handle[], name)

"""
    petsc_init(options::String)

Inicializa PETSc con `options` (una sola vez por proceso: PETSc no admite reinicializarse y se
finaliza al salir de Julia) y activa su registro de eventos para `petsc_log.txt`.
"""
function petsc_init(options::AbstractString)
  GridapPETSc.Initialized() && return
  GridapPETSc.Init(args=split(options))
  @check_error_code ccall(petsc_fn(:PetscLogDefaultBegin), PETSC.PetscErrorCode, ())
end

const MEASURED_STAGE = Ref{Cint}(-1)

"Abre la etapa de PETSc de la ejecución medida (la registra la primera vez)."
function petsc_stage_push()
  if MEASURED_STAGE[] < 0
    st = Ref{Cint}()
    @check_error_code ccall(petsc_fn(:PetscLogStageRegister), PETSC.PetscErrorCode,
                            (Cstring, Ptr{Cint}), "measured", st)
    MEASURED_STAGE[] = st[]
  end
  @check_error_code ccall(petsc_fn(:PetscLogStagePush), PETSC.PetscErrorCode, (Cint,), MEASURED_STAGE[])
end

petsc_stage_pop() = @check_error_code ccall(petsc_fn(:PetscLogStagePop), PETSC.PetscErrorCode, ())

"Escribe con un visor ASCII de PETSc en `path` (solo escribe el rank 0; llamada colectiva)."
function with_ascii_viewer(f, path)
  viewer = Ref{PETSC.PetscViewer}()
  @check_error_code ccall(petsc_fn(:PetscViewerASCIIOpen), PETSC.PetscErrorCode,
                          (MPI.Comm, Cstring, Ptr{PETSC.PetscViewer}), MPI.COMM_WORLD, path, viewer)
  try
    f(viewer[])
  finally
    @check_error_code ccall(petsc_fn(:PetscViewerDestroy), PETSC.PetscErrorCode,
                            (Ptr{PETSC.PetscViewer},), viewer)
  end
end

write_ksp_view(ksp, path) = with_ascii_viewer(v -> @check_error_code(PETSC.KSPView(ksp, v)), path)

write_log_view(path) = with_ascii_viewer(path) do v
  @check_error_code ccall(petsc_fn(:PetscLogView), PETSC.PetscErrorCode, (PETSC.PetscViewer,), v)
end

"Pide a PETSc que guarde la historia del residuo (array propio de PETSc, se reinicia en cada solve)."
function set_residual_history(ksp)
  @check_error_code ccall(petsc_fn(:KSPSetResidualHistory), PETSC.PetscErrorCode,
                          (PETSC.KSP, Ptr{PETSC.PetscReal}, Int, PETSC.PetscBool),
                          ksp, C_NULL, PETSC.PETSC_DECIDE, PETSC.PETSC_TRUE)
end

function get_residual_history(ksp)
  a = Ref{Ptr{PETSC.PetscReal}}()
  n = Ref{Int}()
  @check_error_code ccall(petsc_fn(:KSPGetResidualHistory), PETSC.PetscErrorCode,
                          (PETSC.KSP, Ptr{Ptr{PETSC.PetscReal}}, Ptr{Int}), ksp, a, n)
  n[] > 0 && a[] != C_NULL ? Float64.(copy(unsafe_wrap(Array, a[], n[]))) : Float64[]
end

# ---------------------------------------------------------------------------
# Lectura de las salidas de texto
# ---------------------------------------------------------------------------

const NUM = raw"([-+]?[\d.]+(?:[eE][-+]?\d+)?)"

"""
    parse_ksp_view(text) -> Dict

Tipo de KSP y PC y, si es multigrid (GAMG), número de niveles, complejidades de malla y de
operador, y filas y nnz de cada nivel (del más grueso al más fino, en el orden en que PETSc los
imprime).
"""
function parse_ksp_view(text)
  out = Dict{String,Any}()
  m = match(r"KSP Object:.*\n\s+type: (\S+)", text);  m === nothing || (out["ksp_type"] = m[1])
  m = match(r"PC Object:.*\n\s+type: (\S+)", text);   m === nothing || (out["pc_type"] = m[1])
  m = match(Regex("Complexity:\\s+grid = $NUM\\s+operator = $NUM"), text)
  if m !== nothing
    out["grid_complexity"] = parse(Float64, m[1])
    out["operator_complexity"] = parse(Float64, m[2])
  end
  m = match(r"levels=(\d+)", text);  m === nothing || (out["levels"] = parse(Int, m[1]))
  # Cada nivel de MG imprime "Down solver (pre-smoother) on level k" (o "Coarse grid solver --
  # level 0") seguido del operador: "rows=..., cols=..." y "total: nonzeros=...".
  rows, nnzs = Int[], Int[]
  for blk in split(text, r"(?=Coarse grid solver|Down solver \(pre-smoother\) on level)")[2:end]
    mr = match(r"rows=(\d+)", blk)
    mn = match(r"total: nonzeros=(\d+)", blk)
    (mr === nothing || mn === nothing) && continue
    push!(rows, parse(Int, mr[1])); push!(nnzs, parse(Int, mn[1]))
  end
  if !isempty(rows)
    out["level_rows"] = rows
    out["level_nnz"] = nnzs
  end
  out
end

"""
    parse_log_view(text; stage="measured", events=...) -> Dict

Para los eventos pedidos de la etapa `stage` del PetscLogView: número de llamadas, tiempo máximo
y cociente máx/mín entre ranks (desequilibrio), flops máximos por rank, mensajes, longitud media
de mensaje (bytes), reducciones y Mflop/s totales.
"""
function parse_log_view(text; stage="measured",
                        events=(# solve: SpMV, suavizado, productos escalares (reducciones), halo
                                "KSPSolve", "PCApply", "MatMult", "MatResidual", "MatMultAdd",
                                "MatMultTranspose", "VecTDot", "VecNorm", "VecAXPY", "VecAYPX",
                                "VecScatterEnd",
                                # setup de GAMG: grafo, agregación, prolongador, operadores gruesos
                                "PCSetUp", "PCGAMGCreateG", "MatCreateGraph", "MatCoarsen",
                                "MatMatMultSym", "MatMatMultNum", "MatPtAPSymbolic",
                                "MatPtAPNumeric", "MatAssemblyEnd"))
  out = Dict{String,Any}()
  i = findfirst(Regex("--- Event Stage \\d+: $stage"), text)
  i === nothing && return out
  sec = text[last(i)+1:end]
  j = findfirst(r"--- Event Stage|-{20,}|\n\nObject Type", sec)
  j === nothing || (sec = sec[1:first(j)-1])
  for line in split(sec, '\n')
    f = split(line)
    length(f) == 21 && f[1] in events || continue
    v = tryparse.(Float64, f[2:end])
    any(isnothing, v) && continue
    # Count(max, ratio) Time(max, ratio) Flop(max, ratio) Mess AvgLen Reduct %T%F%M%L%R(global)
    # %T%F%M%L%R(etapa) Mflop/s
    out[f[1]] = Dict("count" => Int(v[1]), "time_max" => v[3], "time_ratio" => v[4],
                     "flop_max" => v[5], "messages" => v[7], "msg_avg_len" => v[8],
                     "reductions" => v[9], "mflops" => v[20])
  end
  out
end

# ---------------------------------------------------------------------------
# Interfaz para los casos
# ---------------------------------------------------------------------------

"""
    ksp_info(ksp) -> (iterations, converged_reason, residual_norm, residuals)

Iteraciones, motivo de convergencia (`KSPConvergedReason`: > 0 convergió, < 0 divergió), norma
del residuo final e historia del residuo (si se pidió con `ksp_setup`).
"""
function ksp_info(ksp)
  its = Ref{PETSC.PetscInt}()
  @check_error_code PETSC.KSPGetIterationNumber(ksp, its)
  rnorm = Ref{PETSC.PetscReal}()
  @check_error_code PETSC.KSPGetResidualNorm(ksp, rnorm)
  reason = Ref{Cint}()
  @check_error_code ccall(petsc_fn(:KSPGetConvergedReason), PETSC.PetscErrorCode,
                          (PETSC.KSP, Ptr{Cint}), ksp, reason)
  (; iterations=Int(its[]), converged_reason=Int(reason[]), residual_norm=Float64(rnorm[]),
     residuals=get_residual_history(ksp))
end

"""
    write_petsc_diagnostics(ksp, dir)

Escribe `ksp_view.txt` y `petsc_log.txt` en `dir`. Colectiva: la llaman todos los ranks y solo
escribe el rank 0. Llamar después de `petsc_stage_pop()`.
"""
function write_petsc_diagnostics(ksp, dir)
  mkpath(dir)
  write_ksp_view(ksp, joinpath(dir, "ksp_view.txt"))
  write_log_view(joinpath(dir, "petsc_log.txt"))
end

"""
    effective_bandwidth(events) -> Dict

Ancho de banda de memoria efectivo (GB/s, agregado entre ranks) estimado a partir de los Mflop/s
de PETSc. Un producto matriz-vector AIJ hace 2 flops por nnz y lee al menos el valor (8 B) y el
índice de columna (`sizeof(PetscInt)`) de cada nnz: `bytes_per_flop = (8 + sizeof(PetscInt)) / 2`.
Ignora vectores y punteros de fila, así que es una **cota inferior** del tráfico real. Se aplica a
`MatMult` (el SpMV puro) y a `KSPSolve` (dominado por SpMV: suavizadores, residuos, MatMult).
Comparar con STREAM Triad dice si el solve ya está limitado por la memoria.
"""
function effective_bandwidth(events)
  bpf = (8 + sizeof(PETSC.PetscInt)) / 2
  out = Dict{String,Any}("bytes_per_flop" => bpf)
  for (ev, key) in (("MatMult", "matmult_gbs"), ("KSPSolve", "ksp_solve_gbs"))
    haskey(events, ev) && (out[key] = events[ev]["mflops"] * 1e6 * bpf / 1e9)
  end
  out
end

"""
    read_petsc_diagnostics(dir; residuals=Float64[]) -> Dict

Lee `ksp_view.txt` y `petsc_log.txt` de `dir` y devuelve las métricas para `metrics.toml`:
`"pc"` (jerarquía de GAMG), `"petsc"` (eventos), `"bandwidth"` (ancho de banda efectivo, ver
[`effective_bandwidth`](@ref)) y `"petsc_matrices_bytes"` (memoria estimada de
todas las matrices de la jerarquía: AIJ con PetscInt de 8 B, 8 B valor + 8 B columna por nnz +
punteros de fila). Con `residuals`, escribe también `residuals.csv`.
"""
function read_petsc_diagnostics(dir; residuals=Float64[])
  out = Dict{String,Any}()
  f_ksp, f_log = joinpath(dir, "ksp_view.txt"), joinpath(dir, "petsc_log.txt")
  if isfile(f_ksp)
    pc = parse_ksp_view(read(f_ksp, String))
    out["pc"] = pc
    haskey(pc, "level_nnz") &&
      (out["petsc_matrices_bytes"] = 16 * sum(pc["level_nnz"]) + 8 * sum(pc["level_rows"]))
  end
  if isfile(f_log)
    ev = parse_log_view(read(f_log, String))
    out["petsc"] = ev
    out["bandwidth"] = effective_bandwidth(ev)
  end
  isempty(residuals) || write_csv(joinpath(dir, "residuals.csv"),
    Dict("iteration" => collect(0:length(residuals)-1), "residual" => residuals); first=["iteration"])
  out
end
