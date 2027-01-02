export restart_fields!, restart_flux!
export flux!, update_nueff!, inverse_diagonal!, H!, correct_velocity!

## UPDATE EFFECTIVE VISCOSITY

function update_nueff!(nueff, nu, turb_model)
    if typeof(turb_model) <: Laminar
        launch!(update_nueff_laminar!, length(nueff), nu, nueff)
    else
        launch!(update_nueff_turbulent!, length(nueff), nu, turb_model.nutf, nueff)
    end
end

@kernel function update_nueff_laminar!(nu, nueff)
    i = @index(Global)

    @inbounds begin
        nueff[i] = nu[i]
    end
end

@kernel function update_nueff_turbulent!(nu, νtf, nueff)
    i = @index(Global)

    @inbounds begin
        nueff[i] = nu[i] + νtf[i]
    end
end


## FLUX CALCULATION

"""
    flux!(mdotf, φf::FaceView[, rhof])

Fills the bound face values `φf` (`interpolate!(φf)`), then the face flux `mdotf = φf⋅S_f`
(times `rhof` when given).
"""
flux!(phif::FaceScalarField, v::FaceView) = (interpolate!(v); flux!(phif, v.result))
flux!(phif::FS, v::FaceView, rhof::FS) where FS<:FaceScalarField = (interpolate!(v); flux!(phif, v.result, rhof))

function flux!(phif::FS, psif::FV) where {FS<:FaceScalarField,FV<:FaceVectorField}
    launch!(flux_kernel!, length(phif), phif, psif, psif.mesh.faces)
end

@kernel function flux_kernel!(phif, psif, faces)
    i = @index(Global)

    @uniform begin
        (; values) = phif
    end

    @inbounds begin
        (; area, normal) = faces[i]
        Sf = area * normal
        values[i] = psif[i] ⋅ Sf
    end
end

function flux!(phif::FS, psif::FV, rhof::FS) where {FS<:FaceScalarField,FV<:FaceVectorField}
    launch!(_flux!, length(phif), phif, psif, rhof, psif.mesh.faces)
end

@kernel function _flux!(phif, psif, rhof, faces)
    i = @index(Global)

    @uniform begin
        (; values) = phif
    end

    @inbounds begin
        (; area, normal) = faces[i]
        Sf = area * normal
        values[i] = (psif[i] ⋅ Sf) * rhof[i]
    end
end


volumes(mesh) = [mesh.cells[i].volume for i ∈ eachindex(mesh.cells)]

# INVERSE DIAGONAL CALCULATION

# SIMPLEC (simple!, csimple!): rDt = V/(a_P + Σ a_N) does not shrink with the velocity relaxation
# like rD = V/a_P; rows whose sum is not clearly positive keep rD; ghosts stale until the exchange
function consistent_inverse_diagonal!(rDt, rD, U_eqn::Equation)
    (; A, diag_nz) = U_eqn.eqn.equation
    nzval, colval, rowptr = get_sparse_fields(A)
    launch!(_consistent_inverse_diagonal!, length(rDt),
        rDt, rD, nzval, rowptr, diag_nz, rDt.mesh.cells)
    exchange!(rDt)
end

@kernel function _consistent_inverse_diagonal!(rDt, rD, nzval, rowptr, diag_nz, cells)
    i = @index(Global)
    @inbounds begin
        rowsum = zero(eltype(nzval))
        for k ∈ rowptr[i]:(rowptr[i+1] - 1)
            rowsum += nzval[k]
        end
        aP = nzval[diag_nz[i]]
        rDt[i] = rowsum > aP/1000 ? cells[i].volume/rowsum : rD[i]
    end
end

# Face part of the consistent correction, ρ_f (rDt - rD)_f (p_N - p_P) gDiff_f, with the face
# coefficient of the pressure Laplacian; boundary faces use the owner cell and the boundary
# pressure in pf. rhof = nothing for incompressible (volumetric) fluxes.
function consistent_flux!(mdotf, rhof, rDt, rD, p, pf, config)
    (; faces, boundary_cellsID, face_gDiff) = p.mesh
    launch!(_consistent_flux!, length(mdotf),
        mdotf, rhof, rDt, rD, p, pf, faces, boundary_cellsID, face_gDiff)
end

@kernel function _consistent_flux!(mdotf, rhof, rDt, rD, p, pf, faces, boundary_cellsID, face_gDiff)
    fID = @index(Global)
    @uniform begin
        n_bfaces = length(boundary_cellsID)
    end
    @inbounds begin
        (; ownerCells, weight) = faces[fID]
        rho = _face_rho(rhof, fID, weight)
        if fID <= n_bfaces
            c = boundary_cellsID[fID]
            mdotf[fID] += rho*(rDt[c] - rD[c])*(pf[fID] - p[c])*face_gDiff[fID]
        else
            c1, c2 = ownerCells
            drD = weight*(rDt[c1] - rD[c1]) + (one(weight) - weight)*(rDt[c2] - rD[c2])
            mdotf[fID] += rho*drD*(p[c2] - p[c1])*face_gDiff[fID]
        end
    end
end

@inline _face_rho(rhof, fID, w) = rhof[fID]
@inline _face_rho(::Nothing, fID, w) = one(w)

# Cell part of the consistent correction, H/a_P + (rDt - rD) ∇p, so that U = Hv - rDt ∇p.
function consistent_H!(Hv, rDt, rD, ∇p, config)
    gradp = ∇p.result
    foreach_cell(rD) do i
        Hv[i] = Hv[i] + (rDt[i] - rD[i])*gradp[i]
    end
end

## TIME-CONSISTENT FACE FLUX
# The face flux interpolates H/a_P, whose old-time source rD·ρⁿUⁿ/Δt is a cell value; on interior
# and periodic faces it is moved towards rD_f·ṁⁿ/Δt, the face's own old flux (`_time_flux_weight`).
struct TimeFlux{F,V,W,M,P,T,O}
    mold::F     # ṁⁿ (mass flux of the time term's quantity)
    uold::V     # ρⁿUⁿ
    w::V        # scratch: rD·ρⁿUⁿ/Δt
    wf::W
    rDf::F
    phiw::F     # flux of the face-interpolated w
    phi::F
    mask::M     # faces corrected: interior and the owning faces of connections
    pairs::P    # (owning, partner) face IDs of the connections; the partner takes -correction
    dt::T       # [Δtⁿ]
    pold::O     # Crank-Nicolson: start-of-step pressure (`nothing` for other schemes)
end

# Crank-Nicolson: pressure of the last step, its cell gradient (as held in ddtⁿ) and their changes
struct OldPressure{S,C,V,F,L}
    state::S    # the Time operator's CNState (its clock holds c of the step)
    p::C        # pⁿ
    gradp::V    # ∇pⁿ (cell)
    dp::C       # pⁿ - pⁿ⁻¹
    dgradp::V   # ∇pⁿ - ∇pⁿ⁻¹
    phi::F      # scratch
    laplacian::L # scheme of the pressure Laplacian
end
_old_pressure(term, laplacian, mesh) = nothing
_old_pressure(term::Time{CrankNicolson,<:Discretise.CNState}, laplacian, mesh) = OldPressure(term.state,
    ScalarField(mesh), VectorField(mesh), ScalarField(mesh), VectorField(mesh), FaceScalarField(mesh), laplacian)

_transient(::Nothing) = false
_transient(t) = !(t.type isa Time{SteadyState})

# `nothing` for equations without a time derivative (steady solvers); `laplacian`: scheme of the pressure Laplacian
function TimeFlux(U_eqn::Equation, mesh, BCs, laplacian)
    _transient(U_eqn.time_term) || return nothing
    nb = length(mesh.boundary_cellsID)
    mask = zeros(Bool, length(mesh.faces))
    mask[nb+1:end] .= true
    parents, partners = _get_int(mesh)[], _get_int(mesh)[]
    for BC ∈ BCs
        c = connection(BC)
        isnothing(c) && continue
        IDs_range, face_map, _ = c
        mask[IDs_range] .= true
        append!(parents, IDs_range); append!(partners, Array(face_map))
    end
    backend = _get_backend(mesh)
    TimeFlux(FaceScalarField(mesh), VectorField(mesh), VectorField(mesh), FaceVectorField(mesh),
        FaceScalarField(mesh), FaceScalarField(mesh), FaceScalarField(mesh), adapt(backend, mask),
        (adapt(backend, parents), adapt(backend, partners)), [one(value_type(mesh))],
        _old_pressure(U_eqn.time_term.type, laplacian, mesh))
end

# old levels at the start of a step: face mass flux rhof*mdotf (`rhof` is `nothing` for a mass flux)
# and cell rho*U (`rho` is `nothing` for unit density); `pressure = (p, ∇p)` for Crank-Nicolson
begin_time_flux!(::Nothing, args...; kwargs...) = nothing
function begin_time_flux!(tf::TimeFlux, mdotf, U, rho, rhof, dt; pressure=nothing)
    store_old_pressure!(tf.pold, pressure)
    isnothing(rhof) ? copyto!(tf.mold.values, mdotf.values) :
        (@. tf.mold.values = rhof.values*mdotf.values)
    r = isnothing(rho) ? one(eltype(U.x.values)) : rho.values
    @. tf.uold.x.values = r*U.x.values
    @. tf.uold.y.values = r*U.y.values
    @. tf.uold.z.values = r*U.z.values
    tf.dt[1] = dt
    nothing
end

# the parts of the time flux that depend on rD alone, once per rD: the face flux of rD·ρⁿUⁿ/Δt, the face
# rD_f (a copy of the face coefficient `rDf` before any scaling) and the Crank-Nicolson old pressure flux
time_flux_coefficients!(::Nothing, rD, rDf, BCs, time) = nothing
function time_flux_coefficients!(tf::TimeFlux, rD, rDf, BCs, time)
    dt = eltype(rDf.values)(tf.dt[1])
    (; w, wf, uold, phiw) = tf
    @. w.x.values = rD.values*uold.x.values/dt
    @. w.y.values = rD.values*uold.y.values/dt
    @. w.z.values = rD.values*uold.z.values/dt
    interpolate!(wf, w)
    correct_boundaries!(wf, w, BCs, time, launch_config(wf))
    flux!(phiw, wf)
    copyto!(tf.rDf.values, rDf.values)
    old_pressure_flux!(tf.pold, tf, rD, BCs, time)
end

# in the face flux of the interpolated H/a_P, the old-time source by its face value rD_f·ṁⁿ/Δt;
# `rhof`: face density relating this volume flux to the mass flux ṁ (`nothing`: unit density)
time_flux!(::Nothing, args...; kwargs...) = nothing
function time_flux!(tf::TimeFlux, flux; rhof=nothing)
    dt = eltype(flux.values)(tf.dt[1])
    (; rDf, phiw, phi, mold, mask, pairs) = tf
    r = isnothing(rhof) ? one(dt) : rhof.values
    @. phi.values = ifelse(mask, _time_flux_weight(rDf.values, r, mold.values, phiw.values, dt)*
        (rDf.values*mold.values/dt - phiw.values), zero(dt))
    add_old_pressure_flux!(phi, tf.pold, mask)
    @. flux.values += phi.values
    parents, partners = pairs
    isempty(parents) || (@views flux.values[partners] .-= phi.values[parents])
    nothing
end

store_old_pressure!(::Nothing, pressure) = nothing
store_old_pressure!(::OldPressure, ::Nothing) = throw(ArgumentError(
    "begin_time_flux!: Crank-Nicolson needs the start-of-step pressure, pressure = (p, ∇p)"))
function store_old_pressure!(op::OldPressure, (p, ∇p))
    g, g0, dg = ∇p.result, op.gradp, op.dgradp
    @. op.dp.values = p.values - op.p.values
    @. dg.x.values = g.x.values - g0.x.values
    @. dg.y.values = g.y.values - g0.y.values
    @. dg.z.values = g.z.values - g0.z.values
    copyto!(op.p.values, p.values)
    copyto!(g0.x.values, g.x.values); copyto!(g0.y.values, g.y.values); copyto!(g0.z.values, g.z.values)
    nothing
end

# Crank-Nicolson: c·ddtⁿ in H/a_P holds -c∇pⁿ; interpolated, pⁿ enters the pressure equation by the
# wide Laplacian and an odd-even mode in time grows on non-orthogonal meshes. Half the step change
# of pⁿ takes the compact face gradient instead (Rhie-Chow); smooth pressures change by O(Δt²).
old_pressure_flux!(::Nothing, args...) = nothing
function old_pressure_flux!(op::OldPressure, tf, rD, BCs, time)
    iszero(op.state.clock.v[3]) && return nothing
    (; w, wf, rDf) = tf
    g = op.dgradp
    @. w.x.values = rD.values*g.x.values
    @. w.y.values = rD.values*g.y.values
    @. w.z.values = rD.values*g.z.values
    interpolate!(wf, w)
    correct_boundaries!(wf, w, BCs, time, launch_config(wf))
    flux!(op.phi, wf)
    compact_pressure_flux!(op.phi, op.dp, g, rDf, BCs, op.laplacian)
end

add_old_pressure_flux!(phi, ::Nothing, mask) = nothing
function add_old_pressure_flux!(phi, op::OldPressure, mask)
    F = eltype(phi.values)
    c = F(op.state.clock.v[3])
    iszero(c) && return nothing
    @. phi.values += ifelse(mask, c/2*op.phi.values, zero(F))
    nothing
end

# phif -= rD_f·(∇p)_f·S with the face gradient of the pressure Laplacian, whose scheme `laplacian` takes the
# explicit part of a Corrected() one from the cell gradient ∇p; on interior faces and the owning face of each connection
function compact_pressure_flux!(phif, p, ∇p, rDf, BCs, laplacian)
    mesh = p.mesh
    n_bfaces = length(mesh.boundary_cellsID)
    launch!(_compact_pressure_flux!, length(mesh.faces) - n_bfaces,
        phif, p, ∇p, rDf, mesh.face_gDiff, mesh.faces, mesh.cells, n_bfaces, laplacian)
    connection_loop!(_compact_pressure_pair!, BCs, phif, p, rDf)
end

@kernel function _compact_pressure_flux!(phif, p, ∇p, rDf, face_gDiff, faces, cells, n_bfaces, laplacian)
    i = @index(Global)
    fID = i + n_bfaces
    @inbounds begin
        cID1, cID2 = faces.ownerCells[fID]
        phif[fID] -= rDf[fID]*face_gDiff[fID]*(p[cID2] - p[cID1]) +
            _nonorthogonal_part(laplacian, faces[fID], cells, ∇p, rDf[fID])
    end
end

@inline _nonorthogonal_part(::Corrected, face, cells, ∇p, rDf) = nonorthogonal_flux(face, cells, ∇p, rDf)
@inline _nonorthogonal_part(::Orthogonal, face, cells, ∇p, rDf) = zero(rDf)

# the face coefficient of the connection's Laplacian
@inline function _compact_pressure_pair!(fID, pfID, cID, pcID, transform, faces, cells, phif, p, rDf)
    Ef_mag, Δ = connection_distance(faces, cells, fID, cID, pcID, transform)
    phif[fID] -= (rDf[fID]*Ef_mag)/Δ*(p[pcID] - p[cID])
end

# Carried in full, the face memory evolves the mismatch e = ṁⁿ - (ρU)ⁿ_f·S as e ← (ρ_f·rD_f/Δt)·e,
# which grows where a_P < ρV/Δt (Linear convection on graded meshes). θ_f = min(1, Δt/(ρ_f·rD_f))
# bounds that gain by one; c_f = 1 - min(|e|/|ṁⁿ|, 1) damps faces whose old and cell fluxes differ.
@inline function _time_flux_weight(rDf, rhof, m, phi, dt)
    e = m - phi*dt/rDf
    θ = min(one(dt), dt/(rhof*rDf))
    c = one(dt) - min(abs(e)/(abs(m) + eps(typeof(dt))^2), one(dt))
    θ*c
end

# ν_t and ν_eff of the current fields, for time schemes that extrapolate the explicit terms
explicit_terms(turbulenceModel, model, S, nueff, nu, time, config) = () -> begin
    eddy_viscosity!(turbulenceModel, model, S, time, config)
    update_nueff!(nueff, nu, model.turbulence)
end

"""
    inverse_diagonal!(rD, eqn)

`rD = V/a_P` from the diagonal of the assembled matrix of `eqn`; ghost cells are exchanged.
"""
inverse_diagonal!(rD::ScalarField, eqn::Equation) = (_inverse_diagonal_owned!(rD, eqn); exchange!(rD); nothing)

function _inverse_diagonal_owned!(rD, eqn::Equation)
    (; A, diag_nz) = eqn.eqn.equation
    nzval, colval, rowptr = get_sparse_fields(A)
    launch!(_inverse_diagonal!, length(rD), rD, nzval, colval, rowptr, diag_nz, rD.mesh.cells)
end

@kernel function _inverse_diagonal!(rD, nzval, colval, rowptr, diag_nz, cells)
    i = @index(Global)

    @uniform begin
        (; values) = rD
    end

    @inbounds begin
        idx = diag_nz[i]
        D = nzval[idx]
        (; volume) = cells[i]
        values[i] = volume / D
    end
end

# NEW SECTION: pressure correction

# rD = V/a_P and its face value, shared on the connections of `bcs`
function face_coefficient!(rDf, rD, U_eqn, bcs, tflux=nothing)
    inverse_diagonal!(rD, U_eqn)
    interpolate!(rDf, rD, Linear(), nothing, bcs)
    time_flux_coefficients!(tflux, rD, rDf, bcs, U_eqn.clock.time)
end

# the face flux from the unrelaxed pressure solution, the velocity from the relaxed one
function pressure_correction!(U, mdotf, Hv, rD, p_eqn, ∇p, config; final=false)
    correct_mass_flux!(mdotf, p_eqn, config)
    relax!(p_eqn; final)
    grad!(∇p)
    correct_velocity!(U, Hv, ∇p, rD)
end

## VELOCITY CORRECTION

# ghost U needs no exchange: Hv, ∇p and rD are exchanged and the update is pointwise
correct_velocity!(U, Hv, ∇p, rD) = launch!(_correct_velocity!, length(U), U, Hv, ∇p, rD)

@kernel function _correct_velocity!(U, Hv, ∇p, rD)
    i = @index(Global)

    @uniform begin
        Ux, Uy, Uz = U.x, U.y, U.z
        Hvx, Hvy, Hvz = Hv.x, Hv.y, Hv.z
        dpdx, dpdy, dpdz = ∇p.x, ∇p.y, ∇p.z
        rDvalues = rD.values
    end

    @inbounds begin
        rDvalues_i = rDvalues[i]
        Ux[i] = Hvx[i] - dpdx[i] * rDvalues_i
        Uy[i] = Hvy[i] - dpdy[i] * rDvalues_i
        Uz[i] = Hvz[i] - dpdz[i] * rDvalues_i
    end
end

"""
    H!(Hv, U_eqn)
    H!(Hv, rD, U_eqn)

`Hv = H/a_P` of the assembled momentum equation `U_eqn`, from the off-diagonal entries, the
source and the current velocity. The three-argument form also sets `rD = V/a_P` and exchanges
both in one message.
"""
H!(Hv, U_eqn::Equation) = (_H_owned!(Hv, U_eqn); exchange!(Hv); nothing)
function H!(Hv, rD::ScalarField, U_eqn::Equation)
    _inverse_diagonal_owned!(rD, U_eqn)
    _H_owned!(Hv, U_eqn)
    exchange!((rD, Hv))
    nothing
end

function _H_owned!(Hv, U_eqn::Equation)
    (; cells, cell_neighbours) = Hv.mesh
    (; A, bx, by, bz, diag_nz) = U_eqn.eqn.equation
    nzval, colval, rowptr = get_sparse_fields(A)
    launch!(_H!, length(cells), cells, cell_neighbours,
        nzval, rowptr, colval, diag_nz, bx, by, bz, U_eqn.unknown, Hv)
end

# Pressure correction kernel
@kernel function _H!(cells::AbstractArray{Cell{TF,SV,UR}}, cell_neighbours,
    nzval, rowptr, colval, diag_nz, bx, by, bz, U, Hv) where {TF,SV,UR}
    i = @index(Global)

    @uniform begin
        Ux, Uy, Uz = U.x, U.y, U.z
        Hx, Hy, Hz = Hv.x, Hv.y, Hv.z
    end

    sumx = zero(TF)
    sumy = zero(TF)
    sumz = zero(TF)

    @inbounds begin

        start_index = rowptr[i]
        end_index = rowptr[i+1] - 1
        for nzi ∈ start_index:end_index
            nID = colval[nzi]
            val = nzval[nzi]
            sumx += val * Ux[nID]
            sumy += val * Uy[nID]
            sumz += val * Uz[nID]
        end

        DIndex = diag_nz[i]

        # remove diagonal contribution
        D = nzval[DIndex]
        sumx -= D*Ux[i]
        sumy -= D*Uy[i]
        sumz -= D*Uz[i]

        rD = one(D)/D
        Hx[i] = (bx[i] - sumx)*rD
        Hy[i] = (by[i] - sumy)*rD
        Hz[i] = (bz[i] - sumz)*rD
    end
end

## GLOBAL REDUCTION SEAMS

# global_max seam: serial = identity, Distribute = MPI.Allreduce(max)
global_max(v, mesh) = v

# NEW SECTION: restart hooks

# cell state and loop position before the initial calculations, face flux after them; the
# distributed module implements both for results written with output=OpenFOAM()
restart_fields!(mesh, model, ::Nothing, config) = (0, nothing)
restart_fields!(mesh, model, restart, config) =
    error("restart is supported on a distributed mesh whose results were written with output=OpenFOAM()")
restart_flux!(mesh, mdotf, ::Nothing, config) = nothing
restart_flux!(mesh, mdotf, restart, config) = restart_fields!(mesh, nothing, restart, config)

# NEW SECTION: run continuation
# first-iteration flux of a new binding (a continued run keeps its own): the previous run!'s
# conservative flux when U and p are untouched since, otherwise built from U
function first_flux!(mdotf, momentum, mesh, args...)
    flux!(mdotf, args...)
    continue_flux!(mdotf, momentum, mesh)
end
continue_flux!(mdotf, momentum, mesh) = nothing
function continue_flux!(mdotf, momentum::ModelPhysics.regular, mesh)
    (; U, p, Umdot, pmdot) = momentum
    fresh = U.x.values == Umdot.x.values && U.y.values == Umdot.y.values &&
        U.z.values == Umdot.z.values && p.values == pmdot.values &&
        all(isfinite, momentum.mdotf.values)
    global_any(!fresh, mesh) && return nothing # all ranks rebuild if any rank cannot reuse
    copyto!(mdotf.values, momentum.mdotf.values)
    nothing
end

store_flux!(momentum, mdotf) = nothing
function store_flux!(momentum::ModelPhysics.regular, mdotf)
    (; U, p, Umdot, pmdot) = momentum
    copyto!(momentum.mdotf.values, mdotf.values)
    copyto!(Umdot.x.values, U.x.values); copyto!(Umdot.y.values, U.y.values)
    copyto!(Umdot.z.values, U.z.values); copyto!(pmdot.values, p.values)
    nothing
end

# NEW SECTION: distributed support
# Opt-in: a model without a distributed solve seam would silently solve per-rank blocks.
distributed_ready(::Any) = false
distributed_ready(::Nothing) = true                 # a model the case does not define
distributed_ready(::Incompressible) = true
distributed_ready(::Uniform) = true
distributed_ready(::Isothermal) = true
distributed_ready(::Conduction) = true
distributed_ready(::Laminar) = true
distributed_ready(::KOmega) = true
distributed_ready(::KOmegaSST) = true
distributed_ready(::WALE) = true
distributed_ready(A::Type{<:AbstractAlgorithm}, m) = distributed_ready(m)

function unready_models(A::Type{<:AbstractAlgorithm}, model::Physics)
    parts = (fluid=model.fluid, solid=model.solid, turbulence=model.turbulence, energy=model.energy)
    Tuple("the $(nameof(typeof(m))) $kind model" for (kind, m) ∈ pairs(parts) if !distributed_ready(A, m))
end

# Adds pconv_f p_f to mdotf with the face pressure of the scheme that discretises
# Divergence(pconv, p) in the pressure matrix, so mdotf is the flux the pressure equation balances.
# Boundary faces take the boundary pressure pf, as the matrix does.
function add_pressure_convection_flux!(mdotf, pconv, p, pf, scheme::AbstractScheme, config)
    isempty(requires(scheme)) || throw(ArgumentError(
        "the pressure divergence scheme $(typeof(scheme)) needs a cell gradient of p, which the pressure equation does not compute"))
    (; cells, faces, boundary_cellsID) = p.mesh
    n_bfaces = length(boundary_cellsID)
    @views @. mdotf.values[1:n_bfaces] += pconv.values[1:n_bfaces]*pf.values[1:n_bfaces]
    launch!(_add_pressure_convection_flux!, length(faces) - n_bfaces,
        mdotf, pconv, p, cells, faces, scheme, n_bfaces)
end

@kernel function _add_pressure_convection_flux!(mdotf, pconv, p, cells, faces, scheme, n_bfaces)
    i = @index(Global)
    fID = i + n_bfaces
    @inbounds begin
        cID1, cID2 = faces.ownerCells[fID]
        F = pconv[fID]
        mdotf[fID] += F*face_value(scheme, OrientedFace(faces, cells, fID, Int8(1)), F, CellPair(p, nothing, cID1, cID2))
    end
end
