export SensibleEnthalpy, InternalEnergy, TotalEnergy
export temperature_to_energy!, energy_to_temperature!, thermo_Psi!, energy_clamp!

"""
    SensibleEnthalpy(; Tref)

Energy as the sensible enthalpy `he = cp (T - Tref)` of a compressible flow, with the pressure work and the
kinetic-energy terms: owns `he` (solved at `AfterMomentum()`) and `T` (derived), and the face values and
work fields its equation reads. Until 0.8.0 a case gives it as `Energy{SensibleEnthalpy}(Tref=...)`.
"""
@kwdef struct SensibleEnthalpy{T} <: AbstractEnergyModel
    Tref::T
end

"""
    InternalEnergy(; Tref)

Energy as the internal energy `he = cv (T - Tref)`, `cv = cp/γ`, with the pressure work `-p ∇·U` and no
kinetic-energy terms: owns `he` (solved at `AfterMomentum()`) and `T` (derived). Until 0.8.0 a case gives it as
`Energy{InternalEnergy}(Tref=...)`.
"""
@kwdef struct InternalEnergy{T} <: AbstractEnergyModel
    Tref::T
end

const HeEnergy = Union{SensibleEnthalpy,InternalEnergy}
const _WORK = (solved=false, output=false, predicted=false)

Energy{E}(; Tref) where E<:HeEnergy = (m = E(Tref); Energy{E,typeof(m)}(m))

"""
    TotalEnergy()

Energy as the total energy `rhoE` of a density-based algorithm (`Godunov()`), which advances `rhoE` and
recovers `T` through the equation of state: owns `rhoE` and `T`, both written by the algorithm, and the
face values `Tf`. Until 0.8.0 a supersonic case gives `Energy{SensibleEnthalpy}(...)`, which means this.
"""
struct TotalEnergy <: AbstractEnergyModel end

fields(::TotalEnergy) = (rhoE=FieldSpec(ScalarField; solved=false, output=false, predicted=false),
    T=FieldSpec(ScalarField; solved=false, predicted=false), Tf=FieldSpec(FaceScalarField; _WORK...))
update!(::Bound{<:TotalEnergy}) = nothing
_energy(::SensibleEnthalpy, ::SupersonicFlow) = TotalEnergy()

fields(::HeEnergy) = (he=FieldSpec(ScalarField; predicted=false), T=FieldSpec(ScalarField; solved=false, predicted=false),
    mueff_cell=FieldSpec(ScalarField; _WORK...), hef=FieldSpec(FaceScalarField; _WORK...),
    Tf=FieldSpec(FaceScalarField; _WORK...), K=FieldSpec(ScalarField; _WORK...), Kf=FieldSpec(FaceScalarField; _WORK...),
    S_he=FieldSpec(ScalarField; _WORK...))
dependencies(::Type{<:HeEnergy}) = (:U, :p, :rho, :mdotf, :mueff, :cp, :gamma, :Pr)
slot(::HeEnergy) = AfterMomentum()

function setup(m::HeEnergy, state)
    (; he, T, K, S_he, rho, mdotf, region) = state
    (; schemes, boundaries) = region.numerics
    msh = mesh(region)
    phys = region.models
    keff = FaceScalarField(msh)
    divK = ScalarField(msh)
    dKdt = ScalarField(msh)
    Phi = ScalarField(msh) # viscous heating: ∇·(τeff·U) for h, τeff:∇U for e
    # keep he when it already yields T (a continued run); rebuild it from a changed T
    energy_to_temperature!(phys, he, divK) # divK as scratch, set in update! before use
    divK.values == T.values || temperature_to_energy!(phys, T, he)
    g = _total_gradient(m, schemes.he, he, K, msh, region, boundaries.he)
    energy_eqn = Equation(
        Time(rho, he) + _he_convection(schemes.he.divergence, mdotf, he, g) - Laplacian(keff, he)
        == Source(S_he) - Source(divK) - Source(dKdt) + Source(Phi); region)
    rates = _energy_rates(m, energy_eqn.time_term, phys, S_he, dKdt, region)
    (; energy_eqn, keff, divK, dKdt, Phi, total_gradient=g, rates, gradU=bind!(region, grad(state.U)))
end

# the internal-energy equation has no kinetic-energy flux
_total_gradient(::SensibleEnthalpy, args...) = total_enthalpy_grad(args...)
_total_gradient(::InternalEnergy, args...) = nothing

# dp/dt; d(ρK)/dt from ρK and ρⁿ½|Uⁿ|² (no old level of K: it would hold the predicted velocity's)
_energy_rates(::InternalEnergy, args...) = nothing
_energy_rates(::SensibleEnthalpy, term, model, S_he, dKdt, region) = (p=rate(model.momentum.p, term; region, result=S_he),
    K=rate(term; region, result=dKdt), K0=_kinetic_levels(term.type, model, region))
_kinetic_levels(t::Time, model, region) = _kinetic_levels(Discretise.ddt_scheme(t), model, region)
_kinetic_levels(::SteadyState, model, region) = nothing
_kinetic_levels(s, model, region) =
    ntuple(k -> (old(region, model.fluid.rho, k), old(region, model.momentum.U, k)), Discretise.previous_levels(s))

_kinetic_rate!(r, rho, K, ::Nothing) = nothing
function _kinetic_rate!(r, rho, K, levels::Tuple{Any}) # one level, held in the result
    rho0, U0 = only(levels)
    rhoK0 = r.result.values
    @. rhoK0 = rho0.values*0.5*(U0.x.values^2 + U0.y.values^2 + U0.z.values^2)
    ddt!(r, Base.broadcasted(*, rho.values, K.values), rhoK0)
end
_kinetic_rate!(r, rho, K, levels) = ddt!(r, Base.broadcasted(*, rho.values, K.values),
    map(((ρ, U),) -> Base.broadcasted(_kinetic_energy, ρ.values, U.x.values, U.y.values, U.z.values), levels))
@inline _kinetic_energy(ρ, x, y, z) = ρ*0.5*(x^2 + y^2 + z^2)

# the he equation with the coefficients and sources of the current flow, then T from he
function update!(m::Bound{<:HeEnergy})
    (; he, T, region) = m
    _conductivity!(m.params, m)
    _sources!(m.params, m)
    solve!(m.energy_eqn)
    limit = region.numerics.solvers.he.limit
    isnothing(limit) || energy_clamp!(region.models, he, limit...)
    energy_to_temperature!(region.models, he, T)
end

_conductivity!(::SensibleEnthalpy, m) = @. m.keff.values = m.mueff.values / m.Pr.values
_conductivity!(::InternalEnergy, m) = @. m.keff.values = m.mueff.values * m.gamma.values / m.Pr.values # keff/cv = mueff γ/Pr

# h + K: kinetic-energy transport, dp/dt and the viscous work ∇·(τ·U)
function _sources!(::SensibleEnthalpy, m)
    (; U, rho, mdotf, mueff, he, K, Kf, mueff_cell, region, energy_eqn, divK, Phi, total_gradient, rates, gradU) = m
    # the solver refreshed ∇U from the predicted U; the viscous work reads its face values
    Uf = gradU.buffer
    @. K.values = 0.5*(U.x.values^2 + U.y.values^2 + U.z.values^2)
    # K takes the face interpolation of the he convection term, so h + K is convected
    # by one discrete operator; boundary faces keep K of the boundary velocity
    @. Kf.values = 0.5*(Uf.x.values^2 + Uf.y.values^2 + Uf.z.values^2)
    kinetic_face!(Kf, K, he, total_gradient, mdotf, find_term(Divergence, energy_eqn).type.scheme)
    @. Kf.values *= mdotf.values
    div!(Div(Kf; mesh=mesh(region), result=divK))
    time_level!(energy_eqn.time_term, he, rho, energy_eqn.clock) # c of a Crank-Nicolson step
    _kinetic_rate!(rates.K, rho, K, rates.K0)
    ddt!(rates.p)
    viscous_work!(Phi, mueff, mueff_cell, U, Uf, gradU, mdotf, region.numerics.boundaries.U, region.clock.time,
        region.numerics)
end

# e: pressure work -p ∇·U and the dissipation τ:∇U, no kinetic terms
function _sources!(::InternalEnergy, m)
    (; p, S_he, mueff_cell, divK, dKdt, Phi, gradU, region) = m
    @. divK.values = 0
    @. dKdt.values = 0
    _compute_pdivU!(S_he, p, gradU, region.numerics)
    @. S_he.values = -S_he.values
    viscous_dissipation!(Phi, mueff_cell.values, gradU, region.numerics.boundaries.U, region.numerics)
end

# Thermodynamic dispatch functions — SensibleEnthalpy

function thermo_Psi!(
    model::Physics{T,F,SO,M,Tu,E,D,BI}, Psi::ScalarField
    ) where {T,F<:AbstractCompressible,SO,M,Tu,E<:Declared{<:SensibleEnthalpy},D,BI}
    (; he) = model.energy
    (; Tref) = model.energy.params
    Cp = model.fluid.cp; R = model.fluid.R
    @. Psi.values = Cp.values/(R.values*(he.values + Cp.values*Tref))
end

function thermo_Psi!(
    model::Physics{T,F,SO,M,Tu,E,D,BI}, Psif::FaceScalarField, time, config
    ) where {T,F<:AbstractCompressible,SO,M,Tu,E<:Declared{<:SensibleEnthalpy},D,BI}
    (; hef, he) = model.energy
    interpolate!(hef, he)
    correct_boundaries!(hef, he, config.boundaries.he, time, config)
    (; Tref) = model.energy.params
    Cp = model.fluid.cp; R = model.fluid.R
    @. Psif.values = Cp.values/(R.values*(hef.values + Cp.values*Tref))
end

function temperature_to_energy!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, T::ScalarField, he::ScalarField
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:Declared{<:SensibleEnthalpy},D,BI}
    (; Tref) = model.energy.params
    Cp = model.fluid.cp
    @. he.values = Cp.values*(T.values-Tref)
end


function energy_to_temperature!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, he::ScalarField, T::ScalarField
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:Declared{<:SensibleEnthalpy},D,BI}
    (; Tref) = model.energy.params
    Cp = model.fluid.cp
    @. T.values = (he.values/Cp.values) + Tref
end

function energy_clamp!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, he::ScalarField, Tmin, Tmax
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:Declared{<:SensibleEnthalpy},D,BI}
    (; Tref) = model.energy.params
    Cp = model.fluid.cp
    hmin = Cp.values*(Tmin-Tref)
    hmax = Cp.values*(Tmax-Tref)
    clamp!(he.values, hmin, hmax)
end

function energy_clamp!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, hef::FaceScalarField, Tmin, Tmax
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:Declared{<:SensibleEnthalpy},D,BI}
    (; Tref) = model.energy.params
    Cp = model.fluid.cp
    hmin = Cp.values*(Tmin-Tref)
    hmax = Cp.values*(Tmax-Tref)
    clamp!(hef.values, hmin, hmax)
end


# Thermodynamic dispatch functions — InternalEnergy

function thermo_Psi!(
    model::Physics{T,F,SO,M,Tu,E,D,BI}, Psi::ScalarField
    ) where {T,F<:AbstractCompressible,SO,M,Tu,E<:Declared{<:InternalEnergy},D,BI}
    (; he) = model.energy
    (; Tref) = model.energy.params
    Cp = model.fluid.cp; R = model.fluid.R; gamma = model.fluid.gamma
    @. Psi.values = (Cp.values/gamma.values) / (R.values*(he.values + (Cp.values/gamma.values)*Tref))
end


function thermo_Psi!(
    model::Physics{T,F,SO,M,Tu,E,D,BI}, Psif::FaceScalarField, time, config
    ) where {T,F<:AbstractCompressible,SO,M,Tu,E<:Declared{<:InternalEnergy},D,BI}
    (; hef, he) = model.energy
    interpolate!(hef, he)
    correct_boundaries!(hef, he, config.boundaries.he, time, config)
    (; Tref) = model.energy.params
    Cp = model.fluid.cp; R = model.fluid.R; gamma = model.fluid.gamma
    @. Psif.values = (Cp.values/gamma.values) / (R.values*(hef.values + (Cp.values/gamma.values)*Tref))
end

function temperature_to_energy!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, T::ScalarField, he::ScalarField
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:Declared{<:InternalEnergy},D,BI}
    (; Tref) = model.energy.params
    Cp = model.fluid.cp; gamma = model.fluid.gamma
    @. he.values = (Cp.values/gamma.values)*(T.values - Tref)
end

function energy_to_temperature!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, he::ScalarField, T::ScalarField
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:Declared{<:InternalEnergy},D,BI}
    (; Tref) = model.energy.params
    Cp = model.fluid.cp; gamma = model.fluid.gamma
    @. T.values = he.values * gamma.values / Cp.values + Tref
end

function energy_clamp!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, he::ScalarField, Tmin, Tmax
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:Declared{<:InternalEnergy},D,BI}
    (; Tref) = model.energy.params
    Cp = model.fluid.cp; gamma = model.fluid.gamma
    cv = Cp.values/gamma.values
    emin = cv*(Tmin - Tref)
    emax = cv*(Tmax - Tref)
    clamp!(he.values, emin, emax)
end


# NEW SECTION: total enthalpy gradient and kinetic-energy face values

# Second-order he with the kinetic flux: h and K are limited as one total enthalpy H = h + K, so that a
# uniform H stays a discrete solution: ∇H = lim(∇h + ∇K), ∇h = ∇H - lim ∇K.
struct TotalEnthalpyGrad{GH,GK,S}
    h::GH # raw gradient of he with its bcs; ∇H - lim ∇K after grad!, read by the he convection term
    K::GK # gradient of K, limited with the he limiter: across connections as h, cell values on other boundary faces
    H::S # h + K, the field the limiter bounds
end

function total_enthalpy_grad(s::Schemes, he, K, mesh, region, bcs)
    isempty(requires(s.divergence)) && return nothing
    Kbcs = filter(is_connection, bcs)
    rawK = Grad(K; region, mesh, scheme=s.gradient, bcs=Kbcs)
    ∇K = s.limiter isa NoLimiter ? rawK : Grad(K; region, mesh, scheme=s.gradient, limiter=s.limiter, bcs=Kbcs, raw=rawK)
    TotalEnthalpyGrad(Grad(he; region, mesh, scheme=s.gradient, bcs), ∇K, ScalarField(mesh))
end

function grad!(g::TotalEnthalpyGrad)
    grad!(g.h)
    isnothing(g.K.raw) || grad!(g.K.raw)
    grad!(g.K)
    _limit_total!(g.K.limiter, g)
end

_limit_total!(::NoLimiter, g) = nothing
function _limit_total!(limiter, g)
    ∇h, ∇K, rawK = g.h.result, g.K.result, g.K.raw.result
    @. g.H.values = g.h.field.values + g.K.field.values
    _add!(∇h, rawK, 1)
    limit!(limiter, g.h, g.H, g.K.work)
    _add!(∇h, ∇K, -1)
end
_add!(a, b, σ) = foreach(c -> (x = getfield(a, c).values; x .+= σ .* getfield(b, c).values), (:x, :y, :z))

# without the kinetic flux the equation binds and refreshes the gradient of he
_he_convection(scheme, mdotf, he, ::Nothing) = Divergence(mdotf, he)
_he_convection(scheme, mdotf, he, g) = Divergence(scheme, mdotf, he, g.h)

# Internal-face K with the face value of the he scheme; with a gradient its correction is that of H less that of h
kinetic_face!(Kf, K, he, ::Nothing, mdotf, scheme) = _kinetic_face!(Kf, K, he, nothing, nothing, mdotf, scheme)
kinetic_face!(Kf, K, he, g, mdotf, scheme) = (grad!(g); _kinetic_face!(Kf, K, he, g.K, g.h, mdotf, scheme))

function _kinetic_face!(Kf, K, he, ∇K, ∇h, mdotf, scheme)
    (; cells, faces, boundary_cellsID) = Kf.mesh
    nbfaces = length(boundary_cellsID)
    launch!(_kinetic_face_kernel!, length(faces) - nbfaces, Kf, K, he, ∇K, ∇h, mdotf, scheme, nbfaces, cells, faces)
end

@kernel inbounds=true function _kinetic_face_kernel!(Kf, K, h, ∇K, ∇h, mdotf, scheme, nbfaces, cells, faces)
    j = @index(Global)
    i = j + nbfaces
    P, N = faces.ownerCells[i]
    Kf[i] = _kinetic_value(scheme, OrientedFace(faces, cells, i, Int8(1)), mdotf[i], K, h, ∇K, ∇h, P, N)
end

# the weights act on K; only the corrections are differenced, so h ≫ K cancels no digits of K
@inline function _kinetic_value(s, face, F, K, h, ∇K, ∇h, P, N)
    wP, wN = face_weights(s, face, F)
    v = wP*K[P] + wN*K[N]
    has_correction(s) ? v + _kinetic_correction(s, face, F, K, h, ∇K, ∇h, P, N) : v
end
@inline _kinetic_correction(s, face, F, K, h, ::Nothing, ∇h, P, N) = face_correction(s, face, F, CellPair(K, nothing, P, N))
@inline _kinetic_correction(s, face, F, K, h, ∇K, ∇h, P, N) =
    face_correction(s, face, F, TotalCells(h, K, ∇h, ∇K, P, N)) - face_correction(s, face, F, CellPair(h, ∇h, P, N))

# h + K and ∇h + ∇K at the cells P and N, loaded on use (the cell data `face_value` reads)
struct TotalCells{A,B,GA,GB,I}
    h::A
    K::B
    ∇h::GA
    ∇K::GB
    P::I
    N::I
end
@inline Base.getproperty(c::TotalCells, s::Symbol) = _total(c, Val(s))
@inline _total(c, ::Val{:φ_owner}) = _sum(c, :h, :K, :P)
@inline _total(c, ::Val{:φ_neighbour}) = _sum(c, :h, :K, :N)
@inline _total(c, ::Val{:∇φ_owner}) = _sum(c, :∇h, :∇K, :P)
@inline _total(c, ::Val{:∇φ_neighbour}) = _sum(c, :∇h, :∇K, :N)
@inline _sum(c, a, b, i) = (n = getfield(c, i); getfield(c, a)[n] + getfield(c, b)[n])

function viscous_dissipation!(Phi::ScalarField, mueff_cell, gradU, U_BCs, config)
    mesh = Phi.mesh
    n_cells = length(mesh.cells)

    launch!(_viscous_dissipation!, n_cells, Phi.values, mueff_cell, gradU.result)

    for BC ∈ U_BCs
        zero_viscous_dissipation!(BC, Phi, mesh)
    end
end

zero_viscous_dissipation!(BC, Phi, mesh) = nothing

function zero_viscous_dissipation!(
    BC::Union{Slip,Symmetry}, Phi, mesh)
    IDs_range = patch_faces(BC)
    ndrange = length(IDs_range)
    ndrange == 0 && return nothing
    launch!(_zero_viscous_dissipation!, ndrange, Phi.values, mesh.boundary_cellsID, IDs_range)
end

@kernel function _zero_viscous_dissipation!(Phi, boundary_cellsID, IDs_range)
    i = @index(Global)
    fID = IDs_range[i]
    cID = boundary_cellsID[fID]
    Phi[cID] = 0
end

@kernel function _viscous_dissipation!(Phi, mueff, gradU)
    i = @index(Global)

    G = gradU[i]

    divU = G[1,1] + G[2,2] + G[3,3]
    diag_terms_sq = G[1,1]^2 + G[2,2]^2 + G[3,3]^2
    cross_terms_sq = (G[1,2] + G[2,1])^2 +
                     (G[1,3] + G[3,1])^2 +
                     (G[2,3] + G[3,2])^2

    Phi[i] = mueff[i] * (2.0 * diag_terms_sq + cross_terms_sq - (2.0/3.0) * divU^2)
end


# Viscous work ∇·(τ·U) as Σ_f U_f·F_f, F_f the momentum viscous face force (Laplacian plus transpose
# stress), U_f upwinded by the mass flux; boundary faces use `boundary_gradient` at `time`, periodic
# faces the internal-face force of the pair; slip, symmetry and empty faces do no work.
function viscous_work!(Phi::ScalarField, mueff, mueff_cell, U, Uf, gradU, mdotf, U_BCs, time, config)
    mesh = Phi.mesh
    (; cells, cell_faces, cell_nsign, faces, face_gDiff) = mesh
    G = gradU.result
    launch!(_viscous_work_cells!, length(cells), Phi.values, mueff.values, mueff_cell.values, G, U, mdotf.values,
        face_gDiff, cells, cell_faces, cell_nsign, faces)
    for BC ∈ U_BCs
        _viscous_work_boundary!(
            Phi.values, mueff.values, mueff_cell.values, G, U, Uf, mdotf.values, BC, time, mesh)
    end
    nothing
end

# stress per unit viscosity, τ/μ_eff, from G[i,j] = ∂U_i/∂x_j
@inline _stress(G, ::Type{TF}) where TF = G + G' - (TF(2)/3)*tr(G)*I

@kernel inbounds=true function _viscous_work_cells!(
    Phi, mueff, mueffc, gradU, U, mdotf, gDiff, cells::AbstractArray{Cell{TF,SV,UR}}, cell_faces, cell_nsign, faces
    ) where {TF,SV,UR}
    i = @index(Global)
    volume, faces_range = cells.volume[i], cells.faces_range[i]
    Ti = dev2(gradU[i]')
    μi = _cell_coefficient(mueffc, i, TF)
    Ui = U[i]
    work = zero(TF)
    for fi ∈ faces_range
        fID = cell_faces[fi]
        nsign = cell_nsign[fi]
        ownerCells, area, normal, weight = faces.ownerCells[fID], faces.area[fID], faces.normal[fID], faces.weight[fID]
        owner = ownerCells[1] == i
        wi = owner ? weight : one(TF) - weight
        nID = owner ? ownerCells[2] : ownerCells[1]
        Un = U[nID]
        Tt = _face_flux_tensor(nothing, mueffc, fID, wi, μi, Ti, nID, dev2(gradU[nID]'))
        force = mueff[fID]*gDiff[fID]*(Un - Ui) + (Tt*normal)*(area*nsign)
        Uup = mdotf[fID] >= zero(TF) ? U[ownerCells[1]] : U[ownerCells[2]]
        work += Uup⋅force
    end
    Phi[i] = work/volume
end

_viscous_work_boundary!(
    Phi, mueff, mueffc, gradU, U, Uf, mdotf, ::Union{Slip,Symmetry,Empty}, time, mesh) =
    nothing

function _viscous_work_boundary!(
    Phi, mueff, mueffc, gradU, U, Uf, mdotf, BC::Union{Periodic,PeriodicParent}, time, mesh)
    IDs_range = patch_faces(BC)
    isempty(IDs_range) && return nothing
    (; face_map, transform) = BC.value
    (; cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    # the partner cell centre is shifted by -distance seen from the parent patch, +distance from the other
    shift = BC isa PeriodicParent ? -transform.distance : transform.distance
    launch!(_viscous_work_periodic_kernel!, length(boundary_cells),
        Phi, mueff, mueffc, gradU, U, mdotf, IDs_range, face_map, shift, BC isa PeriodicParent, cells, faces,
        boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
end

# Periodic face: internal-face work with the matched face's owner as neighbour (Laplacian coefficient
# and viscosity of the parent face, interpolated transpose part); the upwind cell follows the parent
# face's mass flux, so both faces of a pair use the same velocity and opposite forces.
@kernel inbounds=true function _viscous_work_periodic_kernel!(
    Phi, mueff, mueffc, gradU, U, mdotf, IDs_range, face_map, shift, isparent,
    cells::AbstractArray{Cell{TF,SV,UR}}, faces,
    boundary_cells, boundary_cell_faces_range, boundary_cell_faces) where {TF,SV,UR}
    j = @index(Global)
    cID = boundary_cells[j]
    for k ∈ boundary_cell_faces_range[j]
        fID = boundary_cell_faces[k]
        fID ∈ IDs_range || continue
        pfID = face_map[fID - first(IDs_range) + 1]
        pcID = faces.ownerCells[pfID][1]
        area, normal = faces.area[fID], faces.normal[fID]
        delta, pdelta = faces.delta[fID], faces.delta[pfID]
        w = pdelta/(delta + pdelta) # share of the owner cell
        Ui, Un = U[cID], U[pcID]
        fP = isparent ? fID : pfID
        gD = faces.area[fP]/(abs(faces.normal[fP]⋅faces.e[fP])*norm(cells.centre[pcID] + shift - cells.centre[cID]))
        Tt = _face_flux_tensor(nothing, mueffc, fID, w, _cell_coefficient(mueffc, cID, TF),
            dev2(gradU[cID]'), pcID, dev2(gradU[pcID]'))
        force = mueff[fP]*gD*(Un - Ui) + (Tt*normal)*area
        # parent mass flux, positive out of the parent cell; at zero flux both faces take the parent cell
        out = isparent ? mdotf[fID] >= zero(TF) : -mdotf[pfID] > zero(TF)
        Uup = out ? Ui : Un
        Phi[cID] += (Uup⋅force)/cells.volume[cID]
    end
end

# one work item per boundary cell adds its faces of this patch in face order (deterministic)
function _viscous_work_boundary!(
    Phi, mueff, mueffc, gradU, U, Uf, mdotf, BC, time, mesh)
    IDs_range = patch_faces(BC)
    isempty(IDs_range) && return nothing
    (; cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    launch!(_viscous_work_boundary_kernel!, length(boundary_cells),
        Phi, mueff, gradU, U, Uf, BC, IDs_range, cells, faces, time,
        boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
end

@kernel inbounds=true function _viscous_work_boundary_kernel!(Phi, mueff, gradU, U, Uf, BC, IDs_range, cells, faces, time,
    boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
    j = @index(Global)
    cID = boundary_cells[j]
    for k ∈ boundary_cell_faces_range[j]
        fID = boundary_cell_faces[k]
        fID ∈ IDs_range || continue
        normal, area = faces.normal[fID], faces.area[fID]
        Mb = boundary_gradient(BC, U[cID], gradU[cID], faces, fID, time)
        τb = mueff[fID]*_stress(Mb, typeof(area))
        Phi[cID] += (Uf[fID]⋅(τb*normal))*(area/cells.volume[cID])
    end
end

function _compute_pdivU!(S::ScalarField, p, gradU, config)
    mesh = S.mesh
    n_cells = length(mesh.cells)
    launch!(_pdivU_kernel!, n_cells, S.values, p.values, gradU.result)
end

@kernel function _pdivU_kernel!(S, p, gradU)
    i = @index(Global)
    G = gradU[i]
    divU = G[1,1] + G[2,2] + G[3,3]
    S[i] = p[i] * divU
end
