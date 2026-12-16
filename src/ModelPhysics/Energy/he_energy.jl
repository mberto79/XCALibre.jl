export SensibleEnthalpy, InternalEnergy
export temperature_to_energy!, energy_to_temperature!, thermo_Psi!, energy_clamp!

# Model type definitions

"""
    SensibleEnthalpy <: AbstractEnergyModel

Type that represents energy model, coefficients and respective fields.

### Fields
- `he`: Sensible enthalpy ScalarField.
- `T`: Temperature ScalarField.
- `hef`: Sensible enthalpy FaceScalarField.
- `Tf`: Temperature FaceScalarField.
- `K`: Specific kinetic energy ScalarField.
- `S_he`: Energy source term ScalarField (dp/dt for enthalpy).
- `coeffs`: A tuple of model coefficients.

"""
struct SensibleEnthalpy{S,FS,C} <: AbstractEnergyModel
    he::S
    T::S
    mueff_cell::S
    hef::FS
    Tf::FS
    K::S
    Kf::FS
    S_he::S
    coeffs::C
end
Adapt.@adapt_structure SensibleEnthalpy

"""
    InternalEnergy <: AbstractEnergyModel

Type that represents the internal energy transport model, coefficients and respective fields.
The solved variable is `e = cv*(T - Tref)` where `cv = cp/gamma`.

### Fields
- `he`: Internal energy ScalarField (e = cv*(T - Tref)).
- `T`: Temperature ScalarField.
- `hef`: Internal energy FaceScalarField.
- `Tf`: Temperature FaceScalarField.
- `K`: Specific kinetic energy ScalarField.
- `S_he`: Energy source term ScalarField (-p*div(U) for internal energy).
- `coeffs`: A tuple of model coefficients.

"""
struct InternalEnergy{S,FS,C} <: AbstractEnergyModel
    he::S
    T::S
    mueff_cell::S
    hef::FS
    Tf::FS
    K::S
    Kf::FS
    S_he::S
    coeffs::C
end
Adapt.@adapt_structure InternalEnergy

# Unified equation model container
struct EnergyEquationModel{E1,W,State,G,R}
    energy_eqn::E1
    work::W # coefficient and sources of the energy equation
    state::State
    total_gradient::G # TotalEnthalpyGrad of a second-order he with the kinetic flux (or nothing)
    rates::R # dp/dt, d(ρK)/dt and the old levels of ρ and U it reads (`nothing`: internal energy)
end
Adapt.@adapt_structure EnergyEquationModel

# API constructors
Energy{SensibleEnthalpy}(; Tref) = begin
    coeffs = (Tref=Tref, other=nothing)
    ARG = typeof(coeffs)
    Energy{SensibleEnthalpy,ARG}(coeffs)
end

Energy{InternalEnergy}(; Tref) = begin
    coeffs = (Tref=Tref, other=nothing)
    ARG = typeof(coeffs)
    Energy{InternalEnergy,ARG}(coeffs)
end

# Functor constructors
(energy::Energy{EnergyModel, ARG})(mesh, fluid) where {EnergyModel,ARG} = begin
    he = ScalarField(mesh)
    T = ScalarField(mesh)
    mueff_cell = ScalarField(mesh)
    hef = FaceScalarField(mesh)
    Tf = FaceScalarField(mesh)
    K = ScalarField(mesh)
    Kf = FaceScalarField(mesh)
    S_he = ScalarField(mesh)
    coeffs = energy.args
    EnergyModel(he, T, mueff_cell, hef, Tf, K, Kf, S_he, coeffs)
end

# Unified initialise
function initialise(
    energy::Union{SensibleEnthalpy, InternalEnergy},
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, mdotf, rho, peqn, config; region
    ) where {T1,F,SO,M,Tu,E,D,BI}

    (; he, T, S_he) = energy
    (; solvers, schemes, runtime, boundaries) = config
    mesh = model.domain

    keff = FaceScalarField(mesh)
    divK = ScalarField(mesh)
    dKdt = ScalarField(mesh)
    Phi = ScalarField(mesh)  # viscous heating: ∇·(τeff·U) for h, τeff:∇U for e

    # keep he when it already yields T (a continued run); rebuild it from a changed T
    energy_to_temperature!(model, he, divK) # divK as scratch, set in energy! before use
    divK.values == T.values || temperature_to_energy!(model, T, he)

    # the internal-energy equation has no kinetic-energy flux
    g = energy isa SensibleEnthalpy ? total_enthalpy_grad(schemes.he, he, energy.K, mesh, region, boundaries.he) : nothing

    energy_eqn = Equation(
        Time(rho, he) + _he_convection(schemes.he.divergence, mdotf, he, g) - Laplacian(keff, he)
        == Source(S_he) - Source(divK) - Source(dKdt) + Source(Phi);
        name=:he, region, bcs=boundaries.he, schemes=schemes.he, solver=solvers.he, runtime, storage=peqn)

    init_residual = (:he, 1.0)
    state = ModelState(init_residual, false)
    rates = energy isa SensibleEnthalpy ? _energy_rates(energy_eqn.time_term, model, S_he, dKdt, region) : nothing
    return EnergyEquationModel(energy_eqn, (; keff, S_he, divK, dKdt, Phi), state, g, rates)
end

# dp/dt; d(ρK)/dt from ρK and ρⁿ½|Uⁿ|² (no old level of K: it would hold the predicted velocity's)
_energy_rates(term, model, S_he, dKdt, region) = (p=rate(model.momentum.p, term; region, result=S_he),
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

"""
    energy!(energy::EnergyEquationModel, model::Physics, mdotf, gradP, gradU, mueff, time, config)

Run energy transport equations (sensible enthalpy or internal energy).

# Input
- `energy`: EnergyEquationModel.
- `model`: Physics model defined by user.
- `mdotf`: Face mass flow.
- `gradP`: Pressure gradient.
- `gradU`: Velocity gradient.
- `mueff`: Effective viscosity FaceScalarField.
- `time`: Simulation runtime.
- `config`: Configuration structure defined by user with solvers, schemes, runtime and hardware structures set.

"""
function energy!(
    energy::EnergyEquationModel, model::Physics{T1,F,SO,M,Tu,E,D,BI}, mdotf, gradP, gradU, mueff, time, config
    ) where {T1,F,SO,M,Tu,E,D,BI}

    mesh = model.domain

    (; rho, nu, Pr) = model.fluid
    (; U, p) = model.momentum
    (; he, hef, T, K, Kf, S_he, mueff_cell) = model.energy
    (; energy_eqn, state, total_gradient, rates) = energy
    (; solvers, schemes, runtime, boundaries) = config

    (; keff, S_he, divK, dKdt, Phi) = energy.work

    # Set diffusion coefficient based on energy model type
    if model.energy isa SensibleEnthalpy
        @. keff.values = mueff.values / Pr.values
    else  # InternalEnergy: keff/cv = mueff * gamma / Pr
        gamma = model.fluid.gamma
        @. keff.values = mueff.values * gamma.values / Pr.values
    end

    # Kinetic-energy transport (divK, dKdt) and pressure work depend on the formulation.
    # Enthalpy: solves h_s, needs +div(rho U K)+d(rho K)/dt and dp/dt source.
    # Internal energy: solves e, has NO kinetic-energy terms; pressure work is -p*div(U).
    if model.energy isa SensibleEnthalpy
        # the solver refreshed ∇U from the predicted U; the viscous work reads its face values
        Uf = gradU.buffer
        @. K.values = 0.5*(U.x.values^2 + U.y.values^2 + U.z.values^2)
        # K takes the face interpolation of the he convection term, so h + K is convected
        # by one discrete operator; boundary faces keep K of the boundary velocity
        @. Kf.values = 0.5*(Uf.x.values^2 + Uf.y.values^2 + Uf.z.values^2)
        kinetic_face!(Kf, K, he, total_gradient, mdotf, find_term(Divergence, energy_eqn).type.scheme)
        @. Kf.values *= mdotf.values
        div!(Div(Kf; mesh, result=divK))
        time_level!(energy_eqn.time_term, he, rho, energy_eqn.clock) # c of a Crank-Nicolson step
        _kinetic_rate!(rates.K, rho, K, rates.K0)
        ddt!(rates.p)
    else
        @. divK.values = 0
        @. dKdt.values = 0
        _compute_pdivU!(S_he, p, gradU, config)
        @. S_he.values = -S_he.values
    end

    # h + K form: viscous work ∇·(τ·U); the e form takes the dissipation τ:∇U
    if model.energy isa SensibleEnthalpy
        viscous_work!(Phi, mueff, mueff_cell, U, Uf, gradU, mdotf, boundaries.U, time, config)
    else
        viscous_dissipation!(Phi, mueff_cell.values, gradU, boundaries.U, config)
    end

    he_res = solve!(energy_eqn).initial_residual

    if !isnothing(solvers.he.limit)
        Tmin = solvers.he.limit[1]; Tmax = solvers.he.limit[2]
        energy_clamp!(model, he, Tmin, Tmax)
    end

    energy_to_temperature!(model, he, T)

    residuals = (:he, he_res)
    converged = he_res <= solvers.he.convergence
    state.residuals = residuals
    state.converged = converged

    return nothing
end

# Thermodynamic dispatch functions — SensibleEnthalpy

function thermo_Psi!(
    model::Physics{T,F,SO,M,Tu,E,D,BI}, Psi::ScalarField
    ) where {T,F<:AbstractCompressible,SO,M,Tu,E<:SensibleEnthalpy,D,BI}
    (; coeffs, he) = model.energy
    (; Tref) = coeffs
    Cp = model.fluid.cp; R = model.fluid.R
    @. Psi.values = Cp.values/(R.values*(he.values + Cp.values*Tref))
end

function thermo_Psi!(
    model::Physics{T,F,SO,M,Tu,E,D,BI}, Psif::FaceScalarField, time, config
    ) where {T,F<:AbstractCompressible,SO,M,Tu,E<:SensibleEnthalpy,D,BI}
    (; coeffs, hef, he) = model.energy
    interpolate!(hef, he)
    correct_boundaries!(hef, he, config.boundaries.he, time, config)
    (; Tref) = coeffs
    Cp = model.fluid.cp; R = model.fluid.R
    @. Psif.values = Cp.values/(R.values*(hef.values + Cp.values*Tref))
end

function temperature_to_energy!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, T::ScalarField, he::ScalarField
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:SensibleEnthalpy,D,BI}
    (; coeffs) = model.energy
    (; Tref) = coeffs
    Cp = model.fluid.cp
    @. he.values = Cp.values*(T.values-Tref)
end


function energy_to_temperature!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, he::ScalarField, T::ScalarField
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:SensibleEnthalpy,D,BI}
    (; coeffs) = model.energy
    (; Tref) = coeffs
    Cp = model.fluid.cp
    @. T.values = (he.values/Cp.values) + Tref
end

function energy_clamp!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, he::ScalarField, Tmin, Tmax
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:SensibleEnthalpy,D,BI}
    (; coeffs) = model.energy
    (; Tref) = coeffs
    Cp = model.fluid.cp
    hmin = Cp.values*(Tmin-Tref)
    hmax = Cp.values*(Tmax-Tref)
    clamp!(he.values, hmin, hmax)
end

function energy_clamp!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, hef::FaceScalarField, Tmin, Tmax
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:SensibleEnthalpy,D,BI}
    (; coeffs) = model.energy
    (; Tref) = coeffs
    Cp = model.fluid.cp
    hmin = Cp.values*(Tmin-Tref)
    hmax = Cp.values*(Tmax-Tref)
    clamp!(hef.values, hmin, hmax)
end


# Thermodynamic dispatch functions — InternalEnergy

function thermo_Psi!(
    model::Physics{T,F,SO,M,Tu,E,D,BI}, Psi::ScalarField
    ) where {T,F<:AbstractCompressible,SO,M,Tu,E<:InternalEnergy,D,BI}
    (; coeffs, he) = model.energy
    (; Tref) = coeffs
    Cp = model.fluid.cp; R = model.fluid.R; gamma = model.fluid.gamma
    @. Psi.values = (Cp.values/gamma.values) / (R.values*(he.values + (Cp.values/gamma.values)*Tref))
end


function thermo_Psi!(
    model::Physics{T,F,SO,M,Tu,E,D,BI}, Psif::FaceScalarField, time, config
    ) where {T,F<:AbstractCompressible,SO,M,Tu,E<:InternalEnergy,D,BI}
    (; coeffs, hef, he) = model.energy
    interpolate!(hef, he)
    correct_boundaries!(hef, he, config.boundaries.he, time, config)
    (; Tref) = coeffs
    Cp = model.fluid.cp; R = model.fluid.R; gamma = model.fluid.gamma
    @. Psif.values = (Cp.values/gamma.values) / (R.values*(hef.values + (Cp.values/gamma.values)*Tref))
end

function temperature_to_energy!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, T::ScalarField, he::ScalarField
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:InternalEnergy,D,BI}
    (; coeffs) = model.energy
    (; Tref) = coeffs
    Cp = model.fluid.cp; gamma = model.fluid.gamma
    @. he.values = (Cp.values/gamma.values)*(T.values - Tref)
end

function energy_to_temperature!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, he::ScalarField, T::ScalarField
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:InternalEnergy,D,BI}
    (; coeffs) = model.energy
    (; Tref) = coeffs
    Cp = model.fluid.cp; gamma = model.fluid.gamma
    @. T.values = he.values * gamma.values / Cp.values + Tref
end

function energy_clamp!(
    model::Physics{T1,F,SO,M,Tu,E,D,BI}, he::ScalarField, Tmin, Tmax
    ) where {T1,F<:AbstractCompressible,SO,M,Tu,E<:InternalEnergy,D,BI}
    (; coeffs) = model.energy
    (; Tref) = coeffs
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
    (; IDs_range) = BC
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
# stress), U_f upwinded by the mass flux; boundary faces use `_boundary_sngrad` at `time`, periodic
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

# stress per unit viscosity, τ/μ_eff, and its transpose part dev2((∇U)ᵀ), from G[i,j] = ∂U_i/∂x_j
@inline _stress(G, ::Type{TF}) where TF = G + G' - (TF(2)/3)*tr(G)*I
@inline _dev2_transpose(G, ::Type{TF}) where TF = G' - (TF(2)/3)*tr(G)*I

@kernel inbounds=true function _viscous_work_cells!(
    Phi, mueff, mueffc, gradU, U, mdotf, gDiff, cells::AbstractArray{Cell{TF,SV,UR}}, cell_faces, cell_nsign, faces
    ) where {TF,SV,UR}
    i = @index(Global)
    volume, faces_range = cells.volume[i], cells.faces_range[i]
    Ti = _dev2_transpose(gradU[i], TF)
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
        Tt = _face_flux_tensor(nothing, mueffc, fID, wi, μi, Ti, nID, _dev2_transpose(gradU[nID], TF))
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
    (; IDs_range) = BC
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
            _dev2_transpose(gradU[cID], TF), pcID, _dev2_transpose(gradU[pcID], TF))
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
    (; IDs_range) = BC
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
        normal, area, delta = faces.normal[fID], faces.area[fID], faces.delta[fID]
        Mb = _patch_gradient(gradU[cID], _boundary_sngrad(BC, U[cID], delta, normal, faces, fID, time), normal)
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
