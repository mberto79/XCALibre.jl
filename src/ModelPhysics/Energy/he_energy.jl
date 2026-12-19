export SensibleEnthalpy, InternalEnergy, TotalEnergy
export thermo_Psi!

"""
    SensibleEnthalpy(; Tref, T_limits=nothing)

Energy as the sensible enthalpy `he = cp (T - Tref)` of a compressible flow, with the pressure work and the
kinetic-energy terms: owns `he` (solved at `AfterMomentum()`) and `T` (derived), and the face values and
work fields its equation reads. `T_limits = (Tmin, Tmax)` clamps the temperature after each energy solve.
"""
struct SensibleEnthalpy{T,L} <: AbstractEnergyModel
    Tref::T
    T_limits::L
end
SensibleEnthalpy(; Tref, T_limits=nothing) = SensibleEnthalpy(values(to_si(SensibleEnthalpy; Tref, T_limits))...)

"""
    InternalEnergy(; Tref, T_limits=nothing)

Energy as the internal energy `he = cv (T - Tref)`, `cv = cp/γ`, with the pressure work `-p ∇·U` and no
kinetic-energy terms: owns `he` (solved at `AfterMomentum()`) and `T` (derived). `T_limits = (Tmin, Tmax)` clamps
the temperature after each energy solve.
"""
struct InternalEnergy{T,L} <: AbstractEnergyModel
    Tref::T
    T_limits::L
end
InternalEnergy(; Tref, T_limits=nothing) = InternalEnergy(values(to_si(InternalEnergy; Tref, T_limits))...)

const HeEnergy = Union{SensibleEnthalpy,InternalEnergy}
units(::Type{<:HeEnergy}) = (Tref=SI.temperature, T_limits=SI.temperature)

Energy{E}(; kwargs...) where E<:HeEnergy = (m = E(; kwargs...); Energy{E,typeof(m)}(m))

"""
    TotalEnergy()

Energy as the total energy `rhoE` of a density-based algorithm (`Godunov()`), which advances `rhoE` and
recovers `T` through the equation of state: owns `rhoE` and `T`, both written by the algorithm, and the
face values `Tf`. Until 0.8.0 a supersonic case gives `Energy{SensibleEnthalpy}(...)`, which means this.
"""
struct TotalEnergy <: AbstractEnergyModel end
Energy{TotalEnergy}() = Energy{TotalEnergy,TotalEnergy}(TotalEnergy())

fields(::TotalEnergy) = (rhoE=work_field(ScalarField; units=SI.pressure),
    T=FieldSpec(ScalarField; units=SI.temperature, solved=false, predicted=false), Tf=work_field(FaceScalarField; units=SI.temperature))
update!(::Bound{<:TotalEnergy}) = nothing

fields(::HeEnergy) = (he=FieldSpec(ScalarField; units=SI.specific_energy, predicted=false), T=FieldSpec(ScalarField; units=SI.temperature, solved=false, predicted=false),
    mueff_cell=work_field(ScalarField; units=SI.dynamic_viscosity), hef=work_field(FaceScalarField; units=SI.specific_energy),
    Tf=work_field(FaceScalarField; units=SI.temperature), K=work_field(ScalarField; units=SI.specific_energy), Kf=work_field(FaceScalarField; units=SI.specific_energy),
    S_he=work_field(ScalarField; units=SI.pressure*SI.frequency))
dependencies(::Type{<:HeEnergy}) = (:U, :p, :rho, :mdotf, :mueff, :cp, :gamma, :Pr)
slot(::HeEnergy) = AfterMomentum()

function setup(m::HeEnergy, state)
    (; he, T, K, S_he, rho, mdotf, region) = state
    (; schemes, boundaries) = region.numerics
    msh = mesh(region)
    (; cp, gamma) = state
    keff = FaceScalarField(msh)
    divK = ScalarField(msh)
    dKdt = ScalarField(msh)
    Phi = ScalarField(msh) # viscous heating: ∇·(τeff·U) for h, τeff:∇U for e
    # keep he when it already yields T (a continued run); rebuild it from a changed T
    divK.values .= temperature.(Ref(m), he.values, cp.values, gamma.values) # divK as scratch, set in update! before use
    divK.values == T.values || (he.values .= energy.(Ref(m), T.values, cp.values, gamma.values))
    g = _total_gradient(m, schemes.he, he, K, msh, region, boundaries.he)
    energy_eqn = Equation(
        Time(rho, he) + _he_convection(schemes.he.divergence, mdotf, he, g) - Laplacian(keff, he)
        == Source(S_he) - Source(divK) - Source(dKdt) + Source(Phi); region)
    rates = _energy_rates(m, energy_eqn.time_term, state, S_he, dKdt, region)
    (; energy_eqn, keff, divK, dKdt, Phi, total_gradient=g, rates, gradU=bind!(region, grad(state.U)))
end

# the internal-energy equation has no kinetic-energy flux
_total_gradient(::SensibleEnthalpy, args...) = total_enthalpy_grad(args...)
_total_gradient(::InternalEnergy, args...) = nothing

# dp/dt; d(ρK)/dt from ρK and ρⁿ½|Uⁿ|² (no old level of K: it would hold the predicted velocity's)
_energy_rates(::InternalEnergy, args...) = nothing
_energy_rates(::SensibleEnthalpy, term, state, S_he, dKdt, region) = (p=rate(state.p, term; region, result=S_he),
    K=rate(term; region, result=dKdt), K0=_kinetic_levels(term.type, state, region))
_kinetic_levels(t::Time, state, region) = _kinetic_levels(Discretise.ddt_scheme(t), state, region)
_kinetic_levels(::SteadyState, state, region) = nothing
_kinetic_levels(s, state, region) =
    ntuple(k -> (old(region, state.rho, k), old(region, state.U, k)), Discretise.previous_levels(s))

_kinetic_rate!(r, rho, K, ::Nothing) = nothing
function _kinetic_rate!(r, rho, K, levels::Tuple{Any}) # one level, held in the result
    rho0, U0 = only(levels)
    rhoK0 = r.result.values
    foreach_cell(r.result) do i
        rhoK0[i] = rho0[i]*_kinetic(U0[i])
    end
    ddt!(r, Base.broadcasted(*, rho.values, K.values), rhoK0)
end
_kinetic_rate!(r, rho, K, levels) = ddt!(r, Base.broadcasted(*, rho.values, K.values),
    map(((ρ, U),) -> Base.broadcasted((ρ, x, y, z) -> ρ*_kinetic(SVector(x, y, z)), ρ.values, U.x.values, U.y.values, U.z.values), levels))

# the he equation with the coefficients and sources of the current flow, then T from he
function update!(m::Bound{<:HeEnergy})
    (; he, T, cp, gamma, region, params) = m
    _conductivity!(params, m)
    _sources!(params, m)
    solve!(m.energy_eqn)
    limit = something(params.T_limits, region.numerics.solvers.he.limit, Some(nothing)) # solvers.he.limit: 0.7, until theme 6
    isnothing(limit) || clamp!(he.values, (energy(params, Tl, cp.values, gamma.values) for Tl ∈ limit)...)
    T.values .= temperature.(Ref(params), he.values, cp.values, gamma.values)
end

_conductivity!(::SensibleEnthalpy, m) = @. m.keff.values = m.mueff.values / m.Pr.values
_conductivity!(::InternalEnergy, m) = @. m.keff.values = m.mueff.values * m.gamma.values / m.Pr.values # keff/cv = mueff γ/Pr

# h + K: kinetic-energy transport, dp/dt and the viscous work ∇·(τ·U)
function _sources!(::SensibleEnthalpy, m)
    (; U, rho, mdotf, mueff, he, K, Kf, mueff_cell, region, energy_eqn, divK, Phi, total_gradient, rates, gradU) = m
    # the solver refreshed ∇U from the predicted U; the viscous work reads its face values
    Uf = gradU.buffer
    foreach_cell(K) do i
        K[i] = _kinetic(U[i])
    end
    # K takes the face interpolation of the he convection term, so h + K is convected
    # by one discrete operator; boundary faces keep K of the boundary velocity
    foreach_face(Kf) do i
        Kf[i] = _kinetic(Uf[i])
    end
    kinetic_face!(mesh(region), Kf, K, he, total_gradient, mdotf, find_term(Divergence, energy_eqn).type.scheme)
    @. Kf.values *= mdotf.values
    div!(Div(Kf; mesh=mesh(region), result=divK))
    time_level!(energy_eqn.time_term, he, rho, energy_eqn.clock) # c of a Crank-Nicolson step
    _kinetic_rate!(rates.K, rho, K, rates.K0)
    ddt!(rates.p)
    viscous_work!(mesh(region), Phi, mueff, mueff_cell, U, Uf, gradU, mdotf, region.numerics.boundaries.U, region.clock.time)
end

# e: pressure work -p ∇·U and the dissipation τ:∇U, no kinetic terms
function _sources!(::InternalEnergy, m)
    (; p, S_he, mueff_cell, divK, dKdt, Phi, gradU, region) = m
    @. divK.values = 0
    @. dKdt.values = 0
    G = gradU.result
    foreach_cell(S_he) do i
        S_he[i] = -p[i]*tr(G[i])
    end
    viscous_dissipation!(Phi, mueff_cell.values, gradU, region.numerics.boundaries.U, mesh(region))
end

# NEW SECTION: thermodynamics of he = c (T - Tref): c = cp for the enthalpy, cv = cp/γ for the internal energy

capacity(::SensibleEnthalpy, cp, γ) = cp
capacity(::InternalEnergy, cp, γ) = cp/γ
@inline energy(e::HeEnergy, T, cp, γ) = capacity(e, cp, γ)*(T - oftype(T, e.Tref)) # Tref in the field precision
@inline temperature(e::HeEnergy, he, cp, γ) = he/capacity(e, cp, γ) + e.Tref
# a FixedTemperature bound to the energy variable gives its face value from the model
@inline (e::HeEnergy)(T, cp, γ) = energy(e, T, cp, γ)
energy_variable(::HeEnergy) = :he
# ψ = ρ/p of the ideal gas
@inline compressibility(e::HeEnergy, he, cp, γ, R) = (c = capacity(e, cp, γ); c/(R*(he + c*e.Tref)))

# ψ at the cells and at the faces (he with its boundary values)
function thermo_Psi!(model::Physics, Psi::ScalarField)
    (; cp, gamma, R) = model.material
    Psi.values .= compressibility.(Ref(model.energy.params), model.energy.he.values, cp.values, gamma.values, R.values)
end
function thermo_Psi!(model::Physics, Psif::FaceScalarField, time, config)
    (; hef, he) = model.energy
    (; cp, gamma, R) = model.material
    interpolate!(model.domain, hef, he)
    correct_boundaries!(model.domain, hef, he, config.boundaries.he, time, config)
    Psif.values .= compressibility.(Ref(model.energy.params), hef.values, cp.values, gamma.values, R.values)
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

# internal-face K with the face weights of the he scheme; its correction is that of h + K less that of h, so
# h ≫ K cancels no digits of K
kinetic_face!(mesh, Kf, K, he, ::Nothing, mdotf, s) = interior_face_values!(mesh, Kf) do face, f, P, N
    _kinetic_value(s, face, mdotf[f], K, P, N, () -> face_correction(s, face, mdotf[f], CellPair(K, nothing, P, N)))
end
function kinetic_face!(mesh, Kf, K, he, g, mdotf, s)
    grad!(g)
    H, ∇H, ∇h = Pointwise(+, he, K), Pointwise(+, g.h.result, g.K.result), g.h.result
    interior_face_values!(mesh, Kf) do face, f, P, N
        F = mdotf[f]
        _kinetic_value(s, face, F, K, P, N,
            () -> face_correction(s, face, F, CellPair(H, ∇H, P, N)) - face_correction(s, face, F, CellPair(he, ∇h, P, N)))
    end
end
@inline function _kinetic_value(s, face, F, K, P, N, correction)
    wP, wN = face_weights(s, face, F)
    v = wP*K[P] + wN*K[N]
    has_correction(s) ? v + correction() : v
end

function viscous_dissipation!(Phi::ScalarField, mueff_cell, gradU, U_BCs, mesh)
    G = gradU.result
    foreach_cell(Phi) do i
        Phi[i] = mueff_cell[i]*_devS2(G[i]) # τ:∇U = μ 2 dev(S):dev(S)
    end
    zero_patch_cells!(BC -> BC isa Union{Slip,Symmetry}, Phi, mesh, U_BCs) # no shear stress at the patch
end

