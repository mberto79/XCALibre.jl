export Godunov

# NEW SECTION: acoustic Courant number

# spectral radius of the cell: the convective face sum (|U⋅n| + a)A/2V and the diffusive ΓA/δV (2dΓ/dx² on a Cartesian cell),
# Γ the larger diffusivity of momentum and heat
struct AcousticCo{D,G} <: CourantCriterion
    diffusivity::D
    gas::G # its equations of state
end

function courant_rate!(rate, (; diffusivity, gas)::AcousticCo, model)
    mesh = model.domain
    U, T, Γ = model.flow.U, model.energy.T, diffusivity
    A, n, V, δ = mesh.faces.area, mesh.faces.normal, mesh.cells.volume, mesh.faces.delta
    surface_sum!(rate, mesh) do f, s, i, j
        (abs(U[i] ⋅ n[f]) + sound_speed(gas, T[i]))*A[f]/(2*V[i]) + Γ[i]*A[f]/(δ[f]*V[i])
    end
end

# NEW SECTION: the algorithm

"""
    Godunov(; flux=Rusanov(), reconstruction=Upwind(), pseudo_time=LocalTimeStepping())

The density-based algorithm of a `Compressible()` flow with `TotalEnergy()`, for supersonic flows with
shocks: advances [ρ, ρU, ρE] with the Riemann solver `flux` (`Rusanov()`, `HLLC()`), the face reconstruction
`reconstruction`: a convection scheme, `Upwind()`, or `MUSCL(limiter)` with `VanLeer()`, `MinMod()` or `Superbee()`. The `time` of
the case sets how the state advances:

- `Transient(RK2(); dt)`, also `FEuler()` and `SSPRK3()`: explicitly, the step bound by the acoustic Courant number.
- `Transient(BDF2(); dt)`, also `Euler()`, `TRBDF2()`, `ESDIRK3()` and `ESDIRK4()`: solved at the new time, for longer steps. Each
  of the `outer_loops` is a linearised solve of [ρ, ρU, ρE] with the settings `solvers.W` (a Krylov solver with `Jacobi()`).
- `Steady(iterations=n)`: marched to the steady state with `pseudo_time`, each cell with its own step ([`LocalTimeStepping`](@ref)).

The gas may have laws of its heat capacity and viscosity, and the flow `gravity`. A strong expansion leaves a cell at least a tenth of its
temperature per stage.
"""
@kwdef struct Godunov{F,R,T<:LocalTimeStepping} <: AbstractAlgorithm
    flux::F = Rusanov()
    reconstruction::R = Upwind()
    pseudo_time::T = LocalTimeStepping()
end

built_on(::Type{<:Godunov}) = :flow
accepts(::Type{<:Godunov}, flow) = flow isa Compressible
writes(::Type{<:Godunov}) = (:rho, :rhoE, :T)
closes_pass(::Type{<:Godunov}) = true
supports(::Type{<:Godunov}, ::Union{BDF2,MultistageScheme}) = true
supports(::Type{<:Godunov}, s::AbstractIntegrator) = time_accurate(s)
pseudo_time(a::Godunov) = a.pseudo_time
fields(::Godunov) = (rhoU=work_field(VectorField; units=SI.mass_flux/SI.area, restart=true),) # not bitwise that of ρ and U
default_schemes(::Godunov) = (p=Schemes(),) # of the gradients that the reconstruction reads
@maths courant_criteria((; nu, nut, gamma, Pr, Pr_t, material, U)::Godunov) =
    (AcousticCo(max(nu + nut, gamma*(nu/Pr + nut/Pr_t)), once(PerfectGas, value_type(U), material)),)

# ∂W/∂t + ∇⋅F(W) - ∇⋅Fᵥ(W) = S of the conserved state W = (ρ, ρU, ρE)
@maths function state_equation((; rho, rhoU, rhoE, U, p, T, Uf, nu, nut, kappaf, centre, gravity, material, flux, reconstruction, self)::Godunov)
    law = once(PerfectGas, value_type(U), material)
    g = isnothing(gravity) ? nothing : once(checked_gravity, mesh(self.region), gravity)
    limited = !isempty(requires(reconstruction)) # it reads ∇ρ and ∇p, with the schemes of p
    gas = (; rho, U, p, T, Uf, gradRho=limited ? grad(rho; like=p) : nothing, gradU=grad(U), gradP=limited ? grad(p) : nothing, law, gravity=g, centre)
    viscous = (; gas..., gradU=grad(U; limited=false), gradT=grad(T; limited=false))
    F, Fᵥ = InviscidFlux(flux, gas), ViscousFlux(at_faces(rho*(nu + nut)), kappaf, viscous)
    S = isnothing(g) ? 0 : Source((; rhoU=rho*g, rhoE=rho*(U ⋅ g)))
    W = StateField((; rho, rhoU, rhoE))
    Time(W) + Divergence(F, W; scheme=reconstruction) - Divergence(Fᵥ, W) == S
end

@maths function start!((; rho, rhoU, rhoE, U, p, T, material, self)::Godunov)
    law = once(PerfectGas, value_type(U), material)
    (rho, rhoU, rhoE) .= conserved.(law, density.(law, p, T), U, p)
    properties!(self)
    derived!(self)
    fluxes!(self)
end

@maths function iterate!((; rho, self)::Godunov)
    positive = (; rho=(eps(value_type(rho)), typemax(value_type(rho))))
    W_eqn = state_equation(self)
    if self.region.scheme isa AbstractIntegrator
        advance!(W_eqn; bounds=positive, dt=cell_step(self)) do
            primitives!(self)
        end
    else
        first_pass(self) && primitives!(self) # that of another try of the step
        solve!(W_eqn; bounds=positive)
    end
    primitives!(self)
    fluxes!(self)
end
# of each cell under a pseudo time
cell_step(self) = hasproperty(self, :dt_control) ? cell_time_step(self.dt_control, self.region.clock) : nothing

# velocity, pressure and temperature of the conserved state, then what follows from them at the faces
@maths function primitives!((; rho, rhoU, rhoE, U, p, T, material, self)::Godunov)
    (U, p, T) .= primitive.(once(PerfectGas, value_type(U), material), rho, rhoU, rhoE, T)
    properties!(self)
    derived!(self)
end
# at the end of a pass: the stages of a step do not read them
@maths function fluxes!((; U, rho, rhof, mdotf, normal, area)::Godunov)
    rhof .= mean(rho)
    mdotf .= rho*(U ⋅ normal)*area
end
# the conductivity ρcₚ(ν/Pr + α_t), also of the eddy viscosity that the turbulence model leaves
@maths derived!((; rho, nu, nut, gamma, R, Pr, Pr_t, kappaf)::Godunov) =
    kappaf .= rho*(gamma/(gamma - 1)*R)*(nu/Pr + eddy_diffusivity(nut, Pr; Pr_t))
