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

# NEW SECTION: Setup and main solver loop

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
courant_criteria(s::Bound{<:Godunov}) = (AcousticCo(s.diffusivity, s.gas.law),)

# ∂W/∂t + ∇⋅F(W) - ∇⋅Fv(W) = S of the conserved state W = (ρ, ρU, ρE)
function setup(algorithm::Godunov, state)
    (; model, config, region) = state
    (; schemes, boundaries) = config
    (; U, p, Uf, pf) = model.flow
    (; rho, rhof, nu, gamma) = model.material
    (; T, Tf, rhoE, kappaf) = model.energy
    mesh = model.domain
    TF = value_type(mesh)
    law = PerfectGas(TF, params(model.material))
    g = checked_gravity(mesh, ModelPhysics.gravity(params(model.flow)))
    gravity = isnothing(g) ? nothing : SVector{3,TF}(g)

    gradU = velocity_gradient(region, model.flow) # the turbulence model's ∇U
    gradT = Grad(T, schemes.T; region, bcs=boundaries.T, buffer=Tf)
    # read by the reconstruction alone; ρ has no schemes and takes p's
    p_schemes = schemes.p
    gradRho, gradP = isempty(requires(algorithm.reconstruction)) ? (nothing, nothing) :
        (Grad(rho, p_schemes; region, bcs=(), buffer=rhof), Grad(p, p_schemes; region, bcs=boundaries.p, buffer=pf))
    pface = FaceView(p; region, bcs=boundaries.p, buffer=pf)
    nueff = FaceScalarField(mesh)

    W = StateField((; rho, rhoU=VectorField(mesh), rhoE))
    gas = (; rho, U, p, T, Uf, gradRho, gradU, gradP, gradT, law, gravity, centre=mesh.cells.centre)
    F, Fv = InviscidFlux(algorithm.flux, gas), ViscousFlux(Pointwise(*, rhof, nueff), kappaf, gas)
    W_eqn = Equation(Time(W) + Divergence(F, W; scheme=algorithm.reconstruction) - Divergence(Fv, W) == weight_of(gravity, rho, U);
        region, bounds=(; rho=(eps(TF), typemax(TF))))

    # the conserved state the stages advance; the primitives are derived from it (rebuilt from them, not bitwise)
    restart_data!(region, :rhoU, W.fields.rhoU)
    # the end of a step computes them for the next
    gradients = filter(!isnothing, (; gradU, gradT, gradRho, gradP))
    foreach(((n, f),) -> restart_data!(region, n, f), pairs((; map(∇ -> ∇.result, gradients)..., nueff, kappa_eff=kappaf)))
    Pr, Pr_t = TF(model.material.Pr[1]), TF(params(model.energy).Pr_t)
    alphat = eddy_diffusivity(region, model.turbulence.nutf, model.material.Pr, Pr_t)
    diffusivity = Pointwise((ν, νt, γ) -> max(ν + νt, γ*(ν/Pr + νt/Pr_t)), nu, model.turbulence.nut, gamma)
    (; model, config, W, W_eqn, gas, gradU, gradT, gradRho, gradP, pface, nueff, alphat, diffusivity)
end
weight_of(::Nothing, rho, U) = 0
weight_of(g, rho, U) = Source((; rhoU=Pointwise(ρ -> ρ*g, rho), rhoE=weight_power(g, rho, U)))

# effective viscosity, and thermal conductivity ρ cₚ(ν/Pr + α_t)
function derived!((; model, nueff, alphat, gas)::Bound{<:Godunov})
    (; rhof, nuf, gammaf, Pr) = model.material
    (; kappaf) = model.energy
    (; R) = gas.law
    update_nueff!(nueff, nuf, model.turbulence)
    eddy_diffusivity!(alphat)
    @. kappaf = rhof*heat_capacity(gammaf, R)*(nuf/Pr + alphat.result)
    nothing
end
@inline heat_capacity(γ, R) = γ/(γ - 1)*R

# conserved state, face fields, gradients and viscous coefficients from the primitive fields
function start!(solver::Bound{<:Godunov})
    (; model, W, gas) = solver
    (; U, p, T, law) = gas
    foreach_cell(i -> W[i] = conserved(law, gas_state(law, density(law, p[i], T[i]), U[i], p[i])), W)
    interpolate!(solver.region, model.material.rhof, model.material.rho)
    derived!(material(solver))
    derived!(solver) # the temperature of a wall that takes a heat flux reads the conductivity
    gradients!(solver)
end

iterate!(solver::Bound{<:Godunov}) = advance_state!(solver, solver.region.scheme)
function advance_state!(solver, ::AbstractIntegrator)
    advance!(() -> (gas_state!(solver); derived!(solver)), solver.W_eqn; dt=cell_time_step(solver.dt_control, solver.region.clock))
    gas_state!(solver)
end

# a linearised solve of W at the time of the step or stage
function advance_state!(solver, ::TimeScheme)
    if first_pass(solver) # the conditions are of another time than the last solve's, the state of another try of the step
        gas_state!(solver)
        foreach(derived!, solver.models)
        derived!(solver)
    end
    solve!(solver.W_eqn)
    gas_state!(solver)
end

# the primitives, properties, face values and gradients of the conserved state
function gas_state!(solver)
    (; W, gas) = solver
    (; U, p, T, law) = gas
    foreach_cell(i -> ((U[i], p[i], T[i]) = primitive(law, W[i]..., T[i])), W)
    derived!(material(solver))
    gradients!(solver)
end

# the face values and gradients of the primitives, those the reconstruction reads among them, and the mass flux
function gradients!((; model, region, gradU, gradT, gradRho, gradP, pface))
    (; rho, rhof) = model.material
    if isnothing(gradP)
        interpolate!(region, rhof, rho)
        grad!((gradU, gradT))
        interpolate!(pface) # a total pressure reads Uf
    else
        grad!((gradRho, gradU, gradP, gradT)) # rhof first: the condition of a mass flow reads it
    end
    flux!(model.domain, model.flow.mdotf, model.flow.Uf, rhof)
end
