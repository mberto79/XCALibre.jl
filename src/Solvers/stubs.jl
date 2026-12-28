# stubs while the algorithms are converted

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

export VOFPISO

"""
    VOFPISO(; ncorrectors=0, pref=nothing, inner_loops=3, cAlpha=1.0, max_interface_courant=0.5, flux_memory=nothing)

Transient flow of two immiscible phases (`VOF`): the volume fraction as a bounded explicit transport that keeps the interface
sharp, then a PISO step for `U` and `p_rgh` with surface tension. `cAlpha`: compression of the interface;
`max_interface_courant`: the Courant number an `Adaptive` step aims at in the cells of the interface;
`ncorrectors`, `pref`, `inner_loops`, `flux_memory`: as in [`PISO`](@ref).
"""
@kwdef struct VOFPISO{P,T,C,Y<:Union{Nothing,FluxMemory}} <: AbstractAlgorithm
    pref::P = nothing
    inner_loops::Int = 3
    ncorrectors::Int = 0
    cAlpha::T = 1.0
    max_interface_courant::C = 0.5
    flux_memory::Y = nothing
end

accepts(::Type{<:VOFPISO}, flow) = flow isa VOF
default_algorithm(::VOF, ::Transient) = VOFPISO()

# surface tension σκ∇α and the sources `interface_pressure` (Pa) act on the faces, as the pressure does: a cell force
# would drive the light phase

export DriftFluxPISO

"""
    DriftFluxPISO(; ncorrectors=0, pref=nothing, inner_loops=3, flux_memory=nothing)

Transient flow of a mixture whose dispersed phase drifts through the continuous one (`DriftFlux`): the drift velocity
from drag, buoyancy and the inertia of the grains, the volume fraction as a bounded explicit transport with the drift and the turbulent dispersion, then
a PISO step for `U` and `p_rgh` with the stress of the drift. An `Adaptive` step follows the faster of the two phases. `ncorrectors`, `pref`, `inner_loops`, `flux_memory`: as in [`PISO`](@ref).
"""
@kwdef struct DriftFluxPISO{P,Y<:Union{Nothing,FluxMemory}} <: AbstractAlgorithm
    pref::P = nothing
    inner_loops::Int = 3
    ncorrectors::Int = 0
    flux_memory::Y = nothing
end

accepts(::Type{<:DriftFluxPISO}, flow) = flow isa DriftFlux
default_algorithm(::DriftFlux, ::Transient) = DriftFluxPISO()


export FilmPISO

"""
    FilmPISO(; inner_loops=2, max_capillary_courant=1.0, h_floor=1e-15)

The thickness and velocity of an `EFM` flow, coupled by `inner_loops` correctors per step. `h` is convected by its scheme, `LUST()` for
`Linear()`, under which it is free to oscillate from cell to cell. The step is at most
`max_capillary_courant` of that in which a capillary wave crosses a cell; `h_floor`: the least thickness (m) the wall friction
divides by.
"""
@kwdef struct FilmPISO{C,L} <: AbstractAlgorithm
    inner_loops::Int = 2
    max_capillary_courant::C = 1.0
    h_floor::L = InSI(1e-15)
end
units(::Type{<:FilmPISO}) = (h_floor=SI.distance,)

built_on(::Type{<:FilmPISO}) = :flow
accepts(::Type{<:FilmPISO}, flow) = flow isa EFM
default_algorithm(::EFM, ::Transient) = FilmPISO()
supports(::Type{<:FilmPISO}, ::SteadyState) = false
closes_pass(::Type{<:FilmPISO}) = true
# the wetting field is written after the film's fields
output_fields(solver::Bound{<:FilmPISO}, fields) = [fields; :w => solver.w]

