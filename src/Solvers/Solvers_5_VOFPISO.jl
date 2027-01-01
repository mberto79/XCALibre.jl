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

# local extrema, so no isolated α = 1 cell appears
default_schemes(::VOFPISO) = (alpha=Schemes(divergence=Bounded(TVD(VanLeer()))),)

@maths courant_criteria((; alpha, phif, max_interface_courant)::VOFPISO) = (ConvectiveCo(),
    FluxCo(:interface, abs(phif); weight=near_interface.(alpha), target=max_interface_courant))

@maths start!((; self)::VOFPISO) = start_phases!(self)

@maths function iterate!((; U, p_rgh, alpha, phif, mdotf, rho, nu, nut, gravity, centre, sigma, cAlpha, normal, area, delta, self)::VOFPISO)
    # α moves with the flow, and at min(cα|u⋅n|, max|u⋅n|) along the unit normal n̂ of the interface, which meets a boundary at right angles
    n̂ = interface_normal.(mean(grad(alpha); boundary=zero(gravity)), delta)
    speed, ϕ_c = abs(phif)/area, similar(phif)
    α_f = convected(alpha, phif)
    ϕ_c .= min(cAlpha*speed, maximum(speed))*(n̂ ⋅ normal)*area*α_f*(1 - α_f)
    advance_fraction!(self, Time(alpha) + Divergence(phif, alpha) + FaceFlux(ϕ_c, alpha) == 0, FluxCorrected(LocalExtrema(0, 1)))

    # the surface tension -σ(∇⋅n̂)∇α and the pressure of the interface, on the faces as the pressure is: a force in the cells would drive the light phase
    κ, p_i = div((n̂ ⋅ normal)*area), given_sources(:interface_pressure, alpha)
    at_interface = Weighted(stored(norm(grad(alpha))))
    F = (mean(p_i; scheme=at_interface) - sigma*mean(κ; scheme=at_interface))*normal_gradient(alpha)
    U_eqn = Time(rho, U) + Divergence(mdotf, U) - ViscousStress(rho*(nu + nut), U) == 0
    piso_step!(self, U_eqn, F)
end

# the unit normal ∇α/|∇α|, zero below a noise floor of 1e-8 per cell distance
@inline interface_normal(g, delta) = (m = norm(g); m > oftype(m, 1e-8)/delta ? g/m : zero(g))
@inline near_interface(α) = (α > 0.01) & (α < 0.99)
