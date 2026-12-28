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
function setup(algorithm::VOFPISO, state)
    (; model, region) = state
    (; alpha, alphaf, phif) = model.flow
    mesh = model.domain
    (; area, normal, delta) = mesh.faces
    ∇alpha = kept!(bind!(region, grad(alpha; buffer=alphaf)))
    ∇alphaface = bind!(region, face(∇alpha; bcs=ConstantVector(mesh))) # an interface meets a boundary at right angles
    n̂S = @field (interface_normal(∇alphaface.result, delta) ⋅ normal)*area
    kappa = bind!(region, div(n̂S)) # κ = ∇⋅n̂
    ϕ_c = FaceScalarField(mesh)
    weight = ScalarField(mesh)
    kappaface = bind!(region, face(kappa, Weighted(weight)))
    sources = field_sources(region, :interface_pressure, alpha)
    pressure = isnothing(sources) ? nothing : (; sources, face=bind!(region, face(sources.Su, Weighted(weight))))
    α_eqn = Equation(Time(alpha) + Divergence(phif, alpha; scheme=Bounded(TVD(VanLeer()))) + FaceFlux(ϕ_c, alpha) == 0;
        region, integrator=FEuler(), bounds=FluxCorrected(LocalExtrema(0, 1))) # local extrema, so no isolated α = 1 cell appears
    Δα = FaceJump(alpha, alphaf)
    surface_force = _sum_jumps(params(model.material).sigma*(kappaface*Δα), _pressure_jump(pressure, Δα))
    (; mixture_setup(algorithm, state, α_eqn, ∇alpha; surface_force)..., ϕ_c, n̂S, ∇alphaface, kappa, kappaface, weight, pressure,
        speed=@field abs(phif)/area)
end
_pressure_jump(::Nothing, Δα) = nothing
_pressure_jump(p, Δα) = (-1)*(p.face*Δα)

courant_criteria((; model, phif, params)::Bound{<:VOFPISO}) = (ConvectiveCo(),
    FluxCo(:interface, @field(abs(phif)); weight=@field(near_interface($(model.flow.alpha))), target=params.max_interface_courant))

function iterate!(solver::Bound{<:VOFPISO})
    grad!(solver.∇alpha)
    compress!(solver)
    advance_alpha!(solver)
    update_models!(solver, AfterPhase()) # the material's mixture of the new alpha first
    derived!(solver)
    mass_flux!(solver)
    interface_forces!(solver)
    piso_step!(solver)
end

# NEW SECTION: the interface

# the flux min(cα |u⋅n|, max|u⋅n|) n̂⋅S α(1 - α), which compresses the interface along its normal
function compress!((; region, params, speed, n̂S, alphaface, ∇alphaface, ϕ_c))
    interpolate!(∇alphaface)
    interpolate!(alphaface)
    fastest = maximum(region, speed) # for stability
    @. ϕ_c = min(params.cAlpha*speed, fastest)*n̂S*alphaface*(1 - alphaface)
end

# κ and the interface pressure on the faces, weighted by |∇α|
function interface_forces!((; ∇alpha, ∇alphaface, kappa, kappaface, weight, pressure))
    interpolate!(∇alphaface)
    div!(kappa)
    @. weight = norm(∇alpha)
    interpolate!(kappaface)
    interface_pressure!(pressure)
end
interface_pressure!(::Nothing) = nothing
interface_pressure!((; sources, face)) = (coefficients!(sources); interpolate!(face))

# the unit normal ∇α/|∇α|, zero below a noise floor of 1e-8 per cell distance
@inline interface_normal(g, delta) = (m = norm(g); m > oftype(m, 1e-8)/delta ? g/m : zero(g))
@inline near_interface(α) = (α > 0.01) & (α < 0.99)
