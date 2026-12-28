# NEW SECTION: the weight of a fluid, balanced on the faces with its pressure

# What drives a flow with gravity is ∇p - ρg. Both parts act on the faces, as the jump J = Δp - ρ_f Δ(g⋅x), whose
# least-squares gradient is zero where J is zero on the faces of a cell: a fluid at rest stays at rest on any mesh.
struct Weight{R,F,G}
    rhoface::R # the mean of two cells: ρg⋅Δx is then ∫ρg⋅dx between them where ρ is linear
    flux::F    # ρ_f g⋅S_f
    ∂W∂n::G    # its formula
end

# the gradient that drives the flow of `state`, and the weight of its fluid: `nothing` without gravity, and then ∇p
function driving_gradient((; model, config, region))
    (; p, pf) = model.flow
    flow, mesh = params(model.flow), model.domain
    g = checked_gravity(mesh, ModelPhysics.gravity(flow))
    isnothing(g) && return bind!(region, grad(p; buffer=pf)), nothing
    gx, gxf = ScalarField(mesh), FaceScalarField(mesh)
    on_geometry!(region, () -> (@. gx = g ⋅ mesh.cells.centre; @. gxf = g ⋅ mesh.faces.centre))
    ρ, ρb = weighed_density(flow, model)
    rhoface = bind!(region, face(ρ, Midpoint(); bcs=@field(($(BoundaryCell(ρ, mesh)) + ρb)/2), buffer=FaceScalarField(mesh)))
    head = FaceJump(gx, gxf) + ShiftJump(ConstantScalar(one(value_type(mesh))), g)
    jump = balanced_by(rhoface*head, p; region)
    Δp = FaceJump(bind!(region, face(p; buffer=pf)))
    Grad(Δp + (-1)*jump; region, scheme=LeastSquares(), bcs=config.boundaries.p), Weight(rhoface, FaceScalarField(mesh), NormalGradient(jump; region))
end

weighed_density(flow, (; material)) = material.rho, material.rhof
# β(Tref - T), where the pressure of a flow of constant density is less its hydrostatic part at Tref (Boussinesq)
function weighed_density(::Incompressible, (; energy, material))
    (; beta), (; Tref) = params(material), params(energy)
    map(T -> @field(beta*(Tref - T)), (energy.T, energy.Tf))
end

# the terms of a pressure equation with the coefficient `rf`, and the flux of the weight beside -rf ∇p
weighted(terms, ::Nothing, rf, p) = terms
weighted(terms, w::Weight, rf, p) = terms + FaceFlux(@field(rf*w.flux), p)
# the gradient that drives the flow with its face jump, as the Laplacian `scheme` of the pressure takes it: what SIMPLEC adds with
driving_jump(∇p, scheme) = (∇p, scheme isa Corrected ? corrected(∇p) : jump_of(∇p))

# the weight of the present state, and the gradient that drives the next pass
drive!(solver) = drive!(solver.buoyancy, solver)
drive!(::Nothing, solver) = nothing
drive!(w::Weight, solver) = (weigh!(w); grad!(solver.∇p))
weigh!(::Nothing) = nothing
function weigh!((; rhoface, flux, ∂W∂n)::Weight)
    interpolate!(rhoface)
    @. flux = ∂W∂n
end
