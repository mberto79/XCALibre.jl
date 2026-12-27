# NEW SECTION: the weight of a fluid, balanced on the faces with its pressure

# What drives a flow with gravity is ∇p - ρg. Both parts act on the faces, as the jump J = Δp - ρ_f Δ(g⋅x), whose
# least-squares gradient is zero where J is zero on the faces of a cell: a fluid at rest stays at rest on any mesh.
struct Weight{R,B,D,F,H,J}
    rho::R     # ρ in the cells and on the boundary
    rho_b::B
    density::D # at the faces, zero where a boundary condition leaves the pressure to the fluid, which balances the weight there
    flux::F    # ρ_f g⋅S_f
    head::H    # Δ(g⋅x)
    jump::J    # ρ_f Δ(g⋅x)
end

# the gradient that drives the flow of `state`, and the weight of its fluid: `nothing` without gravity, and then ∇p
function driving_gradient((; model, config, region))
    (; p, pf) = model.flow
    flow, mesh = params(model.flow), model.domain
    g = checked_gravity(mesh, ModelPhysics.gravity(flow))
    isnothing(g) && return bind!(region, grad(p; buffer=pf)), nothing
    gx, gxf, ρf = ScalarField(mesh), FaceScalarField(mesh), FaceScalarField(mesh)
    on_geometry!(region, () -> (head!(gx, g, mesh.cell_centre); head!(gxf, g, mesh.faces.centre)))
    head = FaceJump(gx, gxf) + ShiftJump(ConstantScalar(one(value_type(mesh))), g)
    weight = Weight(weighed_density(flow, model)..., ρf, FaceScalarField(mesh), head, ρf*head)
    Δp = FaceJump(FaceView(p; region, bcs=config.boundaries.p, buffer=pf))
    Grad(Δp + (-1)*weight.jump; region, scheme=LeastSquares(), bcs=config.boundaries.p), weight
end
# the hydrostatic head g⋅x at the points x (cell or face centres)
head!(gx, g, x) = (gx.values .= dot.(Ref(g), x); gx)

weighed_density(flow, (; material)) = material.rho, material.rhof
# β(Tref - T), where the pressure of a flow of constant density is less its hydrostatic part at Tref (Boussinesq)
function weighed_density(::Incompressible, (; energy, material, domain))
    β, Tref = map(value_type(domain), (params(material).beta, params(energy).Tref))
    map(T -> Pointwise(T -> β*(Tref - T), T), (energy.T, energy.Tf))
end

# the terms of a pressure equation with the coefficient `rf`, and the flux of the weight beside -rf ∇p
weighted(terms, ::Nothing, rf, p) = terms
weighted(terms, w::Weight, rf, p) = terms + FaceFlux(Pointwise(*, rf, w.flux), p)
# the gradient that drives the flow with its face jump, as the Laplacian `scheme` of the pressure takes it: what SIMPLEC adds with
driving_jump(∇p, scheme) = (∇p, scheme isa Corrected ? corrected(∇p) : jump_of(∇p))

# the weight of the present state, and the gradient that drives the next pass
drive!(solver) = drive!(solver.buoyancy, solver)
drive!(::Nothing, solver) = nothing
drive!(w::Weight, solver) = (weigh!(w, solver); grad!(solver.∇p))
weigh!(::Nothing, solver) = nothing
function weigh!((; rho, rho_b, density, flux, head)::Weight, (; model, config, region))
    mesh = model.domain
    face_term!(mesh, (density, flux), weighed, head, rho, rho_b, (; bcs=unconnected(config.boundaries.p), region.clock.time);
        partner=(identity, -), boundary=true)
end
# the mean of two cells: ρg⋅Δx is then ∫ρg⋅dx between them where ρ is linear
@inline weighed(face, head, ρ...) = (ρf = face_density(face, ρ...); (ρf, ρf*jump_flux(face, head)))
@inline face_density(face, ρ, ρb, p) = (ρ[face.P] + ρ[face.N])/2
@inline function face_density(face::BoundaryFace, ρ, ρb, p)
    ρf = (ρ[face.cell] + ρb[face.index])/2
    given = with_condition((bc, i) -> boundary_law(bc, BoundaryFace(face.faces, face.index, face.cell, i), patch_data(bc), (; p.time)) isa Value,
        p.bcs, face.index)
    ifelse(something(given, false), ρf, zero(ρf))
end
