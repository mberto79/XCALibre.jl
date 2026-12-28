
potential_condition(bc::Union{AbstractDirichlet,ModelPhysics.TotalPressure}, value) = Dirichlet(bc.patch, value)
potential_condition(bc, value) = connects(bc) ? bc : Zerogradient(bc.patch, value)

# the velocity without divergence nearest to U: U - ∇Φ with ∇²Φ = ∇⋅U
struct Projection <: AbstractModel end
@maths function update!((; U, Phi, phif, area)::Projection; correctors, reference)
    phif .= flux(U)
    Phi_eqn = -Laplacian(1, Phi) == -div(phif)
    solve!(Phi_eqn; correctors, reference, relaxation=nothing)
    phif .+= flux(Phi_eqn)
    U .= reconstruct(phif/area)
end

# the conditions of the potential follow those of p (fixed p: zero potential, periodic stays periodic, else zero gradient); `from_rest` projects the flux
# of the velocity conditions only, else the current velocity (a non-gradient remainder stays as spurious circulation)
function potential_flow!((; domain, flow), (; schemes, solvers, boundaries); ncorrectors=0, pref=nothing, time=0, from_rest=true)
    ncorrectors >= 0 || throw(ArgumentError("ncorrectors must be non-negative"))
    (; U, Uf) = flow
    TF = value_type(domain)
    of_potential = map(bc -> potential_condition(bc, zero(TF)), boundaries.p)
    from_rest && initialise!(U, [0.0, 0.0, 0.0])
    wrote!(U; ghosts=false)
    fields = (; U, Uf, Phi=ScalarField(domain), phif=FaceScalarField(domain))
    region = Region(:potential_flow, domain, Clock(TF; time=TF(time)), fields,
        (; schemes=(; schemes.U, Phi=schemes.p), solvers=(Phi=solvers.p,), boundaries=(; boundaries.U, Phi=of_potential)))
    declare!(region, :Uf, FieldSpec(FaceVectorField; of=:U), Projection())
    m = bound_to(region, Projection())
    options = (correctors=ncorrectors, reference=isnothing(pref) && !any(bc -> bc isa Dirichlet, of_potential) ? zero(TF) : pref)
    define!(m -> update!(m; options...), m)
    update!(m; options...)
    refresh_reads!(region, at_faces(region, U))
    (; residual=only(region.equations).stats[1].initial_residual, flux=fields.phif, potential=fields.Phi)
end
