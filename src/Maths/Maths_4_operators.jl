# NEW SECTION: the operators of a field, current wherever they are read

"""
    grad(φ)

The gradient of a field or formula in the cells, with the schemes and conditions of the field: `∇φ` of a scalar, `G[a, b] = ∂U_a/∂x_b` of a vector. At a face,
the mean of its two cells. `less=b`: `∇p - b`, less the force `b` along the normals that acts with a pressure ([`driving_force`](@ref)), from the two together on the faces. `like=p`: with the schemes of `p`; `cells_only=true`: from the cells
alone, for a field whose values on the boundary nothing gives (`LeastSquares()`).
"""
grad
function apply(self, ::typeof(grad), φ; less=false, like=φ, cells_only=false, limited=true)
    φ, like = _done(φ), _done(like)
    if like !== φ || cells_only
        less === false || throw(ArgumentError("grad(φ; less) takes the schemes of φ"))
        return _cached(() -> _gradient(self.region, φ, schemes_of(self.region, like), limited, cells_only), self.region, :gradient, φ, like, cells_only, limited).result
    end
    less === false && return gradient(self.region, φ; limited).result
    apply(self, reconstruct, apply(self, -, apply(self, normal_gradient, φ), less))
end
function gradient(r, φ; limited=true)
    get(r.fields, something(_name(r, φ), :none), nothing) !== φ ? _cached(() -> _gradient(r, φ, schemes_of(r, φ), limited), r, :gradient, φ, limited) : begin
        g = bind!(Bindings(r), grad(φ; limited))
        isnothing(maker(g.result)) && made_by!(g, r, g.result, φ, g.bcs)
        g
    end
end
function _gradient(r, φ, s, limited, cells_only=false)
    if of_faces(φ) # Gauss' theorem with the values given
        f = apply((; region=r), stored, φ)
        g = Grad(f; region=r, bcs=Prefilled(), buffer=f)
        made_by!(g, r, g.result, f)
        return g
    end
    bcs = cells_only ? CellsOnly() : φ isa Formula ? at_faces(r, φ) : something(conditions(r, φ), ())
    g = Grad(φ; region=r, scheme=s.gradient, limiter=limited ? s.limiter : NoLimiter(), bcs)
    made_by!(g, r, g.result, φ, bcs)
    g
end

"""
    normal_gradient(φ)

`∂φ/∂n` at the faces, along their normals out of the cell that owns each: from the two cells, with the non-orthogonal correction where the Laplacian scheme of
`φ` has it (`like=p`: that of `p`), and to the boundary value on a boundary face.
"""
normal_gradient
apply(self, ::typeof(normal_gradient), φ; like=φ) = _normal_gradient(self.region, _done(φ), _done(like))
function _normal_gradient(r, φ, like)
    beside = get(r.cache, (:driving, φ), nothing)
    isnothing(beside) || like !== φ || return _over_area(r, corrected_part(beside))
    _cached(r, :normal_gradient, φ, like) do
        J = two_cells(r, φ)
        s = schemes_of(r, like).laplacian
        _over_area(r, NormalGradient(s isa Corrected ? corrected(_with_jump(gradient(r, φ; limited=false), J)) : J; region=r, bcs=something(_patch_conditions(r, φ), ())))
    end
end
_over_area(r, g) = Formula(/, g, mesh(r).faces.area)
_patch_conditions(r, φ) = (b = conditions(r, φ); b isa Tuple ? b : ())
# the jump of φ between two cells, and from the cell to the boundary value
two_cells(r, φ::Union{ScalarField,VectorField}) = FaceJump(φ, _patches_of(at_faces(r, φ)); laws=PatchLaws(conditions(r, φ), r.clock))
two_cells(r, φ::Formula) = FaceJump(φ, at_faces(r, φ))
_patches_of(x::AtFaces) = x.boundary
_patches_of(x) = x
# a correction by the gradient ∇φ beside the jump J
_with_jump(g::Grad, J) = GradientOf(J, g)
struct GradientOf{J,G}
    jump::J
    grad::G
end
Calculate.corrected((; jump, grad)::GradientOf) = Calculate.CorrectedJump(jump, grad)

"""
    convected(φ, ϕ)

`φ` at the faces as the flux `ϕ` carries it, by the convection scheme of `φ`: that of `Divergence(ϕ, φ)`. `boundary=`: a value for every boundary face in place of
the conditions of `φ`.
"""
function convected end
_unbounded(s) = s
_unbounded(s::Bounded) = s.scheme
function apply(self, ::typeof(convected), φ, ϕ; boundary=nothing)
    ϕ === false && return false # carried by nothing
    r, φ = self.region, _done(φ)
    ϕ = at_faces(r, _done(ϕ))
    v = _cached(r, :convected, φ, ϕ, boundary) do
        s = schemes_of(r, φ)
        scheme = _unbounded(s.divergence)
        g = isempty(Discretise.requires(scheme)) ? nothing : gradient(r, φ)
        bcs = isnothing(boundary) ? conditions(r, φ) : in_precision(value_type(φ), uniform(boundary))
        FaceView(φ, scheme; region=r, bcs, flux=ϕ, grad=g)
    end
    made_by!(() -> interpolate!(v), r, v.result, φ, ϕ, v.grad, v.bcs)
end

"""
    at_faces(x)

The formula `x` at the faces, from the face values of each field in it, for an operator that takes a formula as it is.
"""
at_faces
apply(self, ::typeof(at_faces), x) = at_faces(self.region, _done(x))

"""
    upwind(φ, ϕ)

`φ` of the cell the flux `ϕ` comes from.
"""
function upwind end
apply(self, ::typeof(upwind), φ, ϕ) = (r = self.region; _scheme_at_faces(r, _done(φ), Upwind(), at_faces(r, _done(ϕ))))
"""
    mean(φ; scheme, boundary=nothing, conditions=nothing)

`φ` at the faces by a mean of its two cells: `Linear()`, `SkewCorrected()`, `Harmonic()`, `Weighted(w)`, `Smallest()`, `Midpoint()` (on a boundary face that of the cell and the boundary value); by default the `interpolation` that the case gives for `φ`. `boundary`: a value for every boundary face in place of the
conditions of `φ`; `conditions=U`: with those of `U`.
"""
function mean end
function apply(self, ::typeof(mean), φ; scheme=nothing, boundary=nothing, conditions=nothing)
    φ === false && return false
    φ = _done(φ)
    scheme = @something(scheme, φ isa Formula ? Linear() : schemes_of(self.region, φ).interpolation)
    _scheme_at_faces(self.region, φ, scheme, nothing, !isnothing(boundary) ? _outer_values(φ, boundary) : isnothing(conditions) ? nothing : Maths.conditions(self.region, conditions))
end
_outer_values(φ, x) = in_precision(value_type(φ), uniform(x))
_outer_values(φ, x::AbstractField) = x
# `given`: a value for every boundary face
function _scheme_at_faces(r, φ, scheme, ϕ, given=nothing)
    _cached(r, :at_faces, φ, scheme, ϕ, given) do
        φ isa Formula || isnothing(given) && return _at_faces(r, φ, scheme, ϕ)
        m, b = mesh(r), isnothing(given) ? at_faces(r, φ) : given
        φb, ∇φ = _patch_store(like(r, φ), m, length(m.boundary_cellsID)), _gradient_for(scheme, r, φ)
        made_by!(() -> _fill_patches!(m, φb, φ, b, r.clock.time, scheme, ϕ, ∇φ), r, φb, φ, b, ϕ, scheme, _beside_pairs(m, ∇φ))
        AtFaces(scheme, φ, ∇φ, φb, ϕ, m.faces, m.cells, length(m.boundary_cellsID))
    end
end

"""
    traction(ViscousStress(μ, U))

The viscous stress `τ⋅n` at the faces, per unit area, as the momentum equation with that term applies it: `μ(∇U + ∇Uᵀ - ⅔(∇⋅U)I)⋅n`, on a boundary face from the
condition of the velocity, zero where it carries no shear.
"""
traction
function apply(self, ::typeof(traction), τ::Operator)
    r, U = self.region, τ.phi
    F = _cached(r, :traction, τ) do
        ∇U = gradient(r, U; limited=false)
        Calculate.StressFlux(Equations.bind_term(τ, schemes_of(r, U), r, ∇U), ∇U)
    end
    Formula(/, F, mesh(r).faces.area)
end

# NEW SECTION: fluxes and divergences

"""
    flux(u)
    flux(equation)

The flux through each face out of the cell that owns it: `u⋅S` of a vector, `u|S|` of a component along the normal, relative to the frame in a rotating zone; and
what the solution of a solved equation carries, as its matrix balances it.
"""
function flux end
function apply(self, ::typeof(flux), x)
    x === false && return false
    r, x = self.region, _done(x)
    ϕH = get(r.cache, (:flux_H, x), nothing) # the velocity without its pressure, with the old flux each face keeps
    isnothing(ϕH) || return ϕH
    (; area, normal) = mesh(r).faces
    v = at_faces(r, x)
    value_like(v) isa Number && return Formula(*, v, area)
    frame = Simulate.frame_flux(r, _name(r, x))
    isnothing(frame) ? Formula(_through, v, area, normal) : Formula(_through, v, area, normal, frame)
end
@inline _through(u, A, n) = u⋅(A*n)
@inline _through(u, A, n, moving) = u⋅(A*n) - moving

"""
    div(ϕ)

The divergence `Σ_f ϕ_f/V` of what crosses each face out of the cell, a number or a vector (a force): that of a velocity is `div(flux(U))`.
"""
div
apply(self, ::typeof(div), F) = from_faces(self, :div, F) do divF, F, r
    div!(divF, F, mesh(r))
end

"""
    from_faces(fill!, self, name, F; result=like)

What an operator that sums over the faces of each cell gives: `fill!(result, F, region)` sets a cell field, `result` by default of the kind of `F`, from the values of the
formula `F` on every face. The field is made once for `F` and filled again when `F` has changed; `F` is evaluated once for each face.
"""
function from_faces(fill!::G, self, name, F; result=nothing) where G
    r, F = self.region, _done(F)
    x = at_faces(r, F)
    φ = _cached(() -> something(result, value_like(x) isa Number ? ScalarField : VectorField)(mesh(r)), r, name, F)
    made_by!(() -> fill!(φ, once_per_face(r, x), r), r, φ, x)
end
# each face is read by its two cells: a formula is stored first
once_per_face(r, x::Union{FaceScalarField,FaceVectorField}) = x
once_per_face(r, x) = (w = face_work(r, x, mesh(r)); w .= x; w)

"""
    reconstruct(F)

The cell vectors whose components along the normals fit `F` at the faces best.
"""
reconstruct
function apply(self, ::typeof(reconstruct), F)
    R = _cached(() -> Reconstruction(mesh(self.region); self.region), self.region, :reconstruction)
    from_faces((u, F, r) -> reconstruct!(R, u, F), self, :reconstruct, apply(self, *, F, OfMesh{:faces}(mesh(self.region).faces.area)); result=VectorField)
end

# NEW SECTION: what drives a flow beside its pressure

"""
    driving_force(F, p; head=nothing)

The part of the force `F` along the normals that can drive a flow with the pressure `p`: `F` between two cells and where a boundary fixes `p`, zero where a boundary
fixes the flux. `F - normal_gradient(p)` is then zero on every face of a fluid at rest, on any mesh: the non-orthogonal correction is that of the two together. `head=ρ*ψ` where `p` is a pressure less `ρψ`, `ψ` a potential of the position: along the shift of a periodic pair it is not periodic.
"""
function driving_force end
function apply(self, ::typeof(driving_force), F, p; head=nothing)
    r, F = self.region, _two_cell_part(_done(F))
    isnothing(head) || isempty(mesh(r).connections) || (F = Formula(-, at_faces(r, F), ShiftStep(_done(head), mesh(r))))
    f = _cached(r, :driving_force, F, p) do
        haskey(r.cache, (:normal_gradient, p, p)) && throw(ArgumentError("give driving_force(F, $(_name(r, p))) before the first normal_gradient($(_name(r, p)))"))
        J, bcs = two_cells(r, p), conditions(r, p)
        f = apply(self, stored, Formula(*, at_faces(r, F), GivenValue(Discretise.unconnected(bcs), mesh(r).faces, r.clock, length(mesh(r).boundary_cellsID))))
        plain = NormalGradient(J; region=r, bcs)
        Ψ = Grad(DrivingJump(J, f, mesh(r).face_gDiff, NeighbourCells(mesh(r)), similar(p.values, length(mesh(r).boundary_cellsID))); region=r, scheme=LeastSquares(), bcs)
        made_by!(() -> grad!(Ψ), r, Ψ.result, J, f, conditions(r, p))
        r.cache[(:driving, p)] = Driving(plain, Ψ, schemes_of(r, p).laplacian isa Corrected ? NormalGradient(corrected(GradientOf(J, Ψ)); region=r, bcs) : plain)
        f
    end
    f
end
apply(self, ::typeof(driving_force), F::Bool, p; head=nothing) = F
# one between two cells and on a boundary face whose condition gives the value now, else zero
struct GivenValue{B,F,C} <: AbstractScalarField
    bcs::B
    faces::F
    clock::C
    n::Int # of boundary faces
end
Adapt.@adapt_structure GivenValue
_visit(v, g::GivenValue) = (v.timed[] = true; _visit_fields(v, g)) # a condition may give a value for a time only
Base.length(g::GivenValue) = length(g.faces)
Fields.value_type(g::GivenValue) = value_type(g.faces.area)
Calculate._on_faces(::GivenValue) = true
of_faces(::GivenValue) = true
Base.@propagate_inbounds function Base.getindex((; bcs, faces, clock, n)::GivenValue, f::Integer)
    f > n && return one(faces.area[f])
    given = Calculate.with_condition((bc, i) -> _gives(Discretise.respond(bc, Discretise.BoundaryFace(faces, f, faces.ownerCells[f][1], i), clock.time)), bcs, f)
    oftype(faces.area[f], something(given, true))
end
@inline _gives(response) = response isa Discretise.Value || response isa Discretise.Mixed && iszero(response.b)
# the gradient of p less the force beside it: ∂p/∂n, the vector it all fits in the cells and ∂p/∂n with the correction of both
struct Driving{P,G,C}
    plain::P
    gradient::G
    corrected::C
end
corrected_part(d::Driving) = d.corrected
# the force of a formula from the two cells of each face alone, its correction taken together with that of the pressure
_two_cell_part(x) = x
_two_cell_part(g::NormalGradient{<:Calculate.CorrectedJump}) =
    NormalGradient(g.jump.jump, g.connections, g.faces, g.cells, g.gDiff, g.boundary_cellsID, g.closed)
_two_cell_part(p::Formula) = Formula(p.f, map(_two_cell_part, p.fields))
# the jump of p less that of the force f along the normal
struct DrivingJump{J,F,G,A,B} <: AbstractJump
    jump::J
    force::F
    gDiff::G
    around::A
    at_boundary::B # its values there: the fit they come from would slow the loop over every cell
end
Adapt.@adapt_structure DrivingJump
@inline Calculate.jump(J::DrivingJump, face) = jump(J.jump, face) - orientation(face)*J.force[face.id]*J.around.faces.area[face.id]/conductance(face, J.gDiff)
# to the value a condition of the pressure gives with that of its cell, the two together again: zero in a fluid at rest
@inline Calculate.boundary_jump(J::DrivingJump, f, P) = J.at_boundary[f]
function Calculate.evaluated(J::DrivingJump)
    (; at_boundary, around) = J
    foreach_face(f -> at_boundary[f] = _fitted_jump(J, f, around.boundary_cells[f]), at_boundary)
    J
end
@inline function _fitted_jump(J::DrivingJump, f, P)
    (; jump, force, gDiff, around) = J
    face = Discretise.BoundaryFace(around.faces, f, P, nothing)
    φP, F = jump.field[P], force[f]*face.area/gDiff[f]
    Δ, α = something(Calculate.at_law((bc, r, here) -> (Discretise.face_value(bc, r, φP, here) - φP - F, Discretise.share(bc, r, here)), jump.laws, face),
        (boundary_jump(jump, f, P) - F, zero(φP)))
    # not in the function of the condition: the force that the fit reads asks for the conditions too
    Δ + α*Discretise.step_to_foot(α, there -> Calculate.jump(J, there), Δ, face, around)
end
@inline Calculate.jump_flux(face::Discretise.BoundaryFace, J::DrivingJump, gDiff) = Calculate.jump_flux(face, J.jump, gDiff) - J.force[face.index]*face.area
@inline Calculate.corrected_flux(face, J::DrivingJump, ∇, gDiff) = Calculate.corrected_flux(face, J.jump, ∇, gDiff) - J.force[face.index]*face.area
Calculate.refresh!((; jump, force)::DrivingJump) = (current!(maker(jump.boundary)); current!(maker(force))) # after a pass of the pressure
Calculate.read_ghosts!(mesh, J::DrivingJump) = (read_ghosts!(mesh, J.jump); read_ghosts!(mesh, J.force))
# what h, a formula of the position, steps by over the shift of a connection, per distance; zero on every other face
struct ShiftStep{H,C,FS,CS,B} <: AbstractScalarField
    head::H
    connections::C
    faces::FS
    cells::CS
    boundary_cellsID::B
end
ShiftStep(h, m::AbstractMesh) = ShiftStep(h, m.connections, m.faces, m.cells, m.boundary_cellsID)
Adapt.@adapt_structure ShiftStep
Base.length(s::ShiftStep) = length(s.faces)
Fields.value_type(s::ShiftStep) = value_type(s.head)
Calculate._on_faces(::ShiftStep) = true
of_faces(::ShiftStep) = true
Calculate.read_ghosts!(mesh, s::ShiftStep) = read_ghosts!(mesh, s.head)
Base.@propagate_inbounds function Base.getindex((; head, connections, faces, cells, boundary_cellsID)::ShiftStep, f::Integer)
    is_paired(connections.pair, f) || return zero(value_type(faces.area))
    face = Discretise.seen_from_here(pair_side(connections, faces, cells, boundary_cellsID, f))
    (head[face.N] - beyond(head, face))*conductance(face)/face.area
end

"""
    distance_to_walls(U; method=MeshWave())

The distance of each cell to the nearest wall, the patches where the condition of `U` is a wall.
"""
function distance_to_walls end
apply(self, ::typeof(distance_to_walls), U; kw...) = distance_to_walls(self, U; kw...)
function distance_to_walls((; region)::Union{Bound,NamedTuple}, U=:U; method=Calculate.MeshWave())
    r = region
    U = U isa Symbol ? Simulate.lookup(r, U) : U
    walls = conditions(r, U)
    walls isa Tuple || throw(ArgumentError("the wall distance needs the walls of a flow: this region has no conditions on the velocity"))
    m = mesh(r)
    made_with_geometry(y -> Calculate.wall_distance!(method, y, m, Discretise.wall_patches(walls, m), r.numerics), r, (:distance_to_walls, _name(r, U), method))
end

"""
    by_condition(rule, φ; inside)

A number for each face by the condition of `φ` there: `rule(bc)` on the patch of the condition `bc`, `inside` between two cells.
"""
by_condition
apply(self, ::typeof(by_condition), rule, φ; inside) = by_condition(rule, conditions(self.region, φ); self.region, inside=in_precision(value_type(φ), inside))

"""
    given_sources(name, φ)

The sum per cell of the sources that the case and its models give under a name which is no unknown (`:interface_pressure`), of the kind of `φ`; `false` without any.
"""
function given_sources end
function apply(self, ::typeof(given_sources), name::Symbol, φ)
    r = self.region
    s = _cached(() -> Equations.field_sources(r, name, φ), r, :given_sources, name)
    isnothing(s) ? false : made_by!(() -> Equations.coefficients!(s), r, s.Su, s.sources)
end

# NEW SECTION: time

"""
    ddt(φ)

`∂φ/∂t` by the time scheme of the run; zero in a steady one.
"""
function ddt end
function apply(self, ::typeof(ddt), φ)
    r, φ = self.region, stored_field(self, φ)
    d = _cached(() -> rate(φ; region=r, result=zero(φ)), r, :ddt, φ)
    held() = keeps_rate(d.scheme) && r.history.closed[]
    made_by!(() -> held() || ddt!(d), r, d.result, φ, Live(TimeNow(r.clock), typeof(r.clock.time)))
end
stored_field(self, x) = apply(self, stored, x)
"""
    old(φ)

`φ` at the start of the time step.
"""
old
apply(self, ::typeof(old), φ, k=1) = old(self.region, stored_field(self, φ), k)
apply(self, ::typeof(old), v::NamedValue) = Live(OldValue(v), typeof(v[]))
apply(self, ::typeof(old), v::Live{<:NamedValue}) = apply(self, old, v.source)
