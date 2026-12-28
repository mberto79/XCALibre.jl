# NEW SECTION: a cell field read at a face

# the value of `field` at a face by a scheme of its two cells, evaluated where it is read; `boundary` holds those of the boundary faces
struct FaceRead{S,F,B,Q,FS,CS} <: AbstractField
    scheme::S
    field::F
    boundary::B
    flux::Q
    faces::FS
    cells::CS
    n_bfaces::Int
end
Adapt.@adapt_structure FaceRead
Base.length(r::FaceRead) = length(r.faces)
Fields.value_type(r::FaceRead) = value_type(r.field)
Base.@propagate_inbounds function Base.getindex(r::FaceRead, f::Integer)
    f <= r.n_bfaces && return r.boundary[f]
    face = OrientedFace(r.faces, r.cells, f, Int8(1))
    face_value(r.scheme, face, _flux_at(r.flux, f), CellPair(r.field, nothing, face.P, face.N))
end
@inline _flux_at(::Nothing, f) = nothing
Base.@propagate_inbounds _flux_at(ϕ, f) = ϕ[f]

_cached(make, r, key...) = get!(make, r.cache, key)
_bcs(r, φ) = _face_bcs(Bindings(r), OwnConditions(), φ)
_name(r, φ) = something(Simulate.registered_name(r, φ), findfirst(f -> f === φ, get(r.cache, :own_fields, (;))), Some(nothing))
_field_schemes(r, φ) = (n = _name(r, φ); isnothing(n) ? Schemes() : n ∈ keys(get(r.cache, :default_schemes, (;))) && !_given(r, n) ?
    r.cache[:default_schemes][n] : _schemes(Bindings(r), n))
_given(r, n) = !isnothing(Simulate.own_entry(r.numerics.schemes, n))
_companion(r, φ) = (n = _name(r, φ); isnothing(n) ? nothing : Simulate.lookup(r, Symbol(n, :f)))

# the values at the faces of a field, a formula or a number
at_faces(r, x) = x
at_faces(r, φ::Union{ScalarField,VectorField,TensorField}) = _cached(() -> _face_read(r, φ), r, :at_faces, φ)
function at_faces(r, p::Pointwise)
    fields = map(φ -> at_faces(r, φ), p.fields)
    all(map(===, fields, p.fields)) ? p : Pointwise(p.f, fields)
end
_boundary_store(::ScalarField, m, n) = FaceScalarField(Fields._zeros(m, n))
_boundary_store(::VectorField, m, n) = FaceVectorField(ntuple(_ -> FaceScalarField(Fields._zeros(m, n)), 3)...)
function _face_read(r, φ)
    m, name, own = mesh(r), _name(r, φ), _companion(r, φ)
    name ∈ (:rho, :nu) && !isnothing(own) && return own # the material gives its properties at the faces
    if name === :nut # read at every face by the flow as well
        v = bind!(r, face(φ; buffer=own))
        return made_by!(() -> ModelPhysics.face_viscosity!(v), v.result, φ, v.bcs)
    end
    n = length(m.boundary_cellsID)
    φb = name ∈ (:U, :p, :p_rgh) && !isnothing(own) ? own : _boundary_store(φ, m, n)
    bcs = _bcs(r, φ)
    made_by!(() -> _boundary_faces!(m, φb, φ, bcs, r.clock), φb, φ, bcs)
    FaceRead(Linear(), φ, φb, nothing, m.faces, m.cells, n)
end
function _boundary_faces!(m, φb, φ, bcs, clock)
    cells = m.boundary_cellsID
    foreach_face(f -> (@inbounds φb[f] = φ[cells[f]]; nothing), cells)
    Discretise.correct_boundaries!(m, φb, φ, bcs, clock.time)
end

# NEW SECTION: the operators, read like fields

"""
    grad(φ)

The gradient of `φ` in the cells, with its schemes and boundary conditions.
"""
apply(r::Region, ::typeof(grad), φ) = _gradient(r, φ).result
function _gradient(r, φ)
    named = _name(r, φ) ∈ keys(r.fields)
    g = named ? bind!(r, _name(r, φ) === :U ? grad(φ; buffer=_companion(r, φ)) : grad(φ)) :
        _cached(r, :gradient, φ) do
            s = _field_schemes(r, φ)
            Grad(φ; region=r, scheme=s.gradient, limiter=s.limiter, bcs=())
        end
    made_by!(() -> grad!(g), g.result, φ, g.bcs, g.raw)
    g
end

# normal_gradient(φ): ∂φ/∂n at a face, along its normal
function apply(r::Region, ::typeof(normal_gradient), φ)
    area = mesh(r).faces.area
    _cached(r, :normal_gradient, φ) do
        fr = at_faces(r, φ)
        φb = fr isa FaceRead ? fr.boundary : fr
        Pointwise(/, NormalGradient(FaceJump(φ, φb); region=r, bcs=something(_bcs(r, φ), ())), area)
    end
end

"""
    carried(φ, ϕ)

`φ` at the faces as the flux `ϕ` carries it, by the convection scheme of `φ`. `boundary`: a value for every boundary face.
"""
function carried end
_unbounded(s) = s
_unbounded(s::Bounded) = s.scheme
function apply(r::Region, ::typeof(carried), φ, ϕ; boundary=nothing)
    v = _cached(r, :carried, φ, ϕ) do
        scheme = _unbounded(_field_schemes(r, φ).divergence)
        g = isempty(Discretise.requires(scheme)) ? nothing : _gradient(r, φ)
        own = _companion(r, φ)
        bcs = isnothing(boundary) ? _bcs(r, φ) : Fields.in_precision(value_type(φ), φ isa VectorField ? ConstantVector(boundary, boundary, boundary) : ConstantScalar(boundary))
        FaceView(φ, scheme; region=r, bcs, flux=ϕ, grad=g, (isnothing(own) ? (;) : (; buffer=own))...)
    end
    made_by!(() -> interpolate!(v), v.result, φ, ϕ, v.grad, v.bcs)
end

"""
    upwind(φ, ϕ)

`φ` in the cell the flux `ϕ` comes from.
"""
function upwind end
apply(r::Region, ::typeof(upwind), φ, ϕ) = (fr = at_faces(r, φ); FaceRead(Upwind(), φ, fr.boundary, ϕ, fr.faces, fr.cells, fr.n_bfaces))

"""
    flux(u)
    flux(equation)

The flux through a face: `u⋅S` of a vector, `u|S|` of a normal component, or what the solution of an equation carries.
"""
function flux end
_isvector(x::Pointwise) = !(value_like(x) isa Number)
_isvector(x) = x isa Union{AbstractVectorField} || x isa FaceRead && x.field isa VectorField
function apply(r::Region, ::typeof(flux), x)
    e = get(r.cache, (:eliminated, x), nothing)
    isnothing(e) || return _flux_of_H(r, e)
    (; area, normal) = mesh(r).faces
    v = at_faces(r, x)
    _isvector(v) ? Pointwise(_through, v, area, normal) : Pointwise(*, v, area)
end
@inline _through(u, A, n) = u⋅(A*n)
function _flux_of_H(r, m)
    ϕ = _cached(() -> FaceScalarField(mesh(r)), r, :flux_H, m.H)
    made_by!(() -> (flux!(ϕ, m); wrote!(m.H); stamp!(maker(m.H))), ϕ, m.momentum.unknown, m.rf, _matrix(m.momentum))
end
_matrix(e) = ScalarField(_nzval(_A(e.eqn))) # its values as something tracked

_as_flux(ϕ) = ϕ
_as_flux(ϕ::FaceVectorField) = Pointwise(identity, ϕ) # what flows through a face is a vector: no velocity to project on it
"""
    div(ϕ)

The divergence of the flux `ϕ`.
"""
function apply(r::Region, ::typeof(div), ϕ)
    d = _cached(() -> Div(_as_flux(at_faces(r, ϕ)); mesh=mesh(r)), r, :div, ϕ)
    made_by!(() -> div!(d), d.result, d.flux)
end

"""
    reconstruct(F)

The cell vectors whose normal components at the faces fit `F`.
"""
function reconstruct end
function apply(r::Region, ::typeof(reconstruct), F)
    R = _cached(() -> Reconstruction(mesh(r); region=r), r, :reconstruction)
    u, F = _cached(r, :reconstructed, F) do
        VectorField(mesh(r)), apply(r, flux, F)
    end
    made_by!(u, F) do
        Fs = Calculate.face_work(r, u.x, mesh(r)) # each face is read by its two cells
        Fs .= F
        reconstruct!(R, u, Fs)
    end
end

"""
    balanced(F, p)

The force `F` at the faces, without the part a wall holds: zero on a boundary face where the pressure `p` is not fixed.
"""
function balanced end
apply(r::Region, ::typeof(balanced), F, p) = _formula(Broadcast.broadcasted(*, at_faces(r, F),
    _cached(() -> by_condition(Discretise.fixes_value, _bcs(r, p); region=r, inside=true), r, :fixed, p)))

"""
    ddt(φ)

`∂φ/∂t` by the time scheme of the run.
"""
function ddt end
function apply(r::Region, ::typeof(ddt), φ)
    d = _cached(() -> rate(φ; region=r, result=zero(φ)), r, :ddt, φ)
    made_by!(() -> ddt!(d), d.result, φ; r.clock)
end
apply(r::Region, ::typeof(old), φ) = old(r, φ)

"""
    stored(x)

The values of the formula `x` kept in a field of their own.
"""
function stored end
function apply(r::Region, ::typeof(stored), x)
    x isa Union{ScalarField,VectorField} && return x
    faces = _of_faces(x)
    φ = _cached(() -> _isvector(x) ? (faces ? FaceVectorField : VectorField)(mesh(r)) : (faces ? FaceScalarField : ScalarField)(mesh(r)), r, :stored, x)
    made_by!(() -> (φ .= x), φ, x)
end

_of_faces(x) = x isa Union{FaceRead,NormalGradient,FaceScalarField,FaceVectorField,Calculate.ByCondition}
_of_faces(p::Pointwise) = any(_of_faces, p.fields)

# `a` and `b` as they are: a function of values
apply(r::Region, f::F, args::Number...) where F = f(args...)
apply(r::Region, f::F, args...; kw...) where F = Broadcast.broadcasted(f, map(_argument, args)...)
_argument(x::Union{AbstractField,Number,AbstractArray,Broadcast.Broadcasted,Type}) = x
_argument(x) = Ref(x)
