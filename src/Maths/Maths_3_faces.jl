# NEW SECTION: a cell field read at the faces

# the value of `field` at a face by a scheme of its two cells, evaluated where it is read; `boundary` holds those of the boundary faces
struct AtFaces{S,F,G,B,Q,FS,CS} <: AbstractField
    scheme::S
    field::F
    gradient::G # for a scheme that takes one
    boundary::B
    flux::Q
    faces::FS
    cells::CS
    n_bfaces::Int
end
Adapt.@adapt_structure AtFaces
Base.length(r::AtFaces) = length(r.faces)
Fields.value_type(r::AtFaces) = value_type(r.field)
Calculate._on_faces(::AtFaces) = true
Calculate.read_ghosts!(mesh, r::AtFaces) = read_ghosts!(mesh, (r.field, r.gradient, r.scheme, r.flux))
Fields.ghosts_current(::AtFaces) = true
Base.@propagate_inbounds function Base.getindex(r::AtFaces, f::Integer)
    f <= r.n_bfaces && return r.boundary[f]
    face = OrientedFace(r.faces, r.cells, f, Int8(1))
    face_value(r.scheme, face, _at(r.flux, f), CellPair(r.field, r.gradient, face.P, face.N))
end
@inline _at(::Nothing, f) = nothing
Base.@propagate_inbounds _at(ϕ, f) = ϕ[f]

_visit(v, ::Centre) = nothing

# a quantity of the mesh, of its `:faces` or its `:cells`: a formula of the one is not read at the other
struct OfMesh{W,A} <: AbstractField
    values::A
end
OfMesh{W}(values) where W = OfMesh{W,typeof(values)}(values)
Adapt.adapt_structure(to, x::OfMesh{W}) where W = OfMesh{W}(adapt(to, x.values))
Base.@propagate_inbounds Base.getindex(x::OfMesh, i::Integer) = x.values[i]
Base.length(x::OfMesh) = length(x.values)
Fields.value_type(x::OfMesh) = eltype(eltype(x.values))
Calculate._on_faces(::OfMesh{W}) where W = W === :faces
Fields.ghosts_current(::OfMesh) = true
Calculate.read_ghosts!(mesh, ::OfMesh) = nothing

# whether a formula has a value for each face
of_faces(x) = false
of_faces(x::Union{AtFaces,NormalGradient,FaceScalarField,FaceVectorField,ByCondition,FaceView,Calculate.StressFlux,ViscousTraction}) = true
of_faces(::OfMesh{W}) where W = W === :faces
of_faces(p::Formula) = any(of_faces, p.fields)

"""
    at_faces(region, x)

The values at the faces of a field, a formula or a number: of a cell field by its two cells and its conditions, of a formula by those of its fields. A
face field is as it is, and so is a property whose owner gives it there (`rhof` of `rho`).
"""
at_faces(r, x) = x
at_faces(r, ::OfMesh{:cells}) = throw(ArgumentError("the volume of the cells has no value at the faces"))
at_faces(r, x::Centre) = Centre(x.faces, x.faces)
at_faces(r, x::Grad) = at_faces(r, x.result)
at_faces(r, φ::Union{ScalarField,VectorField,TensorField}) = _cached(() -> _at_faces(r, φ, schemes_of(r, φ).interpolation, nothing; own=true), r, :at_faces, φ)
function at_faces(r, p::Formula)
    fields = map(φ -> at_faces(r, φ), p.fields)
    all(map(===, fields, p.fields)) ? p : Formula(p.f, fields)
end
# `own`: the values its owner gives, where it does, in place of a scheme
function _at_faces(r, φ, scheme, ϕ; own=false)
    of_owner = own ? _own_face_values(r, φ) : nothing
    isnothing(of_owner) || return of_owner
    m = mesh(r)
    φb = something(isnothing(ϕ) && scheme === schemes_of(r, φ).interpolation ? Simulate.declared_face_values(r, φ) : nothing, _patch_values(φ, m))
    bcs, ∇φ = conditions(r, φ), _gradient_for(scheme, r, φ)
    made_by!(() -> _fill_patches!(m, φb, φ, bcs, r.clock.time, scheme, ϕ, ∇φ), r, φb, φ, bcs, ϕ, scheme, _beside_pairs(m, ∇φ))
    AtFaces(scheme, φ, ∇φ, φb, ϕ, m.faces, m.cells, length(m.boundary_cellsID))
end
# of the boundary faces those of a connection alone take the gradient of the scheme
_beside_pairs(m, ∇φ) = isempty(m.connections) ? nothing : ∇φ
# the gradient a scheme between two cells takes
_gradient_for(scheme, r, φ) = isempty(Discretise.requires(scheme)) ? nothing : gradient(r, φ; limited=false).result
_gradient_for(scheme, r, φ::Formula) = isempty(Discretise.requires(scheme)) ? nothing :
    throw(ArgumentError("$scheme takes the gradient of a field: store the formula first, `x = stored(...)`"))
_patch_values(φ, m) = _patch_store(φ, m, length(m.boundary_cellsID))
_patch_store(::ScalarField, m, n) = FaceScalarField(Fields._zeros(m, n))
_patch_store(::VectorField, m, n) = FaceVectorField(Fields.as_one(ntuple(_ -> FaceScalarField(Fields._zeros(m, n)), 3))...)
_patch_store(::TensorField, m, n) = throw(ArgumentError("a tensor has no values at the faces: read its product with a vector there"))
function _fill_patches!(m, φb, φ, bcs, time, scheme, ϕ, ∇φ=nothing)
    cells = m.boundary_cellsID
    Calculate.patch_values!(m, φb, φ, bcs, time; carried=!isnothing(ϕ))
    # between the cell and the face, as between two cells
    scheme isa Midpoint && foreach_face(f -> (@inbounds φb[f] = (φ[cells[f]] + φb[f])/2; nothing), cells)
    scheme isa Linear || Calculate.connection_loop!(Calculate._scheme_pair!, m, φb, φ, scheme, ϕ, ∇φ)
end

"""
    with_patch_values(set!, region, x, reads)

The values of `x` at the faces, those that `set!(xb, time)` gives in place of its own on some of the boundary faces; `reads`: what these are made from.
"""
function with_patch_values(set!::F, r, x, reads) where F
    _cached(r, :with_patch_values, F, x, reads) do
        m, own = mesh(r), at_faces(r, x)
        xb = _patch_store(like(r, x), m, length(m.boundary_cellsID))
        made_by!(r, xb, own, reads) do
            foreach_face(f -> (@inbounds xb[f] = own[f]; nothing), m.boundary_cellsID)
            set!(xb, r.clock.time)
        end
        AtFaces(Linear(), x, nothing, xb, nothing, m.faces, m.cells, length(m.boundary_cellsID))
    end
end

# NEW SECTION: a field by its name in the region

_name(r, φ) = Simulate.registered_name(r, φ)
_spec(r, n) = get(r.register.declared, n, nothing)
_face_name(n) = Symbol(n, :f)
# the face field whose values the owner of φ gives
function _own_face_values(r, φ)
    n = _name(r, φ)
    isnothing(n) && return nothing
    s = _spec(r, _face_name(n))
    isnothing(s) || s isa FieldSpec && s.of === n ? nothing : Simulate.lookup(r, _face_name(n))
end
# what gives the boundary faces of φ: its conditions, those of the field it follows from, or none
function conditions(r, φ)
    formula = isnothing(_name(r, φ)) && φ isa AbstractField ? get(r.cache, (:formula, φ), nothing) : nothing
    isnothing(formula) ? Equations._own_conditions(Bindings(r), φ) : at_faces(r, formula) # a stored formula has the values of the formula
end
# the stored formula that φ is, or φ
formula_of(r, φ) = isnothing(_name(r, φ)) ? get(r.cache, (:formula, φ), φ) : φ
# the schemes of φ: those of the case, else the default of its algorithm or model
function schemes_of(r, φ)
    n = _name(r, φ)
    isnothing(n) ? Schemes() : schemes_of(r, n)
end
schemes_of(r, n::Symbol) = Equations._field_schemes(r, n, Schemes())
