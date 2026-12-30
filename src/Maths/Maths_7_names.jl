export geometry, made_with_geometry, resolved, is_maths, define!, all_current!

# NEW SECTION: the names of a signature

is_maths(T::Type) = any(s -> T <: component_type(s), signatures())
is_maths(f, T::Type) = any(s -> s.f === f && T <: component_type(s), signatures())
is_maths(b::Bound) = is_maths(typeof(unwrapped(b.params)))

# what the signatures of a component name beside its own fields, found once when it is bound; a name nothing has is an error where it is read
function resolved(b::Bound, owner=b.params)
    names = filter(n -> n !== :self && !haskey(getfield(b, :parts), n), names_read(typeof(unwrapped(b.params))))
    found = [n => something(x) for (n, x) ∈ ((n, find_name(b.params, b.region, n, owner)) for n ∈ names) if !isnothing(x)]
    (; found...)
end
@inline value_of(self, ::Val{S}) where S = hasproperty(self, S) ? getproperty(self, S) : _unknown_name(self, S)
@noinline function _unknown_name(self, S)
    r = self.region
    throw(ArgumentError("$(ModelFramework.model_name(self.params)) reads `$S`, which is no field of the region ($(join(Simulate.registry_names(r), ", "))), no parameter " *
        "of the component, the flow, the material or the energy model, and nothing of the mesh or the clock"))
end
# what a name stands for, scoped as those `owner` reads: a parameter of the component (unless `nothing`), a field of the region, the time step, the geometry, a parameter of the flow, the
# material or the energy model
function find_name(component, r, S::Symbol, owner=component)
    p = unwrapped(component)
    own = hasfield(typeof(p), S)
    own && !isnothing(getfield(p, S)) && return Some(_in_values(r, getfield(p, S)))
    n = ModelFramework.scoped_name(owner, S)
    φ = Simulate.lookup(r, n)
    isnothing(φ) || return Some(_field_named(r, n, φ))
    S === :Δt && return Some(Live(StepSize(r.clock), typeof(r.clock.dt)))
    S === :time && return Some(Live(TimeNow(r.clock), typeof(r.clock.time)))
    if domain(r) isa AbstractMesh
        g = geometry(r, Val(S))
        isnothing(g) || return Some(g)
        S === :centre && return Some(Centre(mesh(r)))
        S ∈ (:normal, :area) && return Some(OfMesh{:faces}(getproperty(mesh(r).faces, S)))
        S === :volume && return Some(OfMesh{:cells}(mesh(r).cells.volume))
        S ∈ (:nut, :nutf) && return Some(ConstantScalar(zero(value_type(mesh(r))))) # a laminar flow
    end
    own && return Some(nothing)
    isnothing(r.models) && return nothing
    parts = (:flow, :material, :energy, :turbulence)
    S ∈ parts && return Some(_part(r.models, S))
    for part ∈ parts
        q = _part(r.models, part)
        isnothing(q) || hasfield(typeof(q), S) && return Some(_in_values(r, getfield(q, S)))
    end
    nothing
end
# a quantity of the mesh by name: `geometry(region, ::Val{:filter_width})` of the LES models
geometry(region, name) = nothing
# a cell field, or a face field `F`, that `make!(φ)` fills from the mesh alone, now and after each change of its geometry
made_with_geometry(make!, region, name; F=ScalarField) = _cached(() -> (φ = F(mesh(region)); made_by!(() -> make!(φ), region, φ)), region, :geometry, name)
# the length of a cell, in the plane of a one-cell-thick mesh; any field's conditions name its Empty patches
function geometry(r, ::Val{:cell_length})
    all = Simulate.region_boundaries(r)
    bcs = isnothing(all) || isempty(all) ? () : first(all)
    made_with_geometry(Δ -> Calculate.cell_length!(Δ, mesh(r), bcs), r, :cell_length)
end
# between the two cells of a face, across a connection too
function geometry(r, ::Val{:delta})
    m = mesh(r)
    isempty(m.connections) ? OfMesh{:faces}(m.faces.delta) : made_with_geometry(δ -> Calculate.cell_distance!(δ, m), r, :delta; F=FaceScalarField)
end
_part(models, S) = hasproperty(models, S) ? params(getproperty(models, S)) : nothing
# the values at the faces that the framework keeps current, by the name of their field (`Uf`)
_field_named(r, n, φ) = (s = _spec(r, n); s isa FieldSpec && !isnothing(s.of) ? at_faces(r, Simulate.lookup(r, s.of)) : φ isa NamedValue ? Live(φ) : φ)
_in_values(r, x) = x
_in_values(r, x::AbstractFloat) = value_type(domain(r))(x)
_in_values(r, x::NTuple{3,AbstractFloat}) = value_type(domain(r)).(x)
_in_values(r, x::StaticArray{<:Any,<:Real}) = value_type(domain(r)).(x)

"""
    define!(f, b)

The first reading of `f(b)`, when a simulation is built: every equation, operator and old level that it names is made, and nothing is computed.
"""
define!(f, b) = (with(() -> f(b), RECORDING => true); nothing)

# a formula may not take the name of a field: the field would keep its values
check_new(self, name) = RECORDING[] && !isnothing(Simulate.lookup(self.region, name)) && throw(ArgumentError(
    "`$name = ...` names a formula, and `$name` is a field of the region: to store into it add it to the signature and write `$name .= ...`"))
