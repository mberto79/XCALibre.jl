# NEW SECTION: what a case names, a field or a formula of names

"""
    quantity(name)

The field of that name, or the formula of names ([`@field`](@ref)`(:p + :rho*(:U ⋅ :U)/2)`) a parameter of a monitor or model gives; a formula or field as it is.
"""
function quantity end
apply(self, ::typeof(quantity), x; kw...) = quantity_of(self.region, x)
quantity_of(r::Region, x) = x
function quantity_of(r::Region, n::Symbol)
    x = find_name(nothing, r, n)
    isnothing(x) || isnothing(something(x)) ? throw(ArgumentError("`$n` is no field of the region; it has $(join(Simulate.registry_names(r), ", "))")) : something(x)
end
"""
    bound_to(region, component)

A component of the framework or a case, outside a simulation's own, with what its functions name of `region`.
"""
bound_to(r::Region, component) = (b = Bound(component, (;), r); Bound(component, resolved(b), r, b.cache))
quantity_of(r::Region, x::FieldName) = quantity_of(r, x.name)
quantity_of(r::Region, d::Equations.GradDescription{Symbol}) = gradient(r, quantity_of(r, d.field); d.limited).result
function quantity_of(r::Region, d::Equations.TractionDescription)
    self = (; region=r)
    U, ν, ρ = quantity_of(r, d.velocity), apply(self, +, quantity_of(r, :nu), quantity_of(r, :nut)), quantity_of(r, :rho)
    apply(self, traction, apply(self, ViscousStress, apply(self, *, ρ, ν), U))
end
# a field of the present values of a formula of names
values_of(r::Region, x) = refresh_reads!(r, apply((; region=r), stored, quantity_of(r, x)))
quantity_of(r::Region, p::Pointwise) = Fields._named(p) ? Fields.resolve(φ -> quantity_of(r, φ), p) : p

# what an integral is given, current: in the cells, or at the faces by the conditions of each field
Calculate.in_cells(r::Region, φ::Union{Symbol,Pointwise}) = (x = quantity_of(r, φ); of_faces(x) && throw(ArgumentError("an integral over the cells reads a face field")); refresh_reads!(r, x))
Calculate.on_faces(r::Region, φ::Union{Symbol,Pointwise,ScalarField,VectorField}) = refresh_reads!(r, at_faces(r, quantity_of(r, φ)))

"""
    at_nodes(φ)

The values of a cell field or formula at the nodes, each the mean of the cells around it.
"""
function at_nodes end
function apply(self, ::typeof(at_nodes), φ)
    r, φ = self.region, _done(φ)
    v = _cached(() -> NodeView(φ; region=r), r, :at_nodes, φ)
    made_by!(() -> interpolate!(v), r, v.result, φ)
end

"""
    diffusive_flux(φ)

What the diffusion of the solved equation of `φ` carries through each face out of the cell that owns it, as its matrix balances it.
"""
function diffusive_flux end
function apply(self, ::typeof(diffusive_flux), φ)
    r = self.region
    unknown = Simulate.face_source(r.models, Simulate.registered_name(r, φ))[1]
    i = findfirst(e -> hasproperty(e, :unknown) && e.unknown === r.fields[unknown], r.equations)
    isnothing(i) && return nothing
    e = r.equations[i]
    F = _cached(() -> FaceScalarField(mesh(r)), r, :diffusive_flux, φ)
    RECORDING[] || (Equations.diffusive_flux!(F, e); wrote!(F))
    F
end

# the value of a cell, on every rank
apply(self, ::typeof(Calculate.value_in), φ, i) = (φ = _done(φ); RECORDING[] ? zero(value_like(φ)) : Calculate.value_in(self.region, refresh_reads!(self.region, φ), i))

# NEW SECTION: numbers kept by name

# the number now of a value of a component or of a formula of such values
number(x) = x
number(x::Union{NamedValue,Live}) = x[]
number(x::Union{Pointwise,ConstantScalar,ConstantVector}) = x[1]
number(x::Broadcast.Broadcasted) = number(_done(x))
Simulate.port_value(x::Union{Live,Pointwise}) = number(x)
store!(self, v::NamedValue, x) = (RECORDING[] || ModelFramework.set!(v, number(_done(x))); v)
store!(self, v::Live{<:NamedValue}, x) = store!(self, v.source, x)

# a value for each cell from a function of the whole of a matrix (a network): the owned cells, then the ghosts
function store!(self, φ::ScalarField, x::AbstractVector{<:AbstractFloat})
    m = mesh(self.region)
    length(x) == n_owned_cells(m) || length(x) == length(φ) || throw(DimensionMismatch("$(label(self.region, φ)) takes a value for each of its $(n_owned_cells(m)) cells, got $(length(x))"))
    RECORDING[] && return φ
    view(φ.values, eachindex(x)) .= x
    wrote!(φ; ghosts=false)
    exchange!(m, φ)
    _after_store!(self.region, φ)
    φ
end

"""
    feature_matrix(names)

The present values of the features `names` (as in [`FeatureBuffer`](@ref)), a row for each and a column per owned cell: what a network reads.
"""
function feature_matrix end
features_of(r, names) = _cached(() -> FeatureBuffer(r, Tuple(names)), r, :features, Tuple(names))
function apply(self, ::typeof(feature_matrix), names)
    X = features_of(self.region, names)
    RECORDING[] || refresh!(X, self.region)
    X.data
end

# the formulas a source gives, of the names its owner's scope gives them
Equations.source_of(r::Region, s, owner) = with(() -> source((b = Bound(s, (;), r); Bound(s, resolved(b, owner), r, b.cache))), RECORDING => true)
