# NEW SECTION: writes counted, so that what is made from a field is made again only after the field changed

# the writes of one array and what makes its values (`nothing` for a field its owner writes)
mutable struct Track
    writes::Int
    maker::Any
end
const TRACKS = IdDict{Any,Track}() # prototype: in the field itself later

# the array that stands for a field
root(φ::Union{ScalarField,FaceScalarField,NodeScalarField}) = φ.values
root(φ::Union{VectorField,FaceVectorField,NodeVectorField}) = root(φ.x)
root(φ::AbstractTensorField) = hasfield(typeof(φ), :xx) ? root(φ.xx) : nothing
root(φ::StateField) = root(first(φ.fields))
root(a::AbstractArray) = a
root(φ) = nothing

track(φ) = get!(() -> Track(0, nothing), TRACKS, root(φ))
maker(φ) = (t = get(TRACKS, root(φ), nothing); isnothing(t) ? nothing : t.maker)
function wrote!(φ)
    t = get(TRACKS, root(φ), nothing)
    isnothing(t) || (t.writes += 1)
    nothing
end
