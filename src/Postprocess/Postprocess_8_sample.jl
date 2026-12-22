export Sample

struct Sample{N,T,F,X,Y} <: AbstractMonitor
    features::N
    targets::T
    name::String
    format::F
    start
    stop
    every
    X::X
    Y::Y
end

"""
    Sample(features; targets=(), name="sample", format=CSV(), start=nothing, stop=nothing, every=Iterations(1))

Training data for a learned model: the `features` (names as in [`FeatureBuffer`](@ref), the list the model reads) and
the `targets` (field names) of every cell, every `every` within the window `start` to `stop`. Each sample is the file
`postProcessing/<name>/<step>.csv`, a header of the feature and target labels and a line per cell in the cell order of
the undecomposed mesh; rank 0 writes it.
"""
Sample(features::Union{Tuple,AbstractVector}; targets=(), name="sample", format=CSV(), start=nothing, stop=nothing, every=Iterations(1)) =
    Sample(Tuple(features), Tuple(targets), String(name), format, start, stop, every, nothing, nothing)

setup(s::Sample, region) = Sample(s.features, s.targets, s.name, s.format, s.start, s.stop, s.every,
    FeatureBuffer(region, s.features), isempty(s.targets) ? nothing : FeatureBuffer(region, s.targets))

update!(s::Sample, region) = (foreach(pack!, _buffers(s)); nothing)

function table(s::Sample, region)
    m = mesh(region)
    [l => gather(view(H, i, :), m) for B ∈ _buffers(s) for H ∈ (Array(B.data),) for (i, l) ∈ enumerate(B.labels)]
end
_buffers(s::Sample) = s.Y === nothing ? (s.X,) : (s.X, s.Y)
