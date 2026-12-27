export Sample

struct Sample{N<:Tuple,T<:Tuple} <: AbstractMonitor
    features::N
    targets::T
end

"""
    Sample(features; targets=(), name="sample", format=CSV(), start=nothing, stop=nothing, every=Iterations(1))

Training data for a learned model: the `features` (names as in [`FeatureBuffer`](@ref), the list the model reads) and
the `targets` (field names) of every cell, every `every` within the window `start` to `stop`. Each sample is the file
`postProcessing/<name>/<step>.csv`, a header of the feature and target labels and a line per cell in the cell order of
the undecomposed mesh; rank 0 writes it.
"""
Sample(features::Union{Tuple,AbstractVector}; targets=(), schedule...) = Recorded(Sample(Tuple(features), Tuple(targets)); schedule...)

setup(s::Sample, (; region)) = (buffers=Tuple(FeatureBuffer(region, names) for names ∈ (s.features, s.targets) if !isempty(names)),)
update!(s::Bound{<:Sample}) = foreach(pack!, s.buffers)
function table(s::Bound{<:Sample})
    m = mesh(s.region)
    [l => gather(view(H, i, :), m) for B ∈ s.buffers for H ∈ (Array(B.data),) for (i, l) ∈ enumerate(B.labels)]
end
