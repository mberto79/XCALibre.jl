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

function table((; region, params)::Bound{<:Sample})
    m = mesh(region)
    buffers = (Maths.features_of(region, names) for names ∈ (params.features, params.targets) if !isempty(names))
    [l => gather(view(H, i, :), m) for B ∈ buffers for H ∈ (Array(Calculate.refresh!(B, region).data),) for (i, l) ∈ enumerate(B.labels)]
end
