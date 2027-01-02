export save_postprocessing

# monitor fields with the results of `iteration`: VTK in <results>_postprocessed, OpenFOAM in the fields' time directory
# with the patch types of p (scalars) or U (vectors); patch values as VTK surface files or OpenFOAM patch values
function save_postprocessing(iteration, time, mesh, writer, BCs, args...)
    cells, points, _ = by_location(args)
    isempty(cells) && isempty(points) || write_results(iteration, time, mesh, writer, BCs, args...; suffix=postprocess_suffix(writer))
    write_patch_values(iteration, time, mesh, writer, args...)
end

write_patch_values(iteration, time, mesh, writer, args...) = nothing

# "" marks post-processed fields for the OpenFOAM writers
postprocess_suffix(writer) = "_postprocessed"
