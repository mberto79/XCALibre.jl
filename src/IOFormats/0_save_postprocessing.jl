export save_postprocessing

# monitor fields with the results of `iteration`: VTK in <results>_postprocessed, OpenFOAM in the fields' time directory
# with the patch types of p (scalars) or U (vectors)
save_postprocessing(iteration, time, mesh, writer, BCs, args...) =
    write_results(iteration, time, mesh, writer, BCs, args...; suffix=postprocess_suffix(writer))

# "" marks post-processed fields for the OpenFOAM writers
postprocess_suffix(writer) = "_postprocessed"
postprocess_suffix(::FOAMWriter) = ""
