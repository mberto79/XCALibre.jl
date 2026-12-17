export save_postprocessing

"""
    save_postprocessing(iteration, time, mesh, writer, BCs, ("name", field)...)

Writes fields of the monitors with the results of `iteration`: in VTK a file of their own
(`<results>_postprocessed`), in OpenFOAM the time directory of the fields, with the patch types of
`p` (scalars) or `U` (vectors).
"""
save_postprocessing(iteration, time, mesh, writer, BCs, args...) =
    write_results(iteration, time, mesh, writer, BCs, args...; suffix=postprocess_suffix(writer))

# "" marks post-processed fields for the OpenFOAM writers
postprocess_suffix(writer) = "_postprocessed"
postprocess_suffix(::FOAMWriter) = ""
