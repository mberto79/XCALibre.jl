# the filter width of an LES model, by name in a signature
Maths.geometry(region, ::Val{:filter_width}) = geometry(region, Val(:cell_length))
