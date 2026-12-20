export attach_state!

# the OpenFOAM writer: its layout and directory (processor<rank> when decomposed); the face flux and the clock a
# solver attaches are written as phi and uniform/time
struct FoamWriter{L}
    layout::L
    dir::String
    flux::Base.RefValue{Any}
    clock::Base.RefValue{Any}
end
FoamWriter(layout, dir=".") = FoamWriter(layout, dir, Ref{Any}(nothing), Ref{Any}(nothing))

# solvers hand the loop state that is not a model field (face flux, clock) to the writer; only
# writers that output it (OpenFOAM) keep it
attach_state!(writer, flux, clock; units=nothing) = nothing
attach_state!(w::FoamWriter, flux, clock; units=nothing) =
    (w.flux[] = flux === nothing ? nothing : (; field=flux, units); w.clock[] = clock; nothing)
