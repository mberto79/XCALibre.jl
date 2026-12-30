# NEW SECTION. User sources

# the sources the case gives (`Physics(sources=...)`), field name => tuple
case_sources(models) = (;)

# the keys of `sources` an equation of `name` takes: its own and, for the pressure of a flow, `continuity`
source_keys(models, name) = (name,)

# the sources a given source implies for the equation of `name` (a rotating zone: the rothalpy work on the energy)
implied_sources(src, models, name) = ()

# the user sources of `name`, taken by the equation (or operation) that solves it, and those other sources imply
function user_sources(r::Region, name::Symbol)
    given = case_sources(r.models)
    keys = filter(k -> haskey(given, k) && !isempty(given[k]), source_keys(r.models, name))
    union!(r.register.sourced, keys)
    (Tuple(s for k ∈ keys for s ∈ given[k])...,
        Tuple(i for ss ∈ values(given) for s ∈ ss for i ∈ implied_sources(s, r.models, name))...)
end

# NEW SECTION. Moving frames

# whether a source moves the frame of its cells (a rotating zone); frame_flux! adds its face flux
moves_frame(src) = false
function frame_flux! end
# whether a source of the region's models moves a frame
moving_frame(r) = any(moves_frame, Iterators.flatten(values(case_sources(r.models))))

"""
    frame_flux(region)

The face flux of the frame velocity, `(Ω × r_f)·S_f` on the faces of a rotating zone (a face of the zone when either of
its cells is), which `flux!` subtracts so that face fluxes are relative to the frame; `nothing` without a moving frame.
"""
function frame_flux(r::Region)
    srcs = Tuple(s for ss ∈ values(case_sources(r.models)) for s ∈ ss if moves_frame(s))
    isempty(srcs) && return nothing
    get!(r.cache, (:frame_flux,)) do
        mesh = region_mesh(r)
        flux = FaceScalarField(mesh)
        on_geometry!(r, () -> (fill!(flux.values, 0); foreach(s -> frame_flux!(flux, s, mesh), srcs)))
        flux
    end
end
frame_flux(::Nothing) = nothing
# of the field `name`: where a source of its own equation moves the frame
frame_flux(r::Region, ::Nothing) = nothing
frame_flux(r::Region, name) = any(moves_frame, get(case_sources(r.models), name, ())) ? frame_flux(r) : nothing
user_sources(::Nothing, name) = ()

# every field given sources has an equation that took them
function check_sources(r::Region)
    solved = unique(e.name for e ∈ r.equations if hasproperty(e, :name))
    # a source moving the frame of its cells binds the frame flux once a velocity flux reads it
    moving_frame(r) && !haskey(r.cache, (:frame_flux,)) && throw(ArgumentError(
        "a rotating zone needs face fluxes relative to its frame, which the algorithm of this case does not form"))
    for (n, s) ∈ pairs(case_sources(r.models))
        isempty(s) || n ∈ r.register.sourced || throw(ArgumentError("sources given for `$n`, which no equation of the case solves; " *
            "the solved fields are " * join(solved, ", ")))
    end
end

