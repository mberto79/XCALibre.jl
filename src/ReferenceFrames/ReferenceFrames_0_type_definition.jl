export RotatingZone


struct RotatingFrames3D{Data,Mask,Bool,Z}
    frames::Data
    global_mask::Mask
    polar::Bool
    zones::Z # the frame definitions, to rebuild the mask
end
Adapt.@adapt_structure RotatingFrames3D

RotatingFrames3D(; hardware, mesh, frames, polar=false) = begin
    global_mask = ScalarField(mesh)
    for (ID, frame) in enumerate(frames)
        (; x0, x1, radius_inner, radius_outer) = frame
        global_mask = disc_mask!(x0, x1, radius_inner, radius_outer, hardware, mesh; ID=ID, mask=global_mask)
    end
    RotatingFrames3D(FramesData(frames, global_mask), global_mask, polar, Tuple(frames))
end

struct RotatingFrames2D{Data,Mask,Bool,Z}
    frames::Data
    global_mask::Mask
    polar::Bool
    zones::Z # the frame definitions, to rebuild the mask
end
Adapt.@adapt_structure RotatingFrames2D

RotatingFrames2D(; hardware, mesh, frames, polar=false) = begin
    global_mask = ScalarField(mesh)
    for (ID, frame) in enumerate(frames)
        (; x0, radius_inner, radius_outer) = frame
        global_mask = radial_mask!(x0, radius_inner, radius_outer, hardware, mesh; ID=ID, mask=global_mask)
    end
    RotatingFrames2D(FramesData(frames, global_mask), global_mask, polar, Tuple(frames))
end

struct FrameData{O,V}
    omega::O
    rotaxis::V
    x0::V
end
Adapt.@adapt_structure FrameData

# frame arrays on the device of the zone mask
function FramesData(frames, mask)
    on(x) = adapt(get_backend(mask.values), x)
    FrameData(on([f.omega for f in frames]), on([f.rotaxis for f in frames]), on([f.x0 for f in frames]))
end

struct RotatingFrame
    omega::Float64
    rotaxis::SVector{3,Float64}
    x0::SVector{3,Float64}
    x1::SVector{3,Float64}
    radius_inner::Float64
    radius_outer::Float64
end
Adapt.@adapt_structure RotatingFrame

RotatingFrame(; omega, rotaxis=nothing, x0=nothing, x1=nothing, radius_inner::Float64=0.0, radius_outer::Float64, hardware, mesh) = begin
    if isnothing(rotaxis)
        if isnothing(x1)
            println("Error: You either need to define two points, x1 and x0, or a point and a rotation vector, x0 and rotaxis.")
        elseif isnothing(x0)
            println("Error: You either need to define two points, x1 and x0, or a point and a rotation vector, x0 and rotaxis.")
        end
        rotaxis = x1 - x0
    elseif isnothing(x0)
        if isnothing(x1)
            println("Error: You either need to define two points, x1 and x0, or a point and a rotation vector, x0 and rotaxis.")
        elseif isnothing(rotaxis)
            println("Error: You either need to define two points, x1 and x0, or a point and a rotation vector, x0 and rotaxis.")
        end
        x0 = x1 - rotaxis
    elseif isnothing(x1)
        if isnothing(x0)
            println("Error: You either need to define two points, x1 and x0, or a point and a rotation vector, x0 and rotaxis.")
        elseif isnothing(rotaxis)
            println("Error: You either need to define two points, x1 and x0, or a point and a rotation vector, x0 and rotaxis.")
        end
        x1 = x0 + rotaxis
    end

    RotatingFrame(omega, SVector{3,Float64}(rotaxis), SVector{3,Float64}(x0), SVector{3,Float64}(x1),
        radius_inner, radius_outer)
end
"""
    RotatingZone(name; omega, axis, origin=(0, 0, 0), radius_outer, radius_inner=0.0)

A zone rotating at `omega` (rad/s) about `axis` through `origin`, given as a source of the momentum
equation, `Physics(sources = (U = (RotatingZone(:fan; ...),),))`: its cells are those between
`radius_inner` and `radius_outer` of the axis. The flow is solved in the rotating frame there (MRF).
"""
struct RotatingZone{W,A,O,I,R}
    name::Symbol
    omega::W
    axis::A
    origin::O
    radius_inner::I
    radius_outer::R
end
RotatingZone(name::Symbol; omega, axis, origin=(0, 0, 0), radius_outer, radius_inner=0.0) =
    RotatingZone(name, omega, axis, origin, radius_inner, radius_outer)
units(::Type{<:RotatingZone}) = (omega=SI.frequency, axis=SI.dimensionless, origin=SI.distance, radius_inner=SI.distance,
    radius_outer=SI.distance)

# the zones of one field's sources, as the frames the MRF algorithm reads
rotating_frames(zones, mesh) = (hardware = (backend=_get_backend(mesh), workgroup=AutoTune());
    _frames(Val(_mesh_dim(mesh)), mesh, hardware, [RotatingFrame(; omega=Float64(z.omega),
        rotaxis=SVector{3,Float64}(z.axis...), x0=SVector{3,Float64}(z.origin...), radius_inner=Float64(z.radius_inner),
        radius_outer=Float64(z.radius_outer), hardware, mesh) for z ∈ zones]))
_frames(::Val{2}, mesh, hardware, frames) = RotatingFrames2D(; hardware, mesh, frames)
_frames(::Val{3}, mesh, hardware, frames) = RotatingFrames3D(; hardware, mesh, frames)

# read by SIMPLE_MRF, not by the momentum equation
Equations.bind_source(::Union{RotatingFrames2D,RotatingFrames3D}, region, b, φ, N) = nothing
