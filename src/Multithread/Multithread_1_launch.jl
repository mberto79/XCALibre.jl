export KernelView, LaunchSettings, LAUNCH, launch_settings
export launch!, foreach_cell, foreach_face, check_kernel_args, launch_config

"""
    KernelView()

`Adapt` target applied to every kernel argument by `launch!`, `foreach_cell`, `foreach_face`
and field broadcast. Fields lose their mesh, bound objects (`Grad`) become their values, and
closures are rebuilt with their captured variables adapted, so no kernel receives a mesh.
"""
struct KernelView end

"""
    LaunchSettings(cpu, gpu, static)

Run settings read by the launcher: the CPU workgroup (`0` gives one chunk per thread), the GPU
workgroup and the static CPU schedule. They change speed, never results. Set for a run with
`with(LAUNCH => settings) do ... end`; outside a run the default `LaunchSettings()` applies.
"""
struct LaunchSettings
    cpu::Int
    gpu::Int
    static::Bool
end
LaunchSettings(; cpu=1024, gpu=32, static=false) = LaunchSettings(cpu, gpu, static)

const LAUNCH = ScopedValue(LaunchSettings())

# today's Hardware(backend, workgroup) mapped to the scoped settings
launch_settings(backend::CPU, workgroup::Integer) = LaunchSettings(Int(workgroup), LaunchSettings().gpu, backend.static)
launch_settings(backend::CPU, ::AutoTune) = LaunchSettings(0, LaunchSettings().gpu, backend.static)
launch_settings(backend, workgroup::Integer) = LaunchSettings(LaunchSettings().cpu, Int(workgroup), false)
launch_settings(backend, ::AutoTune) = LaunchSettings()

_launch_backend(::CPU, s::LaunchSettings) = CPU(static=s.static)
_launch_backend(backend, s::LaunchSettings) = backend

# NEW SECTION: backend and index space of kernel arguments

# extended for fields in Fields; nothing marks an argument that carries no backend (host values, ranges, static arrays)
kernel_backend(x) = nothing
kernel_backend(x::AbstractArray) = KernelAbstractions.get_backend(x)
kernel_backend(::Union{AbstractRange,StaticArray}) = nothing

# the backend every array and field argument shares; folds to a type check for concrete arguments
@inline _args_backend(args...) = _agreed(nothing, args...)
@inline _agreed(b) = b === nothing ? throw(ArgumentError("a kernel launch needs at least one array or field argument")) : b
@inline _agreed(b, a, rest...) = _agreed(_same_backend(b, kernel_backend(a)), rest...)
_same_backend(::Nothing, ::Nothing) = nothing
_same_backend(::Nothing, a) = a
_same_backend(b, ::Nothing) = b
_same_backend(b::B, ::B) where B = b
@noinline _same_backend(b, a) = throw(ArgumentError("kernel arguments on different backends: $(typeof(b)) and $(typeof(a))"))

# the array whose indices a pass over a field visits; extended for fields in Fields
kernel_index_array(x::AbstractArray) = x

# the config that kernels not yet launched through launch! still take (boundary conditions)
function launch_config(x)
    s = LAUNCH[]
    backend = _launch_backend(kernel_backend(x), s)
    (; hardware=(; backend, workgroup=_launch_workgroup(backend, s)))
end
_launch_workgroup(::CPU, s) = s.cpu == 0 ? AutoTune() : s.cpu
_launch_workgroup(backend, s) = s.gpu

# NEW SECTION: capture check

# extended where non-value objects are defined (meshes, equations): they never enter a kernel
nonvalue(@nospecialize(T::Type)) = false

# not specialised on the type: one compiled method, folded at compile time for concrete arguments
Base.@assume_effects :foldable function _bad_type(@nospecialize(T::Type), depth::Int)
    T <: Core.Box && return true
    nonvalue(T) && return true
    (depth > 6 || !isconcretetype(T) || !isstructtype(T) || T <: AbstractArray) && return false
    for i ∈ 1:fieldcount(T)
        _bad_type(fieldtype(T, i), depth + 1) && return true
    end
    false
end

function _bad_path(@nospecialize(T::Type), depth::Int)
    T <: Core.Box && return "reassigned after capture (a Core.Box); bind it once, for example with `let`"
    nonvalue(T) && return "a $(nameof(T)), which never enters a kernel; pass the arrays it holds"
    (depth > 6 || !isconcretetype(T) || !isstructtype(T) || T <: AbstractArray) && return nothing
    for i ∈ 1:fieldcount(T)
        p = _bad_path(fieldtype(T, i), depth + 1)
        p === nothing && continue
        T <: Tuple && return "argument $i: " * p
        T <: Function && return "captures `$(fieldname(T, i))`, which is " * p
        return "`$(fieldname(T, i))` is " * p
    end
    nothing
end

"""
    check_kernel_args(args::Tuple)

Throws an `ArgumentError` naming the variable when a kernel argument, or a variable captured by
a closure passed as one, is a `Core.Box` or a non-value object (a mesh, an equation). The test
folds away at compile time.
"""
@inline function check_kernel_args(args::A) where A<:Tuple
    _bad_type(A, 0) && _throw_bad_args(A)
    nothing
end
@noinline _throw_bad_args(@nospecialize(A::Type)) = throw(ArgumentError(
    "kernel " * something(_bad_path(A, 0), "argument is not a value")))

# NEW SECTION: launchers

"""
    launch!(kernel, n, args...)

Launches the `KernelAbstractions` kernel function `kernel` over `1:n` on the backend shared by
the array and field arguments (an `ArgumentError` if they differ), then synchronises that backend. Every argument is adapted with
`KernelView()`, so kernels receive fields without their mesh and `Grad` objects as their result.
"""
function launch!(kernel::K, n::Integer, args::Vararg{Any,N}) where {K,N}
    s = LAUNCH[]
    kargs = Adapt.adapt(KernelView(), args)
    backend = _launch_backend(_args_backend(kargs...), s)
    check_kernel_args(kargs)
    n == 0 && return nothing
    _launch!(kernel, backend, s, n, kargs)
    KernelAbstractions.synchronize(backend)
    nothing
end

# one kernel variant on the CPU: a static workgroup beside the dynamic one doubles compiled code
function _launch!(kernel, backend::CPU, s, n, kargs)
    workgroupsize = s.cpu == 0 ? cld(max(n, 1), Threads.nthreads()) : s.cpu
    kernel(backend)(kargs...; workgroupsize, ndrange=n)
end
_launch!(kernel, backend, s, n, kargs) = kernel(backend, s.gpu)(kargs...; ndrange=n)

"""
    foreach_cell(f, field)
    foreach_face(f, field)

Calls `f(i)` for every index of `field` (cells of a cell field, faces of a face field), in one
kernel on the backend of `field`. `f` is usually a `do i` block; the fields it captures reach
the kernel without their mesh.
"""
foreach_cell(f::F, field) where F = _foreach(f, field)
foreach_face(f::F, field) where F = _foreach(f, field)

function _foreach(f::F, field) where F
    s = LAUNCH[]
    backend = _launch_backend(_args_backend(field), s)
    fk = Adapt.adapt(KernelView(), f)
    check_kernel_args((fk,))
    arr = kernel_index_array(field)
    length(arr) == 0 && return nothing
    _foreach_launch(fk, arr, backend, s)
    KernelAbstractions.synchronize(backend)
    nothing
end

_foreach_launch(f, arr, backend::CPU, s) =
    s.cpu == 0 ? _xcal_foreach(f, arr, backend, AutoTune()) : _xcal_foreach(f, arr, backend, s.cpu)
_foreach_launch(f, arr, backend, s) = _xcal_foreach(f, arr, backend, s.gpu)
