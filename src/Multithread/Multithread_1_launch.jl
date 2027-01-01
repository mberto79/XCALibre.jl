export KernelView, LaunchSettings, LAUNCH, launch_settings, with_launch
export launch!, foreach_cell, foreach_face, check_kernel_args, wait_device, device_time, foreach_sum, sum2, dot2

"""
    KernelView()

`Adapt` target applied to every kernel argument by `launch!`, `foreach_cell`, `foreach_face`
and field broadcast. Bound objects (`Grad`) become their values and closures are rebuilt with their
captured variables adapted, so no kernel receives a mesh.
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

# a backend and workgroup (`AutoTune()` or an integer) as the scoped settings
launch_settings(backend::CPU, workgroup::Integer) = LaunchSettings(Int(workgroup), LaunchSettings().gpu, backend.static)
launch_settings(backend::CPU, ::AutoTune) = LaunchSettings(0, LaunchSettings().gpu, backend.static)
launch_settings(backend, workgroup::Integer) = LaunchSettings(LaunchSettings().cpu, Int(workgroup), false)
launch_settings(backend, ::AutoTune) = LaunchSettings()

"""
    with_launch(f, settings::LaunchSettings)
    with_launch(f, backend, workgroup)

Runs `f()` with the launch settings (workgroup, static CPU schedule) of `settings`, or of `backend` and `workgroup`.
"""
with_launch(f::F, s::LaunchSettings) where F = with(f, LAUNCH => s)
with_launch(f::F, backend, workgroup) where F = with_launch(f, launch_settings(backend, workgroup))

# the CPU workgroup; 0 (from `AutoTune()`) gives one chunk per thread, and one to a loop too short to share
_cpu_workgroup(s::LaunchSettings, n) = s.cpu == 0 ? max(cld(n, Threads.nthreads()), 2048) : s.cpu

# NEW SECTION: backend and index space of kernel arguments

# extended for fields in Fields; nothing marks an argument that carries no backend (host values, ranges, static arrays)
kernel_backend(x) = nothing
kernel_backend(x::AbstractArray) = KernelAbstractions.get_backend(x)
kernel_backend(::Union{AbstractRange,StaticArray}) = nothing
kernel_backend(t::Tuple) = foldl((b, a) -> _same_backend(b, kernel_backend(a)), t; init=nothing)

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
@noinline function check_kernel_args(args::A) where A<:Tuple
    # not inlined: a caller that does not infer `A` would test it at every launch
    _bad_type(A, 0) && _throw_bad_args(A)
    nothing
end
@noinline _throw_bad_args(@nospecialize(A::Type)) = throw(ArgumentError(
    "kernel " * something(_bad_path(A, 0), "argument is not a value")))

# NEW SECTION: launchers

"""
    wait_device(x)
    device_time(x)

`wait_device` returns once the work queued on the backend of `x` (a backend, array or field) is
done. `device_time` is the wall time `time()` after that wait, so a timer charges each kernel to
the code that launched it.
"""
wait_device(b::KernelAbstractions.Backend) = KernelAbstractions.synchronize(b)
wait_device(x) = wait_device(_args_backend(x))
device_time(x) = (wait_device(x); time())

"""
    launch!(kernel, n, args...)

Launches the `KernelAbstractions` kernel function `kernel` over `1:n` on the backend shared by
the array and field arguments (an `ArgumentError` if they differ). Every argument is adapted with
`KernelView()`, so kernels receive `Grad` objects as their result.
On a GPU it returns before the kernel ends; work on the same backend runs in launch order, and a
host copy or reduction waits for it. Code that hands device memory to MPI or a raw pointer, or
reads a timer, calls `wait_device` first.
"""
@inline function launch!(kernel::K, n::Integer, args::Vararg{Any,N}) where {K,N}
    # inlined: Julia does not specialise on the functions passed through here
    kargs = Adapt.adapt(KernelView(), args)
    backend = _args_backend(kargs...)
    check_kernel_args(kargs)
    n == 0 && return nothing
    _launch!(kernel, backend, LAUNCH[], n, kargs)
    nothing
end

# one kernel variant on the CPU: a static workgroup beside the dynamic one doubles compiled code
_launch!(kernel, ::CPU, s, n, kargs) =
    kernel(CPU(static=s.static))(kargs...; workgroupsize=_cpu_workgroup(s, n), ndrange=n)
_launch!(kernel, backend, s, n, kargs) = kernel(backend, s.gpu)(kargs...; ndrange=n)

"""
    foreach_cell(f, field)
    foreach_face(f, field)

Calls `f(i)` for every index of `field` (cells of a cell field, faces of a face field), in one
kernel on the backend of `field`. `f` is usually a `do i` block; the fields it captures reach
the kernel as their values.
"""
foreach_cell(f::F, field) where F = _foreach(f, field)
foreach_face(f::F, field) where F = _foreach(f, field)

function _foreach(f::F, field) where F
    backend = _args_backend(field)
    fk = Adapt.adapt(KernelView(), f)
    check_kernel_args((fk,))
    arr = kernel_index_array(field)
    length(arr) == 0 && return nothing
    _foreach_launch(fk, arr, backend, LAUNCH[])
    nothing
end

# thread c begins with chunk c, as xmul! and first touch, whose pages sit in its NUMA domain, and then helps with the blocks that slower threads have left:
# cores differ in speed. `CPU(static=true)` keeps to the chunks
function _foreach_launch(f::F, arr, ::CPU, s) where F
    n, k = length(arr), Threads.nthreads()
    (k == 1 || n <= _cpu_workgroup(s, n)) && return _foreach_index(f, 1:n)
    s.static && return _each_chunk_task(c -> _foreach_index(f, _chunk(n, k, c)), k)
    taken = zeros(Int64, 8k) # of each chunk, a cache line apart
    GC.@preserve taken _each_chunk_task(c -> _share_chunks(f, n, k, c, pointer(taken)), k)
end
const _BLOCKS = 16 # of a chunk
function _share_chunks(f::F, n, k, c, taken) where F
    for q ∈ Iterators.flatten((c:k, 1:c-1))
        counter, chunk = taken + 64*(q - 1), _chunk(n, k, q)
        while unsafe_load(counter, :monotonic) < _BLOCKS && (b = first(unsafe_modify!(counter, +, 1, :monotonic)) + 1) <= _BLOCKS
            _foreach_index(f, chunk[_chunk(length(chunk), _BLOCKS, b)])
        end
    end
end
@inline function _foreach_index(f::F, r) where F
    for i ∈ r
        @inline f(i)
    end
end

# the closure called by the kernel itself is scalarised; through a callee that is not inlined, its environment (here whole
# fields) would be copied to the local memory of each thread
_foreach_launch(f, arr, backend, s) = _foreach!(backend)(f; workgroupsize=s.gpu, ndrange=length(arr))

@kernel inbounds=true function _foreach!(func)
    i = @index(Global)
    @inline func(i)
end

"""
    foreach_sum(f, zero, field)

Calls `f(i)` once for every index of `field`, as `foreach_cell` does, and returns the sum of what it returns, of the type of
`zero` (a number or a static vector): work on the cells and the sums over them in one pass and, on a GPU, one synchronisation.
On the CPU the sum repeats from run to run on the same threads.
"""
function foreach_sum(f::F, zero, field) where F
    fk = Adapt.adapt(KernelView(), f)
    check_kernel_args((fk,))
    a = kernel_index_array(field)
    _foreach_sum(Broadcast.BroadcastStyle(typeof(a)), fk, zero, length(a))
end
_foreach_sum(::Broadcast.DefaultArrayStyle, f::F, z::T, n) where {F,T} = _reduce_chunks(n, T, 2048) do r
    s = z
    for i ∈ r
        s += @inline f(i)
    end
    s
end
_foreach_sum(style, f::F, z, n) where F = n == 0 ? z :
    mapreduce(identity, +, Broadcast.instantiate(Broadcast.Broadcasted(style, f, (Base.OneTo(n),))); init=z)

"""
    sum2(f, g, a, b)

`(Σ f(aᵢ), Σ g(bᵢ))` of two arrays of one length on their backend: one pass and one device synchronisation on a
GPU, one threaded pass on the CPU, whose sums repeat from run to run on the same threads.
"""
sum2(f::F, g::G, a, b) where {F,G} = _sum2(_args_backend(a, b), f, g, a, b)
_sum2(::CPU, f::F, g::G, a, b) where {F,G} =
    _chunk_sum2(i -> @inbounds(f(a[i])), i -> @inbounds(g(b[i])), length(a), zero(promote_type(eltype(a), eltype(b))))
# `init`: the arrays of a rank without cells are empty
_sum2(_, f::F, g::G, a, b) where {F,G} =
    Tuple(mapreduce((x, y) -> SVector(f(x), g(y)), +, a, b; init=zero(SVector{2,promote_type(eltype(a), eltype(b))})))

"""
    dot2(a, b, c)

`(a⋅b, b⋅c)`, the products of `b` with two vectors, in one pass (one device synchronisation on a GPU).
"""
dot2(a, b, c) = _dot2(get_backend(b), a, b, c)
_dot2(::CPU, a, b, c) =
    _chunk_sum2(i -> @inbounds(a[i]*b[i]), i -> @inbounds(b[i]*c[i]), length(b), zero(promote_type(eltype(a), eltype(b), eltype(c))))
_dot2(_, a, b, c) = Tuple(mapreduce((x, y, z) -> SVector(x*y, y*z), +, a, b, c;
    init=zero(SVector{2,promote_type(eltype(a), eltype(b), eltype(c))})))

# NEW SECTION: stash

# the values of an array at fixed positions `at`: `stash!` copies them in, `unstash!` puts them back
struct Stash{VI<:AbstractVector,VF<:AbstractVector}
    at::VI
    values::VF
end
Adapt.@adapt_structure Stash
Stash(at; like) = Stash(at, similar(like, length(at)))
stash!(s::Stash, a) = foreach_cell(s.values) do i
    @inbounds s.values[i] = a[s.at[i]]
end
unstash!(s::Stash, a) = foreach_cell(s.values) do i
    @inbounds a[s.at[i]] = s.values[i]
end
