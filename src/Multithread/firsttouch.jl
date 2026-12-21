export FirstTouch, first_touch

# NEW SECTION: NUMA placement by parallel first touch
# a page lands in the NUMA domain of the thread that first writes it; KernelAbstractions'
# zeros/copyto! on CPU(static=true) write chunk c from thread c, as the solver's loops read it

# the CPU backend arrays are built with: static inside a run with `backend = CPU(static=true)`
_active_backend(backend) = backend
_active_backend(::CPU) = CPU(static=LAUNCH[].static)

# zeros of the element type and backend of `a`, first-touched in a static run
zeros_like(a, n=length(a)) = KernelAbstractions.zeros(_active_backend(get_backend(a)), eltype(a), n)

"""
    FirstTouch()

Adapt.jl target that copies every `Array` of a structure in the static chunks of `CPU(static=true)`; see
[`first_touch`](@ref).
"""
struct FirstTouch end

Adapt.adapt_storage(::FirstTouch, a::Array) = begin
    backend = CPU(static=true)
    KernelAbstractions.copyto!(backend, KernelAbstractions.allocate(backend, eltype(a), size(a)), a)
end

Adapt.adapt_structure(to::FirstTouch, A::SparseXCSR{Bi}) where Bi = begin
    B = parent(A)
    SparseXCSR(SparseMatrixCSR{Bi}(B.m, B.n, Adapt.adapt(to, B.rowptr), Adapt.adapt(to, B.colval),
        Adapt.adapt(to, B.nzval)))
end

"""
    first_touch(mesh)

Copy `mesh` (or any structure of `Array`s) in parallel so that, in a run with `backend = CPU(static=true)`
and pinned threads, each thread first writes, and so places in its NUMA domain, the chunk of cells, faces
or nodes it later works on. The mesh is read on one thread,
so call it before building the model: `mesh = first_touch(mesh)`. Pays on multi-socket (NUMA)
nodes; results are unchanged.
"""
first_touch(x) = Adapt.adapt(FirstTouch(), x)
