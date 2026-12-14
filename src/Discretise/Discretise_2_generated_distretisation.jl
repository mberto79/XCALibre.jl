export discretise!, update_equation!

# NEW SECTION: kernel arguments
# Kernel arguments are copied by value into per-thread local memory, so terms, sources and fields
# reach the discretise kernels without their mesh; phi keeps only the face_gDiff column schemes read.
_kernel_field(f, m=()) = f
_kernel_field(f::ScalarField, m=()) = ScalarField(f.values, m)
_kernel_field(f::FaceScalarField, m=()) = FaceScalarField(f.values, m)
_kernel_field(f::VectorField, m=()) = VectorField(_kernel_field(f.x), _kernel_field(f.y), _kernel_field(f.z), m)
_kernel_field(f::FaceVectorField, m=()) =
    FaceVectorField(_kernel_field(f.x), _kernel_field(f.y), _kernel_field(f.z), m)
_kernel_field(t::TensorField, m=()) = TensorField(
    _kernel_field(t.xx), _kernel_field(t.xy), _kernel_field(t.xz),
    _kernel_field(t.yx), _kernel_field(t.yy), _kernel_field(t.yz),
    _kernel_field(t.zx), _kernel_field(t.zy), _kernel_field(t.zz), m)

# a gradient a term owns (made for its scheme) is refreshed before assembly; a declared one is not
refresh_gradient!(g) = nothing
_refresh_gradients!(terms) = (map(t -> refresh_gradient!(t.grad), terms); nothing)

# the time step only; run control is host data
_kernel_runtime(runtime) = adapt(KernelView(), runtime)

# `extra` sources of one solve (the pressure gradient of a momentum solve) come first
_kernel_model(model, mesh, extra=()) = begin
    m = (; face_gDiff=mesh.face_gDiff)
    terms = map(t -> Operator(
        _kernel_field(t.flux), _kernel_field(t.phi, m), t.sign, _kernel_type(t.type),
        _kernel_field(t.grad)), model.terms)
    sources = map(s -> Source(_kernel_field(s.field), s.sign), (extra..., model.sources...)) # lowers Production
    terms, sources
end

function discretise!(
    eqn::ModelEquation{T,M,E,S,P}, prev, config; rho_prev=eqn.model.terms[1].flux, time=nothing, extra=()
    ) where {T<:VectorModel,M,E,S,P}
    (; hardware, runtime) = config
    (; backend, workgroup) = hardware
    _refresh_gradients!(eqn.model.terms)
    prev = time_level!(eqn.model.terms[1], prev, rho_prev, time, config)

    # Retrieve variabels for defition
    mesh = eqn.model.terms[1].phi.mesh
    model = eqn.model

    # Sparse array and b accessor call
    A = _A(eqn)
    A0 = _A0(eqn)
    (; bx, by, bz) = eqn.equation

    # Sparse array fields accessors
    nzval = _nzval(A)
    nzval0 = _nzval(A0)
    (; diag_nz, face_nz) = eqn.equation

    _pattern_extended(nzval0, mesh) && fill_nzval!(nzval0, config)

    terms, sources = _kernel_model(model, mesh, extra)
    (; cells, faces, cell_faces, cell_neighbours, cell_nsign) = mesh
    ndrange = length(cells)
    kernel! = _sized(_discretise_vector_model!, backend, workgroup, ndrange)
    kernel!(terms, sources, cells, faces, cell_faces, cell_neighbours, cell_nsign, nzval0,
        diag_nz, face_nz, bx, by, bz, _kernel_field(prev), _kernel_runtime(runtime), _kernel_field(rho_prev))
    # # KernelAbstractions.synchronize(backend)
end

@kernel function _discretise_vector_model!(
    terms::TERMS, sources::SRCS, cells, faces, cell_faces, cell_neighbours, cell_nsign,
    nzval0::AbstractArray{F}, diag_nz, face_nz, bx, by, bz, prev, runtime, rho_prev) where {F,TERMS,SRCS}
    i = @index(Global)

    @inbounds begin
        # Define workitem cell and extract required fields
        faces_range = cells.faces_range[i]
        volume = cells.volume[i]


        cIndex = diag_nz[i]

        # For loop over workitem cell faces
        ac_sum = zero(F)
        bf = _face_source_init(terms, zero(SVector{3,F}))
        for fi in faces_range
            # Retrieve indices for discretisation
            fID = cell_faces[fi]
            ns = cell_nsign[fi] # normal sign
            nID = cell_neighbours[fi]
            nIndex = face_nz[fi]


            # Call scheme generated fucntion
            ac, an = _scheme!(terms, nzval0, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)
            ac_sum += ac
            nzval0[nIndex] = an
            bf = _scheme_face_source!(terms, bf, cells, faces, i, nID, ns, fID)
        end

        
        # Call scheme source generated function NEEDS UPDATING!
        ac, bx1, by1, bz1 = _scheme_source!(terms, cells, i, cIndex, prev, runtime, rho_prev)
        
        nzval0[cIndex] = ac_sum + ac

        # Call sources generated function
        bx2, by2, bz2 = _vector_sources!(sources, volume, i)
        bx[i] = _add_face_source(bx1 + bx2, bf, 1)
        by[i] = _add_face_source(by1 + by2, bf, 2)
        bz[i] = _add_face_source(bz1 + bz2, bf, 3)
    end
end

function discretise!(
    eqn::ModelEquation{T,M,E,S,P}, prev, config; rho_prev=eqn.model.terms[1].flux, time=nothing, extra=()
    ) where {T<:ScalarModel,M,E,S,P}

    (; hardware, runtime) = config
    (; backend, workgroup) = hardware
    _refresh_gradients!(eqn.model.terms)
    prev = time_level!(eqn.model.terms[1], prev, rho_prev, time, config)

    # Retrieve variabels for defition
    mesh = eqn.model.terms[1].phi.mesh
    model = eqn.model

    # Sparse array and b accessor call
    A = _A(eqn)
    b = _b(eqn)

    # Sparse array fields accessors
    nzval = _nzval(A)
    (; diag_nz, face_nz) = eqn.equation

    _pattern_extended(nzval, mesh) && fill_nzval!(nzval, config)

    terms, sources = _kernel_model(model, mesh, extra)
    (; cells, faces, cell_faces, cell_neighbours, cell_nsign) = mesh
    ndrange = length(cells)
    kernel! = _sized(_discretise_scalar_model!, backend, workgroup, ndrange)
    kernel!(terms, sources, cells, faces, cell_faces, cell_neighbours, cell_nsign, nzval,
        diag_nz, face_nz, b, _kernel_field(prev), _kernel_runtime(runtime), _kernel_field(rho_prev))
    # # KernelAbstractions.synchronize(backend)
end

# the kernels assign every diagonal and one entry per cell face, which is the whole pattern unless a
# boundary condition added entries (periodic) or two faces share a cell pair; only then is a reset needed
_pattern_extended(nzval, mesh) = length(nzval) != length(mesh.cells) + length(mesh.cell_faces)

fill_nzval!(nzval, config) = begin
    z = zero(eltype(nzval))
    foreach_cell(nzval) do i
        nzval[i] = z
    end
end

@kernel function _discretise_scalar_model!(
    terms::TERMS, sources::SRCS, cells, faces, cell_faces, cell_neighbours, cell_nsign,
    nzval::AbstractArray{F}, diag_nz, face_nz, b, prev, runtime, rho_prev) where {F,TERMS,SRCS}

    i = @index(Global)

    @inbounds begin
        # Define workitem cell and extract required fields
        faces_range = cells.faces_range[i]
        volume = cells.volume[i]

        cIndex = diag_nz[i]

        # For loop over workitem cell faces
        ac_sum = zero(F)
        bf = _face_source_init(terms, zero(F))
        for fi in faces_range
            # Retrieve indices for discretisation
            fID = cell_faces[fi]
            ns = cell_nsign[fi] # normal sign
            nID = cell_neighbours[fi]
            nIndex = face_nz[fi]

            # Call scheme generated fucntion
            ac, an = _scheme!(terms, nzval, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)
            ac_sum += ac
            nzval[nIndex] = an
            bf = _scheme_face_source!(terms, bf, cells, faces, i, nID, ns, fID)
        end
        
        # Call scheme source generated function
        ac, b1 = _scheme_source!(terms, cells, i, cIndex, prev, runtime, rho_prev)
        nzval[cIndex] = ac_sum + ac

        # Call sources generated function
        b2 = _sources!(sources, volume, i)
        b[i] = _add_face_source(b2 + b1, bf, 1)
    end
end

# term sums are left folds from zero in term order, with the conversions of the former generated code
@inline _scheme!(terms, nzval::AbstractArray{F}, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime) where F =
    _scheme_fold(terms, zero(F), zero(F), nzval, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)
@inline _scheme_fold(::Tuple{}, AC, AN, args...) = (AC, AN)
@inline function _scheme_fold(terms::Tuple{Any,Vararg}, AC::F, AN::F, nzval, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime) where F
    ac, an = scheme!(first(terms), nzval, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)
    _scheme_fold(Base.tail(terms), AC + F(ac), AN + F(an), nzval, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)
end

# `bf` sums the explicit face sources (SVector{3} for vectors); `nothing` when no operator has one.
# Plain recursion, not @generated: a generator would not see methods of schemes defined after it.
@inline _face_source_init(terms, z) = _has_face_source(terms) ? z : nothing
@inline _has_face_source(::Tuple{}) = false
@inline _has_face_source(terms::Tuple) = has_face_source(typeof(first(terms))) || _has_face_source(Base.tail(terms))

@inline _scheme_face_source!(::Tuple{}, bf, cells, faces, cID, nID, ns, fID) = bf
@inline _scheme_face_source!(terms::Tuple, bf, cells, faces, cID, nID, ns, fID) = _scheme_face_source!(
    Base.tail(terms), _face_source_term(first(terms), bf, cells, faces, cID, nID, ns, fID), cells, faces, cID, nID, ns, fID)
@inline _face_source_term(t, bf, cells, faces, cID, nID, ns, fID) =
    has_face_source(typeof(t)) ? bf + scheme_face_source!(t, cells, faces, cID, nID, ns, fID) : bf

@inline _add_face_source(b, ::Nothing, k) = b
@inline _add_face_source(b, bf::AbstractVector, k) = b + bf[k]
@inline _add_face_source(b, bf::Number, k) = b + bf

@inline _scheme_source!(terms, cells::AbstractVector{<:Cell{F}}, cID, cIndex, prev, runtime, rho_prev) where F =
    _scheme_source_fold(terms, zero(F), zero(F), cells, cID, cIndex, prev, runtime, rho_prev)
@inline _scheme_source_fold(::Tuple{}, AC, B, args...) = (AC, B)
@inline function _scheme_source_fold(terms::Tuple{Any,Vararg}, AC::F, B::F, cells, cID, cIndex, prev, runtime, rho_prev) where F
    ac, b = scheme_source!(first(terms), cells, cID, cIndex, prev, runtime, rho_prev)
    _scheme_source_fold(Base.tail(terms), AC + F(ac), B + F(b), cells, cID, cIndex, prev, runtime, rho_prev)
end

# vector unknown: one call per component; the diagonal is taken from the z call (equal for all three)
@inline _scheme_source!(terms, cells::AbstractVector{<:Cell{F}}, cID, cIndex, prev::AbstractVectorField, runtime, rho_prev) where F =
    _scheme_source_fold(terms, zero(F), zero(F), zero(F), zero(F), cells, cID, cIndex, prev, runtime, rho_prev)
@inline _scheme_source_fold(::Tuple{}, AC, BX, BY, BZ, args...) = (AC, BX, BY, BZ)
@inline function _scheme_source_fold(terms::Tuple{Any,Vararg}, AC::F, BX::F, BY::F, BZ::F, cells, cID, cIndex, prev, runtime, rho_prev) where F
    t = first(terms)
    ac, bx = scheme_source!(t, cells, cID, cIndex, prev.x, runtime, rho_prev)
    ac, by = scheme_source!(t, cells, cID, cIndex, prev.y, runtime, rho_prev)
    ac, bz = scheme_source!(t, cells, cID, cIndex, prev.z, runtime, rho_prev)
    _scheme_source_fold(Base.tail(terms), AC + F(ac), BX + F(bx), BY + F(by), BZ + F(bz),
        cells, cID, cIndex, prev, runtime, rho_prev)
end

@inline _sources!(sources, volume::F, cID) where F = _sources_fold(sources, zero(F), volume, cID)
@inline _sources_fold(::Tuple{}, B, volume, cID) = B
@inline function _sources_fold(sources::Tuple{Any,Vararg}, B::F, volume, cID) where F
    (; field, sign) = first(sources)
    _sources_fold(Base.tail(sources), B + F(sign*field[cID]*volume), volume, cID)
end

@inline _vector_sources!(sources, volume::F, cID) where F =
    _vector_sources_fold(sources, zero(F), zero(F), zero(F), volume, cID)
@inline _vector_sources_fold(::Tuple{}, Bx, By, Bz, volume, cID) = (Bx, By, Bz)
@inline function _vector_sources_fold(sources::Tuple{Any,Vararg}, Bx::F, By::F, Bz::F, volume, cID) where F
    (; field, sign) = first(sources)
    _vector_sources_fold(Base.tail(sources), Bx + F(sign*field.x[cID]*volume),
        By + F(sign*field.y[cID]*volume), Bz + F(sign*field.z[cID]*volume), volume, cID)
end

@kernel function set_nzval!(nzval::AbstractArray{T}) where T
    i = @index(Global)

    @inbounds begin
        nzval[i] = zero(T)
    end
end

# Reset main equation to reuse in segregated solver
function update_equation!(eqn::ModelEquation{T,M,E,S,P}, config) where {T<:VectorModel,M,E,S,P}
    # Sparse array and b accessor call
    A = _A(eqn)
    A0 = _A0(eqn)

    # Sparse array fields accessors
    nzval0 = _nzval(A0)
    nzval = _nzval(A)

    launch!(_update_equation!, length(nzval0), nzval, nzval0)
end

@kernel function _update_equation!(nzval, nzval0) 
    i = @index(Global)

    @inbounds begin
        nzval[i] = nzval0[i]
    end
end
