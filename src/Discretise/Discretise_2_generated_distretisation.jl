export discretise!

# the coefficient of the Time term at the old level (`nothing` without a Time term)
_time_flux(eqn) = _flux_of(find_term(Time, eqn.model.terms))
_flux_of(::Nothing) = nothing
_flux_of(t) = t.flux

# `extra` sources of one solve (the pressure gradient of a momentum solve) come first
_assembly_sources(model, extra) = map(assembly_source, (extra..., model.sources...))

function discretise!(mesh,
    eqn::ModelEquation{T,M,E,S,P}, prev; rho_prev=(_time_flux(eqn),), clock=Clock(value_type(mesh)), extra=()
    ) where {T<:VectorModel,M,E,S,P}
    check_clock(find_term(Time, eqn.model.terms), clock)
    step = StepData(clock)

    model = eqn.model

    nzval = _nzval(_A(eqn))
    (; bx, by, bz, diag_nz, face_nz, assembled) = eqn.equation
    _pattern_extended(nzval, mesh) && fill_nzval!(nzval)

    (; cells, faces, face_gDiff, cell_faces, cell_neighbours, cell_nsign) = mesh
    launch!(_discretise_vector_model!, length(cells), model.terms, _assembly_sources(model, extra), cells, faces,
        face_gDiff, cell_faces, cell_neighbours, cell_nsign, nzval, diag_nz, face_nz, bx, by, bz, prev, step, rho_prev)
    stash!(assembled, nzval)
end

@kernel function _discretise_vector_model!(
    terms::TERMS, sources::SRCS, cells, faces, face_gDiff, cell_faces, cell_neighbours, cell_nsign,
    nzval::AbstractArray{F}, diag_nz, face_nz, bx, by, bz, prev, step, rho_prev) where {F,TERMS,SRCS}
    i = @index(Global)

    @inbounds begin
        # Define workitem cell and extract required fields
        faces_range = cells.faces_range[i]

        cIndex = diag_nz[i]

        ac_sum = zero(F)
        bf = zero(SVector{3,F}) # explicit face fluxes
        for fi in faces_range
            fID = cell_faces[fi]
            ns = cell_nsign[fi] # normal sign
            nID = cell_neighbours[fi]
            nIndex = face_nz[fi]

            ac, an, bf = _face_coeffs(terms, bf, OrientedFace(faces, cells, fID, ns), i, nID, face_gDiff)
            ac_sum += ac
            nzval[nIndex] = an
        end


        ac, b1 = _cell_coeffs(terms, cells, i, prev, step, rho_prev)
        as, b2 = _sources!(sources, first(terms).phi, cells, i, step, zero(SVector{3,F}))
        nzval[cIndex] = _with_diagonal(ac_sum + ac, as)
        bx[i] = b1[1] + b2[1] + bf[1]
        by[i] = b1[2] + b2[2] + bf[2]
        bz[i] = b1[3] + b2[3] + bf[3]
    end
end

function discretise!(mesh,
    eqn::ModelEquation{T,M,E,S,P}, prev; rho_prev=(_time_flux(eqn),), clock=Clock(value_type(mesh)), extra=()
    ) where {T<:ScalarModel,M,E,S,P}

    check_clock(find_term(Time, eqn.model.terms), clock)
    step = StepData(clock)

    model = eqn.model

    # Sparse array and b accessor call
    A = _A(eqn)
    b = _b(eqn)

    # Sparse array fields accessors
    nzval = _nzval(A)
    (; diag_nz, face_nz) = eqn.equation

    _pattern_extended(nzval, mesh) && fill_nzval!(nzval)

    (; cells, faces, face_gDiff, cell_faces, cell_neighbours, cell_nsign) = mesh
    launch!(_discretise_scalar_model!, length(cells), model.terms, _assembly_sources(model, extra), cells, faces,
        face_gDiff, cell_faces, cell_neighbours, cell_nsign, nzval, diag_nz, face_nz, b, prev, step, rho_prev)
end

# the kernels assign every diagonal and one entry per cell face, which is the whole pattern unless the
# connections added entries or two faces share a cell pair; only then is a reset needed
_pattern_extended(nzval, mesh) = length(nzval) != length(mesh.cells) + length(mesh.cell_faces)

fill_nzval!(nzval) = begin
    z = zero(eltype(nzval))
    foreach_cell(nzval) do i
        nzval[i] = z
    end
end

@kernel function _discretise_scalar_model!(
    terms::TERMS, sources::SRCS, cells, faces, face_gDiff, cell_faces, cell_neighbours, cell_nsign,
    nzval::AbstractArray{F}, diag_nz, face_nz, b, prev, step, rho_prev) where {F,TERMS,SRCS}

    i = @index(Global)

    @inbounds begin
        # Define workitem cell and extract required fields
        faces_range = cells.faces_range[i]

        cIndex = diag_nz[i]

        ac_sum = zero(F)
        bf = zero(F) # explicit face fluxes
        for fi in faces_range
            fID = cell_faces[fi]
            ns = cell_nsign[fi] # normal sign
            nID = cell_neighbours[fi]
            nIndex = face_nz[fi]

            ac, an, bf = _face_coeffs(terms, bf, OrientedFace(faces, cells, fID, ns), i, nID, face_gDiff)
            ac_sum += ac
            nzval[nIndex] = an
        end
        
        ac, b1 = _cell_coeffs(terms, cells, i, prev, step, rho_prev)
        as, b2 = _sources!(sources, first(terms).phi, cells, i, step, zero(F))
        nzval[cIndex] = _with_diagonal(ac_sum + ac, as)
        b[i] = b2 + b1 + bf
    end
end

# term sums are left folds from zero in term order, in the matrix float type; `bf` runs on over the faces of the cell
@inline _face_coeffs(terms, bf, face, P, N, gDiff::AbstractArray{F}) where F =
    _face_fold(terms, zero(F), zero(F), bf, face, P, N, gDiff)
@inline _face_fold(::Tuple{}, AC, AN, bf, args...) = (AC, AN, bf)
@inline function _face_fold(terms::Tuple{Any,Vararg}, AC::F, AN::F, bf, face, P, N, gDiff) where F
    ac, an, b = face_coeffs(first(terms), face, P, N, gDiff)
    _face_fold(Base.tail(terms), AC + F(ac), AN + F(an), _add_flux(bf, b), face, P, N, gDiff)
end

# a vector unknown sums SVector sources (a term without one returns a scalar zero)
@inline _cell_coeffs(terms, cells::AbstractVector{<:Cell{F}}, cID, prev, step, rho_prev) where F =
    _cell_fold(terms, zero(F), _zero_source(first(terms).phi, F), cells, cID, prev, step, rho_prev)
@inline _cell_fold(::Tuple{}, AC, B, args...) = (AC, B)
@inline function _cell_fold(terms::Tuple{Any,Vararg}, AC::F, B, cells, cID, prev, step, rho_prev) where F
    ac, b = cell_coeffs(first(terms), cells, cID, prev, step, rho_prev)
    _cell_fold(Base.tail(terms), AC + F(ac), _add_source(B, b, F), cells, cID, prev, step, rho_prev)
end
@inline _zero_source(phi, F) = zero(F)
@inline _zero_source(phi::AbstractVectorField, F) = zero(SVector{3,F})
@inline _add_source(B::Number, b, F) = B + F(b)
@inline _add_source(B::SVector, b, F) = B .+ F.(b)
