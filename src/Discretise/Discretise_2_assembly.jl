export discretise!

# the coefficient of the Time term at the old level (`nothing` without a Time term)
_time_flux(eqn) = _flux_of(find_term(Time, eqn.model.terms))
_flux_of(::Nothing) = nothing
_flux_of(t) = t.flux

# `extra` sources of one solve (the pressure gradient of a momentum solve) come first
_assembly_sources(model, extra) = map(assembly_source, (extra..., model.sources...))

function discretise!(mesh,
    eqn::ModelEquation{T,M,E,S,P}, prev; rho_prev=(_time_flux(eqn),), clock=Clock(float_type(mesh)), extra=(), face_values=nothing
    ) where {T,M,E,S,P}

    check_clock(find_term(Time, eqn.model.terms), clock)
    step = StepData(clock)

    model = eqn.model

    # Sparse array and b accessor call
    A = _A(eqn)
    b = _b(eqn)

    # Sparse array fields accessors
    nzval = _nzval(A)
    (; diag_nz, face_nz) = eqn.equation

    shared = _shares_entries(nzval, mesh)
    shared && fill_nzval!(nzval)

    (; cells, faces, face_gDiff, cell_faces, cell_neighbours, cell_nsign) = mesh
    source = kept(FaceSource(model.terms, faces, cells), face_values, length(mesh.boundary_cellsID))
    launch!(_discretise!, length(cells), model.terms, source, _assembly_sources(model, extra), cells, faces,
        face_gDiff, cell_faces, cell_neighbours, cell_nsign, nzval, diag_nz, face_nz, b, prev, step, rho_prev, shared)
end

# one entry per cell and per face of a cell is the whole pattern, unless two faces join the same two cells or a connection
# adds to it: such entries start from zero and add up
_shares_entries(nzval, mesh) = !isempty(mesh.connections) || length(nzval) != length(mesh.cells) + length(mesh.cell_faces) - length(mesh.boundary_cellsID)

fill_nzval!(nzval) = begin
    z = zero(eltype(nzval))
    foreach_cell(nzval) do i
        nzval[i] = z
    end
end

@kernel function _discretise!(
    terms::TERMS, source, sources::SRCS, cells, faces, face_gDiff, cell_faces, cell_neighbours, cell_nsign,
    nzval::AbstractArray{F}, diag_nz, face_nz, b, prev, step, rho_prev, shared) where {F,TERMS,SRCS}

    i = @index(Global)

    @inbounds begin
        # Define workitem cell and extract required fields
        faces_range = cells.faces_range[i]

        cIndex = diag_nz[i]

        ac_sum = zero(F)
        bf = zero(eltype(b)) # explicit face fluxes
        for fi in faces_range
            fID = cell_faces[fi]
            ns = cell_nsign[fi] # normal sign
            nID = cell_neighbours[fi]
            nIndex = face_nz[fi]

            ac, an, bf = _face_fold(row_coeffs, terms, zero(F), zero(F), bf, OrientedFace(faces, cells, fID, ns), i, nID, face_gDiff)
            bf = _add_flux(bf, scaled(ns, source[fID]))
            ac_sum += ac
            nzval[nIndex] = shared ? nzval[nIndex] + an : an
        end
        
        ac, b1 = _cell_fold(terms, zero(F), zero(eltype(b)), cells, i, prev, step, rho_prev)
        as, b2 = _sources!(sources, first(terms).phi, cells, i, step, zero(eltype(b)))
        nzval[cIndex] = _with_diagonal(ac_sum + ac, as)
        b[i] = b2 + b1 + bf
    end
end

# term sums are left folds from zero in term order, in the matrix float type; `bf` runs on over the faces of the cell
@inline _face_coeffs(terms, bf, face, P, N, gDiff) = (z = zero(eltype(bf)); _face_fold(face_coeffs, terms, z, z, bf, face, P, N, gDiff))
@inline _face_fold(coeffs, ::Tuple{}, AC, AN, bf, args...) = (AC, AN, bf)
@inline function _face_fold(coeffs::C, terms::Tuple{Any,Vararg}, AC::F, AN::F, bf, face, P, N, gDiff) where {C,F}
    ac, an, b = coeffs(first(terms), face, P, N, gDiff)
    _face_fold(coeffs, Base.tail(terms), AC + F(ac), AN + F(an), _add_flux(bf, b), face, P, N, gDiff)
end

# a vector unknown sums SVector sources (a term without one returns a scalar zero)
@inline _cell_fold(::Tuple{}, AC, B, args...) = (AC, B)
@inline function _cell_fold(terms::Tuple{Any,Vararg}, AC::F, B, cells, cID, prev, step, rho_prev) where F
    ac, b = cell_coeffs(first(terms), cells, cID, prev, step, rho_prev)
    _cell_fold(Base.tail(terms), AC + F(ac), _add_source(B, b, F), cells, cID, prev, step, rho_prev)
end
@inline _add_source(B::Number, b, F) = B + F(b)
@inline _add_source(B::SVector, b, F) = B .+ F.(b)
