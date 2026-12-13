
# TRANSIENT TERM 
@inline (bc::AbstractBoundary)( # Used for all schemes (using "T")
    term::Operator{F,P,I,<:Time{T}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,T,TF} = begin
    # nothing
    z = zero(TF)
    z, z
end

# a convection scheme without boundary code of its own takes upwind values on boundary faces
# (bounded upwind for Bounded), so every condition reuses its Upwind method
@inline (bc::AbstractBoundary)(
    term::Operator{F,P,I,Divergence{S}}, colval, rowptr, nzval, cellID, zcellID,
    cells, faces, fID, i, component, time
    ) where {F,P,I,S<:ConvectionScheme} = _upwind_boundary(S, bc,
        term, colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time)
@inline _upwind_boundary(::Type, bc, term, args...) = bc(_upwind(term), args...)
# a condition with no Upwind method itself: the method error, not a recursion
_upwind_boundary(::Type{<:Union{Upwind,BoundedUpwind}}, bc, term, args...) = throw(MethodError(bc, (term, args...)))

# LUSTDC: boundary faces take the LUST coefficients, so the converged state is that of LUST
@inline (bc::AbstractBoundary)(
    term::Operator{F,P,I,Divergence{LUSTDC}}, colval, rowptr, nzval, cellID, zcellID,
    cells, faces, fID, i, component, time
    ) where {F,P,I} = bc(
        Operator(term.flux, term.phi, term.sign, Divergence{LUST}()),
        colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time)

# LUSTLU: boundary faces take the LUST coefficients (periodic patches add the correction, periodic.jl)
@inline (bc::AbstractBoundary)(
    term::Operator{F,P,I,Divergence{LUSTLU}}, colval, rowptr, nzval, cellID, zcellID,
    cells, faces, fID, i, component, time
    ) where {F,P,I} = bc(
        _lust(term), colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time)

# KWallFunction
@inline (bc::KWallFunction)(
    term::Operator{F,P,I,Laplacian{T}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,T,TF}  = begin
    phi = term.phi 
    values = get_values(phi, component)
    J = term.flux[fID]
    area, delta = faces.area[fID], faces.delta[fID]
    flux = -J*area/delta
    ap = term.sign*(flux)
    ap, ap*values[cellID] # original
    z = zero(TF)
    z, z
end

# OmegaWallFunction
@inline (bc::OmegaWallFunction)(
    term::Operator{F,P,I,Laplacian{T}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,T,TF} = begin
    phi = term.phi 
    values = get_values(phi, component)
    J = term.flux[fID]
    area, delta = faces.area[fID], faces.delta[fID]
    flux = -J*area/delta
    ap = term.sign*(flux)
    TF(ap), TF(ap*values[cellID]) # original
    # 0.0, 0.0
end

# KWallFunction 
@inline (bc::KWallFunction)(
    term::Operator{F,P,I,Divergence{Linear}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF} = begin
    flux = term.flux[fID]
    ap = term.sign*(flux) 
    TF(ap), zero(TF) # original
end

# OmegaWallFunction 
@inline (bc::OmegaWallFunction)(
    term::Operator{F,P,I,Divergence{Linear}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF}  = begin
    flux = term.flux[fID]
    ap = term.sign*(flux) 
    TF(ap), zero(TF) # original
end

# KWallFunction
@inline (bc::KWallFunction)(
    term::Operator{F,P,I,Divergence{LUST}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF} = begin
    flux = term.flux[fID]
    ap = term.sign*(flux) 
    TF(ap), zero(TF) # original
end

@inline (bc::KWallFunction)(
    term::Operator{F,P,I,Divergence{Upwind}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF} = begin
    flux = term.flux[fID]
    ap = term.sign*(flux) 
    TF(ap), zero(TF) # original
end

@inline (bc::KWallFunction)(
    term::Operator{F,P,I,Divergence{BoundedUpwind}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF} = begin
    flux = term.flux[fID]
    ap = term.sign*(flux)
    TF(ap-flux), zero(TF)
end

# OmegaWallFunction
@inline (bc::OmegaWallFunction)(
    term::Operator{F,P,I,Divergence{LUST}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF}  = begin
    flux = term.flux[fID]
    ap = term.sign*(flux) 
    TF(ap), zero(TF) # original
end

@inline (bc::OmegaWallFunction)(
    term::Operator{F,P,I,Divergence{Upwind}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF}  = begin
    flux = term.flux[fID]
    ap = term.sign*(flux) 
    TF(ap), zero(TF) # original
end

@inline (bc::OmegaWallFunction)(
    term::Operator{F,P,I,Divergence{BoundedUpwind}}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF}  = begin
    flux = term.flux[fID]
    ap = term.sign*(flux)
    TF(ap-flux), zero(TF)
end

# KWallFunction 
@inline (bc::KWallFunction)(
    term::Operator{F,P,I,Si}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF} = begin
    z = zero(TF)
    z, z
end

# OmegaWallFunction 
@inline (bc::OmegaWallFunction)(
    term::Operator{F,P,I,Si}, colval, rowptr, nzval, cellID, zcellID,
    cells::AbstractVector{<:Cell{TF}}, faces, fID, i, component, time
    ) where {F,P,I,TF} = begin

    # phi = term.phi[cellID] 
    # flux = term.sign*term.flux[cellID]

    z = zero(TF)
    z, z
end
