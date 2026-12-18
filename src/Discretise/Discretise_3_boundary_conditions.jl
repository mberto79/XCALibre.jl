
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
    ) where {F,P,I,S<:ConvectionScheme} = _upwind_boundary(term.type.scheme, bc,
        term, colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time)
@inline _upwind_boundary(s, bc, term, args...) = bc(_upwind(term), args...)
# a condition with no Upwind method itself: the method error, not a recursion
_upwind_boundary(::Union{Upwind,Bounded{Upwind}}, bc, term, args...) = throw(MethodError(bc, (term, args...)))

# LUSTDC and LUSTLU: boundary faces take the LUST coefficients, so LUSTDC converges to LUST (periodic
# patches add the LUSTLU correction, periodic.jl)
@inline (bc::AbstractBoundary)(
    term::Operator{F,P,I,<:Divergence{<:Union{LUSTDC,LUSTLU}}}, colval, rowptr, nzval, cellID, zcellID,
    cells, faces, fID, i, component, time
    ) where {F,P,I} = bc(
        _lust(term), colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time)

# wall functions: the model sets production (k), the wall-cell value (omega) and the wall nut
@inline boundary_law(bc::Union{KWallFunction,NutWallFunction,NutMixingLengthWallFunction}, face, data, step) = Gradient(0)
@inline boundary_law(bc::OmegaWallFunction, face, data, step) = LaggedValue()
