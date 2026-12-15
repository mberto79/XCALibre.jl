export inner_product!
export double_inner_product!
export magnitude!, magnitude2!

inner_product!(S::F, ∇1::Grad, ∇2::Grad, config) where F<:ScalarField = begin
    launch!(_inner_product!, length(S), S, ∇1, ∇2)
end

# the gradients arrive as their result fields
@kernel function _inner_product!(S::F, ∇1, ∇2) where F<:ScalarField
    i = @index(Global)
    @uniform values = S.values
    # for i ∈ eachindex(S.values)
        values[i] = ∇1[i]⋅∇2[i]
    # end
end

double_inner_product!(
    s, t0::AbstractTensorField, t2) = 
begin
    sum = 0.0
    for i ∈ eachindex(s)
        t1 = 2.0.*t0[i] .- (2/3)*t0[i]*I
        sum = 0.0
        for j ∈ 1:3
            for k ∈ 1:3
                sum +=   t1[j,k]*t2[i][k,j]
            end
        end
        s[i] = sum
    end
end

# function magnitude!(magS::ScalarField, S::AbstractVectorField, config)
function magnitude!(magS::ScalarField, S, config)
    launch!(_magnitude!, length(magS), magS, S)
end

# @kernel function _magnitude!(magS::ScalarField, S::AbstractVectorField)
@kernel function _magnitude!(magS::AbstractScalarField, S)
    i = @index(Global)
    @uniform values = magS.values
    
    @inbounds values[i] = norm(S[i])
end

function magnitude2!(
    magS, S, config; scale_factor=1.0
    )
    scale = value_type(magS)(scale_factor)
    launch!(_magnitude2!, length(magS), magS, S, scale)
end

@kernel function _magnitude2!(
    magS::ScalarField, S::AbstractTensorField, scale_factor
    )
    i = @index(Global)

    @uniform values = magS.values

    @inbounds begin
        sum = zero(eltype(values))
        Sjk = S[i]
        for j ∈ 1:3
            for k ∈ 1:3
                sum +=   Sjk[j,k]*Sjk[j,k]
                # sum +=   S(i)[j,k]*S(i)[k,j]
            end
        end
        magS.values[i] = sum*scale_factor
    end
end

@kernel function _magnitude2!(
    magS::AbstractScalarField, S::AbstractVectorField, scale_factor
    )
    i = @index(Global)

    @uniform values = magS.values

    @inbounds begin
        # sum = 0.0
        Si = S[i]
        # for j ∈ 1:3
        #     for k ∈ 1:3
                # sum +=   Sjk[j,k]*Sjk[j,k]
                res =   Si⋅Si
        #     end
        # end
        magS.values[i] = res*scale_factor
    end
end

function square!(psi2, psi, config; scale_factor=1.0)
    scale = value_type(psi2)(scale_factor)
    launch!(_square!, length(psi2), psi2, psi, scale)
    nothing
end

@kernel function _square!(
    psi2::AbstractTensorField, psi::AbstractVectorField, scale_factor
    )
    i = @index(Global)

    @inbounds begin
        vi = psi[i]
        psi2[i] = vi*vi'
    end
end
