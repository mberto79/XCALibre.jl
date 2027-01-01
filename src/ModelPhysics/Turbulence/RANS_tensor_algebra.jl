export magnitude2!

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
