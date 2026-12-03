export AbstractSolid
export Solid
export Uniform, NonUniform

abstract type AbstractSolid end

Base.show(io::IO, solid::AbstractSolid) = print(io, typeof(solid).name.wrapper)


"""
    Solid <: AbstractSolid

Abstract solid model type for constructing new solid models.

### Fields
- 'args' -- Model arguments.

"""
struct Solid{T,ARG}
    args::ARG
end

@kwdef struct Uniform{S1, F1, S2, S3, S4, F2} <: AbstractSolid
    k::S1
    kf::F1
    cp::S2
    rho::S3
    rhocp::S4
    rDf::F2
end
Adapt.@adapt_structure Uniform

Solid{Uniform}(; k, cp=0.0, rho=0.0) = begin 
    coeffs = (; k=k, cp, rho)
    ARG = typeof(coeffs)
    Solid{Uniform,ARG}(coeffs)
end

(solid::Solid{Uniform, ARG})(mesh, time) where ARG = begin
    coeffs = solid.args
    (; k, cp, rho) = coeffs
    
    if (typeof(time) == Transient) && (rho == 0.0 || cp == 0.0)
        @warn "Transient requested but cp/rho missing; proceeding with rhocp=0 (steady-state behavior)."
    end
    
    k = ConstantScalar(k)
    kf = ConstantScalar(k.values[1])

    cp = ConstantScalar(cp)
    rho = ConstantScalar(rho)
    
    # Face coefficient of the conduction Laplacian, i.e. the conductivity k
    # itself: the energy equation is rho*cp*dT/dt = div(k*grad(T)). (It used to
    # hold 1/k, which solved the problem for a conductivity of 1/k.)
    rDf = ConstantScalar(k.values[1])

    rhocp = rho.values[1] * cp.values[1]
    rhocp = ConstantScalar(rhocp)

    Uniform(k, kf, cp, rho, rhocp, rDf)
end



@kwdef struct NonUniform{S1, F1, S2, S3, C1 <: MaterialCoefficients, C2 <: MaterialCoefficients, S4, F2} <: AbstractSolid
    k::S1
    kf::F1
    cp::S2
    rho::S3
    k_coeffs::C1
    cp_coeffs::C2
    rhocp::S4
    rDf::F2
end
Adapt.@adapt_structure NonUniform

Solid{NonUniform}(; material=nothing, k=nothing, cp=nothing, rho) = begin 
    coeffs = (; material, rho, k, cp)
    ARG = typeof(coeffs)
    Solid{NonUniform,ARG}(coeffs)
end



(solid::Solid{NonUniform, ARG})(mesh, time) where ARG = begin
    coeffs = solid.args
    (; material, k, cp, rho) = coeffs

    k_coeffs = k
    cp_coeffs = cp

    if material !== nothing
        k_coeffs, cp_coeffs = material_coefficients(material)
    end

    k = ScalarField(mesh)
    kf = FaceScalarField(mesh)

    cp = ScalarField(mesh)
    rho = ConstantScalar(rho)
    
    rDf = FaceScalarField(mesh)
    rhocp  = ScalarField(mesh)

    NonUniform(k, kf, cp, rho, k_coeffs, cp_coeffs, rhocp, rDf)
end