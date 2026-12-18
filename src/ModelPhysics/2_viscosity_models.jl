export Viscosity, ConstantViscosity, SutherlandViscosity
export initialise_viscosity

# Generic Viscosity struct to hold viscosity model arguments
struct Viscosity{T,ARG}
    args::ARG
end

# CONSTANT VISCOSITY

struct ConstantViscosity{} <: AbstractViscosityModel
end
Adapt.@adapt_structure ConstantViscosity

Viscosity{ConstantViscosity}(; nu) = begin
    coeffs = (nu=nu, other=nothing)
    ARG = typeof(coeffs)
    Viscosity{ConstantViscosity,ARG}(coeffs)
end

# Initialise ConstantViscosity fields on mesh from a Viscosity{ConstantViscosity} input
initialise_viscosity(nu::Viscosity{ConstantViscosity}, mesh) = begin
    nu = ConstantScalar(nu.args.nu)
    nuf = nu
    return nu, nuf, ConstantViscosity()
end

# Initialise ConstantViscosity fields on mesh from a Float64 kinematic viscosity
initialise_viscosity(nu::Float64, mesh) = begin
    nu = ConstantScalar(nu)
    nuf = nu
    return nu, nuf, ConstantViscosity()
end


# SUTHERLAND VISCOSITY

struct SutherlandViscosity{C} <: AbstractViscosityModel
    coeffs::C  # Coefficients for the Sutherland model
end

# Adapt structure for GPU compatibility
Adapt.@adapt_structure SutherlandViscosity

Viscosity{SutherlandViscosity}(; mu_ref, T_ref, S) = begin
    coeffs = (mu_ref=mu_ref, T_ref=T_ref, S=S, other=nothing)
    ARG = typeof(coeffs)
    Viscosity{SutherlandViscosity,ARG}(coeffs)
end

initialise_viscosity(nu::Viscosity{SutherlandViscosity}, mesh) = begin
    coeffs = nu.args
    nu = ScalarField(mesh)
    nuf = FaceScalarField(mesh)
    return nu, nuf, SutherlandViscosity(coeffs)
end
