export Viscosity, ConstantViscosity, SutherlandViscosity
export initialise_viscosity, update_viscosity!

# Generic Viscosity struct to hold viscosity model arguments
struct Viscosity{T,ARG}
    args::ARG
end


function update_viscosity!(fluid, energy, config)
    update_viscosity_cell!(fluid, fluid.visc_model, energy)
    update_viscosity_face!(fluid, fluid.visc_model, config)
end

update_viscosity_cell!(fluid, visc_model, energy) =
    launch!(_update_viscosity_cell!, length(fluid.nu), fluid.nu, visc_model, fluid, energy)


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

update_viscosity_cell!(fluid, ::ConstantViscosity, energy) = nothing
update_viscosity_face!(fluid, ::ConstantViscosity, config) = nothing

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

@kernel function _update_viscosity_cell!(nu, visc_model, fluid, energy)
    i = @index(Global)

    @uniform begin
        rho_field = fluid.rho
        T_field = energy.T
    end

    @inbounds begin
        nu[i] = visc_model.coeffs.mu_ref * (T_field[i] / visc_model.coeffs.T_ref)^(3/2) * (visc_model.coeffs.T_ref + visc_model.coeffs.S) / (T_field[i] + visc_model.coeffs.S) / rho_field[i]
    end
end

function update_viscosity_face!(fluid, visc_model::SutherlandViscosity, config)
    interpolate!(fluid.nuf, fluid.nu)
end
