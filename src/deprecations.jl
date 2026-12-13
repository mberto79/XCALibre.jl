# Old internal call forms, forwarded to the new ones until their last caller moves (stage 1 on).
# Each is removed with its last caller; from 0.8.0 this file holds only errors naming the new call.

Calculate.interpolate!(phif::FaceScalarField, phi::ScalarField, config) = Calculate.interpolate!(phif, phi)
Calculate.interpolate!(psif::FaceVectorField, psi::VectorField, config) = Calculate.interpolate!(psif, psi)

Solvers.update_nueff!(nueff, nu, turb_model, config) = Solvers.update_nueff!(nueff, nu, turb_model)
Solvers.flux!(phif::FaceScalarField, psif::FaceVectorField, config) = Solvers.flux!(phif, psif)
Solvers.flux!(phif::FS, psif::FaceVectorField, rhof::FS, config) where FS<:FaceScalarField =
    Solvers.flux!(phif, psif, rhof)
Solvers.inverse_diagonal!(rD::ScalarField, eqn, config; halo=true) =
    halo ? Solvers.inverse_diagonal!(rD, eqn) : Solvers._inverse_diagonal_owned!(rD, eqn)
Solvers.correct_velocity!(U, Hv, ∇p, rD, config) = Solvers.correct_velocity!(U, Hv, ∇p, rD)
Solvers.remove_pressure_source!(U_eqn, ∇p, config) = Solvers.remove_pressure_source!(U_eqn, ∇p)
Solvers.H!(Hv, U::VectorField, U_eqn, config; halo=true) =
    halo ? Solvers.H!(Hv, U_eqn) : Solvers._H_owned!(Hv, U_eqn)

export xcal_foreach
xcal_foreach(func, arr, config) = Simulate.with_launch(() -> foreach_cell(func, arr), config.hardware)

# user-script gradient, limiter and divergence forms of 0.7.2, kept until 0.8.0
Calculate.Grad{S}(phi::Union{ScalarField,VectorField}) where S<:GradientScheme =
    Calculate.Grad(phi; mesh=phi.mesh, scheme=S(), bcs=nothing)
Calculate.Grad{S}(phif::FaceScalarField) where S<:GradientScheme =
    Calculate.Grad(phif; mesh=phif.mesh, scheme=S(), bcs=nothing, buffer=phif)
Calculate.grad!(∇::Calculate.Grad, phif, phi, BCs, time, config) = Calculate._grad!(∇, phif, phi, BCs, time, config)
Calculate.grad!(∇::Calculate.Grad, phif, phi, time, config) = Calculate._grad!(∇, phif, phi, time, config)
Calculate.grad!(∇::Calculate.Grad{Gauss}, phif, config) =
    (Calculate.green_gauss!(∇, phif, config); Calculate.exchange!(∇.result))
export limit_gradient!
limit_gradient!(lim::GradientLimiter, ∇F, F, config) = limit!(lim, ∇F, F, limiter_work(lim, ∇F.mesh))
limit_gradient!(::Nothing, ∇F, F, config) = nothing
Calculate.div!(phi::ScalarField, psif::Union{FaceScalarField,FaceVectorField}) = Calculate._div!(phi, psif)
Calculate.div!(phi::ScalarField, psif::Union{FaceScalarField,FaceVectorField}, config) = Calculate._div!(phi, psif)
