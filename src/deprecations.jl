# Old internal call forms, forwarded to the new ones until their last caller moves (stage 1 on).
# Each is removed with its last caller; from 0.8.0 this file holds only errors naming the new call.

Calculate.interpolate!(phif::FaceScalarField, phi::ScalarField, config) = Calculate.interpolate!(phif, phi)
Calculate.interpolate!(psif::FaceVectorField, psi::VectorField, config) = Calculate.interpolate!(psif, psi)
Calculate.div!(phi::ScalarField, psif::FaceVectorField, config) = Calculate.div!(phi, psif)
Calculate.div!(phi::ScalarField, psif::FaceScalarField, config) = Calculate.div!(phi, psif)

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
