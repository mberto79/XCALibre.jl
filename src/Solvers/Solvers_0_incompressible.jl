# NEW SECTION: what SIMPLE, SIMPLEC, PISO and Coupled share

# the momentum equation, the velocity eliminated from it and the pressure equation of SIMPLE, PISO and Coupled;
# `consistent`: the coefficient of SIMPLEC
function incompressible_setup(state; ncorrectors=0, preconditioner=nothing, memory=NoFluxMemory(), consistent=false)
    (; model, config, region) = state
    (; boundaries) = config
    (; U, p, Uf, pf, phif) = model.flow
    mesh = model.domain

    pface = FaceView(p; region, bcs=boundaries.p, buffer=pf)
    (∇p, buoyancy), gradU = driving_gradient(state, pface), velocity_gradient(region, model.flow)
    nueff = FaceScalarField(mesh)
    stress = viscous_stress(state, nueff, U, cell_nueff(model.material.nu, model.turbulence))
    U_eqn = Equation(Time(U) + Divergence(phif, U) - stress == 0; region, preconditioner)
    m = Elimination(U_eqn; region, memory, consistent=consistent ? (pface, driving_flux(pface, buoyancy), ∇p) : nothing)
    div_flux = Div(phif; mesh)
    p_eqn = Equation(weighted(-Laplacian(m.rf, p), buoyancy, m.rf, p) == -Source(div_flux.result);
        region, relaxation=FieldRelaxation(), correctors=ncorrectors, grad=∇p, preconditioner)

    flow_restart_data!(region, phif, ∇p, gradU)
    Uface = FaceView(U; region, bcs=boundaries.U, buffer=Uf)
    (; model, config, U, p, flux=phif, nueff, m, div_flux, ∇p, buoyancy, gradU, U_eqn, p_eqn, Uface)
end

const IncompressibleFamily = Union{SIMPLEFamily,PISO,Coupled}

# what the first iteration reads
function start!(solver::Bound{<:IncompressibleFamily})
    (; flux, ∇p, gradU, Uface) = solver
    flux!(flux, Uface)
    grad!(∇p)
    grad!(gradU) # for the stress term
    derived!(solver)
end
derived!(solver::Bound{<:IncompressibleFamily}) = update_nueff!(solver.nueff, solver.model.material.nu, solver.model.turbulence)

predicted_flux!(solver::Bound{<:Union{SIMPLEFamily,PISO}}) = (flux!(solver.flux, solver.m); add_consistent!(solver.flux, solver.m))
