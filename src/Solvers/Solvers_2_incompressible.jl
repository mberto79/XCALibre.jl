# NEW SECTION: what SIMPLE, SIMPLEC, PISO and Coupled share

# the momentum equation, the velocity eliminated from it and the pressure equation of SIMPLE, PISO and Coupled;
# `consistent`: the coefficient of SIMPLEC
function incompressible_setup(state; ncorrectors=0, preconditioner=nothing, memory=NoFluxMemory(), consistent=false)
    (; model, config, region) = state
    (; solvers, schemes, boundaries) = config
    (; U, p, Uf, pf, mdotf) = model.flow
    mesh = model.domain

    bindings, ∇p, gradU = flow_bindings(state, (; U, p); pf)
    nueff = FaceScalarField(mesh)
    U_eqn = Equation(Time(U) + Divergence(mdotf, U) -
            viscous_stress(state, nueff, U, cell_nueff(model.material.nu, model.turbulence)) == 0;
        name=:U, region, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, preconditioner, bindings)
    pface = FaceView(p; region, bcs=boundaries.p, buffer=pf)
    m = Elimination(U_eqn; region, memory, consistent=consistent ? (pface, ∇p) : nothing)
    div_ṁ = Div(mdotf; mesh)
    p_eqn = Equation(-Laplacian(m.rf, p) == -Source(div_ṁ.result);
        name=:p, region, bcs=boundaries.p, schemes=schemes.p, solver=solvers.p,
        relaxation=FieldRelaxation(), correctors=ncorrectors, grad=∇p, preconditioner)

    flow_restart_data!(region, mdotf, ∇p, gradU)
    Uface = FaceView(U; region, bcs=boundaries.U, buffer=Uf)
    (; model, config, U, p, mdotf, nueff, m, div_ṁ, ∇p, gradU, U_eqn, p_eqn, Uface)
end

const IncompressibleFamily = Union{SIMPLEFamily,PISO,Coupled}

# what the first iteration reads
function start!(solver::Bound{<:IncompressibleFamily})
    (; model, config, mdotf, ∇p, gradU, Uface) = solver
    flux!(mdotf, Uface)
    grad!(∇p)
    grad!(gradU) # for the stress term
    prime_face_nut!(model, config.boundaries, solver.region.clock.time)
    derived!(solver)
end
derived!(solver::Bound{<:IncompressibleFamily}) = update_nueff!(solver.nueff, solver.model.material.nu, solver.model.turbulence)

predicted_flux!(solver::Bound{<:Union{SIMPLEFamily,PISO}}) = (flux!(solver.mdotf, solver.m); add_consistent!(solver.mdotf, solver.m))
