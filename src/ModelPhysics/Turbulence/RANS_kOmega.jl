export KOmega

# Reference:
# Wilcox, D. C., Turbulence Modeling for CFD, 2nd edition, DCW Industries, Inc., La Canada CA, 1998

# Model type definition
"""
    KOmega <: AbstractTurbulenceModel

kOmega model containing all kOmega field parameters.

### Fields
- `k` -- Turbulent kinetic energy ScalarField.
- `omega` -- Specific dissipation rate ScalarField.
- `nut` -- Eddy viscosity ScalarField.
- `nutf` -- Eddy viscosity FaceScalarField.
- `coeffs` -- Model coefficients.

"""
struct KOmega{S1,S2,S3,F3,C} <: AbstractRANSModel
    k::S1
    omega::S2
    nut::S3
    nutf::F3
    coeffs::C
end
Adapt.@adapt_structure KOmega

struct KOmegaModel{T,E1,E2,W,S1,WS,L}
    turbulence::T
    k_eqn::E1
    ω_eqn::E2
    work::W # coefficients and sources of the two equations
    state::S1
    wall_scratch::WS
    levels::L # lagged copies and old levels under Crank-Nicolson (`nothing` otherwise)
end
Adapt.@adapt_structure KOmegaModel

# Model API constructor (pass user input as keyword arguments and process as needed)
RANS{KOmega}(; β⁺=0.09, α1=0.52, β1=0.072, σk=0.5, σω=0.5) = begin 
    coeffs = (β⁺=β⁺, α1=α1, β1=β1, σk=σk, σω=σω)
    ARG = typeof(coeffs)
    RANS{KOmega,ARG}(coeffs)
end

# Functor as constructor (internally called by Physics API): Returns fields and user data
(rans::RANS{KOmega, ARG})(mesh) where ARG = begin
    k = ScalarField(mesh)
    omega = ScalarField(mesh)
    nut = ScalarField(mesh)
    nutf = FaceScalarField(mesh)
    scalar = ScalarFloat(mesh)
    coeffs = (
        β⁺=scalar(rans.args.β⁺),
        α1=scalar(rans.args.α1),
        β1=scalar(rans.args.β1),
        σk=scalar(rans.args.σk),
        σω=scalar(rans.args.σω),
    )
    KOmega(k, omega, nut, nutf, coeffs)
end

# Model initialisation
"""
    initialise(turbulence::KOmega, model::Physics{T,F,SO,M,Tu,E,D,BI}, mdotf, peqn, config
    ) where {T,F,SO,M,Tu,E,D,BI}

Initialisation of turbulent transport equations.

### Input
- `turbulence` -- turbulence model.
- `model`  -- Physics model defined by user.
- `mdtof`  -- Face mass flow.
- `peqn`   -- Pressure equation.
- `config` -- Configuration structure defined by user with solvers, schemes, runtime and 
          hardware structures set.

### Output
- `KOmegaModel(
        turbulence,
        k_eqn, 
        ω_eqn,
        state
        )`  -- Turbulence model structure.

"""
function initialise(
    turbulence::KOmega, model::Physics{T,F,SO,M,Tu,E,D,BI}, mdotf, peqn, config; region
    ) where {T,F,SO,M,Tu,E,D,BI}

    (; k, omega, nut) = turbulence
    (; rho) = model.fluid
    (; solvers, schemes, runtime, boundaries) = config
    mesh = model.domain

    mueffk = FaceScalarField(mesh)
    mueffω = FaceScalarField(mesh)
    Dkf = ScalarField(mesh)
    Dωf = ScalarField(mesh)
    Pk = ScalarField(mesh)
    Pω = ScalarField(mesh)
    levels = scheme_levels(schemes.k.time, (k=k, omega=omega), mesh)
    wall = wall_scratch(mesh, boundaries, config)

    # k and ω share the pressure matrix storage and k's preconditioner
    k_eqn = Equation(
        Time(rho, k) + Divergence(mdotf, k) - Laplacian(mueffk, k) + Si(Dkf, k) == Production(Pk);
        name=:k, region, bcs=boundaries.k, schemes=schemes.k, solver=solvers.k, runtime,
        storage=peqn, old=old_level(levels, :k, k), bounds=NeighbourAverage())
    ω_eqn = Equation(
        Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(mueffω, omega) + Si(Dωf, omega) == Source(Pω);
        name=:omega, region, bcs=boundaries.omega, schemes=schemes.omega, solver=solvers.omega, runtime,
        storage=peqn, preconditioner=k_eqn, old=old_level(levels, :omega, omega), bounds=NeighbourAverage(),
        constraint=eqn -> constrain_equation!(eqn, boundaries.omega, model, config, wall))

    initial_residual = ((:k, 1.0),(:omega, 1.0))
    work = (; mueffk, mueffω, Dkf, Dωf, Pk, Pω)
    return KOmegaModel(turbulence, k_eqn, ω_eqn, work, ModelState(initial_residual, false), wall, levels), config
end

# Model solver call (implementation)
"""
    turbulence!(rans::KOmegaModel, model::Physics{T,F,SO,M,Tu,E,D,BI}, S, prev, time, config
    ) where {T,F,SO,M,Tu<:AbstractTurbulenceModel,E,D,BI}

Run turbulence model transport equations.

### Input
- `rans::KOmegaModel` -- KOmega turbulence model.
- `model`  -- Physics model defined by user.
- `S`   -- Strain rate tensor.
- `prev`  -- Previous field.
- `time`   -- 
- `config` -- Configuration structure defined by user with solvers, schemes, runtime and 
              hardware structures set.

"""
function turbulence!(
    rans::KOmegaModel, model::Physics{T,F,SO,M,Tu,E,D,BI}, S, prev, time, config
    ) where {T,F,SO,M,Tu<:AbstractTurbulenceModel,E,D,BI}

    (; rho, rhof, nu, nuf) = model.fluid
    (;k, omega, nut, nutf, coeffs) = rans.turbulence
    (; U, Uf, gradU) = S
    (;k_eqn, ω_eqn, state, wall_scratch) = rans
    (; mueffk, mueffω, Dkf, Dωf, Pk, Pω) = rans.work
    (; solvers, runtime, boundaries) = config

    grad!(gradU)
    lagged_coefficients!(rans.levels, (k=k, omega=omega))
    # One pass over the cells and one over the faces: the strain-rate magnitude feeds both
    # productions, so writing it to Pk and reading it back twice was three passes for one.
    gradUr = gradU.result
    foreach_cell(Pk) do i
        @inbounds begin
            gradi = gradUr[i]
            Sij = (gradi + gradi')/2
            GbyNu = 2*sum(Sij .* Sij)
            rhoi = rho[i]
            omegai = omega[i]
            Pω[i] = rhoi*coeffs.α1*GbyNu
            Pk[i] = rhoi*nut[i]*GbyNu
            Dωf[i] = rhoi*coeffs.β1*omegai
            Dkf[i] = rhoi*coeffs.β⁺*omegai
        end
    end
    correct_production!(Pk, boundaries.k, model, S.gradU, config, wall_scratch) # Must be after previous line
    foreach_face(mueffk) do i
        @inbounds begin
            rhofi = rhof[i]
            nufi = nuf[i]
            nutfi = nutf[i]
            mueffω[i] = rhofi*(nufi + coeffs.σω*nutfi)
            mueffk[i] = rhofi*(nufi + coeffs.σk*nutfi)
        end
    end

    ω_res = solve!(ω_eqn).initial_residual
    k_res = solve!(k_eqn).initial_residual

    foreach_cell(nut) do i
        nut[i] = k[i]/omega[i]
    end

    interpolate!(nutf, nut)
    correct_boundaries!(nutf, nut, boundaries.nut, time, config)
    correct_eddy_viscosity!(nutf, boundaries.nut, model, config, wall_scratch)

    state.residuals = ((:k , k_res),(:omega, ω_res))
    state.converged = k_res < solvers.k.convergence && ω_res < solvers.omega.convergence
    return nothing
end

function eddy_viscosity!(rans::KOmegaModel, model::Physics, S, time, config)
    (; k, omega, nut, nutf) = rans.turbulence
    foreach_cell(nut) do i
        nut[i] = k[i]/omega[i]
    end
    interpolate!(nutf, nut)
    correct_boundaries!(nutf, nut, config.boundaries.nut, time, config)
    correct_eddy_viscosity!(nutf, config.boundaries.nut, model, config, rans.wall_scratch)
end

# Specialise VTK writer
function save_output(model::Physics{T,F,SO,M,Tu,E,D,BI}, outputWriter, iteration, time, config
    ) where {T,F,SO,M,Tu<:KOmega,E,D,BI}
    if typeof(model.fluid)<:AbstractCompressible
        args = (
            ("U", model.momentum.U), 
            ("p", model.momentum.p),
            ("rho", model.fluid.rho),
            ("T", model.energy.T),
            ("k", model.turbulence.k),
            ("omega", model.turbulence.omega),
            ("nut", model.turbulence.nut)
        )
    else
        args = (
            ("U", model.momentum.U), 
            ("p", model.momentum.p),
            ("k", model.turbulence.k),
            ("omega", model.turbulence.omega),
            ("nut", model.turbulence.nut)
        )
    end
    write_results(iteration, time, model.domain, outputWriter, config.boundaries, args...)
end
