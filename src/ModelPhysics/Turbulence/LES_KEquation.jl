export KEquation

# Model type definition
"""
    KEquation <: AbstractTurbulenceModel

KEquation LES model containing all Smagorinksy field parameters.

### Fields
- `nut` -- Eddy viscosity ScalarField.
- `nutf` -- Eddy viscosity FaceScalarField.
- `coeffs` -- Model coefficients.

"""
struct KEquation{S,SF,C} <: AbstractLESModel
    nut::S
    nutf::SF
    k::S
    kf::SF
    coeffs::C #I know there is only one coefficient for LES but this makes the DES implementation easier
end
Adapt.@adapt_structure KEquation

struct KEquationModel{T,D,S1,S2,E1,W,WS,L}
    turbulence::T
    Δ::D
    magS::S1
    k_eqn::E1
    work::W # coefficients and sources of the k equation
    state::S2
    wall_scratch::WS
    levels::L   # lagged copy and old level of k under Crank-Nicolson (`nothing` otherwise)
end
Adapt.@adapt_structure KEquationModel

# Model API constructor (pass user input as keyword arguments and process as needed)
LES{KEquation}(; ck=0.094, ce=1.048) = begin 
    coeffs = (ck=ck, ce=ce)
    ARG = typeof(coeffs)
    LES{KEquation,ARG}(coeffs)
end

# Functor as constructor (internally called by Physics API): Returns fields and user data
(les::LES{KEquation, ARG})(mesh) where ARG = begin
    nut = ScalarField(mesh)
    nutf = FaceScalarField(mesh)
    k = ScalarField(mesh)
    kf = FaceScalarField(mesh)
    coeffs = map(ScalarFloat(mesh), les.args)
    KEquation(nut, nutf, k, kf, coeffs)
end

# Model initialisation
"""
    initialise(turbulence::KEquation, model::Physics{T,F,SO,M,Tu,E,D,BI}, mdotf, peqn, config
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
- `KEquationModel(
        turbulence, 
        Δ, 
        magS, 
        ModelState((), false)
    )`  -- Turbulence model structure.

"""
function initialise(
    turbulence::KEquation, model::Physics{T,F,SO,M,Tu,E,D,BI}, mdotf, peqn, config; region
    ) where {T,F,SO,M,Tu,E,D,BI}

    (; solvers, schemes, runtime) = config
    mesh = model.domain
    (; k, nut) = turbulence
    (; rho) = model.fluid

    magS = ScalarField(mesh)
    Δ = ScalarField(mesh)
    Pk = ScalarField(mesh)
    mueffk = FaceScalarField(mesh)
    Dkf = ScalarField(mesh)
    divU = ScalarField(mesh)

    delta!(Δ, mesh, config)
    on_geometry!(region, () -> delta!(Δ, mesh, config))

    levels = scheme_levels(schemes.k.time, (k=k,), mesh)
    k_eqn = Equation(
        Time(rho, k) + Divergence(mdotf, k) - Laplacian(mueffk, k)
        + Si(Dkf, k) + Si(divU, k) == Source(Pk);
        name=:k, region, bcs=config.boundaries.k, schemes=schemes.k, solver=solvers.k, runtime,
        storage=peqn, old=old_level(levels, :k, k), bounds=NeighbourAverage())

    initial_residual = ((:k, 1.0),)
    return KEquationModel(
        turbulence, 
        Δ, 
        magS, 
        k_eqn,
        (; Pk, mueffk, Dkf, divU),
        ModelState(initial_residual, false),
        wall_scratch(mesh, config.boundaries, config),
        levels
    ), config
end

# Model solver call (implementation)
"""
    turbulence!(les::KEquationModel, model::Physics{T,F,SO,M,Tu,E,D,BI}, S, S2, prev, time, config
    ) where {T,F,SO,M,Tu<:AbstractTurbulenceModel,E,D,BI}

Run turbulence model transport equations.

### Input
- `les::KEquationModel` -- KEquation LES turbulence model.
- `model`  -- Physics model defined by user.
- `S`   -- Strain rate tensor.
- `S2`  -- Square of the strain rate magnitude.
- `prev`  -- Previous field.
- `time`   -- 
- `config` -- Configuration structure defined by user with solvers, schemes, runtime and 
              hardware structures set.

"""
function turbulence!(
    les::KEquationModel, model::Physics{T,F,SO,M,Tu,E,D,BI}, S, prev, time, config
    ) where {T,F,SO,M,Tu<:AbstractTurbulenceModel,E,D,BI}

    mesh = model.domain
    (; solvers, runtime, boundaries) = config
    (; rho, rhof, nu, nuf) = model.fluid
    (; k, kf, nut, nutf, coeffs) = les.turbulence
    (; k_eqn, state) = les
    (; U, Uf, gradU) = S
    (; Δ, magS) = les

    (; Pk, mueffk, Dkf, divU) = les.work

    grad!(gradU)
    lagged_coefficients!(les.levels, (k=k,))

    foreach_face(mueffk) do i
        mueffk[i] = rhof[i]*(nuf[i] + nutf[i])
    end

    twoThirds = ScalarFloat(mesh)(2/3)
    gradUr = gradU.result
    foreach_cell(Pk) do i
        gradUi = gradUr[i]
        Si = (gradUi + gradUi')/2
        DevSi = Si - eltype(Si)(1/3)*tr(Si)*I # Dev(S)[i]
        rhoi = rho[i]
        Pk[i] = 2*nut[i]*rhoi*(gradUi⋅DevSi)
        Dkf[i] = coeffs.ce*rhoi*sqrt(k[i])/Δ[i]
        divU[i] = twoThirds*rhoi*tr(gradUi)
    end
    
    k_res = solve!(k_eqn).initial_residual

    foreach_cell(nut) do i
        nut[i] = coeffs.ck*Δ[i]*sqrt(k[i])
    end

    interpolate!(nutf, nut)
    correct_boundaries!(nutf, nut, boundaries.nut, time, config)
    correct_eddy_viscosity!(nutf, boundaries.nut, model, config, les.wall_scratch)

    # update solver state
    state.residuals = ((:k , k_res),)
    state.converged = k_res < solvers.k.convergence
    nothing
end

function eddy_viscosity!(les::KEquationModel, model::Physics, S, time, config)
    (; k, nut, nutf, coeffs) = les.turbulence
    Δ = les.Δ
    foreach_cell(nut) do i
        nut[i] = coeffs.ck*Δ[i]*sqrt(max(k[i], zero(value_type(k))))
    end
    interpolate!(nutf, nut)
    correct_boundaries!(nutf, nut, config.boundaries.nut, time, config)
    correct_eddy_viscosity!(nutf, config.boundaries.nut, model, config, les.wall_scratch)
end

# Specialise VTK writer
function save_output(model::Physics{T,F,SO,M,Tu,E,D,BI}, outputWriter, iteration, time, config
    ) where {T,F,SO,M,Tu<:KEquation,E,D,BI}
    if typeof(model.fluid)<:AbstractCompressible
        args = (
            ("U", model.momentum.U), 
            ("p", model.momentum.p),
            ("k", model.turbulence.k),
            ("nut", model.turbulence.nut),
            ("T", model.energy.T)
        )
    else
        args = (
            ("U", model.momentum.U), 
            ("p", model.momentum.p),
            ("k", model.turbulence.k),
            ("nut", model.turbulence.nut)
        )
    end
    write_results(iteration, time, model.domain, outputWriter, config.boundaries, args...)
end