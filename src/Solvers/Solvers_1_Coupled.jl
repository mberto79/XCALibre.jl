export Coupled

"""
    Coupled(; pref=nothing, rtol=0.3, itmax=50, memory=15)

Coupled pressure–velocity solution of incompressible flow, steady or transient: each pass linearises the convection and solves
momentum and continuity together for `U` and `p`, with the Rhie–Chow face flux implicit in both, by a flexible Krylov method to
a reduction `rtol` of the residual, in at most `itmax` iterations. Its preconditioner is a momentum solve and two pressure
solves with the settings `solvers.U` and `solvers.p`, each approximate (`rtol` of 0.1 to 0.3).

A steady run needs far fewer passes than `SIMPLEC` and gains with the size of the mesh: give `U` a relaxation close to one
(`relax=0.99`) and an `AMG()` preconditioner for both solves. The pressure takes no relaxation (`relax=1`). A transient run
solves each step as tightly as `rtol` asks, without a splitting error: give `rtol=1e-3` or less with one pass per step.

`pref`: pressure in cell 1 for cases with no fixed-pressure boundary; `memory`: iterations between restarts, each keeping two
vectors of `U` and `p`. The solution is that of `SIMPLE` and `PISO`.
"""
@kwdef struct Coupled{P} <: AbstractAlgorithm
    pref::P = nothing
    rtol::Float64 = 0.3
    itmax::Int = 50
    memory::Int = 15
end

built_on(::Type{<:Coupled}) = :flow
accepts(::Type{<:Coupled}, fluid) = fluid isa Incompressible
slots(::Type{<:Coupled}) = (BeforeFlow(), AfterFlow())
supports(::Type{<:Coupled}, ::PredictedScheme) = true
restart_flux(solver::Bound{<:Coupled}) = solver.mdotf

function setup(algorithm::Coupled, state)
    (; model, config, region) = state
    isone(config.solvers.p.relax) || throw(ArgumentError(
        "Coupled() solves the pressure together with the velocity: give `solvers.p` a `relax` of 1, not $(config.solvers.p.relax)"))
    base = incompressible_setup(state; preconditioner=Own())
    (; U, p, divHv, gradU, U_eqn, p_eqn) = base
    (; boundaries) = base.config
    mesh = model.domain
    S = StrainRate(gradU, transpose(gradU), U)
    Uface = FaceView(U; region, bcs=boundaries.U, buffer=model.flow.Uf)
    # U⁰, p⁰: the solution at the start of the pass, while U and p hold the Krylov directions; ṁ their face flux, as the
    # conditions read the flow direction from mdotf
    U⁰, p⁰, ṁ = VectorField(mesh), ScalarField(mesh), FaceScalarField(mesh)
    W, AU, rD = VectorField(mesh), VectorField(mesh), ScalarField(mesh)
    Wface = FaceView(W; region, bcs=boundaries.U, buffer=face_work(region, W))
    div_ṁ = Div(ṁ; mesh, result=divHv)
    # what the values of the conditions add to ∇p, ∇⋅W and K(U, p)
    ∇p⁰, div⁰ = VectorField(mesh), ScalarField(mesh)
    krylov = FlexibleGCR(p.values, n_owned_cells(mesh)*(length(U_eqn.stats) + 1), algorithm.memory)
    K⁰, weight = similar(krylov.x), similar(krylov.x)
    (; base..., S, Uface, U⁰, p⁰, ṁ, W, AU, rD, Wface, div_ṁ, ∇p⁰, div⁰, K⁰, weight, krylov, V=mesh.cell_volume,
        A=AssembledSystem(U_eqn), L=AssembledSystem(p_eqn))
end

constraints(solver::Bound{<:Coupled}) = (solver.p,)
predicted(solver::Bound{<:Coupled}) = (solver.mdotf => (-Inf, Inf), solver.nueff => (0, Inf), solver.gradU.result => nothing)

start!(solver::Bound{<:Coupled}) = incompressible_start!(solver, solver.Uface)

function iterate!(solver::Bound{<:Coupled})
    (; model, U, p, ∇p, gradU, U_eqn, p_eqn, U⁰, p⁰, ṁ, mdotf, krylov) = solver
    (; pref, rtol, itmax) = solver.params
    mesh = model.domain
    t0 = device_time(U)

    update_models!(solver, BeforeFlow())
    residuals = assemble_residual!(solver)
    @. U⁰ = U
    @. p⁰ = p
    boundary_part!(solver)
    size = power_scale(solver)
    iterations, reduction = flexible_solve!((z, q, r, ρ) -> precondition!(z, q, r, size/ρ, solver), krylov, mesh; rtol, itmax)
    foreach(copyto!, pair(solver, U, p), columns(krylov.x, solver))
    exchange!(mesh, (U, p))
    @. U = U⁰ + U
    @. p = p⁰ + p
    grad!(∇p)
    predicted_flux!(solver)
    correct_mass_flux!(ṁ, p_eqn, solver.config.boundaries.U)
    @. mdotf = ṁ
    anchor!(mesh, p, pref)
    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf
    seconds = device_time(U) - t0
    foreach((e, r) -> keep_stats!(e, r, iterations, reduction, reduction ≤ rtol, seconds), (U_eqn, p_eqn), residuals)

    if last_pass(solver)
        update_models!(solver, AfterFlow())
        update_nueff!(solver.nueff, model.material.nu, model.turbulence)
    end
end

# NEW SECTION: the coupled operator, K(U, p) = (A U + V ∇p, V ∇⋅ṁ), ṁ = (U + rD ∇p)_f⋅S_f - rDf ∇ₙp A_f

# the face flux of W = U + rD ∇p, the H/a_P of the segregated algorithms
function predicted_flux!(solver::Bound{<:Coupled})
    (; U, ∇p, U_eqn, rD, rDf, W, Wface, ṁ) = solver
    @. W = U + rD*∇p
    flux!(ṁ, Wface)
    ddt_correction!(ṁ, rD, rDf, U_eqn)
end

# assembles both equations at the current fields and leaves their residual b - K(U, p) in the Krylov solver, each row over the
# root of its diagonal: ‖r‖² is a power for momentum and continuity alike. Returns the residuals `solve!` reports
function assemble_residual!(solver)
    (; config, U, ∇p, U_eqn, p_eqn, A, L, AU, V, rD, rDf, ṁ, div_ṁ, weight, krylov) = solver
    grad!(∇p) # its conditions may be of another time than the last solve's
    momentum = assemble!(A, -∇p)
    face_coefficient!(rDf, rD, U_eqn, config.boundaries.U)
    predicted_flux!(solver)
    div!(div_ṁ)
    continuity = assemble!(L; reference=solver.params.pref)
    correct_mass_flux!(ṁ, p_eqn, config.boundaries.U)
    div!(div_ṁ)
    product!(AU, A, U)
    AU .= rhs(U_eqn) .- AU
    div_ṁ.result .*= -1 .* V
    foreach((w, d) -> (@. w = inv(sqrt(abs(d)))), columns(weight, solver), pair(solver, A.diagonal, L.diagonal))
    weighted!(krylov.r, solver, AU, div_ṁ.result)
    momentum, continuity
end

# √Σ a_P: the norm of a weighted residual that asks for velocities of order one, the size of the directions given to the solves
power_scale(solver) = sqrt(global_sum(sum(a -> sum(abs, a), Base.front(pair(solver, solver.A.diagonal, solver.L.diagonal))),
    solver.model.domain))

# q = K(U, p) at the values U, p and ∇p hold, without the old face fluxes of a transient run
function apply_operator!(q, solver)
    (; config, p_eqn, A, AU, U, V, ∇p, rD, W, Wface, ṁ, div_ṁ) = solver
    @. W = U + rD*∇p
    flux!(ṁ, Wface)
    correct_mass_flux!(ṁ, p_eqn, config.boundaries.U)
    div!(div_ṁ)
    div_ṁ.result .*= V
    product!(AU, A, U)
    @. AU = AU + V*∇p
    weighted!(q, solver, AU, div_ṁ.result)
end

# at U = 0 and p = 0: what the values of the conditions add
function boundary_part!(solver)
    (; U, p, ∇p, ∇p⁰, W, Wface, ṁ, div_ṁ, div⁰, K⁰) = solver
    foreach(a -> fill!(a, 0), arrays((U, p, W)))
    flux!(ṁ, Wface)
    div!(div_ṁ)
    @. div⁰ = div_ṁ.result
    grad!(∇p)
    @. ∇p⁰ = ∇p
    apply_operator!(K⁰, solver)
end

# NEW SECTION: its preconditioner

# z ≈ size K⁻¹r and q = K z, U and p holding z: the momentum solve for U, then the pressure from the Schur complement
# S = K₂₂ - D A⁻¹V G, K₂₂ the Rhie-Chow part. With M = 1/a_P and L the Laplacian of the pressure equation, the commutator of A
# with M gives S⁻¹ ≈ L⁻¹(K₂₂ - D M A M V G)L⁻¹, whose iterations do not grow with the mesh as those of S ≈ L (SIMPLE) do
function precondition!(z, q, r, size, solver)
    (; model, U, p, U_eqn, p_eqn, A, AU, W, V, rD, weight, K⁰) = solver
    s = rhs(p_eqn)
    @. z = size*r/weight
    foreach(copyto!, pair(solver, rhs(U_eqn), s), columns(z, solver))
    solve!(A)
    @. W = U
    s .-= volume_divergence!(solver)
    solve_pressure!(solver)
    product!(AU, A, W)
    @. W = W - rD/V*AU
    exchange!(model.domain, W)
    s .+= volume_divergence!(solver)
    solve_pressure!(solver)
    @. U = U - W
    foreach(copyto!, columns(z, solver), pair(solver, U, p))
    apply_operator!(q, solver)
    @. q -= K⁰
end

# L p = s and W = rD ∇p
function solve_pressure!(solver)
    (; L, ∇p, ∇p⁰, rD, W) = solver
    solve!(L)
    grad!(∇p)
    @. W = rD*(∇p - ∇p⁰)
end

# V ∇⋅W, less what the values of the conditions add
function volume_divergence!(solver)
    (; Wface, V, ṁ, div_ṁ, div⁰) = solver
    flux!(ṁ, Wface)
    div!(div_ṁ)
    div_ṁ.result .= V .* (div_ṁ.result .- div⁰)
    div_ṁ.result.values
end

# NEW SECTION: the unknowns as one vector

# the owned values of the solved components of a velocity and a pressure, and the parts of a Krylov vector that hold them
function pair(solver, U, p)
    d = length(solver.U_eqn.stats)
    n = length(solver.weight) ÷ (d + 1)
    map(a -> view(a, 1:n), (arrays(U)[1:d]..., arrays(p)...))
end
columns(v, solver) = eachcol(reshape(v, :, length(solver.U_eqn.stats) + 1))
weighted!(q, solver, U, p) =
    foreach((q, w, a) -> (@. q = w*a), columns(q, solver), columns(solver.weight, solver), pair(solver, U, p))
