export Coupled

"""
    Coupled(; pref=nothing, rtol=0.3, itmax=50, memory=15, flux_memory=nothing)

Coupled pressure–velocity solution of incompressible flow, steady or transient: each pass linearises the convection and solves
momentum and continuity together for `U` and `p`, with the Rhie–Chow face flux implicit in both, by a flexible Krylov method to
a reduction `rtol` of the residual, in at most `itmax` iterations. Its preconditioner is a momentum solve and two pressure
solves with the settings `solvers.U` and `solvers.p`, each approximate (`rtol` of 0.1 to 0.3).

A steady run needs far fewer passes than `SIMPLEC` and gains with the size of the mesh: give `U` a relaxation close to one
(`relax=0.99`) and an `AMG()` preconditioner for both solves. The pressure takes no relaxation (`relax=1`). A transient run
solves each step as tightly as `rtol` asks, without a splitting error: give `rtol=1e-3` or less with one pass per step.

`pref`: pressure in cell 1 for cases with no fixed-pressure boundary; `memory`: iterations between restarts, each keeping two
vectors of `U` and `p`. `flux_memory`, in a transient
run: how much of its old flux a face keeps, a [`FluxMemory`](@ref) (default: none for an LES model, full otherwise). The solution
is that of `SIMPLE` and `PISO`.
"""
@kwdef struct Coupled{P,Y<:Union{Nothing,FluxMemory}} <: AbstractAlgorithm
    pref::P = nothing
    rtol::Float64 = 0.3
    itmax::Int = 50
    memory::Int = 15
    flux_memory::Y = nothing
end

built_on(::Type{<:Coupled}) = :flow
accepts(::Type{<:Coupled}, fluid) = fluid isa Incompressible
supports(::Type{<:Coupled}, ::PredictedScheme) = true
restart_flux(solver::Bound{<:Coupled}) = solver.flux

function setup(algorithm::Coupled, state)
    (; model, config, region) = state
    refuse_derivatives(model.domain, "Coupled()")
    isone(config.solvers.p.relax) || throw(ArgumentError(
        "Coupled() solves the pressure together with the velocity: give `solvers.p` a `relax` of 1, not $(config.solvers.p.relax)"))
    base = incompressible_setup(state; preconditioner=Own(), memory=face_memory(algorithm, model))
    (; p, U_eqn, p_eqn) = base
    mesh = model.domain
    # U⁰, p⁰: the solution at the start of the pass, while U and p hold the Krylov directions; ṁ their face flux, as the
    # conditions read the flow direction from the flux of the region
    U⁰, p⁰, ṁ = VectorField(mesh), ScalarField(mesh), FaceScalarField(mesh)
    AU, div_ṁ = VectorField(mesh), Div(ṁ; mesh, base.div_flux.result)
    # what the values of the conditions add to ∇p, ∇⋅W and K(U, p)
    ∇p⁰, div⁰ = VectorField(mesh), ScalarField(mesh)
    krylov = FlexibleGCR(p.values, n_owned_cells(mesh)*(length(U_eqn.stats) + 1), algorithm.memory)
    K⁰, weight = similar(krylov.x), similar(krylov.x)
    (; base..., U⁰, p⁰, ṁ, AU, div_ṁ, ∇p⁰, div⁰, K⁰, weight, krylov, V=mesh.cell_volume,
        A=AssembledSystem(U_eqn), L=AssembledSystem(p_eqn))
end

function iterate!(solver::Bound{<:Coupled})
    (; model, config, U, p, ∇p, m, U_eqn, p_eqn, U⁰, p⁰, ṁ, flux, krylov) = solver
    (; pref, rtol, itmax) = solver.params
    mesh = model.domain
    t0 = device_time(U)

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
    momentum_flux!(solver)
    add_old_flux!(ṁ, m)
    add_flux!(ṁ, p_eqn; fixed=config.boundaries.U)
    @. flux = ṁ
    anchor!(mesh, p, pref)
    corrected_gradients!(solver)
    seconds = device_time(U) - t0
    foreach((e, r) -> keep_stats!(e, r, iterations, reduction, reduction ≤ rtol, seconds), (U_eqn, p_eqn), residuals)
end

# NEW SECTION: the coupled operator, K(U, p) = (A U + V ∇p, V ∇⋅ṁ), ṁ = (U + r ∇p)_f⋅S_f - r_f ∇ₙp A_f

# the face flux of H/a_P = U + r ∇p
function momentum_flux!(solver)
    (; U, ∇p, m, ṁ) = solver
    @. m.H = U + m.r*∇p
    flux!(ṁ, m.Hf)
end

# assembles both equations at the current fields and leaves their residual b - K(U, p) in the Krylov solver, each row over the
# root of its diagonal: ‖r‖² is a power for momentum and continuity alike. Returns the residuals `solve!` reports
function assemble_residual!(solver)
    (; config, U, ∇p, m, U_eqn, p_eqn, A, L, AU, V, ṁ, div_ṁ, weight, krylov) = solver
    weigh!(solver.buoyancy, solver)
    grad!(∇p) # its conditions may be of another time than the last solve's
    momentum = assemble!(A, -∇p)
    eliminate!(m)
    momentum_flux!(solver)
    add_old_flux!(ṁ, m)
    div!(div_ṁ)
    continuity = assemble!(L; reference=solver.params.pref)
    add_flux!(ṁ, p_eqn; fixed=config.boundaries.U)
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
    (; config, p_eqn, A, AU, U, V, ∇p, ṁ, div_ṁ) = solver
    momentum_flux!(solver)
    add_flux!(ṁ, p_eqn; fixed=config.boundaries.U)
    div!(div_ṁ)
    div_ṁ.result .*= V
    product!(AU, A, U)
    @. AU = AU + V*∇p
    weighted!(q, solver, AU, div_ṁ.result)
end

# at U = 0 and p = 0: what the values of the conditions add
function boundary_part!(solver)
    (; U, p, ∇p, ∇p⁰, m, ṁ, div_ṁ, div⁰, K⁰) = solver
    foreach(a -> fill!(a, 0), arrays((U, p, m.H)))
    flux!(ṁ, m.Hf)
    div!(div_ṁ)
    @. div⁰ = div_ṁ.result
    grad!(∇p)
    @. ∇p⁰ = ∇p
    apply_operator!(K⁰, solver)
end

# NEW SECTION: its preconditioner

# z ≈ size K⁻¹r and q = K z, U and p holding z: a momentum solve, then the pressure from S = K₂₂ - D A⁻¹V G. M = 1/a_P and the
# Laplacian L of the pressure equation give S⁻¹ ≈ L⁻¹(K₂₂ - D M A M V G)L⁻¹, whose iterations do not grow with the mesh
function precondition!(z, q, r, size, solver)
    (; model, U, p, U_eqn, p_eqn, A, AU, m, V, weight, K⁰) = solver
    s, W = rhs(p_eqn), m.H
    @. z = size*r/weight
    foreach(copyto!, pair(solver, rhs(U_eqn), s), columns(z, solver))
    solve!(A)
    @. W = U
    s .-= volume_divergence!(solver)
    pressure_correction!(solver)
    product!(AU, A, W)
    @. W = W - m.r/V*AU
    exchange!(model.domain, W)
    s .+= volume_divergence!(solver)
    pressure_correction!(solver)
    @. U = U - W
    foreach(copyto!, columns(z, solver), pair(solver, U, p))
    apply_operator!(q, solver)
    @. q -= K⁰
end

# L p = s and W = r ∇p
function pressure_correction!(solver)
    (; L, ∇p, ∇p⁰, m) = solver
    solve!(L)
    grad!(∇p)
    @. m.H = m.r*(∇p - ∇p⁰)
end

# V ∇⋅W, less what the values of the conditions add
function volume_divergence!(solver)
    (; m, V, ṁ, div_ṁ, div⁰) = solver
    flux!(ṁ, m.Hf)
    div!(div_ṁ)
    div_ṁ.result .= V .* (div_ṁ.result .- div⁰)
    div_ṁ.result.values
end

# NEW SECTION: the unknowns as one vector

# the owned values of the solved components of a velocity and a pressure, and the parts of a Krylov vector that hold them
function pair(solver, U, p)
    components = arrays(U)[eachindex(solver.U_eqn.stats)]
    map(a -> owned(solver.model.domain, a), (components..., arrays(p)...))
end
columns(v, solver) = eachcol(reshape(v, :, length(solver.U_eqn.stats) + 1))
weighted!(q, solver, U, p) =
    foreach((q, w, a) -> (@. q = w*a), columns(q, solver), columns(solver.weight, solver), pair(solver, U, p))
