# NEW SECTION: momentum and continuity solved together

"""
    solve_with_pressure!(momentum, p, ϕ; force=false, reference=nothing, memory=FullFluxMemory(), rtol=0.3, itmax=50, restart=15)

Solves the momentum equation `momentum`, driven by `-∇p` and the force `force` along the normals ([`driving_force`](@ref)), together with continuity, `∇⋅ϕ = 0`, for the velocity,
the pressure `p` and the volume flux `ϕ` of the velocity, whose Rhie–Chow part is implicit in both. A flexible Krylov method, to a reduction `rtol` of the residual in at most
`itmax` iterations, `restart` between restarts, preconditioned by a momentum solve and two pressure solves with the settings of the two unknowns. `reference`: the pressure of cell 1
where no boundary fixes it; `memory`: how much of its old flux a face keeps ([`FluxMemory`](@ref)).
"""
function solve_with_pressure! end
function apply(self, ::typeof(solve_with_pressure!), d::Model, p, ϕ; force=false, reference=nothing, memory=FullFluxMemory(), rtol=0.3, itmax=50, restart=15)
    r = self.region
    U_eqn = posed(self, d; preconditioner=Own()).equation
    s = _cached(() -> SaddlePoint(r, U_eqn, p, ϕ, _done(force); memory, restart), r, :saddle_point, U_eqn.unknown, p)
    RECORDING[] && return nothing
    solve_together!(s, ϕ; reference, rtol, itmax)
end

# K(U, p) = (A U + V ∇p, V ∇⋅ṁ), ṁ = (U + r ∇p)_f⋅S_f - r_f ∂p/∂n A_f. While it is solved U and p hold the Krylov directions, `U⁰`, `p⁰` the solution
# at the start and `ṁ` their flux: the conditions read the direction of the flow from the flux of the region
struct SaddlePoint{E,P,M,G,D,A,L,F,VF,SF,K,B}
    U_eqn::E
    p_eqn::P
    m::M
    ∇p::G
    div_ṁ::D
    A::A
    L::L
    ṁ::F
    U⁰::VF
    AU::VF
    ∇p⁰::VF
    p⁰::SF
    div⁰::SF
    krylov::K
    K⁰::B
    weight::B
end
function SaddlePoint(r, U_eqn, p, ϕ, force; memory, restart)
    U, mesh = U_eqn.unknown, domain(r)
    refuse_derivatives(mesh, "Coupled()")
    relax = r.numerics.solvers[Simulate.registered_name(r, p)].relax
    isone(relax) || throw(ArgumentError("the pressure solved together with the velocity takes no relaxation: give `solvers.p` a `relax` of 1, not $relax"))
    m = elimination(r, U_eqn, ϕ; memory)
    driving = get(r.cache, (:driving, p), nothing)
    ∇p = isnothing(driving) ? gradient(r, p; limited=false) : driving.gradient
    ṁ = FaceScalarField(mesh)
    div_ṁ = ScalarField(mesh)
    pressure = -Laplacian(m.rf, p)
    force === false || (pressure += FaceFlux(Formula((r, b, A) -> r*b*A, m.rf, force, mesh.faces.area), p))
    p_eqn = Equation(pressure == -Source(div_ṁ); region=r, relaxation=nothing, grad=∇p, preconditioner=Own())
    _keep_current!(r, p_eqn, pressure == 0; explicit=true)
    krylov = FlexibleGCR(p.values, n_owned_cells(mesh)*(length(U_eqn.stats) + 1), restart)
    SaddlePoint(U_eqn, p_eqn, m, ∇p, div_ṁ, AssembledSystem(U_eqn), AssembledSystem(p_eqn), ṁ, zero(U), zero(U), zero(U), zero(p), zero(p),
        krylov, similar(krylov.x), similar(krylov.x))
end
_velocity(s) = s.U_eqn.unknown
_mesh(s) = Equations.mesh(s.U_eqn)
_pressure(s) = s.p_eqn.unknown

function solve_together!(s::SaddlePoint, ϕ; reference, rtol, itmax)
    (; U_eqn, p_eqn, m, ṁ, U⁰, p⁰, krylov) = s
    U, p, Ω = _velocity(s), _pressure(s), _mesh(s)
    t0 = device_time(U)
    U⁰ .= U
    p⁰ .= p
    residuals = assemble_residual!(s, reference)
    seen = track(U).writes # a condition of p that reads U has that of the start
    boundary_part!(s, seen)
    size = power_scale(s)
    iterations, reduction = flexible_solve!((z, q, r, ρ) -> precondition!(z, q, r, size/ρ, s, seen), krylov, Ω; rtol, itmax)
    foreach(copyto!, pair(s, U, p), columns(krylov.x, s))
    exchange!(Ω, (U, p))
    U .= U⁰ .+ U
    p .= p⁰ .+ p
    pressure_gradient!(s, seen)
    momentum_flux!(s)
    add_old_flux!(ṁ, m)
    add_flux!(ṁ, p_eqn)
    ϕ .= ṁ
    anchor!(Ω, p, reference)
    foreach(wrote!, (U, p))
    seconds = device_time(U) - t0
    foreach((e, r) -> keep_stats!(e, r, iterations, reduction, reduction ≤ rtol, seconds), (U_eqn, p_eqn), residuals)
end

# ∇p of the direction p holds, whose conditions keep the velocity of the start
function pressure_gradient!(s, seen)
    t = track(_velocity(s))
    writes, t.writes = t.writes, seen
    wrote!(_pressure(s))
    _make!(maker(s.∇p.result)) # not `current!`: the check mode would make the values of the start again
    t.writes = writes
end

# the flux of H/a_P = U + r ∇p
function momentum_flux!(s)
    (; m, ∇p, ṁ) = s
    m.H .= _velocity(s) .+ m.r .* ∇p.result
    flux!(ṁ, m.Hf)
end

# assembles both equations at the current fields and leaves their residual b - K(U, p) in the Krylov solver, each row over the
# root of its diagonal: ‖r‖² is a power for momentum and continuity alike. Returns the residuals `solve!` reports
function assemble_residual!(s, reference)
    (; U_eqn, p_eqn, m, ∇p, A, L, AU, ṁ, div_ṁ, krylov) = s
    current!(maker(∇p.result))
    momentum = assemble!(A, -Source(∇p.result))
    eliminate!(m)
    momentum_flux!(s)
    add_old_flux!(ṁ, m)
    div!(div_ṁ, ṁ, _mesh(s))
    continuity = assemble!(L; reference)
    add_flux!(ṁ, p_eqn)
    div!(div_ṁ, ṁ, _mesh(s))
    product!(AU, A, _velocity(s))
    AU .= rhs(U_eqn) .- AU
    div_ṁ .*= -1 .* _volume(s)
    foreach((w, d) -> (@. w = inv(sqrt(abs(d)))), columns(s.weight, s), pair(s, A.diagonal, L.diagonal))
    weighted!(krylov.r, s, AU, div_ṁ)
    momentum, continuity
end
_volume(s) = _mesh(s).cell_volume

# √Σ a_P: the norm of a weighted residual that asks for velocities of order one, the size of the directions given to the solves
power_scale(s) = sqrt(global_sum(sum(a -> sum(abs, a), Base.front(pair(s, s.A.diagonal, s.L.diagonal))), _mesh(s)))

# q = K(U, p) at the values U, p and ∇p hold, without the old face fluxes of a transient run
function apply_operator!(q, s)
    (; p_eqn, A, AU, ∇p, ṁ, div_ṁ) = s
    momentum_flux!(s)
    add_flux!(ṁ, p_eqn)
    div!(div_ṁ, ṁ, _mesh(s))
    div_ṁ .*= _volume(s)
    product!(AU, A, _velocity(s))
    AU .+= _volume(s) .* ∇p.result
    weighted!(q, s, AU, div_ṁ)
end

# at U = 0 and p = 0: what the values of the conditions and the force beside ∇p add
function boundary_part!(s, seen)
    (; m, ∇p, ∇p⁰, ṁ, div_ṁ, div⁰) = s
    foreach(a -> fill!(a, 0), arrays((_velocity(s), _pressure(s), m.H)))
    flux!(ṁ, m.Hf)
    div!(div_ṁ, ṁ, _mesh(s))
    div⁰ .= div_ṁ
    pressure_gradient!(s, seen)
    ∇p⁰ .= ∇p.result
    apply_operator!(s.K⁰, s)
end

# NEW SECTION: its preconditioner

# z ≈ size K⁻¹r and q = K z, U and p holding z: a momentum solve, then the pressure from S = K₂₂ - D A⁻¹V G. M = 1/a_P and the
# Laplacian L of the pressure equation give S⁻¹ ≈ L⁻¹(K₂₂ - D M A M V G)L⁻¹, whose iterations do not grow with the mesh
function precondition!(z, q, r, size, s, seen)
    (; U_eqn, p_eqn, A, AU, m) = s
    U, p, W, b, V = _velocity(s), _pressure(s), m.H, rhs(p_eqn), _volume(s)
    @. z = size*r/s.weight
    foreach(copyto!, pair(s, rhs(U_eqn), b), columns(z, s))
    solve!(A)
    W .= U
    b .-= volume_divergence!(s)
    pressure_correction!(s, seen)
    product!(AU, A, W)
    @. W = W - m.r/V*AU
    exchange!(_mesh(s), W)
    b .+= volume_divergence!(s)
    pressure_correction!(s, seen)
    U .= U .- W
    foreach(copyto!, columns(z, s), pair(s, U, p))
    apply_operator!(q, s)
    q .-= s.K⁰
end

# L p = b and W = r ∇p
function pressure_correction!(s, seen)
    solve!(s.L)
    pressure_gradient!(s, seen)
    s.m.H .= s.m.r .* (s.∇p.result .- s.∇p⁰)
end

# V ∇⋅W, less what the values of the conditions add
function volume_divergence!(s)
    (; m, ṁ, div_ṁ, div⁰) = s
    flux!(ṁ, m.Hf)
    div!(div_ṁ, ṁ, _mesh(s))
    div_ṁ .= _volume(s) .* (div_ṁ .- div⁰)
    div_ṁ.values
end

# NEW SECTION: the unknowns as one vector

# the owned values of the solved components of a velocity and a pressure, and the parts of a Krylov vector that hold them
function pair(s, U, p)
    components = arrays(U)[eachindex(s.U_eqn.stats)]
    map(a -> owned(_mesh(s), a), (components..., arrays(p)...))
end
columns(v, s) = eachcol(reshape(v, :, length(s.U_eqn.stats) + 1))
weighted!(q, s, U, p) = foreach((q, w, a) -> (@. q = w*a), columns(q, s), columns(s.weight, s), pair(s, U, p))
