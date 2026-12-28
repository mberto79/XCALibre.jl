export Elimination, eliminate!, correct!, add_consistent!, add_old_flux!, H!, inverse_diagonal!
export FluxMemory, FullFluxMemory, LimitedFluxMemory, NoFluxMemory

# NEW SECTION: how much of its old flux a face keeps

"""
    FluxMemory

How much of its own old flux each face keeps from one time step to the next, `flux_memory` of `PISO`, `CPISO`, `VOFPISO`,
`DriftFluxPISO` and `Coupled` in a transient run (a steady algorithm keeps none):

- `FullFluxMemory()`: all of it. The steady state a transient run reaches does not depend on the time step, and the
  pressure stays smooth at small steps. In an under-resolved turbulent flow the face flux departs from the cell velocity
  and the large scales lose energy.
- `LimitedFluxMemory()`: less where the old flux and the old cell velocity disagree, by `1 - min(|ṁ - ρU⋅S|/|ṁ|, 1)`.
- `NoFluxMemory()`: none, the old flux is interpolated from the cells. Least dissipative in LES; the result depends on
  the time step, and the pressure may alternate from cell to cell when the step is very small.

By default an LES model takes `NoFluxMemory()` and every other flow `FullFluxMemory()`.
"""
abstract type FluxMemory end
struct FullFluxMemory <: FluxMemory end
struct LimitedFluxMemory <: FluxMemory end
struct NoFluxMemory <: FluxMemory end
Base.broadcastable(m::FluxMemory) = Ref(m)

# θ(a - b), a the face's old flux and b that of the old cell values
@inline flux_correction(::FullFluxMemory, θ, a, b) = θ*(a - b)
@inline flux_correction(::LimitedFluxMemory, θ, a, b) = abs(a - b) < abs(a) ? θ*(1 - abs(a - b)/abs(a))*(a - b) : zero(θ*a)

# NEW SECTION: the velocity eliminated from its momentum equation

"""
    Elimination(momentum; region, flux, rhof=nothing, memory=FullFluxMemory(), consistent=nothing)

The velocity of the bound equation `momentum` in terms of the pressure, `U = H/a_P - r ∇p`: what every segregated and
coupled pressure–velocity algorithm builds its pressure equation from. Holds `H` (the field H/a_P), `r = V/a_P` and its
face value `rf`, the coefficient of the pressure Laplacian, and what a face keeps of its old flux.

- `flux`: the face flux of `U` that is kept between time steps (default: that of the Divergence term) and `rhof` its
  density when it is a mass flux; `memory`: how much of it, a [`FluxMemory`](@ref) (a steady equation keeps none).
- `consistent=(∇p, J)`, the bound gradient of the pressure and its face jump, `corrected(∇p)` where the pressure equation has the
  non-orthogonal correction: `r = V/(a_P + Σ a_N)`, the coefficient of SIMPLEC.

A pass of an algorithm:

    solve!(momentum, -∇p)
    eliminate!(m)                 # r = V/a_P
    flux!(ϕ, m)                   # (H/a_P)_f⋅S_f, from the present U
    solve!(pressure)              # -∇⋅(rf ∇p) = -∇⋅ϕ
    add_flux!(ϕ, pressure)        # - rf ∇p⋅S_f
    correct!(U, m, pressure)      # U = H/a_P - r ∇p
"""
struct Elimination{E<:Equation,V,VF,R,RF,RV,O,C}
    momentum::E
    H::V
    Hf::VF
    r::R
    rf::RF
    rface::RV # its face view
    old_flux::O
    consistent::C
end
function Elimination(momentum::Equation; region=nothing, flux=find_term(Divergence, momentum).flux, rhof=nothing,
        memory::FluxMemory=FullFluxMemory(), consistent=nothing)
    (; mesh, bcs) = momentum
    H, r, rf = VectorField(mesh), ScalarField(mesh), FaceScalarField(mesh)
    initialise!(rf, 1.0)
    Elimination(momentum, H, FaceView(H; region, mesh, bcs, buffer=face_work(region, H, mesh)), r, rf, FaceView(r; mesh, buffer=rf),
        _old_flux(memory, momentum, flux, rhof, region), _consistent(consistent, r, region))
end

"""
    eliminate!(m::Elimination)

`r = V/a_P` (cells and faces) of the momentum equation as last assembled and solved.
"""
function eliminate!(m::Elimination)
    _coefficient!(m.consistent, m)
    interpolate!(m.rface)
    _old_flux_coefficients!(m.old_flux, m)
end
_coefficient!(::Nothing, m) = inverse_diagonal!(m.r, m.momentum)

"""
    flux!(ϕ, m::Elimination)

`ϕ = (H/a_P)_f⋅S_f` from the present velocity, with the old flux each face keeps: a volume flux.
"""
function flux!(ϕ, m::Elimination)
    H!(m.H, m.momentum)
    flux!(ϕ, m.Hf)
    add_old_flux!(ϕ, m)
end

# H/a_P of the present velocity with what the coefficient of SIMPLEC adds to it, and the flux of it with the old flux each face keeps
function eliminated!(m::Elimination)
    H!(m.H, m.momentum)
    _add_consistent!(m.consistent, m)
end
eliminated_flux!(ϕ, m::Elimination) = (flux!(ϕ, m); add_consistent!(ϕ, m))

"""
    correct!(U, m::Elimination, pressure; final=false)

`U = H/a_P - r ∇p` after a solve of the bound `pressure` equation, relaxed first (`relax!`, `final` as there) when it is
bound with `FieldRelaxation()`.
"""
function correct!(U, m::Elimination, pressure::Equation; final=false)
    pressure.method.relaxation isa FieldRelaxation && relax!(pressure; final)
    ∇p, H, r = pressure.method.grad, m.H, m.r
    any(s -> s isa Source && s.field === ∇p.result, m.momentum.eqn.model.sources) && throw(ArgumentError("the gradient of " *
        "$(pressure.name) is a source of the $(m.momentum.name) equation, so H/a_P holds it: give it to the solve, `solve!(eqn, -∇p)`"))
    grad!(∇p)
    @. U = H - ∇p*r # ghosts need no exchange: H, r and ∇p have theirs
end

"""
    inverse_diagonal!(r, eqn)

`r = V/a_P` from the diagonal of the assembled matrix of `eqn`; ghost cells are exchanged.
"""
function inverse_diagonal!(r::ScalarField, eqn::Equation)
    V, aP = mesh(eqn).cell_volume, diagonal(eqn)
    foreach_cell(i -> r[i] = V[i]/aP[i], r)
    exchange!(mesh(eqn), r)
end

"""
    H!(H, eqn)

`H = (b - Σ_N a_N U_N)/a_P` of the assembled momentum equation `eqn`, from its off-diagonal entries, its
right-hand side and the present velocity; ghost cells are exchanged. The right-hand side is that of the last `solve!`, without
the source given to it (`solve!(U_eqn, -∇p)`).
"""
function H!(H, eqn::Equation)
    b, ΣN, aP = rhs(eqn), neighbour_sum(eqn, eqn.unknown), diagonal(eqn)
    foreach_cell(H) do i
        H[i] = (b[i] - ΣN[i])*inv(aP[i])
    end
    add_turned!(H, eqn, eqn.unknown, i -> -inv(aP[i]))
    exchange!(mesh(eqn), H)
end

"""
    add_turned!(y, eqn, φ, scale=one)

Adds `scale(i) Σ_N a_N φ_N` over the connections that turn, the part of the vectors `φ` beyond them that the matrix of `eqn`
does not hold, as `neighbour_sum(eqn, φ)` gives the rest. Nothing on other meshes and for a scalar.
"""
add_turned!(y, eqn::Equation, φ, scale=i -> true) = _add_turned!(turned_pairs(eqn.eqn.equation), y, φ, scale, mesh(eqn))
_add_turned!(::Nothing, args...) = nothing
_add_turned!((; coefficient)::TurnedPairs, y, φ, scale, mesh) =
    pair_sum!(s -> scale(own_cell(s))*coefficient[_own_face(s)]*explicit_share(φ, other_cell(s)), y, mesh)

# NEW SECTION: the consistent coefficient of SIMPLEC

# r = V/(a_P + Σ a_N) does not shrink with the relaxation of U, as r₀ = V/a_P does
struct Consistent{R,D,G,P}
    r0::R
    Δrf::D # face view of r - r₀
    ∇p::G
    ∂p∂n::P # none on empty patches
end
_consistent(::Nothing, r, region) = nothing
function _consistent((∇p, jump), r, region)
    r0 = zero(r)
    Consistent(r0, FaceView(@field(r - r0); region, ∇p.mesh), ∇p, NormalGradient(jump, mesh(∇p), _unfitted_faces(∇p.bcs, mesh(∇p))))
end

function _coefficient!(c::Consistent, m)
    inverse_diagonal!(c.r0, m.momentum)
    V, aP, Σa = mesh(m.momentum).cell_volume, diagonal(m.momentum), row_sum(m.momentum)
    r, r0 = m.r, c.r0
    @. r = Σa
    add_turned!(r, m.momentum, ConstantScalar(one(eltype(r.values))))
    foreach_cell(r) do i
        s = r[i]
        r[i] = s > aP[i]/1000 ? V[i]/s : r0[i] # a row whose sum is not clearly positive keeps r₀
    end
    exchange!(m.momentum.mesh, r)
end

"""
    add_consistent!(F, m::Elimination[, rhof])

What the larger coefficient of SIMPLEC adds with the pressure of the pass before, so that the converged solution is that
of SIMPLE: `ρ_f (r - r₀)_f |S_f| ∂p/∂n` to the face flux `F` and `(r - r₀) ∇p` to `H/a_P`. Nothing for `r = V/a_P`.
"""
add_consistent!(F, m::Elimination, rhof=ConstantScalar(true)) = _add_consistent!(m.consistent, F, m, rhof)
_add_consistent!(::Nothing, F, m, rhof) = nothing
function _add_consistent!((; Δrf, ∂p∂n)::Consistent, F, m, rhof)
    interpolate!(Δrf)
    @. F = F + rhof*Δrf*∂p∂n
    _add_consistent!(m.consistent, m)
end
_add_consistent!(::Nothing, m) = nothing
_add_consistent!((; r0, ∇p)::Consistent, m) = (@. m.H = m.H + (m.r - r0)*∇p; nothing)

# NEW SECTION: the old flux a face keeps

# The face flux interpolates H/a_P, whose old-time source r·Σₖ aₖρᵏUᵏ/Δt is a cell value; on interior
# and periodic faces it is moved towards r_f·Σₖ aₖṁᵏ/Δt, the face's own old fluxes (`face_flux_weight`).
struct OldFlux{T,Y,U,R,M,C,V,W,S,K,P,F,Q}
    scheme::T
    memory::Y
    U0::U       # (old(U, 1), ...)
    rho0::R     # old levels of the Time coefficient
    m0::M       # old fluxes, of mass or of volume
    coefficients::C # (r·ρ, old(ρ, k)..., face r·ρᵏ, old face densities of a mass flux); `nothing`: unit density
    w::V        # r·Σₖ aₖρᵏUᵏ/Δt
    wf::W
    phiw::S     # flux of the face-interpolated w
    phi::S
    mask::K     # faces corrected: interior and the owning faces of connections
    pairs::P    # (owning, partner) face IDs of the connections; the partner takes -correction
    frame::F    # the frame flux the old fluxes are relative to (rotating zones), else nothing
    sources::Q  # of a multi-stage scheme: the source arrays of ρU and of the flux at the stage, else nothing
end

_transient(::Nothing) = false
_transient(t) = !(ddt_scheme(t.type) isa SteadyState)
_old_flux(::NoFluxMemory, momentum, flux, rhof, region) = nothing
function _old_flux(memory, momentum, flux, rhof, region)
    (; name, mesh, unknown) = momentum
    time_term = momentum.levels.term
    _transient(time_term) || return nothing
    isnothing(region) && throw(ArgumentError("Elimination of $name: a transient one needs `region=`, whose driver keeps the old levels"))
    s = ddt_scheme(time_term.type)
    levels(φ) = ntuple(k -> old(region, φ, k), previous_levels(s))
    # volume fluxes take the face value of r·ρᵏ, as H/a_P holds it: r_f·ρ_f differs (density jumps, compressible flow)
    rhos = levels(time_term.flux)
    convected = find_term(Divergence, momentum).flux === flux
    coefficients = convected && isnothing(rhof) ? nothing :
        (rρ = ScalarField(mesh); (rρ, rhos, map(_ -> FaceView(rρ; mesh), rhos), isnothing(rhof) ? nothing : levels(rhof)))
    nb = length(mesh.boundary_cellsID)
    mask = zeros(Bool, length(mesh.faces))
    mask[nb+1:end] .= true
    c = mesh.connections
    mask[Array(c.face)] .= true
    # wf and phi live inside one call (_old_flux_coefficients!, add_old_flux!); phiw is read by every corrector
    w = VectorField(mesh)
    OldFlux(s, memory, levels(unknown), rhos, levels(flux), coefficients, w,
        FaceView(w; mesh, momentum.bcs, momentum.clock, buffer=face_work(region, unknown, mesh)), FaceScalarField(mesh), face_work(region, unknown.x, mesh),
        adapt(_get_backend(mesh), mask), (c.face, c.partner), frame_flux(region), _stage_sources(s, region, name, unknown, flux, rhof))
end

# the flux as a quantity with a rate of its own beside that of ρU
_stage_sources(s, region, name, U, flux, rhof) = nothing
function _stage_sources(s::MultistageScheme, region, name, U, flux, rhof)
    isnothing(rhof) || isnothing(frame_flux(region)) || throw(ArgumentError("$(nameof(typeof(s))) keeps the rate of the mass " *
        "flux, which in a compressible flow with a rotating zone is relative to a moving density: use BDF2() or GeneralizedAlpha()"))
    source = zero(flux)
    keep_rate!(region, Symbol(name, :_flux_ddt0), flux, ConstantScalar(one(eltype(flux.values))), zero(flux), source; oriented=true)
    (; momentum=rate_source(region.history, U), flux=source)
end

"""
    add_old_flux!(ϕ, m::Elimination)

Corrects the face flux `ϕ` of the interpolated `H/a_P` for its old-time source: on interior faces and connections the face
value `r_f·Σₖ aₖṁᵏ/Δt` replaces the interpolated `r·Σₖ aₖρᵏUᵏ/Δt` (`aₖ` of the time scheme), weighted by the `memory` of
`m`. Part of `flux!(ϕ, m)`; it does nothing in a steady run or with `NoFluxMemory()`.
"""
add_old_flux!(ϕ, m::Elimination) = _add_old_flux!(m.old_flux, ϕ, m.rf, m.momentum.clock)

_add_old_flux!(::Nothing, args...) = nothing
function _add_old_flux!(d::OldFlux, flux, rDf, clock)
    dt = eltype(flux.values)(clock.dt)
    (; memory, phiw, phi, mask, pairs) = d
    a0, a = _old_weights(d.scheme, clock, typeof(dt))
    C, Mⁿ = _old_face_flux(d.coefficients, d, rDf, a0, a)
    M = _add_stage_flux(d.sources, Mⁿ, d, rDf, a0, dt)
    @. phi = ifelse(mask, flux_correction(memory, face_flux_weight(C, dt, a0), M/dt, phiw), zero(dt))
    @. flux += phi
    parents, partners = pairs
    isempty(parents) || (@views flux.values[partners] .-= phi.values[parents])
    nothing
end

# (ρ·rD)_f of θ_f and Σₖ aₖ(ρᵏ·rD)_f·ϕᵏ, with ϕᵏ the absolute volume fluxes (ṁᵏ/ρᵏ_f of a mass flux), as w is absolute
_old_face_flux(::Nothing, d, rDf, a0, a) =
    rDf.values, Base.broadcasted(*, rDf.values, Base.broadcasted(OldSum(a), _volume_fluxes(d.m0, nothing, d.frame)...))
function _old_face_flux((_, _, faces, rhofs), d, rDf, a0, a)
    c = map(f -> f.result.values, faces)
    Base.broadcasted(old_face_coefficient, Ref(a), a0, c...),
        Base.broadcasted(OldSum(a), map((cₖ, ϕ) -> Base.broadcasted(*, cₖ, ϕ), c, _volume_fluxes(d.m0, rhofs, d.frame))...)
end
# and the rates of the flux at the stages before, Δt·source - a₀ṁⁿ
_add_stage_flux(::Nothing, M, d, rDf, a0, dt) = M
_add_stage_flux(s, M, d, rDf, a0, dt) = Base.broadcasted((M, r, q, m) -> M + r*(dt*q - a0*m), M, rDf.values, s.flux.values, only(d.m0).values)
_volume_fluxes(m0, rhofs, frame) = map(ϕ -> _absolute(ϕ, frame), _volume_fluxes(m0, rhofs))
_volume_fluxes(m0, ::Nothing) = map(m -> m.values, m0)
_volume_fluxes(m0, rhofs) = map((m, ρ) -> Base.broadcasted(/, m.values, ρ.values), m0, rhofs)
_absolute(ϕ, ::Nothing) = ϕ
_absolute(ϕ, frame) = Base.broadcasted(+, ϕ, frame.values)
# the coefficient of θ_f from the old levels, whose face memory it bounds: each of a₁, |a₂| (BDF2) within Schur stability
@inline old_face_coefficient(a, a0, c...) = max(OldSum(a)(c...), map((aₖ, cₖ) -> abs(aₖ)*cₖ, Base.tail(a), Base.tail(c))...)/a0

_face_coefficients!(::Nothing, rD) = nothing
function _face_coefficients!((rDρ, rhos, faces, _), rD)
    foreach(rhos, faces) do ρ, f
        @. rDρ = rD*ρ
        interpolate!(f)
    end
end

# (a₀, (a₁, ...)) of the old levels in H/a_P
function _old_weights(s, clock, F)
    a0, a = ddt_weights(s, StepData(clock))
    F(a0), map(F, a)
end

# the parts of the correction that depend on rD alone, once per rD: the face flux of rD·Σₖ aₖρᵏUᵏ/Δt and the face
# coefficients of a volume flux
_old_flux_coefficients!(::Nothing, m) = nothing
function _old_flux_coefficients!(d::OldFlux, m)
    (; mesh, clock) = m.momentum
    rD, dt = m.r, eltype(m.rf.values)(clock.dt)
    (; w, wf, phiw) = d
    _old_momentum!(d.sources, w, rD, d, last(_old_weights(d.scheme, clock, typeof(dt))), dt)
    flux!(phiw, wf)
    _face_coefficients!(d.coefficients, rD)
end

function _old_momentum!(::Nothing, w, rD, d, a, dt)
    ρU = Base.broadcasted(OldSum(a), map((ρ, u) -> Base.broadcasted(*, ρ, u), d.rho0, d.U0)...)
    @. w = rD*ρU/dt
end
_old_momentum!(s, w, rD, d, a, dt) = (@. w = rD*s.momentum)

# θ_f of the face memory e = ṁⁿ - (ρU)ⁿ_f·S, which evolves as e ← g(a₁eⁿ - |a₂|eⁿ⁻¹), g = θ_f·ρ_f·rD_f/Δt: Schur-stable
# iff g·a₀ < 1 (a₀ = a₁ - |a₂|); with x = Δt/(a₀ρ_f·rD_f) < 1 only where the spatial a_P < 0, θ_f = x/(2 - x) gives
# g·a₀ = 1/(2 - x). No per-step damping: the steady state of a transient run does not depend on Δt
@inline function face_flux_weight(rhorDf, dt, a0)
    x = dt/(a0*rhorDf)
    ifelse(x < 1, x/(2 - x), one(x))
end
