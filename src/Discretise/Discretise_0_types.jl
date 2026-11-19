export AbstractScheme, AbstractBoundary
export AbstractDirichlet, AbstractNeumann, AbstractPhysicalConstraint, AbstractWallFunction
export KWallFunction, OmegaWallFunction, NutWallFunction, NutMixingLengthWallFunction
export WallCoordinate, KBased, Spalding
# export Constant, Linear, Upwind, LUST
export Linear, Upwind, LUST, LUSTDC, LUSTLU, LinearUpwind, LimitedLinearUpwind
export BoundedUpwind
export SteadyState, Euler, CrankNicolson
export Gauss, Midpoint, LeastSquares

# SUPPORTED DISCRETISATION SCHEMES 

abstract type AbstractScheme end
# struct Constant <: AbstractScheme end
struct Linear <: AbstractScheme end
struct Upwind <: AbstractScheme end
struct LUST <: AbstractScheme end

@doc raw"""
    LUSTDC <: AbstractScheme

`LUST` in deferred-correction form. The matrix holds the upwind coefficients, so it stays
diagonally dominant, and the face correction ``\frac{3}{4}(\phi_{lin} - \phi_U)`` is added
explicitly from the current field, with ``\phi_{lin}`` the linearly interpolated and ``\phi_U``
the upwind face value. A converged steady solution has the face values of `LUST`,
``\phi_f = \frac{3}{4}\phi_{lin} + \frac{1}{4}\phi_U``. Boundary faces use the `LUST`
boundary coefficients (periodic patches keep its implicit coupling). No gradient is needed.
Intended for steady runs: in transient runs the correction lags one time step, so results
differ from `LUST` by ``O(\Delta t)`` and the stable time step is smaller; use `LUST` for
transient and LES runs. This is not OpenFOAM's `LUST`, which keeps the linear part implicit and
corrects the remaining quarter explicitly with the upwind-cell gradient, as `LinearUpwind` does.
"""
struct LUSTDC <: AbstractScheme end

@doc raw"""
    LUSTLU <: AbstractScheme

`LUST` plus an explicit second-order correction of its upwind share, for transient and LES runs.
The matrix holds the `LUST` coefficients (75 % linear, 25 % upwind), and the upwind quarter of the
face value is corrected explicitly with the gradient of the upwind cell, as in `LinearUpwind`:

``\phi_f = \frac{3}{4}\phi_{lin} + \frac{1}{4}\left[\phi_U + (\nabla\phi)_U \cdot (\mathbf{x}_f - \mathbf{x}_U)\right]``.

The face value is second order on any mesh and `LUST`'s first-order dissipation is removed. The
gradient is supplied through the equation's operator, `Divergence{LUSTLU}(flux, phi, grad)`; the
solvers pass the gradient of `U` (limited with `Schemes(limiter=...)`). Boundary faces take the
`LUST` coefficients; periodic patches also get the correction. Without a gradient the scheme
reduces to `LUST` (as in the film and multiphase solvers). It is not available for `he`.
"""
struct LUSTLU <: AbstractScheme end

@doc raw"""
    LinearUpwind <: AbstractScheme

Second-order upwind divergence scheme. The matrix holds the upwind coefficients and the face
value is corrected explicitly (deferred correction) with the gradient of the upwind cell,
``\phi_f = \phi_U + (\nabla\phi)_U \cdot (\mathbf{x}_f - \mathbf{x}_U)``. The gradient is
supplied through the equation's operator, `Divergence{LinearUpwind}(flux, phi, grad)`; the
solvers pass the gradient of `U` (limited with `Schemes(limiter=...)`). Boundary faces use
upwind values. Without a gradient the scheme reduces to `Upwind`.
"""
struct LinearUpwind <: AbstractScheme end

@doc raw"""
    LimitedLinearUpwind <: AbstractScheme

Bounded form of `LinearUpwind`. The face correction ``\delta`` is limited per face with the
downwind value, ``0 \le \delta/\Delta \le \min(r, 1)``, where ``\Delta = \phi_D - \phi_U`` and
``r = 2 (\nabla\phi)_U \cdot (\mathbf{x}_D - \mathbf{x}_U)/\Delta - 1``. The face value then lies
between the upwind and downwind values and local extrema are convected with upwind values. Steady
solutions stay bounded on regular meshes, and over- and undershoots are much reduced on irregular
ones. The limiter is inactive for linear fields on uniform meshes (``r = 1``) and reduces the
scheme to first order at extrema and discontinuities.
"""
struct LimitedLinearUpwind <: AbstractScheme end
struct BoundedUpwind <: AbstractScheme end

struct Gauss <: AbstractScheme end
struct Midpoint <: AbstractScheme end

@doc raw"""
    LeastSquares <: AbstractScheme

Gradient scheme, selected with `Schemes(gradient=LeastSquares)`. The gradient of a cell is the
weighted least-squares fit ``\min \sum_f w_f (\phi_f - \phi_P - \nabla\phi\cdot\mathbf{d}_f)^2``
over its faces, with ``\mathbf{d}_f`` the vector from the cell centre to the neighbour centre
(internal faces) or to the face centre (boundary faces, which use the boundary value) and
``w_f = 1/|\mathbf{d}_f|^2``, so near neighbours dominate on stretched meshes. It is exact for
linear fields on any mesh, skewed or stretched, where `Gauss` is not, and is computed cell by
cell from a 3 x 3 normal matrix inverted once per `Grad`.
"""
struct LeastSquares <: AbstractScheme end
struct SteadyState <: AbstractScheme end 
struct Euler <: AbstractScheme end 
"""
    CrankNicolson(ψ=1)

Crank-Nicolson time scheme in trapezoidal form, with every other term of the equation at tⁿ⁺¹:
the Time term is the time derivative at tⁿ⁺¹, ddtⁿ⁺¹ = (1 + ψ)(xⁿ⁺¹ - xⁿ)/Δt - ψ ddtⁿ, where
ddtⁿ is kept from the previous step. `ψ = 1` is the second-order trapezoidal rule, `ψ = 0` is
backward Euler, and values in between damp the oscillations the trapezoidal rule leaves
undamped. `CrankNicolson` without arguments is `CrankNicolson(1)`. The first time step of a run
is a backward-Euler step.
"""
struct CrankNicolson <: AbstractScheme
    ψ::Float64
end
CrankNicolson() = CrankNicolson(1.0)
crank_nicolson_coefficient(::Type{CrankNicolson}) = 1.0
crank_nicolson_coefficient(c::CrankNicolson) = c.ψ


# SUPPORTED BOUNDARY CONDITIONS 

abstract type AbstractBoundary end
abstract type AbstractDirichlet <: AbstractBoundary end
abstract type AbstractNeumann <: AbstractBoundary end
abstract type AbstractWallFunction <: AbstractBoundary end
abstract type AbstractPhysicalConstraint <: AbstractBoundary end

y_plus_laminar(E, kappa) = begin
    yL = 11.0; for i ∈ 1:10; yL = log(max(yL*E, 1.0))/kappa; end
    yL
end

# --- wall coordinate -------------------------------------------------------
"""
    WallCoordinate

How a wall function obtains the friction velocity `u_tau`, and with it `y+`,
`dU/dy` and the log-layer `omega`. Selected per patch with the `wall_coord`
keyword of [`KWallFunction`](@ref), [`OmegaWallFunction`](@ref) and
[`NutWallFunction`](@ref).

Carried as a singleton in a type parameter so the branch resolves at compile
time and the struct stays `isbits` for GPU execution.
"""
abstract type WallCoordinate end

"""
    KBased() <: WallCoordinate

`u_tau = cmu^0.25*sqrt(k)`, the equilibrium Launder-Spalding estimate. Default,
and the historical behaviour of every wall function here.

The weakness is circular: `y+` is built from `k`, the wall treatment is selected
on `y+`, and the wall treatment sets the production of `k`. A transient dip in
`k` therefore changes the wall treatment, which is how the near-wall latch
documented at `ω_blend` becomes possible. Use [`Spalding`](@ref) where `k` is
not reliable - a boiling or bubbly wall, where the near-wall mixture viscosity
and density swing by an order of magnitude as void appears.
"""
struct KBased <: WallCoordinate end

"""
    Spalding() <: WallCoordinate

`u_tau` from Spalding's single formula for the law of the wall, solved by Newton
iteration on the near-wall tangential velocity:

    y+ = u+ + (1/E)*[exp(k*u+) - 1 - k*u+ - (k*u+)^2/2 - (k*u+)^3/6]

One smooth relation valid continuously from the wall through the buffer layer
into the log layer, so nothing switches on `y+` anywhere, and `k` does not enter
at all. That breaks the `k -> y+ -> P_k -> k` loop, which has no physical
content - it is an artefact of using `k` to define the wall coordinate.

`U` near the wall is set by the pressure gradient and the inlet, so unlike `k` it
cannot collapse. The trade is that any `u_tau`-from-velocity form assumes a local
equilibrium layer, so it is wrong in separation and at stagnation where the
tangential velocity vanishes - but it degrades there rather than latching,
because recovery does not depend on the quantity that collapsed.

Spalding's original cubic term is retained; OpenFOAM's `nutUSpaldingWallFunction`
drops it, which makes a small difference in the buffer layer only.
"""
struct Spalding <: WallCoordinate end

wall_coordinate(c::WallCoordinate) = c
wall_coordinate(s::Symbol) =
    s === :k         ? KBased()   :
    s === :spalding  ? Spalding()  :
    throw(ArgumentError(
        "`wall_coord` must be :k or :spalding (or a WallCoordinate), got :$s"))

# Kwall function structure and constructor
struct KWallFunction{I,V,R<:UnitRange} <: AbstractWallFunction
    ID::I 
    value::V
    IDs_range::R
end
Adapt.@adapt_structure KWallFunction

@kwdef struct KWallFunctionValue{F<:AbstractFloat,C<:WallCoordinate}
    kappa::F
    beta1::F
    cmu::F
    B::F
    E::F
    yPlusLam::F
    coord::C = KBased()
end
Adapt.@adapt_structure KWallFunctionValue

adapt_value(value::KWallFunctionValue, mesh) = begin
    F = _get_float(mesh)
    (; kappa, beta1, cmu, B, E, yPlusLam, coord) = value
    KWallFunctionValue{F,typeof(coord)}(
            kappa=kappa, beta1=beta1, cmu=cmu, B=B, E=E, yPlusLam=yPlusLam,
            coord=coord
            )
end
KWallFunction(name::Symbol; kappa=0.41, beta1=0.075, cmu=0.09, B=5.2, E=9.8,
              wall_coord=:k) = begin
    yPlusLam = y_plus_laminar(E, kappa)
    KWallFunction(name, KWallFunctionValue(
        kappa=kappa, beta1=beta1, cmu=cmu, B=B, E=E, yPlusLam=yPlusLam,
        coord=wall_coordinate(wall_coord)))
end
# Omega wall function structure and constructor
struct OmegaWallFunction{I,V,R<:UnitRange} <: AbstractWallFunction
    ID::I 
    value::V
    IDs_range::R
end
Adapt.@adapt_structure OmegaWallFunction

@kwdef struct OmegaWallFunctionValue{F<:AbstractFloat,C<:WallCoordinate}
    kappa::F
    beta1::F
    cmu::F
    B::F
    E::F
    yPlusLam::F
    coord::C = KBased()
end
Adapt.@adapt_structure OmegaWallFunctionValue

adapt_value(value::OmegaWallFunctionValue, mesh) = begin
    F = _get_float(mesh)
    (; kappa, beta1, cmu, B, E, yPlusLam, coord) = value
    OmegaWallFunctionValue{F,typeof(coord)}(
            kappa=kappa, beta1=beta1, cmu=cmu, B=B, E=E, yPlusLam=yPlusLam,
            coord=coord
            )
end

OmegaWallFunction(name::Symbol; kappa=0.41, beta1=0.075, cmu=0.09, B=5.2, E=9.8,
                  wall_coord=:k) = begin
    yPlusLam = y_plus_laminar(E, kappa)
    OmegaWallFunction(
        name, OmegaWallFunctionValue(
            kappa=kappa, beta1=beta1, cmu=cmu, B=B, E=E, yPlusLam=yPlusLam,
            coord=wall_coordinate(wall_coord))
        )
end

# Nut wall function structure and constructor
struct NutWallFunction{I,V,R<:UnitRange} <: AbstractWallFunction 
    ID::I 
    value::V
    IDs_range::R
end
Adapt.@adapt_structure NutWallFunction

@kwdef struct NutWallFunctionValue{F<:AbstractFloat,C<:WallCoordinate}
    kappa::F
    beta1::F
    cmu::F
    B::F
    E::F
    yPlusLam::F
    coord::C = KBased()
end
Adapt.Adapt.@adapt_structure NutWallFunctionValue

adapt_value(value::NutWallFunctionValue, mesh) = begin
    F = _get_float(mesh)
    (; kappa, beta1, cmu, B, E, yPlusLam, coord) = value
    NutWallFunctionValue{F,typeof(coord)}(
            kappa=kappa, beta1=beta1, cmu=cmu, B=B, E=E, yPlusLam=yPlusLam,
            coord=coord
            )
end

NutWallFunction(name::Symbol; kappa=0.41, beta1=0.075, cmu=0.09, B=5.2, E=9.8,
                wall_coord=:k) = begin
    yPlusLam = y_plus_laminar(E, kappa)
    NutWallFunction(name, NutWallFunctionValue(
        kappa=kappa, beta1=beta1, cmu=cmu, B=B, E=E, yPlusLam=yPlusLam,
        coord=wall_coordinate(wall_coord)))
end
# Nut mixing-length wall function (LES wall model, no TKE required)
struct NutMixingLengthWallFunction{I,V,R<:UnitRange} <: AbstractWallFunction
    ID::I
    value::V
    IDs_range::R
end
Adapt.@adapt_structure NutMixingLengthWallFunction

@kwdef struct NutMixingLengthWallFunctionValue{F<:AbstractFloat}
    kappa::F
    E::F
    yPlusLam::F
end
Adapt.@adapt_structure NutMixingLengthWallFunctionValue

adapt_value(value::NutMixingLengthWallFunctionValue, mesh) = begin
    F = _get_float(mesh)
    (; kappa, E, yPlusLam) = value
    NutMixingLengthWallFunctionValue{F}(kappa=kappa, E=E, yPlusLam=yPlusLam)
end

NutMixingLengthWallFunction(name::Symbol; kappa=0.41, E=9.8) = begin
    yPlusLam = y_plus_laminar(E, kappa)
    NutMixingLengthWallFunction(
        name, NutMixingLengthWallFunctionValue(kappa=kappa, E=E, yPlusLam=yPlusLam)
    )
end