export AbstractScheme, AbstractBoundary
export TimeScheme, InterpolationScheme, ConvectionScheme, DiffusionScheme, GradientScheme, GradientLimiter
export AbstractDirichlet, AbstractNeumann, AbstractPhysicalConstraint, AbstractWallFunction
export patch_index, patch_faces
export KWallFunction, OmegaWallFunction, NutWallFunction, NutMixingLengthWallFunction
export Linear, Upwind, LUST, LUSTDC, LUSTLU, LinearUpwind, Limited, TVD, MUSCL
export FluxLimiter, VanLeer, MinMod, Superbee
export Bounded, bounded, unwrap
export Orthogonal, Corrected, NoLimiter
export SteadyState, Euler, CrankNicolson, GeneralizedAlpha, BDF2, MultistageScheme, TRBDF2, ESDIRK3, ESDIRK4
export Gauss, Midpoint, LeastSquares

# SUPPORTED DISCRETISATION SCHEMES 

abstract type AbstractScheme end
abstract type TimeScheme <: AbstractScheme end
abstract type InterpolationScheme <: AbstractScheme end
@doc raw"""
    ConvectionScheme

Face values of a transported field ``\phi`` for the divergence term
``\sum_f \dot{m}_f \phi_f``. A scheme writes the face value seen from the cell ``P`` of the
matrix row, for the flux ``\dot{m}`` leaving ``P``, as implicit weights plus an explicit correction:

``\phi_f = w_P \phi_P + w_N \phi_N + \delta_f``.

Required: a singleton `struct MyScheme <: ConvectionScheme end` and
`face_weights(::MyScheme, face, flux) -> (wP, wN)` with ``w_P + w_N = 1``.
Optional: `has_correction(::MyScheme) = true` with `face_correction(::MyScheme, face, flux, c)`
returning ``\delta_f``, and `requires(::MyScheme) = (CellGradient(),)` when the correction reads
cell gradients. The assembly, the explicit face value (`face_value`), the `Bounded` wrapper and the
boundary faces (upwind values unless the boundary condition has code for the scheme) come with it.
Check a scheme with `XCALibre.Testing.test_scheme`; `docs/templates/scheme_template.jl` is a full example.
"""
abstract type ConvectionScheme <: InterpolationScheme end
abstract type DiffusionScheme <: AbstractScheme end
abstract type GradientScheme <: AbstractScheme end
abstract type GradientLimiter <: AbstractScheme end

@doc raw"""
    Linear <: ConvectionScheme

Linear interpolation, ``\phi_f = w \phi_P + (1 - w) \phi_N`` with the geometric weight ``w`` of
the face. Second order on uniform meshes, unbounded.
"""
struct Linear <: ConvectionScheme end

@doc raw"""
    Upwind <: ConvectionScheme

The upwind cell value, ``\phi_f = \phi_P`` for ``\dot{m} \ge 0`` and ``\phi_N`` otherwise. First
order and bounded.
"""
struct Upwind <: ConvectionScheme end

@doc raw"""
    LUST <: ConvectionScheme

Linear-upwind blend, ``\phi_f = \frac{3}{4}\phi_{lin} + \frac{1}{4}\phi_U``, fully implicit. See
`LUSTDC` and `LUSTLU` for the deferred-correction forms.
"""
struct LUST <: ConvectionScheme end

@doc raw"""
    LUSTDC <: ConvectionScheme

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
struct LUSTDC <: ConvectionScheme end

@doc raw"""
    LUSTLU <: ConvectionScheme

`LUST` plus an explicit second-order correction of its upwind share, for transient and LES runs.
The matrix holds the `LUST` coefficients (75 % linear, 25 % upwind), and the upwind quarter of the
face value is corrected explicitly with the gradient of the upwind cell, as in `LinearUpwind`:

``\phi_f = \frac{3}{4}\phi_{lin} + \frac{1}{4}\left[\phi_U + (\nabla\phi)_U \cdot (\mathbf{x}_f - \mathbf{x}_U)\right]``.

The face value is second order on any mesh and `LUST`'s first-order dissipation is removed. The
cell gradient is required (limited with `Schemes(limiter=...)`); an `Equation` binds it. Boundary
faces take the `LUST` coefficients; periodic patches also get the correction.
"""
struct LUSTLU <: ConvectionScheme end

@doc raw"""
    LinearUpwind <: ConvectionScheme

Second-order upwind divergence scheme. The matrix holds the upwind coefficients and the face
value is corrected explicitly (deferred correction) with the gradient of the upwind cell,
``\phi_f = \phi_U + (\nabla\phi)_U \cdot (\mathbf{x}_f - \mathbf{x}_U)``. The cell gradient is
required (limited with `Schemes(limiter=...)`); an `Equation` binds it. Boundary faces use
upwind values.
"""
struct LinearUpwind <: ConvectionScheme end

@doc raw"""
    FluxLimiter

A limiter function ``\psi(r)`` of the ratio ``r`` of consecutive differences, used by `TVD`. A limiter is a singleton `struct MyLimiter <: FluxLimiter end` with
`limiter_value(::MyLimiter, r)`; it is TVD when ``0 \le \psi(r) \le \min(2r, 2)``.
"""
abstract type FluxLimiter end

@doc raw"""Van Leer limiter: ``\psi(r) = (r + |r|)/(1 + |r|)``."""
struct VanLeer <: FluxLimiter end

@doc raw"""MinMod limiter (most diffusive TVD): ``\psi(r) = \max(0, \min(1, r))``."""
struct MinMod <: FluxLimiter end

@doc raw"""Superbee limiter (least diffusive TVD): ``\psi(r) = \max(0, \min(2r, 1), \min(r, 2))``."""
struct Superbee <: FluxLimiter end

@doc raw"""
    TVD(limiter::FluxLimiter)

Total variation diminishing convection scheme, e.g. `TVD(VanLeer())`. With the upwind and downwind
cells ``U`` and ``D`` and ``\Delta = \phi_D - \phi_U``, the face value is
``\phi_f = \phi_U + \frac{1}{2}\psi(r)\Delta`` with
``r = 2 (\nabla\phi)_U \cdot (\mathbf{x}_D - \mathbf{x}_U)/\Delta - 1``, the ratio of `Limited`.
It lies between ``\phi_U`` and ``\phi_D`` and is second order on smooth fields away from extrema.
The matrix holds the upwind coefficients and the limited part is added explicitly, so the cell
gradient is required. `MUSCL(limiter)` is the same scheme, the usual name where it gives the states either side of a
face to a Riemann solver (`Godunov(reconstruction=MUSCL(VanLeer()))`).
"""
struct TVD{L<:FluxLimiter} <: ConvectionScheme
    limiter::L
end
TVD{L}() where L = TVD(L())
const MUSCL = TVD

@doc raw"""
    Limited(scheme::ConvectionScheme)

The face value of `scheme` limited per face with the downwind value. With the upwind and downwind
cells ``U`` and ``D``, ``\Delta = \phi_D - \phi_U`` and ``\delta = \phi_f - \phi_U``, the face value
is kept in ``0 \le \delta/\Delta \le \min(r, 1)``, where
``r = 2 (\nabla\phi)_U \cdot (\mathbf{x}_D - \mathbf{x}_U)/\Delta - 1``. It then lies between the
upwind and downwind values and local extrema are convected with upwind values. Steady solutions stay
bounded on regular meshes, and over- and undershoots are much reduced on irregular ones. The limit is
inactive for linear fields on uniform meshes (``r = 1``). The matrix is that of `scheme`; the limited
part is added explicitly, so the cell gradient is required. `Limited(Bounded(s))` is
`Bounded(Limited(s))`.
"""
struct Limited{S<:ConvectionScheme} <: ConvectionScheme
    scheme::S
end

@doc raw"""
    Bounded(scheme::ConvectionScheme)

The convection scheme `scheme` minus ``\phi_P \sum_f \dot{m}_f``, the continuity error of the face
fluxes times the cell value, added to the diagonal. Face values
are those of `scheme`. Meant for steady runs, where the fluxes satisfy continuity only at
convergence.
"""
struct Bounded{S<:ConvectionScheme} <: ConvectionScheme
    scheme::S
end
Limited(b::Bounded) = Bounded(Limited(b.scheme))

@doc raw"""
    bounded(scheme::ConvectionScheme)

`true` for a `Bounded` scheme, whose matrix carries ``-\sum_f \dot{m}_f`` on the diagonal.
"""
bounded(::ConvectionScheme) = false
bounded(::Bounded) = true

"""
    unwrap(scheme::ConvectionScheme)

The scheme inside the wrappers `Bounded` and `Limited`; any other scheme is returned as it is.
"""
unwrap(s::ConvectionScheme) = s
unwrap(b::Bounded) = unwrap(b.scheme)
unwrap(l::Limited) = unwrap(l.scheme)

@doc raw"""
    Orthogonal()

Laplacian scheme without non-orthogonal correction: the face gradient is ``(\phi_N - \phi_P)/|\mathbf{d}|``
projected on the face normal.
"""
struct Orthogonal <: DiffusionScheme end

"""
    Corrected()

Laplacian scheme with explicit non-orthogonal correction, `Γ_f (∇φ)_f⋅k_f A_f` on interior faces (`k_f` the
part of the face normal not along the cell-centre vector), added at every assembly from the cell gradient of the
unknown. `ncorrectors` of the algorithm (`SIMPLE(ncorrectors=n)`, ...) adds pressure passes that converge the correction
within the solve.
"""
struct Corrected <: DiffusionScheme end

struct Gauss <: GradientScheme end
struct Midpoint <: GradientScheme end

"""
    NoLimiter()

Gradient limiter that leaves the gradient unchanged (the default).
"""
struct NoLimiter <: GradientLimiter end

@doc raw"""
    LeastSquares <: GradientScheme

Gradient scheme, selected with `Schemes(gradient=LeastSquares())`. The gradient of a cell is the
weighted least-squares fit ``\min \sum_f w_f (\phi_f - \phi_P - \nabla\phi\cdot\mathbf{d}_f)^2``
over its faces, with ``\mathbf{d}_f`` the vector from the cell centre to the neighbour centre
(internal faces) or to the face centre (boundary faces, which use the boundary value) and
``w_f = 1/|\mathbf{d}_f|^2``, so near neighbours dominate on stretched meshes. It is exact for
linear fields on any mesh, skewed or stretched, where `Gauss` is not, and is computed cell by
cell from a 3 x 3 normal matrix inverted once per `Grad`.
"""
struct LeastSquares <: GradientScheme end
struct SteadyState <: TimeScheme end
struct Euler <: TimeScheme end
"""
    CrankNicolson()

Crank-Nicolson time scheme in midpoint form, second order and undamped: every unknown and term of an equation is
solved at tⁿ⁺¹ᐟ² (boundary values and sources too), and the step ends by advancing each field to
xⁿ⁺¹ = 2xⁿ⁺¹ᐟ² - xⁿ. For a linear problem this is the trapezoidal rule. It is `GeneralizedAlpha(1)` without the
rate; the first time step of a run is a backward-Euler step. `GeneralizedAlpha(ρ∞ < 1)` and `BDF2()` damp the
stiff modes it leaves undamped. With `PISO` keep the Courant number below 2 or take 3 outer passes.
"""
struct CrankNicolson <: TimeScheme end

"""
    GeneralizedAlpha(ρ∞)

Generalized-α time scheme (Jansen, Whiting and Hulbert), second order: every unknown and term of an equation is
solved at tⁿ⁺ᵅᶠ, and the step ends by advancing each field to xⁿ⁺¹ = xⁿ + (xⁿ⁺ᵅᶠ - xⁿ)/α_f, and its rate. ρ∞ in
[0, 1] damps the highest frequencies by the factor ρ∞ per step: 1 is `CrankNicolson()`, 0 damps them in one step;
0.4 to 0.7 suits LES and DNS. It keeps the rate of each unknown; the first time step of a run is a backward-Euler
step.
"""
struct GeneralizedAlpha <: TimeScheme
    rho_inf::Float64
    GeneralizedAlpha(ρ::Real) = 0 <= ρ <= 1 ? new(ρ) : throw(ArgumentError("GeneralizedAlpha(ρ∞): ρ∞ = $ρ is not in [0, 1]"))
end

"""
    BDF2()

Second-order backward differentiation, with every term of the equation at tⁿ⁺¹: the Time term is
((1 + 2r)/(1 + r) xⁿ⁺¹ - (1 + r) xⁿ + r²/(1 + r) xⁿ⁻¹)/Δtⁿ with r = Δtⁿ/Δtⁿ⁻¹. A- and L-stable, it damps
the stiff modes (acoustics at low Mach, impulsive starts) that Crank-Nicolson leaves undamped. It keeps
two old levels and no rate; the first time step of a run is a backward-Euler step.
"""
struct BDF2 <: TimeScheme end

"""
    MultistageScheme

A time scheme of several implicit stages per step (ESDIRK): the driver repeats the outer passes at the time of each
stage, so every equation, condition and model takes its stage values, and the last stage is the solution at tⁿ⁺¹.
`TRBDF2()`, `ESDIRK3()`, `ESDIRK4()`; one of your own is a subtype with `tableau(scheme)`, `starting_tableau(scheme)`
and `stage_diagonal(scheme)`.
"""
abstract type MultistageScheme <: TimeScheme end

"""
    TRBDF2()

The trapezoidal rule to tⁿ + (2 - √2)Δt, then BDF2 to tⁿ⁺¹ (Bank et al.; Hosea and Shampine): two implicit stages with
one diagonal, second order, L-stable. Its third-order companion estimates the error of the step, which
`Adaptive(tolerance=...)` keeps within a tolerance.
"""
struct TRBDF2 <: MultistageScheme end

"""
    ESDIRK3()
    ESDIRK4()

The implicit schemes ARK3(2)4L[2]SA and ARK4(3)6L[2]SA of Kennedy and Carpenter: three and five implicit stages with one
diagonal, third and fourth order, L-stable, each with an estimate of the error of the step (`Adaptive(tolerance=...)`).
Coefficients an equation lags converge by one order per outer pass: `Runtime(outer_loops=2)` for third order in a
nonlinear flow, 3 for fourth. The pressure of an incompressible flow falls to second order where a boundary velocity varies
in time.
"""
struct ESDIRK3 <: MultistageScheme end
@doc (@doc ESDIRK3)
struct ESDIRK4 <: MultistageScheme end

# a₀ρ(φ - φ⁰)/Δt about a level φ⁰ of the step: the implicit part of a quantity linearised in φ
struct Increment{S<:TimeScheme} <: TimeScheme
    scheme::S
end

# xⁿ⁺¹ ≈ xⁿ + (Δtⁿ/Δtⁿ⁻¹)(xⁿ - xⁿ⁻¹)
struct LinearExtrapolation end
@inline extrapolate(::LinearExtrapolation, x, x0, r) = x + r*(x - x0)
@inline extrapolate(::Nothing, x, x0, r) = x

# what the driver keeps for a time scheme: the predictor of explicitly read fields and the number of old levels
predictor(scheme) = nothing
# the schemes above first order: the explicitly read fields are predicted
const PredictedScheme = Union{CrankNicolson,GeneralizedAlpha,BDF2,MultistageScheme}
predictor(::PredictedScheme) = LinearExtrapolation()
previous_levels(scheme) = 1
previous_levels(::SteadyState) = 0
previous_levels(::BDF2) = 2


# SUPPORTED BOUNDARY CONDITIONS 

abstract type AbstractBoundary end
abstract type AbstractDirichlet <: AbstractBoundary end
abstract type AbstractNeumann <: AbstractBoundary end
abstract type AbstractWallFunction <: AbstractBoundary end
abstract type AbstractPhysicalConstraint <: AbstractBoundary end

# the patch of a bound BC, in place of the user's patch name: its index, faces, the data of a BC with
# dependencies or storage, and the patch's boundary cells with their faces (for its own launches)
struct BoundPatch{I<:Integer,R<:AbstractUnitRange,D,C}
    index::I
    faces::R
    data::D
    cells::C
end
BoundPatch(index, faces) = BoundPatch(index, faces, nothing, nothing)
Adapt.@adapt_structure BoundPatch
_bound(bc, p::BoundPatch) = p
_bound(bc, p) = throw(ArgumentError("$(nameof(typeof(bc)))($(repr(p))) is not bound to a mesh: give it in `Configuration(boundaries=...)`, which `Simulation` binds"))

"""
    patch_index(bc)
    patch_faces(bc)

The index of the mesh patch of a bound boundary condition, and the range of its faces.
"""
patch_index(bc::AbstractBoundary) = _bound(bc, bc.patch).index
patch_faces(bc::AbstractBoundary) = _bound(bc, bc.patch).faces
# the conditions of several fields on one patch
patch_faces(c::NamedTuple) = patch_faces(first(c))
patch_index(c::NamedTuple) = patch_index(first(c))
# the data the law and hooks of a bound BC read; `nothing` for a BC without dependencies or storage
patch_data(bc::AbstractBoundary) = _bound(bc, bc.patch).data
@doc (@doc patch_index) patch_faces


y_plus_laminar(E, kappa) = begin
    yL = 11.0; for i ∈ 1:10; yL = log(max(yL*E, 1.0))/kappa; end
    yL
end

# Kwall function structure and constructor
struct KWallFunction{P,V} <: AbstractWallFunction
    patch::P
    value::V
end

@kwdef struct KWallFunctionValue{F<:Real}
    kappa::F
    beta1::F
    cmu::F
    B::F
    E::F
    yPlusLam::F
end
Adapt.@adapt_structure KWallFunctionValue

KWallFunction(name::Symbol; kappa=0.41, beta1=0.075, cmu=0.09, B=5.2, E=9.8) = begin
    yPlusLam = y_plus_laminar(E, kappa)
    KWallFunction(name, KWallFunctionValue(
        kappa=kappa, beta1=beta1, cmu=cmu, B=B, E=E, yPlusLam=yPlusLam))
end
# Omega wall function structure and constructor
struct OmegaWallFunction{P,V} <: AbstractWallFunction
    patch::P
    value::V
end

@kwdef struct OmegaWallFunctionValue{F<:Real}
    kappa::F
    beta1::F
    cmu::F
    B::F
    E::F
    yPlusLam::F
end
Adapt.@adapt_structure OmegaWallFunctionValue

OmegaWallFunction(name::Symbol; kappa=0.41, beta1=0.075, cmu=0.09, B=5.2, E=9.8) = begin
    yPlusLam = y_plus_laminar(E, kappa)
    OmegaWallFunction(
        name, OmegaWallFunctionValue(
            kappa=kappa, beta1=beta1, cmu=cmu, B=B, E=E, yPlusLam=yPlusLam)
        )
end

# Nut wall function structure and constructor
struct NutWallFunction{P,V} <: AbstractWallFunction
    patch::P
    value::V
end

@kwdef struct NutWallFunctionValue{F<:Real}
    kappa::F
    beta1::F
    cmu::F
    B::F
    E::F
    yPlusLam::F
end
Adapt.Adapt.@adapt_structure NutWallFunctionValue

NutWallFunction(name::Symbol; kappa=0.41, beta1=0.075, cmu=0.09, B=5.2, E=9.8) = begin
    yPlusLam = y_plus_laminar(E, kappa)
    NutWallFunction(name, NutWallFunctionValue(kappa=kappa, beta1=beta1, cmu=cmu, B=B, E=E, yPlusLam=yPlusLam))
end
# Nut mixing-length wall function (LES wall model, no TKE required)
struct NutMixingLengthWallFunction{P,V} <: AbstractWallFunction
    patch::P
    value::V
end

@kwdef struct NutMixingLengthWallFunctionValue{F<:Real}
    kappa::F
    E::F
    yPlusLam::F
end
Adapt.@adapt_structure NutMixingLengthWallFunctionValue

# the wall-function constants in the precision of the field
convert_value(::Type{E}, v::V) where {E,V<:Union{KWallFunctionValue,OmegaWallFunctionValue,NutWallFunctionValue,
    NutMixingLengthWallFunctionValue}} = Base.typename(V).wrapper(map(eltype(E), ntuple(i -> getfield(v, i), fieldcount(V)))...)

NutMixingLengthWallFunction(name::Symbol; kappa=0.41, E=9.8) = begin
    yPlusLam = y_plus_laminar(E, kappa)
    NutMixingLengthWallFunction(
        name, NutMixingLengthWallFunctionValue(kappa=kappa, E=E, yPlusLam=yPlusLam)
    )
end