export AbstractOperator, AbstractSource, AbstractFieldSource, AbstractEquation, source
export Operator, Source, AbstractSourceTerm, source_field
export Time, Laplacian, Divergence, ViscousStress, ElasticStress, FaceFlux, Si, One
export Model, ScalarEquation, VectorEquation, ModelEquation, ScalarModel, VectorModel
export nzval_index
export spindex, spindex_csc

# ABSTRACT TYPES 

"""
    AbstractSource

A source `S = Su + Sp·φ` of the equation of a solved field, given in `Physics(sources = (φ = (...),))`, with
`Sp ≤ 0` for stability (`+ Si(D, φ)` on the left-hand side is the same with `D = -Sp`). Three forms:

- a function `(x, t) -> Su` of the cell centre and the time (explicit);
- a pointwise source, a subtype with `source(src, cell, data, step)` returning `(Su, Sp)`, run inside the assembly
  kernel; `data` holds its `dependencies` by local name (`(nu = :nu, gT = grad(:T))`) and the cell centres `centre`.
  On a vector field `Sp` may be a number, a vector (one coefficient per component) or a 3×3 matrix (its diagonal implicit, the rest explicit);
- a field source, an `AbstractFieldSource` with `update!(src, S, data, clock)` filling the explicit cell field `S`
  before each assembly (batched work such as network inference).

A source with a field `group` (a type parameter, given a cell group's name) acts in that cell group only
(`add_cellgroup!`); the name becomes the group's index at bind. The key `continuity` gives a source of the continuity
equation, `alpha` one of the volume fraction.

`test_source(src)` checks the contract (`XCALibre.Testing`); template `docs/templates/source_template.jl`.
"""
abstract type AbstractSource end

"""
    AbstractFieldSource <: AbstractSource

A source that fills a whole cell field `S` with `update!(src, S, data, clock)` before each assembly of its
equation; `S` is added explicitly, `+∫ S dV`.
"""
abstract type AbstractFieldSource <: AbstractSource end

"""
    source(src, cell, data, step)

`(Su, Sp)` of the pointwise source `src` in cell `cell`, `S = Su + Sp·φ` per unit volume, `Sp ≤ 0`; `data`
holds the dependencies of `src` by local name, `step` the time (`step.time`, `step.dt`).
"""
function source end

abstract type AbstractOperator end
abstract type AbstractEquation end

# OPERATORS

# Base Operator

# `grad`: what the explicit face flux reads (∇phi of corrected convection, explicit parts of a Laplacian, or nothing)
struct Operator{F,P,S,T,G} <: AbstractOperator
    flux::F
    phi::P 
    sign::S
    type::T
    grad::G
end
Adapt.@adapt_structure Operator
Operator(flux, phi, sign, type) = Operator(flux, phi, sign, type, nothing)

# operators

struct Time{T} end
Adapt.adapt_structure(to, itp::Time) = itp

struct Laplacian{T} end
function Adapt.adapt_structure(to, itp::Laplacian{T}) where {T}
    Laplacian{T}()
end

# `scheme` is the convection scheme instance; its type is the parameter BC methods dispatch on
struct Divergence{T}
    scheme::T
end
Adapt.adapt_structure(to, d::Divergence) = d

struct Si end
function Adapt.adapt_structure(to, itp::Si)
    Si()
end

# constructors

Time{T}(flux, phi) where T = Operator(
    flux, phi, 1, Time{T}()
    )

Time{T}(phi) where T = Operator(
    ConstantScalar(one(value_type(phi))), phi, 1, Time{T}()
    )

# a scheme instance as the parameter (the old spelling with `Schemes` fields) forwards to the instance form
Laplacian{T}(flux, phi) where T =
    T isa Type ? Operator(flux, phi, 1, Laplacian{T}()) : Laplacian(T, flux, phi)

# the time scheme of a Time{T} kind, given as a type or an instance
_scheme_instance(T::Type) = T()
_scheme_instance(s) = s

Divergence{T}(flux, phi, args...) where T = throw(Removed08("Divergence{$T}(flux, phi)",
    "give the scheme instance, `Divergence(flux, phi; scheme=$T())` in an `Equation`, or `Divergence($T(), flux, phi)`"))

Divergence(scheme, flux, phi) = Operator(flux, phi, 1, Divergence(scheme))

# schemes without a face reconstruction ignore the gradient (see `LinearUpwind`)
Divergence(scheme, flux, phi, grad) = Divergence(scheme, flux, phi)

Si(flux, phi) = Operator(coefficient(flux, phi), phi, 1, Si())

"""
    FaceFlux(F, φ)

The term `∇⋅F` of an equation of `φ`: `F` a face field with the flux along each face normal, already times the area. It takes part in
what an equation does with its fluxes: the flux through each face, a `FluxCorrected` bound.
"""
struct FaceFlux end
Adapt.adapt_structure(to, t::FaceFlux) = t
FaceFlux(F, φ) = Operator(F, φ, 1, FaceFlux())

# DESCRIPTIONS

# marks on the kind of a term: `Coupled`, implicit in another unknown of a `System`; `Deferred`, evaluated at the current
# values and moved to the right-hand side
struct Coupled{K}
    kind::K
end
struct Deferred{K}
    kind::K
end
Adapt.adapt_structure(to, m::Union{Coupled,Deferred}) = m

@inline unmarked(t::Operator) = t
@inline unmarked(t::Operator{<:Any,<:Any,<:Any,<:Union{Coupled,Deferred}}) = Operator(t.flux, t.phi, t.sign, t.type.kind, t.grad)

"""
    One()

Unit coefficient of a term, as in `Time(U)` (`∂U/∂t`).
"""
struct One end

# a term whose scheme is bound later from the unknown's `Schemes` (or from `scheme=`)
struct Unbound{K,S}
    scheme::S
end
Unbound{K}(scheme) where K = Unbound{K,typeof(scheme)}(scheme)

"""
    Time(coefficient, φ)
    Time(f::Function, φ)
    Time(φ)

Time derivative `∂(coefficient φ)/∂t` of the unknown `φ`, the coefficient a field or a number; the time scheme is bound
from the schemes of `φ` when the equation is bound. With a function `f` it is `∂f(φ)/∂t`, what a unit volume stores at `φ`, linearised
about the current values at each assembly.
"""
Time(flux, phi) = Operator(uniform(flux), phi, 1, Unbound{Time}(nothing))
Time(f::Function, phi) = Operator(Stored(f), phi, 1, Unbound{Time}(nothing))
# the coefficient of a time derivative of f(φ)
struct Stored{F}
    f::F
end
Adapt.adapt_structure(to, s::Stored) = s
# the coefficient of a term on φ: a field, a uniform value, or a function of the unknown
coefficient(Γ, φ) = uniform(Γ)
coefficient(f::Function, φ) = map(f, φ)
Time(phi::AbstractField) = Time(One(), phi)

"""
    Laplacian(Γ, φ; scheme=nothing)

Diffusion `∇·(Γ∇φ)` of the unknown `φ`: `Γ` is a face field, a number, or a value in the cells interpolated to the faces before each
assembly: a cell field, an expression `map(f, a, b)` of cell fields, or a function `f` of the unknown, `Laplacian(φ -> 1 + φ^2, φ)`. The
scheme is bound from the schemes of `φ` unless `scheme` is given.
"""
Laplacian(flux, phi; scheme=nothing) = Operator(coefficient(flux, phi), phi, 1, Unbound{Laplacian}(scheme))

"""
    Divergence(ṁ, φ; scheme=nothing)

Convection `∇·(ṁ φ)` of the unknown `φ` by the face flux `ṁ`. The scheme is bound from the
schemes of `φ` unless `scheme` is given; a gradient the scheme requires is bound with it.
"""
Divergence(flux, phi; scheme=nothing) = Operator(flux, phi, 1, Unbound{Divergence}(scheme))

"""
    ViscousStress(μ, U)

Viscous stress `∇·[μ(∇U + ∇Uᵀ - ⅔(∇·U)I)]` of the velocity `U` with face viscosity `μ` (`ν_eff` or
`μ_eff`). It is bound as an implicit `Laplacian(μ, U)` plus the explicit rest `∇·(μ dev2(∇Uᵀ))`, a face
flux evaluated at every assembly from the cell gradient of `U` (on boundary faces with the normal gradient of
each boundary law).
"""
struct ViscousStress end
ViscousStress(mu, U) = Operator(uniform(mu), U, 1, Unbound{ViscousStress}((; cell=nothing)))

"""
    ElasticStress(λ, μ, u)

The divergence of the stress of a linear elastic solid, `∇·[μ(∇u + ∇uᵀ) + λ(∇·u)I]`, of the displacement `u`, `λ` and `μ` the Lamé
constants (numbers, or fields in the cells). It is bound as an implicit `Laplacian(2μ + λ, u)` plus the explicit rest, a face flux from the cell
gradient of `u`; `newton!` of a `System` solves for both together. `Traction` gives the force on a patch.
"""
struct ElasticStress end
ElasticStress(lambda, mu, u) = Operator((λ=uniform(lambda), μ=uniform(mu)), u, 1, Unbound{ElasticStress}(nothing))

# SOURCES

"""
    AbstractSourceTerm

Explicit source on the right-hand side of an equation, `∫ S dV` with `S` read per cell from
`source_field(t)`. A subtype tags the role of a source, for the conditions that set it in their cells (`cell_source`),
such as the `Production` of a turbulence model; every subtype is assembled as a `Source` of the same field and sign.
"""
abstract type AbstractSourceTerm <: AbstractSource end

"""
    Source(field)

Explicit source `+∫ field dV` (`-Source(field)` subtracts it). `field` is a cell field, or a uniform value: a number,
or a vector `(0, 0, -9.81)`; of a state, those of its quantities by name, `(; rhoU=..., rhoE=...)`.
"""
struct Source{F,S} <: AbstractSourceTerm
    field::F
    sign::S
end
Adapt.@adapt_structure Source
Source(f) = Source(uniform(f), 1)
Source(by_quantity::NamedTuple) = Source(by_quantity, 1) # of a state

source_field(s::AbstractSourceTerm) = s.field
_flip(s::AbstractSourceTerm) = @set s.sign = -s.sign

# MODEL TYPE
struct Model{TN,SN,T,S}
    terms::T
    sources::S
end
# Adapt.@adapt_structure Model
function Adapt.adapt_structure(to, itp::Model{TN,SN,TT,SS}) where {TN,SN,TT,SS}
    terms = Adapt.adapt(to, itp.terms); T = typeof(terms)
    sources = Adapt.adapt(to, itp.sources); S = typeof(sources)
    Model{TN,SN,T,S}(terms, sources)
end
Model{TN,SN}(terms::T, sources::S) where {TN,SN,T,S} = begin
    Model{TN,SN,T,S}(terms, sources)
end

# NEW SECTION: linear-system storage

_build_A(backend::CPU, i, j, v, n) = (A = SparseXCSR(sparsecsr(i, j, v, n, n)); backend.static ? first_touch(A) : A)
_build_opA(A::SparseXCSR) = A

# a matrix of the pattern of `A` holding `nzval`: the index arrays are shared, not copied
with_values(A::SparseXCSR{Bi}, nzval) where Bi = (B = parent(A); SparseXCSR(SparseMatrixCSR{Bi}(B.m, B.n, B.rowptr, B.colval, nzval)))

# the values of Aᵀ on the pattern of `A`, which is symmetric
function transpose_values!(nzval, A)
    values, colval, rowptr = _nzval(A), _colval(A), _rowptr(A)
    foreach_cell(view(rowptr, 1:length(rowptr) - 1)) do i
        @inbounds for k ∈ rowptr[i]:(rowptr[i+1] - 1)
            nzval[k] = values[spindex(rowptr, colval, colval[k], i)]
        end
    end
end

# the CSR pattern of the matrices of a mesh, its connections included, and the nzval index of
# A[i,i] (`diag_nz`) and of A[owner, neighbour] (`face_nz`, indexed like mesh.cell_neighbours); every matrix built
# on it shares these arrays
struct Sparsity{M,VI<:AbstractVector}
    A::M
    diag_nz::VI
    face_nz::VI
end

function Sparsity(mesh::AbstractMesh)
    mesh_temp = adapt(CPU(), mesh)
    i, j, _ = sparse_matrix_connectivity(mesh_temp)
    _check_index_capacity(eltype(i), length(j) + 1, "the matrix entry count")
    backend = _get_backend(mesh)
    A = _build_A(backend, i, j, zeros(float_type(mesh), length(j)), length(mesh.cells))
    carries_derivatives(mesh) && (A = with_values(A, zeros_like(_nzval(A), length(j), value_type(mesh)))) # no device builds a matrix of them
    Sparsity(A, nz_index_maps(mesh_temp, A, backend)...)
end

Base.:(==)(a::Sparsity, b::Sparsity) = typeof(a.A) == typeof(b.A) && size(a.A) == size(b.A) &&
    Array(_rowptr(a.A)) == Array(_rowptr(b.A)) && Array(_colval(a.A)) == Array(_colval(b.A))

# the pattern with a matrix of its own, of zeros, for a further equation
with_new_matrix(s::Sparsity) = Sparsity(with_values(s.A, zeros_like(_nzval(s.A))), s.diag_nz, s.face_nz)

# scratch of the residual of a solve, (R, Fx): shared by the equations of a region, which solve one at a time
residual_scratch(mesh) = (b = _get_backend(mesh); n = length(mesh.cells); T = value_type(mesh);
    (KernelAbstractions.zeros(b, T, n), KernelAbstractions.zeros(b, T, n)))

struct ScalarEquation{VTf<:AbstractVector, VTi<:AbstractVector, ASA<:AbstractSparseArray, OP} <: AbstractEquation
    A::ASA
    opA::OP
    b::VTf
    R::VTf
    Fx::VTf
    diag_nz::VTi
    face_nz::VTi
end
Adapt.@adapt_structure ScalarEquation

# a required contract function a component does not define
# a 0.7 user form removed in 0.8: the error names its replacement (docs/src/migration_0.8.md)
struct Removed08 <: Exception
    old::String
    new::String
end
Base.showerror(io::IO, e::Removed08) =
    print(io, e.old, " was removed in XCALibre 0.8: ", e.new, ". See docs/src/migration_0.8.md")

struct MissingMethodError <: Exception
    f::Symbol
    T::Type
    hint::String
end
Base.showerror(io::IO, e::MissingMethodError) =
    print(io, "MissingMethodError: $(nameof(e.T)) does not implement `$(e.f)`. ", e.hint)

_zeros(s::Sparsity) = zeros_like(_nzval(s.A), length(s.diag_nz))

ScalarEquation(mesh::AbstractMesh) = ScalarEquation(Sparsity(mesh), residual_scratch(mesh))
function ScalarEquation(s::Sparsity, (R, Fx))
    A = s.A
    ScalarEquation(A, _build_opA(A), _zeros(s), R, Fx, s.diag_nz, s.face_nz)
end

struct VectorEquation{VTf<:AbstractVector, VTi<:AbstractVector, ASA<:AbstractSparseArray, OP, ST, TP} <: AbstractEquation
    A::ASA
    opA::OP
    bx::VTf
    by::VTf
    bz::VTf
    R::VTf
    Fx::VTf
    diag_nz::VTi
    face_nz::VTi
    assembled::ST # the assembled entries a component changes, put back before each further component
    turned::TP    # `TurnedPairs` on a mesh with a connection that turns, else nothing
end
Adapt.@adapt_structure VectorEquation

# per boundary face on a connection that turns: the coefficient a_N of the vector across, and of a_N φ_N what the matrix does
# not hold, on the right-hand side of each component while it is solved
struct TurnedPairs{V}
    coefficient::V
    rest::NTuple{3,V}
end
Adapt.@adapt_structure TurnedPairs
function TurnedPairs(mesh, like)
    turns(mesh) || return nothing
    face_values() = zeros_like(like, length(mesh.boundary_cellsID))
    TurnedPairs(face_values(), ntuple(_ -> face_values(), 3))
end
turned_pairs(::AbstractEquation) = nothing
turned_pairs(e::VectorEquation) = e.turned

VectorEquation(mesh::AbstractMesh) = VectorEquation(Sparsity(mesh), residual_scratch(mesh), mesh)
function VectorEquation(s::Sparsity, (R, Fx), mesh)
    A = s.A
    VectorEquation(A, _build_opA(A), _zeros(s), _zeros(s), _zeros(s), R, Fx, s.diag_nz, s.face_nz,
        Stash(component_entries(s, mesh); like=_nzval(A)), TurnedPairs(mesh, _nzval(A)))
end

# nzval positions the boundary conditions and relaxation of a component may change: every diagonal and every
# entry of a boundary-cell row (a connection adds to them), so a law left off a list cannot give a wrong matrix
function component_entries(s::Sparsity, mesh)
    rowptr = Array(_rowptr(s.A))
    kept = falses(rowptr[end] - 1)
    kept[Array(s.diag_nz)] .= true
    for c ∈ Array(mesh.boundary_cellsID), k ∈ rowptr[c]:rowptr[c + 1] - 1
        kept[k] = true
    end
    adapt(_get_backend(mesh), eltype(s.diag_nz).(findall(kept)))
end

# the pattern and residual scratch an equation was built on
sparsity(eq::AbstractEquation) = Sparsity(eq.A, eq.diag_nz, eq.face_nz)
residual_scratch(eq::AbstractEquation) = (eq.R, eq.Fx)

Base.show(io::IO, model_eqn::AbstractEquation) = begin
    output = "Equation storage ready!"
    print(io, output)
end

# Sparse matrix connectivity function definition
function sparse_matrix_connectivity(mesh::AbstractMesh)
    (; cells, cell_neighbours) = mesh
    nCells = length(cells)
    TI = _get_int(mesh)
    TF = value_type(mesh)
    i = TI[]
    j = TI[]
    for cID = 1:nCells   
        cell = cells[cID]
        push!(i, cID) # diagonal row index
        push!(j, cID) # diagonal column index
        for fi ∈ cell.faces_range
            neighbour = cell_neighbours[fi]
            push!(i, cID) # cell index (row)
            push!(j, neighbour) # neighbour index (column)
        end
    end
    c = mesh.connections # a pair joins its two cells as an interior face does
    for (f, p) ∈ zip(c.face, c.partner)
        a, b = mesh.boundary_cellsID[f], mesh.boundary_cellsID[p]
        push!(i, a, b)
        push!(j, b, a)
    end
    v = zeros(TF, length(i))
    return i, j, v
end


# The CSR sparsity pattern is fixed for the life of an equation, so the nzval index of every
# coefficient the assembly writes can be resolved once instead of searched for on every call.
# Built on the host from a host mesh, then moved to the backend with the rest of the equation.
function nz_index_maps(mesh, A, backend)
    TI = _get_int(mesh)
    rowptr = _rowptr(A) |> Array
    colval = _colval(A) |> Array
    (; cells, cell_neighbours) = mesh
    diag_nz = KernelAbstractions.zeros(_active_backend(CPU()), TI, length(cells))
    face_nz = KernelAbstractions.zeros(_active_backend(CPU()), TI, length(cell_neighbours))
    for cID ∈ eachindex(cells)
        diag_nz[cID] = spindex(rowptr, colval, cID, cID)
        for fi ∈ cells[cID].faces_range
            face_nz[fi] = spindex(rowptr, colval, cID, cell_neighbours[fi])
        end
    end
    (adapt(backend, diag_nz), adapt(backend, face_nz))
end

# Sparse CSR format
function spindex(rowptr::AbstractArray{T}, colval, i, j) where T
    start_ind = rowptr[i]
    end_ind = rowptr[i+1] - one(T)

    ind = zero(T)
    for nzi in start_ind:end_ind
        if colval[nzi] == j
            ind = nzi
            break
        end
    end
    return ind
end

# Sparse CSC format
function spindex_csc(colptr::AbstractArray{T}, rowval, i, j) where T
    start_ind = colptr[j]
    end_ind = colptr[j+1] - one(T)

    ind = zero(T)
    for nzi in start_ind:end_ind
        if rowval[nzi] == i
            ind = nzi
            break
        end
    end
    return ind
end

# Model equation type 
struct ScalarModel end
Adapt.@adapt_structure ScalarModel

struct VectorModel end
Adapt.@adapt_structure VectorModel

struct ModelEquation{T,M,E,S,P}
    type::T
    model::M 
    equation::E 
    solver::S
    preconditioner::P
end
Adapt.@adapt_structure ModelEquation
nonvalue(@nospecialize(T::Type{<:ModelEquation})) = true

# NEW SECTION: extension point contracts

"""
    contract(T::Type)

The functions an extension point (`AbstractAlgorithm`, `AbstractMonitor`, `ConvectionScheme`, ...)
asks of its kinds, `(required=(f, ...), optional=(g, ...))`, declared next to the abstract type;
an optional one has a default. `nothing` for a type without a declared contract. `describe(T)`
shows it with the functions a kind defines itself.
"""
contract(::Type) = nothing
