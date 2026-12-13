"""
    test_scheme(scheme; float_types=(Float64, Float32))

Conformance tests for a convection scheme, run as a `@testset` (returned):
- contract: `face_weights` defined, `face_correction` if `has_correction`, `requires` a tuple;
- consistency: ``w_P + w_N = 1`` from both cells and both flux signs, constant scalar and vector
  fields kept at every face, inferred types in each float type, no allocations;
- assembly: interior rows of the assembled matrix sum to zero for a divergence-free flux, and
  ``A\\phi - b`` equals ``\\sum_f \\dot{m}_f \\phi_f`` from `face_value` (the generic path runs the scheme's kernels);
- order: face-value error on three refined skewed meshes falls with order ≥ 0.9.
"""
function test_scheme(s::ConvectionScheme; float_types=(Float64, Float32))
    @testset "test_scheme($s)" begin
        @testset "contract" begin
            _contract(s)
        end
        for TF ∈ float_types
            mesh = test_mesh_2d(8, 8; skew=0.2, jitter=0.15, float_type=TF)
            @testset "consistency ($TF)" begin
                _consistency(s, mesh)
            end
            @testset "assembly ($TF)" begin
                _assembly(s, mesh)
            end
        end
        @testset "order" begin
            _order(s)
        end
    end
end

function _contract(s)
    @test hasmethod(face_weights, Tuple{typeof(s),Any,Any})
    @test requires(s) isa Tuple
    @test has_correction(s) isa Bool
    @test bounded(s) isa Bool
    has_correction(s) && @test hasmethod(face_correction, Tuple{typeof(s),Any,Any,Any})
end

_internal_faces(mesh) = length(mesh.boundary_cellsID)+1:length(mesh.face_area)

# the face and its cells (P, N) as the row of P sees them
function _oriented(mesh, fID, ns)
    owners = mesh.face_ownerCells[fID]
    P, N = ns > 0 ? (owners[1], owners[2]) : (owners[2], owners[1])
    OrientedFace(mesh.faces, mesh.cells, fID, ns), P, N
end

_allocations(f, args...) = (f(args...); @allocated f(args...))

function _consistency(s, mesh)
    TF = eltype(mesh.face_area)
    ncells = length(mesh.cell_volume)
    φ, ∇φ = fill(TF(1.5), ncells), fill(zero(SVector{3,TF}), ncells)
    U, ∇U = fill(SVector{3,TF}(1, -2, 0.5), ncells), fill(zero(SMatrix{3,3,TF,9}), ncells)
    tol = 16eps(TF)
    faces_where_weights_do_not_sum_to_one = faces_where_a_constant_is_not_kept = 0
    for fID ∈ _internal_faces(mesh), ns ∈ (Int8(1), Int8(-1)), flux ∈ (TF(0.7), zero(TF), TF(-0.7))
        face, P, N = _oriented(mesh, fID, ns)
        wP, wN = face_weights(s, face, flux)
        faces_where_weights_do_not_sum_to_one += !isapprox(wP + wN, one(TF); atol=tol)
        faces_where_a_constant_is_not_kept += !isapprox(face_value(s, face, flux, CellPair(φ, ∇φ, P, N)), φ[P]; rtol=tol)
        faces_where_a_constant_is_not_kept += !isapprox(face_value(s, face, flux, CellPair(U, ∇U, P, N)), U[P]; rtol=tol)
    end
    @test faces_where_weights_do_not_sum_to_one == 0
    @test faces_where_a_constant_is_not_kept == 0
    face, P, N = _oriented(mesh, first(_internal_faces(mesh)), Int8(-1))
    c, cU = CellPair(φ, ∇φ, P, N), CellPair(U, ∇U, P, N)
    @test (@inferred face_weights(s, face, TF(0.7))) isa NTuple{2,TF}
    @test (@inferred face_value(s, face, TF(0.7), c)) isa TF
    @test (@inferred face_value(s, face, TF(-0.7), cU)) isa SVector{3,TF}
    @test _allocations(face_value, s, face, TF(0.7), c) == 0
    @test _allocations(face_value, s, face, TF(-0.7), cU) == 0
end

# smooth test field and its gradient
_φ(x) = sin(π*x[1])*cos(π*x[2]) + x[1]*x[2]
_∇φ(x) = typeof(x)(π*cos(π*x[1])*cos(π*x[2]) + x[2], -π*sin(π*x[1])*sin(π*x[2]) + x[1], 0)

function _uniform_flux(mesh, u)
    mdotf = FaceScalarField(mesh)
    mdotf.values .= dot.(Ref(u), mesh.face_normal) .* mesh.face_area
    mdotf
end

function _assembly(s, mesh)
    TF = eltype(mesh.face_area)
    mdotf = _uniform_flux(mesh, SVector{3,TF}(1, 0.6, 0))
    φ, ∇φ = ScalarField(mesh), VectorField(mesh)
    φ.values .= _φ.(mesh.cell_centre)
    ∇φ.x.values .= getindex.(_∇φ.(mesh.cell_centre), 1)
    ∇φ.y.values .= getindex.(_∇φ.(mesh.cell_centre), 2)
    eqn = (Divergence(s, mdotf, φ, ∇φ) == Source(ConstantScalar(zero(TF)))) → ScalarEquation(φ, ())
    config = Configuration(solvers=nothing, schemes=nothing, boundaries=nothing,
        hardware=Hardware(backend=CPU(), workgroup=4),
        runtime=Runtime(iterations=1, write_interval=-1, time_step=1))
    discretise!(eqn, φ, config)
    nzval, colval, rowptr = get_sparse_fields(eqn.equation.A)
    b = eqn.equation.b
    boundary = Set(mesh.boundary_cellsID)
    interior_rows_with_nonzero_sum = interior_rows_not_matching_face_values = 0
    for i ∈ eachindex(φ.values)
        i ∈ boundary && continue
        row = rowptr[i]:rowptr[i+1]-1
        scale = sum(f -> abs(mdotf[mesh.cell_faces[f]]), mesh.cell_faces_range[i])
        interior_rows_with_nonzero_sum += abs(sum(nzval[row])) > 64eps(TF)*scale
        Aφ = sum(k -> nzval[k]*φ[colval[k]], row) - b[i]
        expected = zero(TF)
        for k ∈ mesh.cell_faces_range[i]
            fID, ns = mesh.cell_faces[k], mesh.cell_nsign[k]
            face, P, N = _oriented(mesh, fID, ns)
            flux = mdotf[fID]*ns
            expected += flux*(face_value(s, face, flux, CellPair(φ.values, ∇φ, P, N)) - (bounded(s) ? φ[P] : zero(TF)))
        end
        interior_rows_not_matching_face_values += !isapprox(Aφ, expected; atol=64eps(TF)*scale*(1 + maximum(abs, φ.values)))
    end
    @test interior_rows_with_nonzero_sum == 0
    @test interior_rows_not_matching_face_values == 0
end

# flux-weighted mean face-value error on an n×n skewed mesh
function _face_error(s, n)
    mesh = test_mesh_2d(n, n; skew=0.2, jitter=0.15)
    mdotf = _uniform_flux(mesh, SVector(1.0, 0.6, 0.0))
    φ, ∇φ = _φ.(mesh.cell_centre), _∇φ.(mesh.cell_centre)
    err = total = 0.0
    for fID ∈ _internal_faces(mesh)
        face, P, N = _oriented(mesh, fID, Int8(1))
        flux = mdotf[fID]
        err += abs(flux)*abs(face_value(s, face, flux, CellPair(φ, ∇φ, P, N)) - _φ(mesh.face_centre[fID]))
        total += abs(flux)
    end
    err/total
end

function _order(s)
    e = map(n -> _face_error(s, n), (8, 16, 32))
    face_value_order = minimum(log2.(e[1:end-1] ./ e[2:end]))
    @test face_value_order ≥ 0.9
end
