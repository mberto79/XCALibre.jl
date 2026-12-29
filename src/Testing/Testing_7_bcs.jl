const BC_PATCHES = (:left, :right, :bottom, :top)

"""
    test_bc(bc; vector, fields=(;), schemes=(Upwind(),), float_types=(Float64, Float32))

Conformance tests for a boundary condition, run as a `@testset` (returned). `bc` sits on its patch of
`test_mesh_2d` (`:left`, `:right`, `:bottom` or `:top`), the other patches `Zerogradient`, on a vector field when
`vector` (default: its value is a vector). The names of its functions resolve on `fields` merged over fields made
on the mesh (`U`, `Uf`, `k`, `omega`, `nut`, `nu`, `rho`), as a Region binds them.
- contract: `check_bc`; bind, `specialise` and the names of its functions resolve;
- law: `boundary_law` inferred and allocation-free, a response at every face; face values and normal gradients
  finite, `share` the change of the face value with the value of the cell; cell hooks inferred;
- lowerings: `Time`, `Divergence` (each of `schemes`), `Laplacian` and `Si` assemble finite rows;
- constant solution kept: a uniform field the law gives its own value and a zero normal gradient at every face
  leaves the assembled rows without residual.
"""
function test_bc(bc::AbstractBoundary; vector::Bool=_vector_valued(bc), fields=(;), schemes=(Upwind(),),
        float_types=(Float64, Float32))
    @testset "test_bc($(nameof(typeof(bc))))" begin
        @testset "contract" begin
            @test check_bc(bc) === nothing
            @test bc.patch ∈ BC_PATCHES
        end
        for TF ∈ float_types
            @testset "$TF" begin
                _bc_checks(bc, vector, fields, schemes, TF)
            end
        end
    end
end

_vector_valued(bc) = hasproperty(bc, :value) && bc.value isa AbstractVector

function _bc_fields(mesh, TF)
    U = VectorField(mesh)
    U.x.values .= TF(0.7); U.y.values .= TF(0.3)
    scalar(v) = (f = ScalarField(mesh); f.values .= TF(v); f)
    mdotf = FaceScalarField(mesh)
    mdotf.values .= TF(0.1)
    (; U, Uf=FaceVectorField(mesh), phif=mdotf, mdotf, k=scalar(0.05), omega=scalar(100), nut=scalar(1e-4),
        nu=ConstantScalar(TF(1e-5)), rho=ConstantScalar(one(TF)))
end

# ∂φ_f/∂φ_P is the share, on a vector for a change along the face; a direction given takes the normal part of the cell explicitly
_shares(b, ::Directed, φP, face) = true
function _shares(b, r, φP, face)
    α, change = share(b, r, face), _along_face(φP, face)
    isnothing(α) || isapprox(face_value(b, r, φP + change, face) - face_value(b, r, φP, face), α*change; atol=100eps(eltype(φP))*norm(φP))
end
_along_face(φP::Number, face) = oneunit(φP)
_along_face(UP::SVector, face) = (n = face.normal; oftype(UP, SVector(-n[2], n[1], 0)))
_finite(x::Number) = isfinite(x)
_finite(x::AbstractArray) = all(isfinite, x)
_finite(::Nothing) = true

function _bc_checks(bc, vector, user, schemes, TF)
    mesh = test_mesh_2d(4, 4; skew=0.2, float_type=TF)
    φ = vector ? VectorField(mesh) : ScalarField(mesh)
    raw = Discretise.bind_patches((φ=[n === bc.patch ? bc : Zerogradient(n) for n ∈ BC_PATCHES],), mesh)
    bcs = specialise(bind_data(raw, merge(_bc_fields(mesh, TF), user), mesh).φ, φ, mesh, :φ)
    b = bcs[findfirst(==(bc.patch), BC_PATCHES)]
    at_place(face) = Discretise.Here(face, patch_data(b), zero(TF))
    face(fID) = BoundaryFace(mesh.faces, fID, mesh.boundary_cellsID[fID], fID - first(patch_faces(b)) + 1)
    f1 = face(first(patch_faces(b)))
    φP = vector ? SVector{3,TF}(1, -0.5, 0.25) : TF(1.5)
    @testset "law" begin
        law, here = Discretise.depends(b) ? b : Discretise._law_view(b), at_place(f1) # a law that reads no data gets none in the shared kernel
        @test (@inferred Discretise.respond(law, f1, zero(TF))) isa BoundaryResponse
        @test _allocations(Discretise.respond, law, f1, zero(TF)) == 0
        rs = [(face(f), Discretise.respond(law, face(f), zero(TF))) for f ∈ patch_faces(b)]
        @test all(((f, r),) -> _finite(face_value(b, r, φP, f)) && _finite(normal_gradient(b, r, φP, f)), rs)
        @test all(((f, r),) -> _shares(b, r, φP, f), rs)
        has_cell_source(b) && @test (@inferred cell_source(b, Production(ScalarField(mesh)), here)) isa TF
        has_cell_constraint(b) && @test (@inferred cell_constraint(b, here)) isa TF
        has_cell_value(b) && @test cell_value(b, here) isa Union{TF,Nothing}
    end
    mdotf, sp = FaceScalarField(mesh), ScalarField(mesh)
    clock = Clock(TF; dt=one(TF))
    @testset "lowerings ($s)" for s ∈ schemes
        mdotf.values .= [TF(0.7)*n[1]*a + TF(0.3)*n[2]*a for (n, a) ∈ zip(mesh.faces.normal, mesh.faces.area)]
        sp.values .= TF(0.5)
        _fill!(φ, φP)
        @test all(_finite, _assembled(mesh, s, mdotf, sp, φ, bcs, clock))
    end
    c = _kept_constant(b, φP, [face(f) for f ∈ patch_faces(b)], zero(TF))
    c === nothing || @testset "constant solution kept" begin
        mdotf.values .= zero(TF)
        sp.values .= zero(TF)
        _fill!(φ, c)
        scale = maximum(abs, c)*maximum(mesh.faces.area)/minimum(mesh.faces.delta)
        @test all(r -> maximum(abs, r) <= 1000eps(TF)*scale, _residuals(mesh, first(schemes), mdotf, sp, φ, bcs, clock))
    end
end

_fill!(φ::ScalarField, c) = (φ.values .= c; φ)
_fill!(U::VectorField, c) = (U.x.values .= c[1]; U.y.values .= c[2]; U.z.values .= c[3]; U)

# a uniform value the law keeps at every face with no normal gradient (from φP, or from the law's face value)
function _kept_constant(b, φP, faces, time)
    kept(c) = all(faces) do f
        r = Discretise.respond(b, f, time)
        g = normal_gradient(b, r, c, f)
        g !== nothing && all(abs.(g) .<= 100eps(eltype(c))*max(1, maximum(abs, c))) &&
            isapprox(face_value(b, r, c, f), c; atol=100eps(eltype(c))*max(1, maximum(abs, c)))
    end
    kept(φP) && return φP
    c = face_value(b, Discretise.respond(b, first(faces), time), φP, first(faces))
    kept(c) ? c : nothing
end

_terms(s, mdotf, sp, φ) = Time{Euler}(φ) + Divergence(s, mdotf, φ) - Laplacian{Linear}(ConstantScalar(eltype(sp.values)(0.1)), φ) + Si(sp, φ)


# matrix values and right-hand sides of the assembled equation with its boundary rows
_assembled(mesh, s, mdotf, sp, φ, bcs, clock) = reduce(vcat, ([nz; b] for (nz, b, _) ∈ _assemble(mesh, s, mdotf, sp, φ, bcs, clock)))
_residuals(mesh, s, mdotf, sp, φ, bcs, clock) = [r for (_, _, r) ∈ _assemble(mesh, s, mdotf, sp, φ, bcs, clock)]

# matrix values, right-hand side and A v - b for the values v of the unknown
function _rows(A, b, v)
    rowptr, colval, nzval = _rowptr(A), _colval(A), _nzval(A)
    r = [sum(nzval[k]*v[colval[k]] for k ∈ rowptr[i]:rowptr[i+1]-1; init=zero(eltype(b))) - b[i] for i ∈ eachindex(b)]
    copy(nzval), copy(b), r
end

function _assemble(mesh, s, mdotf, sp, φ::ScalarField, bcs, clock)
    eqn = ModelEquation(_terms(s, mdotf, sp, φ) == Source(ConstantScalar(zero(eltype(φ.values)))), ScalarEquation(mesh))
    discretise!(mesh, eqn, (φ,); clock)
    apply_boundary_conditions!(mesh, eqn, bcs, nothing, clock.time)
    [_rows(_A(eqn), eqn.equation.b, φ.values)]
end

function _assemble(mesh, s, mdotf, sp, U::VectorField, bcs, clock)
    eqn = ModelEquation(_terms(s, mdotf, sp, U) == Source(VectorField(mesh)), VectorEquation(mesh))
    discretise!(mesh, eqn, (U,); clock)
    map(((XDir(), :bx, U.x), (YDir(), :by, U.y), (ZDir(), :bz, U.z))) do (dir, b, c)
        unstash!(eqn.equation.assembled, _nzval(_A(eqn)))
        apply_boundary_conditions!(mesh, eqn, bcs, dir, clock.time)
        _rows(_A(eqn), getproperty(eqn.equation, b), c.values)
    end
end
