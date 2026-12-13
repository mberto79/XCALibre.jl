# a module of its own: the test files share Main, and this one defines types and helpers
module TestingTests

using XCALibre
using XCALibre.Testing
using Test
using LinearAlgebra

# Σ n·A over the faces of each cell, internal faces signed from the cell, boundary faces outward
function closure(mesh)
    s = zeros(eltype(mesh.face_normal), length(mesh.cell_volume))
    for c ∈ eachindex(s), k ∈ mesh.cell_faces_range[c]
        f = mesh.cell_faces[k]
        s[c] += mesh.cell_nsign[k]*mesh.face_normal[f]*mesh.face_area[f]
    end
    for (f, c) ∈ enumerate(mesh.boundary_cellsID)
        s[c] += mesh.face_normal[f]*mesh.face_area[f]
    end
    maximum(norm, s)
end

@testset "in-memory test meshes" begin
    for mesh ∈ (test_mesh_2d(5, 4; lengths=(2.0, 1.0), skew=0.2, jitter=0.15),
                test_mesh_3d(4, 3, 2; skew=0.1, jitter=0.15))
        @test sum(mesh.cell_volume) ≈ (mesh isa Mesh2 ? 2.0 : 1.0)
        @test closure(mesh) < 1e-12
        @test Set(b.name for b ∈ mesh.boundaries) ⊇ Set((:left, :right, :bottom, :top))
        @test construct_periodic(mesh, CPU(), :left, :right) isa Tuple
    end
    m3 = test_mesh_3d(2, 2, 2)
    @test sum(b -> length(b.IDs_range), m3.boundaries) == 24
    m32 = test_mesh_2d(4, 4; float_type=Float32, integer_type=Int64)
    @test eltype(m32.face_area) == Float32
    @test eltype(m32.cell_faces) == Int64
end

@testset "built-in schemes pass test_scheme" begin
    for s ∈ (Upwind(), Linear(), LUST(), LUSTDC(), LUSTLU(), LinearUpwind(), LimitedLinearUpwind(),
             Bounded(Upwind()), Bounded(LinearUpwind()), Limited(LUSTLU()), Limited(LUSTDC()),
             Bounded(Limited(LUST())))
        test_scheme(s)
    end
end

# records results without printing or throwing, so failing schemes can be tested
mutable struct Quiet <: Test.AbstractTestSet
    results::Vector{Any}
end
Quiet(desc; kw...) = Quiet(Any[])
Test.record(ts::Quiet, r) = push!(ts.results, r)
Test.finish(ts::Quiet) = (Test.get_testset_depth() > 0 && Test.record(Test.get_testset(), ts); ts)
failures(ts::Quiet) = sum(failures, ts.results; init=0)
failures(r::Union{Test.Fail,Test.Error}) = 1
failures(r) = 0
failing(s) = failures(@testset Quiet "bad" begin test_scheme(s) end)

import XCALibre.Discretise: ConvectionScheme, face_weights, face_correction, has_correction
struct WeightsOff <: ConvectionScheme end
face_weights(::WeightsOff, face, flux) = (0.6one(flux), 0.6one(flux))
struct ConstantOff <: ConvectionScheme end
face_weights(::ConstantOff, face, flux) = face_weights(Upwind(), face, flux)
has_correction(::ConstantOff) = true
face_correction(::ConstantOff, face, flux, c) = one(flux)/100*c.φ_owner
struct Float64Weights <: ConvectionScheme end
face_weights(::Float64Weights, face, flux) = (1.0, 0.0)
struct UndeclaredGradient <: ConvectionScheme end # reads ∇φ without `requires`
face_weights(::UndeclaredGradient, face, flux) = face_weights(Upwind(), face, flux)
has_correction(::UndeclaredGradient) = true
face_correction(::UndeclaredGradient, face, flux, c) = c.∇φ_owner[1]*zero(flux)
struct NoWeights <: ConvectionScheme end
unstable_weight = 0.5 # a non-constant global: not inferred, allocates
struct NotInferred <: ConvectionScheme end
face_weights(::NotInferred, face, flux) = (unstable_weight*one(flux), (1 - unstable_weight)*one(flux))

@testset "test_scheme catches broken schemes" begin
    for s ∈ (WeightsOff(), ConstantOff(), Float64Weights(), UndeclaredGradient(), NoWeights(), NotInferred())
        @test failing(s) > 0
    end
end

end
