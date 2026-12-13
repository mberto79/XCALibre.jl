# value_type, mesh-free components and initialise! from a function of the cell centre
@testset "fields" begin
    grid = joinpath(pkgdir(XCALibre), "examples/0_GRIDS/quad.unv")
    for TF ∈ (Float64, Float32)
        mesh = convert_mesh_float(UNV2D_mesh(grid), TF)
        s, fs = ScalarField(mesh), FaceScalarField(mesh)
        v, t = VectorField(mesh), TensorField(mesh)
        @testset "value_type $TF" begin
            @test value_type(mesh) === TF
            @test value_type(s) === TF && value_type(fs) === TF
            @test value_type(v) === TF && value_type(t) === TF
            @test value_type(ConstantScalar(mesh)) === TF
            @test value_type(s.values) === TF
            @test @inferred(value_type(v)) === TF
        end
        @testset "components hold no mesh $TF" begin
            @test s.mesh === mesh && v.mesh === mesh && t.mesh === mesh
            @test v.x.mesh === () && v.z.mesh === () && t.xx.mesh === () && t.zz.mesh === ()
            @test FaceVectorField(mesh).y.mesh === ()
        end
        @testset "initialise! from a function $TF" begin
            initialise!(s, (x, y, z) -> 2x + y)
            initialise!(v, (x, y, z) -> SVector{3}(x, y, z))
            centres = [c.centre for c ∈ mesh.cells]
            @test s.values == [TF(2c[1] + c[2]) for c ∈ centres]
            @test v.x.values == [c[1] for c ∈ centres] && v.y.values == [c[2] for c ∈ centres]
        end
    end
end
