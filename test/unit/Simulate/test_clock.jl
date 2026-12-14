# Clock (host) and StepData (its isbits copy for kernels)
@testset "Clock and StepData" begin
    c = Clock(Float32; time=1, dt=0.5)
    @test c isa Clock{Float32} && c.step == 0 && c.taken == 0 && c.pass == 1
    s = StepData(c)
    @test isbits(s) && s.rdt == 2f0 && s.time == 1f0 && s.t_eval == s.time
    @test StepData(Clock()).rdt == 0.0
end

@testset "bound gradients read the region clock" begin
    mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "quad40.unv"), scale=0.001)
    phi = ScalarField(mesh)
    bcs = assign(region=mesh, (phi=[DirichletFunction(:inlet, (x, t, i) -> 3t), Zerogradient(:outlet),
        Zerogradient(:bottom), Zerogradient(:top)],)).phi
    inlet = mesh.boundaries[boundary_index(mesh.boundaries, :inlet)].IDs_range
    region = Region(:main, mesh, Clock(), (; phi), nothing)
    g = Grad(phi; region, bcs)
    @test g.clock === region.clock && g.mesh === mesh
    for t ∈ (0.5, 2.0)
        region.clock.time = t
        grad!(g)
        @test all(==(3t), g.buffer.values[inlet])
    end
end
