# launch!, foreach_cell, field broadcast, KernelView and the capture check
using XCALibre.Multithread: _bad_type, with, Adapt
using KernelAbstractions

@kernel function _test_axpy!(y, a, x)
    i = @index(Global)
    @inbounds y[i] = a*x[i] + y[i]
end

@kernel function _test_vec!(U, ∇p, rD)
    i = @index(Global)
    @inbounds U[i] = rD[i]*∇p[i]
end

@testset "launch layer" begin
    mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre), "examples/0_GRIDS/quad.unv"))
    n = length(mesh.cells)

    @testset "KernelView strips the mesh" begin
        s, v, t = ScalarField(mesh), VectorField(mesh), TensorField(mesh)
        fs = FaceScalarField(mesh)
        @test Adapt.adapt(KernelView(), s).mesh === ()
        @test Adapt.adapt(KernelView(), s).values === s.values
        @test Adapt.adapt(KernelView(), v).mesh === () && Adapt.adapt(KernelView(), v).x.mesh === ()
        @test Adapt.adapt(KernelView(), t).mesh === () && Adapt.adapt(KernelView(), t).zz.values === t.zz.values
        @test Adapt.adapt(KernelView(), fs).mesh === ()
        ∇p = Grad{Gauss}(s)
        @test Adapt.adapt(KernelView(), ∇p) isa VectorField{<:Any,<:Any,<:Any,Tuple{}}
    end

    @testset "foreach_cell and foreach_face" begin
        a, b = ScalarField(mesh), ScalarField(mesh)
        a.values .= 1:n
        foreach_cell(b) do i
            b[i] = 2a[i]
        end
        @test b.values == 2 .* a.values
        U = VectorField(mesh)
        foreach_cell(U) do i
            U[i] = SVector(a[i], -a[i], 0.0)
        end
        @test U.x.values == a.values && U.y.values == -a.values
        ff = FaceScalarField(mesh)
        foreach_face(ff) do f
            ff[f] = f
        end
        @test ff.values == 1:length(mesh.faces)
        for settings ∈ (LaunchSettings(cpu=0), LaunchSettings(cpu=7), LaunchSettings(static=true))
            b.values .= 0
            with(() -> foreach_cell(i -> (b[i] = a[i]), b), LAUNCH => settings)
            @test b.values == a.values
        end
    end

    @testset "launch!" begin
        x, y = ScalarField(mesh), ScalarField(mesh)
        x.values .= 1; y.values .= 2
        launch!(_test_axpy!, n, y, 3.0, x)
        @test all(==(5.0), y.values)
        p, rD, U = ScalarField(mesh), ScalarField(mesh), VectorField(mesh)
        ∇p = Grad{Gauss}(p)
        ∇p.result.x.values .= 1; rD.values .= 2
        launch!(_test_vec!, n, U, ∇p, rD)
        @test all(==(2.0), U.x.values) && all(==(0.0), U.y.values)
        @test_throws ArgumentError launch!(_test_axpy!, n, 1.0, 2.0)
    end

    @testset "field broadcast" begin
        p, rD = ScalarField(mesh), ScalarField(mesh)
        U, Hv = VectorField(mesh), VectorField(mesh)
        ∇p = Grad{Gauss}(p)
        Hv.x.values .= 1:n; Hv.y.values .= 2; ∇p.result.x.values .= 3; rD.values .= 0.5
        @. U = Hv - rD*∇p
        @test U.x.values == Hv.x.values .- 0.5 .* 3 && all(==(2.0), U.y.values)
        rD .= 1.5
        @test all(==(1.5), rD.values)
        p .= rD .* 2 .+ 1
        @test all(==(4.0), p.values)
        @test_throws DimensionMismatch p .= FaceScalarField(mesh)
        bc!(U, Hv, rD, ∇p) = (@. U = Hv - rD*∇p; nothing)
        bc!(U, Hv, rD, ∇p)
        @test @allocated(bc!(U, Hv, rD, ∇p)) <= 512
    end

    @testset "capture check" begin
        b = ScalarField(mesh)
        function boxed(b)
            x = 1.0
            x = 2.0
            foreach_cell(i -> (b[i] = x), b)
        end
        meshcap(b, mesh) = foreach_cell(i -> (b[i] = mesh.cells[i].volume), b)
        @test_throws "Core.Box" boxed(b)
        @test_throws "captures `mesh`" meshcap(b, mesh)
        @test_throws "Mesh2" launch!(_test_axpy!, n, b, 1.0, mesh)
        ok = Adapt.adapt(KernelView(), (b, 1.0))
        @test !_bad_type(typeof(ok), 0)
        @test _bad_type(typeof((b,)), 0) # a field that still carries its mesh is refused
        good(b) = check_kernel_args((Adapt.adapt(KernelView(), b),))
        good(b)
        @test @allocated(good(b)) == 0
    end

    @testset "allocations no higher than xcal_foreach" begin
        a, b = ScalarField(mesh), ScalarField(mesh)
        config = (; hardware = Hardware(backend=CPU(), workgroup=LaunchSettings().cpu))
        old(a, b, config) = (av = a.values; bv = b.values; xcal_foreach(i -> (bv[i] = av[i]), bv, config))
        new(a, b) = foreach_cell(i -> (b[i] = a[i]), b)
        old(a, b, config); new(a, b)
        @test @allocated(new(a, b)) <= @allocated(old(a, b, config))
    end

    @testset "launch settings" begin
        @test LAUNCH[] == LaunchSettings()
        hw = Hardware(backend=CPU(static=true), workgroup=AutoTune())
        with_launch(hw) do
            @test LAUNCH[] == LaunchSettings(0, LaunchSettings().gpu, true)
        end
        @test launch_settings(CPU(), 64) == LaunchSettings(64, LaunchSettings().gpu, false)
        @test LAUNCH[] == LaunchSettings()
    end
end
