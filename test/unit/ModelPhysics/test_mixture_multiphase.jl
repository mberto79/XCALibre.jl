using XCALibre
using StaticArrays
using Test

# Mean of non-zero entries (ignores untouched cells).
function mean_nonzero(v)
    s, n = 0.0, 0
    @inbounds for x in v
        if abs(x) > 1e-14
            s += x; n += 1
        end
    end
    n == 0 ? 0.0 : s / n
end

# Schiller-Naumann drag factor (Re<1000)
sn_factor(Re) = max(Re < 1000 ? 1 + 0.15*Re^0.687 : 0.0183*Re, 1.0)

# Closed-form Stokes terminal velocity
stokes_terminal(rho_d, rho_c, d, mu_c, g) = abs(g)*(rho_d - rho_c)*d^2 / (18*mu_c)

# Fixed-point Schiller-Naumann terminal velocity (Manninen buoyancy, dilute limit).
function sn_terminal_manninen(rho_d, rho_c, d, mu_c, g; tol=1e-12, itmax=500)
    tau_d = rho_d * d^2 / (18*mu_c)
    buoy = (rho_d - rho_c) / rho_d          # rho_m = rho_c in dilute limit
    u = stokes_terminal(rho_d, rho_c, d, mu_c, g)
    for _ in 1:itmax
        Re = rho_c*abs(u)*d/mu_c
        u_new = (tau_d / sn_factor(Re)) * buoy * abs(g)
        abs(u_new - u) < tol && return u_new
        u = u_new
    end
    return u
end

@testset "Mixture multiphase unit tests" begin
    rho_d, rho_c, mu_c, d, gmag = 2500.0, 1000.0, 1.0e-3, 2.0e-4, 9.81

    grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
    mesh = UNV2D_mesh(joinpath(grids_dir, "quad40.unv"), scale=0.001)
    backend = CPU(); workgroup = AutoTune()
    activate_multithread(backend)
    mesh_dev = adapt(backend, mesh)
    config = (hardware=Hardware(backend=backend, workgroup=workgroup),)

    @testset "blend_properties! linearity" begin
        alpha = ScalarField(mesh_dev)
        prop  = ScalarField(mesh_dev)

        initialise!(alpha, 0.0)
        XCALibre.Solvers.blend_properties!(prop, alpha, 1000.0, 1.225)
        @test all(prop.values .≈ 1.225)

        initialise!(alpha, 1.0)
        XCALibre.Solvers.blend_properties!(prop, alpha, 1000.0, 1.225)
        @test all(prop.values .≈ 1000.0)

        initialise!(alpha, 0.5)
        XCALibre.Solvers.blend_properties!(prop, alpha, 1000.0, 1.225)
        @test all(prop.values .≈ 0.5*(1000.0 + 1.225))
    end

    @testset "compute_DUmDt! with a dUdt jump" begin
        U      = VectorField(mesh_dev)
        U_prev = VectorField(mesh_dev)
        gradU  = Grad{Gauss}(U)
        DUmDt  = VectorField(mesh_dev)

        initialise!(U,      [0.0, 0.2, 0.0])
        initialise!(U_prev, [0.0, 0.1, 0.0])
        dt = 0.01
        XCALibre.Solvers.compute_DUmDt!(DUmDt, U, U_prev, gradU, dt, config)
        @test all(isapprox.(DUmDt.y.values, (0.2 - 0.1) / dt; rtol=1e-10))
    end

    @testset "compute_Ur!" begin
        alpha = ScalarField(mesh_dev)
        rho   = ScalarField(mesh_dev)
        Ur    = VectorField(mesh_dev)
        DUmDt = VectorField(mesh_dev)

        initialise!(alpha, 1.0 - 1e-3)
        XCALibre.Solvers.blend_properties!(rho, alpha, rho_c, rho_d)
        initialise!(Ur,    [0.0, 0.0, 0.0])
        initialise!(DUmDt, [0.0, 0.0, 0.0])

        g_vec = SVector{3,Float64}(0.0, -gmag, 0.0)
        tau_d = rho_d*d^2 / (18*mu_c)
        
        rho_c_f = ConstantScalar(rho_c)
        rho_d_f = ConstantScalar(rho_d)
        mu_c_f  = ConstantScalar(mu_c)
        tau_d_f = ConstantScalar(tau_d)

        for _ in 1:200  # picard iterate
            XCALibre.Solvers.compute_Ur!(Ur, alpha, rho, g_vec, DUmDt,
                                         rho_c_f, rho_d_f, mu_c_f, d, tau_d_f, config)
        end

        u_expected = sn_terminal_manninen(rho_d, rho_c, d, mu_c, gmag)
        @test maximum(abs, Ur.x.values) < 1e-10
        @test maximum(abs, Ur.z.values) < 1e-10
        @test isapprox(-u_expected, mean_nonzero(Ur.y.values); rtol=5e-2)
    end

    @testset "turbulent_dispersion!" begin
        alpha  = ScalarField(mesh_dev)
        Ur     = VectorField(mesh_dev)
        ∇alpha = Grad{Gauss}(alpha)
        initialise!(alpha, 0.5)
        initialise!(Ur, [1.0, 2.0, 3.0])

        XCALibre.Solvers.turbulent_dispersion!(Ur, alpha, ∇alpha, Laminar(nothing), 0.7, config)
        @test all(Ur.x.values .≈ 1.0)
        @test all(Ur.y.values .≈ 2.0)
        @test all(Ur.z.values .≈ 3.0)
    end

    # ∇⋅(α₁α₂ρ₁ρ₂/ρ Ur⊗Ur) of Ur = y along y in a uniform mixture: 2y α₁α₂ρ₁ρ₂/ρ
    @testset "stress of the drift" begin
        alphaf, rhof, rho1f, rho2f = ntuple(_ -> FaceScalarField(mesh_dev), 4)
        initialise!(alphaf, 0.8); initialise!(rho1f, rho_c); initialise!(rho2f, rho_d)
        initialise!(rhof, 0.8*rho_c + 0.2*rho_d)
        Urf, divJ = FaceVectorField(mesh_dev), VectorField(mesh_dev)
        Urf.y.values .= [f.centre[2] for f in mesh_dev.faces]
        XCALibre.Solvers.div_slip_outer!(divJ, alphaf, rhof, rho1f, rho2f, Urf, config)
        c = 0.8*0.2*rho_c*rho_d/(0.8*rho_c + 0.2*rho_d)
        @test divJ.y.values ≈ [2c*cell.centre[2] for cell in mesh_dev.cells]
        @test iszero(divJ.x.values)
    end
end

@testset "multiphase! keeps exact solutions" begin
    mesh = UNV2D_mesh(pkgdir(XCALibre, "examples/0_GRIDS/quad40.unv"), scale=0.001)
    hardware = Hardware(backend=CPU(), workgroup=1024)
    zg(patches...) = map(Zerogradient, patches)
    function flow(fluid_model, rho, mu; gravity, U0, alpha0, iterations, BCs, pref=nothing)
        model = Physics(time=Transient(), fluid=Fluid{Multiphase}(model=fluid_model,
            phases=(Phase(rho=1000.0, mu=mu), Phase(rho=rho, mu=mu)), gravity=Gravity(gravity)),
            turbulence=RANS{Laminar}(), energy=Energy{Isothermal}(), domain=mesh)
        s(solver) = SolverSetup(solver=solver, preconditioner=Jacobi(), convergence=1e-14,
            relax=1.0, rtol=0.0, atol=1e-12, itmax=5000)
        config = Configuration(solvers=(U=s(Bicgstab()), p_rgh=s(Cg()), alpha=s(Bicgstab())),
            schemes=(U=Schemes(time=Euler), p=Schemes(), p_rgh=Schemes(), alpha=Schemes(time=Euler)),
            runtime=Runtime(iterations=iterations, write_interval=-1, time_step=1e-3),
            hardware=hardware, boundaries=assign(region=mesh, BCs))
        initialise!(model.momentum.U, U0); initialise!(model.momentum.p, 0.0)
        initialise!(model.fluid.alpha, alpha0)
        run!(model, config; progress=false, pref=pref)
        model
    end

    # rho and rho*U are carried by one mass flux: a uniform velocity across the drift stays uniform
    @testset "a settling suspension carried along x" begin
        pair = construct_periodic(mesh, CPU(), :inlet, :outlet)
        closed = (zg(:bottom, :top)..., pair...)
        model = flow(Mixture(diameter=2.0e-4), 2500.0, 1e-3; gravity=[0.0, -9.81, 0.0], U0=[1.0, 0.0, 0.0],
            alpha0=0.8, iterations=5, pref=0.0,
            BCs=(U=[Slip(:bottom), Slip(:top), pair...], p_rgh=[closed...], alpha=[closed...]))
        @test maximum(model.fluid.alpha.values) - minimum(model.fluid.alpha.values) > 1e-4 # it settles
        @test maximum(abs, model.momentum.U.x.values .- 1) < 1e-6
    end

    # U = t Δp/(ρL) in every cell, those at the ends too
    @testset "a liquid between two fixed pressures: $(nameof(typeof(fluid_model)))" for fluid_model in
            (VOF(cAlpha=0.0, sigma=0.0), Mixture(diameter=2.0e-4))
        ends = zg(:inlet, :outlet)
        model = flow(fluid_model, 1.2, 1e-9; gravity=[0.0, 0.0, 0.0], U0=[0.0, 0.0, 0.0], alpha0=1.0, iterations=5,
            BCs=(U=[ends..., Slip(:bottom), Slip(:top)], alpha=[ends..., zg(:bottom, :top)...],
                p_rgh=[Dirichlet(:inlet, 8.0), Dirichlet(:outlet, 0.0), zg(:bottom, :top)...]))
        @test all(isapprox.(model.momentum.U.x.values, 5e-3*8.0/1000; rtol=1e-6))
    end
end
