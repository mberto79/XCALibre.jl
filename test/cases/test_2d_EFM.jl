using XCALibre
# using CSV
# using CUDA # Uncomment to run on NVIDIA GPUs
# using AMDGPU # Uncomment to run on AMD GPUs

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS");
grid = "efm_CD1_1.unv";
mesh_file = joinpath(grids_dir, grid);

mesh = UNV2D_mesh(mesh_file, scale=0.001);

# Select backend and setup hardware
backend = CPU(); workgroup=1024
# backend = CUDABackend(); workgroup=32 # run on NVIDIA GPUs
# backend = ROCBackend() # run on AMD GPUs

hardware = Hardware(backend=backend, workgroup=workgroup);

mesh_dev = adapt(backend, mesh)

begin # Model Info
# Meredith et al. CD1 cases as reported in ASME GTP 143(4), Table 2.
# The table heading is "Q x 10^5 (m^3/s)", so the physical flow rate is
# table_Q * 1e-5 m^3/s. This scaling reproduces the reported Reynolds numbers.
function select_case(EFM_CASE)
    if EFM_CASE == 1
        inlet_flow_rate = 1.69e-5 # m^3/s
        ϕ  = 5
        θm = 75
        σ  = 0.069
        β  = 1
    elseif EFM_CASE == 5
        inlet_flow_rate = 3.76e-5 # m^3/s
        ϕ  = 90
        θm = 75
        σ  = 0.069
        β  = 1
    elseif EFM_CASE == 8
        inlet_flow_rate = 25.53e-5 # m^3/s
        ϕ = 90
        θm = 75
        σ  = 0.069
        β = 1
    else
        error("Unsupported EFM_CASE=$(EFM_CASE). Supported cases are 1, 5, and 8.")
    end

    return inlet_flow_rate, ϕ, θm, σ, β
end

EFM_CASE = 8
EFM_DT = 1e-4
EFM_ITERS = 50
EFM_WRITE_INTERVAL = -1
EFM_ADAPTIVE = true
EFM_MAX_CO = 0.1
EFM_MIN_SHRINK = 0.1
EFM_MAX_GROW = 1.2
inlet_width = 0.510; # m
mu = 0.001003; # Pa s
rho_l = 998.2; # kg/m3
nu = mu/rho_l;

inlet_flow_rate, ϕ, θm, σ, β = select_case(EFM_CASE)

g = 9.81
inlet_flow_per_width = inlet_flow_rate/inlet_width # m^2/s
gravity_tangential = g*sind(ϕ)
inlet_height = (3*nu*inlet_flow_per_width/gravity_tangential)^(1/3) # m, Nusselt estimate
inlet_rate = inlet_flow_per_width/inlet_height # m/s
U_inlet = inlet_rate.*[1.0, 0.0, 0.0];
gravity_vector = (g*sind(ϕ), 0.0, -g*cosd(ϕ))
case_reynolds = inlet_rate*inlet_height/nu

h_crit = 1e-10
h_floor = 1e-15

Δt = EFM_DT # 5e-5
end;

@info "EFM paper case setup" case=EFM_CASE inlet_flow_rate inlet_width inlet_flow_per_width inlet_height inlet_rate case_reynolds ϕ θm σ β

model = Physics(
    momentum=Momentum{EFM}(;
        σ=σ,
        β=β,
        θm=θm,
        gravity=gravity_vector,
    ),
    time = Transient(),
    fluid = Fluid{Incompressible}(; nu = nu, rho = rho_l),
    turbulence = RANS{Laminar}(),
    energy = Energy{Isothermal}(),
    domain = mesh_dev
);

BCs = assign(
    region=mesh_dev,
    (
        U = [
            Dirichlet(:inlet, U_inlet),
            # Extrapolated(:inlet),
            Extrapolated(:outlet),
            Wall(:inlet_sides, [0,0,0]),
            Extrapolated(:top_of_plate),
            Extrapolated(:side_1),
            Extrapolated(:side_2),
        ],
        h = [
            Dirichlet(:inlet, inlet_height),
            Extrapolated(:outlet),
            Extrapolated(:inlet_sides),
            Extrapolated(:top_of_plate),
            Extrapolated(:side_1),
            Extrapolated(:side_2)
        ]
    )
);

schemes = (
    U = Schemes(
        time=Euler,
        divergence=Upwind
    ),
    h = Schemes(
        time=Euler,
        divergence=LUST
    ),
);

solvers = (
    U = SolverSetup(
        solver      = Bicgstab(), # Options: Gmres()
        preconditioner = Jacobi(), # Options: NormDiagonal()
        convergence = 1e-11,
        relax       = 1.0,
        rtol = 0.0,
        atol = 1e-8
    ),
    h = SolverSetup(
        solver      = Bicgstab(), # Options: Cg(), Bicgstab(), Gmres()
        preconditioner = Jacobi(), # Options: NormDiagonal()
        convergence = 1e-11,
        relax       = 1.0,
        rtol = 0.0,
        atol = 1e-8
    )
);

time_stepping = if EFM_ADAPTIVE
    AdaptiveTimeStepping(
        dt=Δt,
        maxCo=EFM_MAX_CO,
        minShrink=EFM_MIN_SHRINK,
        maxGrow=EFM_MAX_GROW
    )
else
    Δt
end

runtime = Runtime(
    iterations=EFM_ITERS,
    time_step=time_stepping,
    write_interval=EFM_WRITE_INTERVAL
)

config = Configuration(
    solvers=solvers, schemes=schemes, runtime=runtime, hardware=hardware, boundaries=BCs);

GC.gc(true)
  
initialise!(model.momentum.U, [0,0,0]);
h_init = 0.0;
initialise!(model.momentum.h, h_init)

residuals = run!(model, config, inner_loops=2, progress=false);

h = model.momentum.h.values
@test all(isfinite, h)
@test all(>=(-1e-12), h)
@test maximum(h) < 2*inlet_height
@test mean(h) ≈ 4.58e-6 rtol = 0.02 # film Courant counts boundary-face flux (smaller adaptive dt over the 50 steps)
@test mean(model.momentum.U.x.values) ≈ 0.0263 rtol = 0.02
