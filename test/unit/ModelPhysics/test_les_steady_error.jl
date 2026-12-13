using XCALibre
using Test

@testset "LES models refuse a steady time model" begin
    mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "backwardFacingStep_10mm.unv"), scale=0.001)
    physics(time, turbulence) = Physics(time=time, fluid=Fluid{Incompressible}(nu=1e-3),
        turbulence=turbulence, energy=Energy{Isothermal}(), domain=mesh)

    for les ∈ (LES{Smagorinsky}(), LES{WALE}(), LES{KEquation}(), LES{Laminar}())
        @test_throws ArgumentError physics(Steady(), les)
        @test physics(Transient(), les) isa Physics
    end
    @test physics(Steady(), RANS{Laminar}()) isa Physics
end
