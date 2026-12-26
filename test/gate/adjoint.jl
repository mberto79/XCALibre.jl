# The adjoint of an equation with explicit terms: the reverse pass of Enzyme through the residual, against dual numbers.
include(joinpath(@__DIR__, "transport_case.jl"))
using Enzyme
using XCALibre.Equations: residual!, product!

const SKEWED = on(test_mesh_2d(12, 12; jitter=0.2))
# conditions with numbers, a function and another field, none of them differentiated
const CONDITIONS = (phi=[Dirichlet(:left, 1.5), InletOutlet(:right, 0.3), Robin(:bottom, a=1.0, b=0.5, value=0.4),
    DirichletFunction(:top, let c = 0.7; (x, t, i) -> x[1] > 0.5 ? c*mod(t, c) : floor(t) end)],)
const UPWIND = Schemes(divergence=LinearUpwind()) # reads the gradient, as the non-orthogonal correction does
equation(p; kw...) = (r = transport(p, SKEWED; kw...).regions.main; SI.prepare_boundaries!(r); only(r.equations))

if TB.name === :mpi
    @testset "refused on ranks" begin
        @test contains(errmsg(() -> residual_transpose(equation(P0))), "distributed")
    end
else
    # off the CPU the limiter, whose pass has all that the others have and a kernel of its own
    @testset "⟨w, J v⟩ = ⟨Jᵀ w, v⟩: $name" for (name, schemes) ∈ on_device([
            ("LinearUpwind", UPWIND),
            ("limited gradient", Schemes(divergence=LinearUpwind(), limiter=CellBased()))], 2:2)
        x = getindex.(SKEWED.cells.centre, 1)
        φ, v, w = x .^ 2, sin.(7 .* x), cos.(5 .* x)
        D = ForwardDiff.Dual{:p}
        d = equation([D(q, 0.0) for q ∈ P0]; schemes, boundaries=CONDITIONS)
        d.unknown.values .= D.(φ, v)
        Jv = ForwardDiff.partials.(residual!(zero(d.unknown), d).values, 1)
        e = equation(P0; schemes, boundaries=CONDITIONS)
        e.unknown.values .= φ
        W, JᵀW = zero(e.unknown), zero(e.unknown)
        W.values .= w
        Jᵀ = residual_transpose(e)
        for _ ∈ 1:2 # the second pass starts from the shadows of the first
            product!(JᵀW, Jᵀ, W)
            @test dot(JᵀW.values, v) ≈ dot(w, Jv) rtol=1e-11
        end
        @test Array(e.unknown.values) == Array(φ)
    end
end

if TB.name === :cpu
    @testset "the gradient equals that of forward mode: $name" for (name, relaxation, relax) ∈ [
            ("as solved", DiagonalDominance(), 1.0), ("relaxed explicitly", FieldRelaxation(), 0.8)]
        kw = (schemes=UPWIND, relaxation, setup=tight(; relax), time=Steady(iterations=200, stop_when=Converged(1e-11)))
        @test adjoint_gradient(p -> transport(p, SKEWED; kw...), energy, P0) ≈ gradient(p -> J(p, SKEWED; kw...), P0) rtol=1e-9
    end
    @testset "refused with a reason" begin
        boundaries = (phi=[Dirichlet(:left, 1.5), Extrapolated(:right), Zerogradient(:bottom), Zerogradient(:top)],)
        @test contains(errmsg(() -> residual_transpose(equation(P0; boundaries))), "Extrapolated")
    end
end
