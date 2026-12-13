# Coding rules on src/: each count may only go down. Lower a budget when a change removes hits.
using XCALibre.Testing: check_conventions, CONVENTION_RULES

const CONVENTION_BUDGET = (
    abstractfloat_bound = 125, # the XVector Krylov methods keep theirs: Real is ambiguous with Krylov.jl
    generated = 16,
    hardware_argument = 474,
    mesh_read = 187, # from stage 2: no new reads
    hardware_unpack = 44,
    raw_launch = 3,
    untyped_lookup = 14,
)

@testset "coding rules" begin
    hits = check_conventions(pkgdir(XCALibre, "src"))
    for (rule, budget) ∈ pairs(CONVENTION_BUDGET)
        n = length(hits[rule])
        n > budget && @error "$rule: $n hits, budget $budget. $(CONVENTION_RULES[rule])" hits[rule]
        n < budget && @info "$rule: $n hits, lower the budget from $budget to $n"
        @test n <= budget
    end
    @testset "a clean file passes, each rule is caught" begin
        dir = mktempdir()
        clean = joinpath(dir, "clean.jl")
        write(clean, """
            struct Coeffs{T<:Real}
                a::T
            end
            update!(nut, k, omega) = foreach_cell(nut) do i
                nut[i] = k[i]/omega[i]
            end
            """)
        @test all(isempty, values(check_conventions(clean)))
        bad = joinpath(dir, "bad.jl")
        write(bad, """
            struct C{T<:AbstractFloat}
                a::T
            end
            @generated g(x) = :(x)
            f(phi, config) = phi
            function h(phi)
                (; backend, workgroup) = phi
                xcal_foreach(i -> i, phi, nothing)
                Dict{Symbol,Any}()
                phi.mesh
            end
            """)
        hits = check_conventions(bad)
        @test all(r -> length(hits[r]) == 1, keys(CONVENTION_RULES))
        @test hits[:hardware_argument] == [(bad, 5)]
    end
end
