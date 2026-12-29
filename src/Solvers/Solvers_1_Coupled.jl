export Coupled

"""
    Coupled(; pref=nothing, rtol=0.3, itmax=50, memory=15, flux_memory=nothing)

Coupled pressure–velocity solution of incompressible flow, steady or transient: each pass linearises the convection and solves
momentum and continuity together for `U` and `p`, with the Rhie–Chow face flux implicit in both, by a flexible Krylov method to
a reduction `rtol` of the residual, in at most `itmax` iterations. Its preconditioner is a momentum solve and two pressure
solves with the settings `solvers.U` and `solvers.p`, each approximate (`rtol` of 0.1 to 0.3).

A steady run needs far fewer passes than `SIMPLEC` and gains with the size of the mesh: give `U` a relaxation close to one
(`relax=0.99`) and an `AMG()` preconditioner for both solves. The pressure takes no relaxation (`relax=1`). A transient run
solves each step as tightly as `rtol` asks, without a splitting error: give `rtol=1e-3` or less with one pass per step.

`pref`: pressure in cell 1 for cases with no fixed-pressure boundary; `memory`: iterations between restarts, each keeping two
vectors of `U` and `p`. `flux_memory`, in a transient
run: how much of its old flux a face keeps, a [`FluxMemory`](@ref) (default: none for an LES model, full otherwise). The solution
is that of `SIMPLE` and `PISO`.
"""
@kwdef struct Coupled{P,Y<:Union{Nothing,FluxMemory}} <: AbstractAlgorithm
    pref::P = nothing
    rtol::Float64 = 0.3
    itmax::Int = 50
    memory::Int = 15
    flux_memory::Y = nothing
end

built_on(::Type{<:Coupled}) = :flow
accepts(::Type{<:Coupled}, fluid) = fluid isa Incompressible
supports(::Type{<:Coupled}, ::PredictedScheme) = true
restart_flux(solver::Bound{<:Coupled}) = solver.phif

@maths function iterate!((; U, p, phif, nu, nut, pref, rtol, itmax, memory, self)::Coupled)
    U_eqn = Time(U) + Divergence(phif, U) - ViscousStress(nu + nut, U) == 0
    solve_with_pressure!(U_eqn, p, phif; force=weight(self), reference=pref, memory=face_memory(self), rtol, itmax, restart=memory)
end
