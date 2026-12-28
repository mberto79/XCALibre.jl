"""
    viscous_work(Uf::FaceView, stress, ∇U)

The work of the viscous stress `∇⋅(τ⋅U)` as a bound divergence: the force of the momentum's bound term `stress` through each face ([`StressFlux`](@ref))
times the velocity `Uf` there. Slip, symmetry and empty faces do no work.
"""
viscous_work(Uf::FaceView, stress, ∇U) = Div(@field(Uf ⋅ $(StressFlux(stress, ∇U))); mesh=mesh(∇U))
