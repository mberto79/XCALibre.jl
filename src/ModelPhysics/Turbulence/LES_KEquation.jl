export KEquation

"""
    KEquation(; ck=0.094, ce=1.048)

One-equation LES model: a transport equation for the subgrid kinetic energy `k`, `nut = ck Δ √k`. Owns `k`
(solved), `nut` and `nutf`.
"""
@kwdef struct KEquation{T} <: AbstractLESModel
    ck::T = 0.094
    ce::T = 1.048
end

fields(::KEquation) = (
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    nutf = face_values(FaceScalarField, :nut; units=SI.kinematic_viscosity),
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
)

@maths function update!((; k, nut, U, rho, nu, mdotf, ce, filter_width)::KEquation)
    G = grad(U)
    solve!(Time(rho, k) + Divergence(mdotf, k) - Laplacian(rho*(nu + nut), k) + Si(rho*ce*sqrt(k)/filter_width, k) + Si(2/3*rho*tr(G), k) ==
        rho*nut*2*magsqr(dev(symm(G))))
end

@maths derived!((; k, nut, ck, filter_width)::KEquation) = nut .= ck*filter_width*sqrt(max(k, 0))
