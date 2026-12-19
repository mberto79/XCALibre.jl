# user-script gradient, limiter and divergence forms of 0.7.2, kept until 0.8.0
Calculate.Grad{S}(phi::Union{ScalarField,VectorField}) where S<:GradientScheme =
    Calculate.Grad(phi; mesh=_legacy_mesh(phi), scheme=S(), bcs=Calculate.Prefilled())
Calculate.Grad{S}(phif::FaceScalarField) where S<:GradientScheme =
    Calculate.Grad(phif; mesh=_legacy_mesh(phif), scheme=S(), bcs=Calculate.Prefilled(), buffer=phif)
Calculate.grad!(∇::Calculate.Grad, phif, phi, BCs, time, config) = Calculate._grad!(∇, phif, phi, BCs, time, config)
Calculate.grad!(∇::Calculate.Grad, phif, phi, time, config) = Calculate._grad!(∇, phif, phi, time, config)
Calculate.grad!(∇::Calculate.Grad{Gauss}, phif, config) =
    (Calculate.green_gauss!(∇, phif, config); Calculate.exchange!(∇.mesh, ∇.result))
export limit_gradient!
limit_gradient!(lim::GradientLimiter, ∇F, F, config) = limit!(lim, ∇F, F, limiter_work(lim, ∇F.mesh))
limit_gradient!(::Nothing, ∇F, F, config) = nothing
Calculate.div!(phi::ScalarField, psif::Union{FaceScalarField,FaceVectorField}) = Calculate._div!(phi, psif, _legacy_mesh(phi))
Calculate.div!(phi::ScalarField, psif::Union{FaceScalarField,FaceVectorField}, config) = Calculate._div!(phi, psif, _legacy_mesh(phi))
# exported upwind and van Leer face values of 0.7.2, kept until 0.8.0
export interpolate_upwind!, interpolate_vanleer!
interpolate_upwind!(phif, phi, mdotf, config) = interpolate!(_legacy_mesh(phi), phif, phi, Upwind(), mdotf, ())
interpolate_vanleer!(phif, phi, grad, mdotf, config) = interpolate!(_legacy_mesh(phi), phif, phi, TVD(VanLeer()), mdotf, (); grad)
