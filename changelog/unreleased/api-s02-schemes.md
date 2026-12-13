* added: Schemes are given as instances, `Schemes(divergence=LinearUpwind(), laplacian=Corrected(), limiter=FaceBased())`; types such as `Upwind` are still accepted.
* added: `Bounded(s)` bounds any convection scheme; `Bounded(Upwind())` is `BoundedUpwind()`.
* added: A convection scheme is a type and a few methods (`face_weights`, `face_correction`, `has_correction`, `requires`), with no assembly or boundary-condition code; `check_scheme` names a missing method when the term is built. See `?ConvectionScheme` and `docs/templates/scheme_template.jl`.
* added: Bound gradients, `Grad(φ; mesh, scheme, limiter, bcs)`, with `grad!(∇φ)` (computes, then limits) and `limit!(∇φ)`.
* added: `FaceView(φ; mesh, bcs)` with `interpolate!` and `flux!`, and `Div(flux; mesh)` with `div!`.
* added: `XCALibre.Testing`: meshes built in memory (`test_mesh_2d`, `test_mesh_3d`), conformance tests for convection schemes (`test_scheme`) and the coding rules of the CI (`check_conventions`).
* changed: Gradient limiters no longer take the mesh, `FaceBased()` and `MFaceBased()`; `FaceBased(mesh)` is still accepted.
* changed: Boundary faces of a convection scheme with no boundary code of its own, such as `Bounded(LinearUpwind())`, take upwind values instead of raising a `MethodError`.
* changed: With a pressure limiter, the initial pressure gradient of the `CSIMPLE` solver is limited too.
* changed: Steady solvers pass the iteration number as a floating-point time to boundary-condition functions in gradient and face-value updates.
* changed: Results with `LUST` and the second-order schemes differ from 0.7.2 in the last digits (fused multiply-add order; identical with it disabled). Transient turbulent runs amplify this: after 20 steps of a k-omega SST test with second-order schemes, velocity differs by 4e-6 and eddy viscosity by 3e-3 (relative).
* deprecated: `Grad{S}(φ)`, `grad!(∇φ, φf, φ, bcs, time, config)`, `limit_gradient!` and `div!(φ, ψf)`; use `Grad(φ; mesh, ...)`, `grad!(∇φ)`, `limit!(∇φ)` and `div!(Div(ψf; mesh))`.
