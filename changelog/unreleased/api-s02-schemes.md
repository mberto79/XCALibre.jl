* added: Schemes are given as instances, `Schemes(divergence=LinearUpwind(), laplacian=Corrected(), limiter=FaceBased())`; types such as `Upwind` are still accepted.
* added: `Bounded(s)` bounds any convection scheme; `Bounded(Upwind())` is `BoundedUpwind()`.
* added: `Limited(s)` keeps the face value of any convection scheme between the upwind and downwind values; `LimitedLinearUpwind()` is `Limited(LinearUpwind())`.
* added: A convection scheme is a type with `face_weights` and, optionally, `face_correction`; `check_scheme` names a missing method. See `?ConvectionScheme`.
* added: Bound gradients, `Grad(φ; mesh, scheme, limiter, bcs)`, with `grad!(∇φ)` (computes, then limits) and `limit!(∇φ)`.
* added: `FaceView(φ; mesh, bcs)` with `interpolate!` and `flux!`, and `Div(flux; mesh)` with `div!`.
* added: `XCALibre.Testing`: meshes built in memory (`test_mesh_2d`, `test_mesh_3d`), conformance tests for convection schemes (`test_scheme`) and the coding rules of the CI (`check_conventions`).
* changed: Gradient limiters no longer take the mesh, `FaceBased()` and `MFaceBased()`; `FaceBased(mesh)` is still accepted.
* changed: Boundary faces of a convection scheme with no boundary code of its own, such as `Bounded(LinearUpwind())`, take upwind values instead of raising a `MethodError`.
* changed: With a pressure limiter, the initial pressure gradient of the `CSIMPLE` solver is limited too.
* changed: Steady solvers pass the iteration number as a floating-point time to boundary-condition functions in gradient and face-value updates.
* changed: Results with `LUST` and second-order schemes differ from 0.7.2 by fused multiply-add rounding, which transient turbulent runs amplify (relative 3e-3 in eddy viscosity after 20 steps).
* deprecated: `Grad{S}(φ)`, `grad!(∇φ, φf, φ, bcs, time, config)`, `limit_gradient!` and `div!(φ, ψf)`; use `Grad(φ; mesh, ...)`, `grad!(∇φ)`, `limit!(∇φ)` and `div!(Div(ψf; mesh))`.
