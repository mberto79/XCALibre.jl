* added: `launch!`, `foreach_cell` and `foreach_face` run a kernel or a function on every cell or face, on CPU and GPU, without passing the mesh to the kernel.
* added: `value_type(x)` gives the floating-point type of a mesh, field or array.
* changed: `grad!` exchanges each gradient once on distributed meshes, and tensor fields as one message; laminar SIMPLE needs 6 halo exchanges per iteration instead of 8.
* changed: CPU kernels compile one variant, so the first run after loading is several times faster.
* changed: The CPU result of the explicit viscous-stress term with a cell viscosity changes by up to 1e-10 relative, from a different fused multiply-add order.
* changed: The workgroup size in `Hardware` applies inside `run!` only.
* changed: `initialise!(field, f)` raises an error when `f` captures a mesh or a variable reassigned after capture.
* removed: The `store_mesh` keyword of `ScalarField` and `FaceScalarField`.
* removed: `explicit_relaxation!` is no longer exported; use `relax!`.
* deprecated: `xcal_foreach(f, arr, config)`; use `foreach_cell(f, arr)`.
