* added: `faces_around(mesh)` gives all faces of a cell in one loop, those of the boundary too, so a new operator is a loop and one line.
* added: `share(response, face)`, the part of the cell value in the face value of a boundary response, for conditions with a face value of their own.
* changed: `Pointwise` is now `Formula`; `div!` replaces the internal `Div` object. Divergences and gradients are plain loops, up to three times faster.
* changed: The limiter of a field acts on the gradient of its convection scheme; diffusion corrections and the viscous stress read the gradient without it.
* fixed: Boundary conditions on cells that are not orthogonal to the boundary. With `LeastSquares` gradients a linear field is exact and diffusion is second order; it was first order.
* changed: On the CPU a thread that has finished its part of a loop helps the others; `CPU(static=true)` keeps fixed parts.
* added: `limited(limiter, G, i, φ, around)`, the limited gradient of one cell, for limiters of your own. A gradient and its limiter are one loop; `limiter_work` is gone.
* fixed: `ConjugateHeat` on cells oblique to the interface: the heat that one side sends is that of its own equation, for density-based gases too.
* added: `Schemes(interpolation=SkewCorrected())` takes the velocity to the centre of skewed faces. With `gradient=Midpoint()` the pressure drop on tetrahedra is within 0.3 % (was 9 %).
* changed: `Zerogradient` states an outlet: the face takes the value of the cell. At walls use `Wall`, `Slip`, `Symmetry` or `Neumann(patch, 0)`, more accurate on cells oblique to the boundary.
* fixed: Viscous dissipation is no longer set to zero in the cells beside `Slip` and `Symmetry` patches.
* added: `Schemes(gradient=LsqMidpoint())`, the midpoint gradient from a least-squares start in one pass. It costs less than `Midpoint()`, which is unchanged, and is exact for linear fields.
* changed: `Cg()` and `Bicgstab()` do all the work on a cell in one pass, and the components of a vector are solved together with one matrix. The iterates are the same.
* changed: The explicit flux of a face is evaluated once for its two cells, and a multigrid cycle takes one matrix product less on its finest level.
* fixed: An equation written with its rate on the other side, `-Time(φ) + ... == S`, was solved with the wrong sign of the rate.
* fixed: A scalar carried back into the domain through an `Outlet` has the value of the cell; it was zero with upwind schemes.
* fixed: `HeatConduction` with a heat capacity that follows the temperature and several passes in a time step: it conserves `ρcₚ ∂T/∂t`.
* fixed: A value made from a field whose condition is a function of time is made again as time moves, also when nothing else changed.
* fixed: Functions of a value as conditions of tensor components, implicit vector sources given as formulas on 2D meshes, and least-squares gradients beside `Empty` patches.
* fixed: Multigrid: matrices with very small or very large entries, the right-hand side of the second smoothing on coarse levels, and the Chebyshev polynomial, which was not the published one.
* fixed: Multigrid on a GPU: the coarsest matrix of a non-symmetric equation, and `MixedF32` on AMD and Intel devices.
* fixed: A checkpoint restarts a case whose linear solver or preconditioner has changed since; that equation starts afresh.
* fixed: The centroids and areas of concave cells of 2D meshes.
* fixed: `UNV2D_mesh` reads exponents written with `D`, blank lines and empty groups.
* fixed: The values of a formula at the nodes of the mesh, scalar or vector.
* fixed: The conductivity of `N2()`, `H2()` and `H2_para()` includes its critical enhancement, and the viscosity of hydrogen follows the 2022 erratum of its correlation.
* fixed: `HelmholtzEnergy` gives the unstable phase and `L_vap` at saturation, and accepts pressures above critical or below the triple point.
* fixed: `HelmholtzEnergy` accepts `Float32` input; the nitrogen equation of state has its published coefficients.
* fixed: `Diverged` no longer stops a run whose residuals are zero.
* fixed: `KOmegaLKE` treats cross diffusion as an explicit source, which keeps the ω matrix diagonal positive.
* fixed: The convective Courant number of a mesh one cell thick between `Empty` patches uses the cell length in its plane.
* changed: On distributed meshes `Cg()` and `Bicgstab()` with `Jacobi()` are the iterations of a serial run, on GPUs too. Other preconditioners, and given `petsc_options`, use PETSc.
* changed: `Bicgstab()` with `AMG()` suits equations with convection, such as the compressible pressure: its coarse levels stay accurate at shocks, with about a third fewer iterations.
* changed: `SmoothedAggregation()` smooths its interpolation for symmetric matrices only, unless `weight` is given. `NativeAMG(near_null=n)` sets the sweeps that shape the coarse levels.
* fixed: `U` of a `DriftFlux` flow is the velocity of the mass of the mixture throughout. It was that of the volume in the pressure equation, without the slip.
* changed: The drift of a `DriftFlux` flow takes each phase from the cell it comes from. A settled bed stays at rest.
* changed: `adjoint_gradient` of a flow factorises its system whenever that fits in the free memory. Above 50 000 unknowns it took iterations, minutes in place of seconds.
