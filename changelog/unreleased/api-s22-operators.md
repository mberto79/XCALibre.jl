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
