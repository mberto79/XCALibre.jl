* added: `faces_around(mesh)` gives all faces of a cell in one loop, those of the boundary too, so a new operator is a loop and one line.
* added: `share(response, face)`, the part of the cell value in the face value of a boundary response, for conditions with a face value of their own.
* changed: `Pointwise` is now `Formula`; `div!` replaces the internal `Div` object. Divergences and gradients are plain loops, up to three times faster.
* changed: The limiter of a field acts on the gradient of its convection scheme; diffusion corrections and the viscous stress read the gradient without it.
* fixed: Boundary conditions on cells that are not orthogonal to the boundary: a linear field is exact and diffusion is second order up to the boundary.
* changed: On the CPU a thread that has finished its part of a loop helps the others; `CPU(static=true)` keeps fixed parts.
* added: `limited(limiter, G, i, φ, around)`, the limited gradient of one cell, for limiters of your own. A gradient and its limiter are one loop; `limiter_work` is gone.
* fixed: Reversed flow at an `Outlet`, `ConjugateHeat` beside a density-based gas, and interfaces of equations with a gradient convection scheme, on cells oblique to the boundary.
