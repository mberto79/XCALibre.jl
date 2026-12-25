* added: derivatives of a run with ForwardDiff.jl: `Simulation(...; value_type=typeof(p))` carries dual numbers through the case, the linear solves staying in plain numbers.
* added: `adjoint_gradient(case, objective, p)`, the gradient of a steady linear case by the discrete adjoint.
* added: `linsolve_transpose!(λ, eqn, g)`, the solve with the transposed matrix of an equation, serial and through PETSc.
* added: `with_value_type(mesh, T)`, a number type for the fields apart from that of the geometry.
