* added: `NeumannFunction` now applies the face-normal gradient returned by its user function `g(coords, time, index)`, for scalar and vector fields, in every solver.
* fixed: `NeumannFunction` previously ignored its function and acted as a zero-gradient condition.
