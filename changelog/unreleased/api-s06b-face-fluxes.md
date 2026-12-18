* changed: `Corrected()` adds the non-orthogonal correction to every Laplacian at every assembly; `ncorrectors` adds pressure passes. Results change on non-orthogonal meshes (second order where `Orthogonal()` is not).
* changed: the explicit part of `ViscousStress` is a face flux from the current gradient of `U`; `transpose_stress!` is removed. Results change slightly (newest gradient, component order).
* changed: `multiphase!` accepts `ncorrectors`, and an interface at rest stays at rest on non-orthogonal meshes. Gravity, surface-tension and pressure face terms use the Laplacian's face distance, so multiphase results change.
* fixed: the multiphase momentum predictor applied surface tension with the wrong sign relative to the pressure equation.
* removed: `nonorthogonal_face_correction` (now part of assembly); `correct!`, `nonorthogonal_correction!` and `nonorthogonal_flux!` (unused).
* added: `FaceJump`, face jumps combined with face coefficients; a least-squares `Grad` of a jump, `corrected(∇J)` and `jump_flux` for face terms that difference cells as a Laplacian does.
* changed: `Equation(...; grad=∇)` uses `∇` for every term that reads the unknown's gradient, also the gradient of a jump balanced with the unknown.
* added: `dev(A)` and `dev2(A)`, the deviatoric parts of a tensor; `Dev`, `Dev2`, the viscous stress and the viscous work use them.
* added: `check_conventions` rules `matrix_leak`, `io_leak`, `geometry_leak` and `duplicate_definition`; `case_name` covers all of `src/`.
