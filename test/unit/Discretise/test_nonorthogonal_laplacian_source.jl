# `Laplacian{Linear}` assembles only the orthogonal part E_f of each face area vector, and its
# `scheme_source!` returns zero, so the skew part T_f = S_f - E_f is dropped and nothing else in
# the assembly compensates. The matrix is therefore the exact operator plus an error of exactly
# -Sum_f nsign*flux*(T_f . grad(phi)), and `nonorthogonal_face_correction` is the explicit source
# that cancels it. Every pressure equation in the package is built as `- Laplacian(..) == - Src(..)`,
# so with that sign convention the corrected assembly must satisfy, for any field phi,
#
#     A*phi - b  ==  -Sum_{internal f} nsign * flux * (S_f . grad(phi))
#
# For phi = x and unit flux the right-hand side is a pure geometric sum over face area vectors,
# computed below from the mesh alone and so independent of everything the assembly does. This is
# what makes the test non-vacuous: the uncorrected assembly misses it by O(1e-3) on a skewed mesh,
# the corrected one matches to round-off, and the wrong sign would double the error rather than
# remove it.
#
# `discretise!` alone fills only internal-face and diagonal coefficients - boundary contributions
# come from `apply_boundary_conditions!`, which is deliberately not called - so the identity holds
# for every cell, not just interior ones, and needs no interior-cell selection.

using XCALibre
using LinearAlgebra
using Printf
using Test

# A skewed copy of a unit grid. The displacement is built from `sinpi`, which is exactly zero at
# integer arguments, so every boundary node stays exactly put: the domain is still the unit square
# and only interior nodes move.
function skewed_unv(grid, amplitude)
    lines = readlines(pkgdir(XCALibre, "examples", "0_GRIDS", grid))
    start = findfirst(l -> strip(l) == "2411", lines)
    start === nothing && error("no 2411 node block in $grid")
    i = start + 1
    moved = 0
    while i < length(lines)
        strip(lines[i]) == "-1" && break
        length(split(strip(lines[i]))) == 4 || break    # end of the node records
        x, y, z = parse.(Float64, split(strip(lines[i+1])))
        dx = amplitude*sinpi(3x)*sinpi(2y)
        dy = amplitude*sinpi(2x)*sinpi(3y)
        (dx == 0 && dy == 0) || (moved += 1)
        lines[i+1] = @sprintf("%25.16E%25.16E%25.16E", x + dx, y + dy, z)
        i += 2
    end
    file = joinpath(mktempdir(), "skewed_" * grid)
    write(file, join(lines, "\n")*"\n")
    return file, moved
end

# -Sum_{internal f} nsign*(S_f . gradphi) per cell, from the mesh geometry alone (unit flux).
function exact_internal_laplacian(mesh, gradphi)
    (; cells, cell_faces, cell_nsign, faces) = mesh
    out = zeros(_get_float(mesh), length(cells))
    for cID ∈ eachindex(cells), k ∈ cells[cID].faces_range
        face = faces[cell_faces[k]]
        out[cID] -= cell_nsign[k]*face.area*(face.normal ⋅ gradphi)
    end
    return out
end

# Assemble `- Laplacian{Linear}(flux, phi)` for phi = x with unit flux, then report how far the
# assembly sits from the exact internal-face Laplacian before and after the correction.
function nonorthogonal_laplacian_identity(mesh_file)
    mesh = UNV2D_mesh(mesh_file)
    backend = CPU()
    hardware = Hardware(backend=backend, workgroup=1024)
    mesh_dev = adapt(backend, mesh)

    phi = ScalarField(mesh_dev)
    for cID ∈ eachindex(mesh_dev.cells)
        phi.values[cID] = mesh_dev.cells[cID].centre[1]      # phi = x
    end
    gradphi = [1.0, 0.0, 0.0]
    grad = VectorField(mesh_dev)
    initialise!(grad, gradphi)                                # exact for phi = x

    flux = FaceScalarField(mesh_dev)
    flux.values .= one(eltype(flux.values))

    BCs = assign(region = mesh_dev, (
        phi = [Zerogradient(:left_wall), Zerogradient(:right_wall),
               Zerogradient(:bottom_wall), Zerogradient(:upper_wall)],
        ))
    config = Configuration(
        solvers = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-8,
            relax=1.0, rtol=1e-4, atol=1e-5),
        schemes = Schemes(laplacian = Linear),
        runtime = Runtime(iterations=1, write_interval=-1, time_step=1),
        hardware = hardware, boundaries = BCs)

    zero_source = ScalarField(mesh_dev)
    eqn = (
        - Laplacian{config.schemes.laplacian}(flux, phi)
        ==
        - Source(zero_source)
    ) → ScalarEquation(phi, config.boundaries.phi)

    discretise!(eqn, phi, config)
    Aphi = eqn.equation.A.parent*phi.values
    b_before = copy(eqn.equation.b)

    XCALibre.Solvers.nonorthogonal_face_correction(eqn, grad, flux, config)
    b_after = copy(eqn.equation.b)

    exact = exact_internal_laplacian(mesh_dev, gradphi)
    scale = maximum(abs, Aphi)
    source = b_after .- b_before
    return (
        uncorrected = maximum(abs, (Aphi .- b_before) .- exact)/scale,
        corrected   = maximum(abs, (Aphi .- b_after) .- exact)/scale,
        # the same source added with the opposite sign: doubles the error instead of removing it,
        # so this is what a sign slip would look like and the test can tell the two apart
        wrong_sign  = maximum(abs, (Aphi .+ source) .- exact)/scale,
        source      = maximum(abs, source)/scale,
        scale       = scale,
        )
end

orthogonal_file = pkgdir(XCALibre, "examples", "0_GRIDS", "laplace_unit_5by5.unv")
skewed_file, moved_nodes = skewed_unv("laplace_unit_5by5.unv", 0.06)
@test moved_nodes > 0                              # the perturbation really did something

ortho = nonorthogonal_laplacian_identity(orthogonal_file)
skew = nonorthogonal_laplacian_identity(skewed_file)

# On an orthogonal grid T_f is identically zero, so the correction must add nothing at all and
# `Laplacian{Linear}` is already exact. This guards against a correction that "fixes" the skewed
# case by injecting a term that does not belong.
@test ortho.source < 1e-14
@test ortho.uncorrected < 1e-12
@test ortho.corrected < 1e-12

# On the skewed grid the dropped term is a first-order error, and the correction removes it.
@test skew.uncorrected > 1e-3                      # the defect is present and large
@test skew.corrected < 1e-12                       # and the correction cancels it to round-off
@test skew.source > 1e-3                           # by supplying a source of that same size
@test skew.wrong_sign > 1.9*skew.uncorrected       # the sign is the cancelling one, not the doubling one

@info "non-orthogonal Laplacian source" orthogonal=ortho skewed=skew
