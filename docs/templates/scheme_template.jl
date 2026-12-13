# A new convection scheme: copy this file, rename QUICK, replace the maths, run it.
# The whole contract is in `?ConvectionScheme`; XCALibre's CI runs this file (test/unit/test_templates.jl).
using XCALibre
using XCALibre.Testing
import XCALibre: face_weights, face_correction, has_correction, requires

# QUICK: quadratic upwind face value as upwind weights plus a deferred correction from the
# upwind-cell gradient, ``\phi_f = \phi_C + \frac{3}{8}(\phi_D - \phi_C) + \frac{1}{8}\nabla\phi_C \cdot \mathbf{d}_{CD}``
struct QUICK <: ConvectionScheme end

requires(::QUICK) = (CellGradient(),)

@inline face_weights(::QUICK, face, flux) = face_weights(Upwind(), face, flux)

has_correction(::QUICK) = true

@inline function face_correction(::QUICK, face, flux, c)
    # upwind (C) and downwind (D) cells, by the direction of the flux: one gradient is loaded
    φC, φD, ∇φC, dCD = flux ≥ 0 ?
        (c.φ_owner, c.φ_neighbour, c.∇φ_owner, face.dPN) :
        (c.φ_neighbour, c.φ_owner, c.∇φ_neighbour, -face.dPN)
    (3*(φD - φC) + reconstruct(∇φC, dCD))/8      # QUICK face value minus the upwind value
end

# contract, consistency, assembly and order on in-memory meshes, in Float64 and Float32
test_scheme(QUICK())
test_scheme(Bounded(QUICK()))

# in a case: Schemes(divergence=QUICK()) for any field, e.g. schemes = (U = Schemes(divergence=QUICK()), ...)
