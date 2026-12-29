# NEW SECTION: the weight of a fluid, balanced on the faces with its pressure

# gravity acts the same on both sides of rotational `Periodic` patches only along their axis
function checked_gravity(mesh, g)
    global_any(!keeps(mesh, g), mesh) && throw(ArgumentError("the gravity $(Tuple(g)) is not along the axis of the rotational " *
        "`Periodic` patches: the flow is not periodic"))
    g
end

# ρg⋅n on the faces, none without gravity: between two cells with their mean density, so that it is the difference of the hydrostatic pressures of a density
# that is linear between them
@maths function weight((; p, gravity, centre, self)::PressureBasedAlgorithm)
    isnothing(gravity) && return false
    g = once(checked_gravity, mesh(self.region), gravity)
    driving_force(weighed_density(self)*normal_gradient(g ⋅ centre), p)
end
@maths weighed_density((; rho, rhof)::PressureBasedAlgorithm) = mean(rho; scheme=Midpoint(), boundary=rhof)
# where the pressure of a flow of constant density is less its hydrostatic part at Tref (Boussinesq)
@maths weighed_density((; T, Tref, beta)::IncompressibleFamily) = mean(beta*(Tref - T); scheme=Midpoint())
