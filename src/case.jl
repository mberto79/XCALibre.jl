# NEW SECTION: bind checks of the parts of Physics (section 12.1), each error listing the valid choices

const _GIVES_T = "SensibleEnthalpy() or InternalEnergy() (TotalEnergy() with Godunov())"

"""
    check_physics(physics)

Checks the parts of `physics` against each other: a missing or mismatched part is an `ArgumentError` that
lists the valid choices.
"""
function check_physics(m::Physics)
    flow, mat, e = params(m.flow), params(m.material), params(m.energy)
    m.turbulence === nothing || params(m.turbulence) isa Laminar || flow !== nothing ||
        _refuse("a turbulence model needs a flow: give `flow = Incompressible()` or another flow")
    flow !== nothing && mat === nothing &&
        _refuse("$(nameof(typeof(flow)))() reads the viscosity and density of a material: give `material = Newtonian(...)`" *
            (flow isa AbstractCompressible ? " or `IdealGas(...)`" : ""))
    flow isa AbstractCompressible && !(mat isa IdealGas) &&
        _refuse("a $(nameof(typeof(flow)))() flow needs a material with an equation of state: give `material = IdealGas(...)`")
    flow isa AbstractMultiphase && !(mat isa TwoPhaseMixture) &&
        _refuse("a $(nameof(typeof(flow))) flow needs two phases: give `material = TwoPhaseMixture(...)`")
    ModelPhysics.compressible(flow) && !(e isa Union{SensibleEnthalpy,InternalEnergy,TotalEnergy}) &&
        _refuse("a $(nameof(typeof(flow)))() flow needs an energy model that gives T: $_GIVES_T")
    flow isa EFM && e !== nothing &&
        _refuse("a film flow (EFM) has no film energy model yet: give `energy = Isothermal()`")
    e isa Conduction && !(mat isa ConductingSolid) &&
        _refuse("Conduction() needs rho, cp and kappa from a material: give `material = ConductingSolid(...)`")
    mat isa IdealGas{<:Any,<:Sutherland} && e === nothing &&
        _refuse("Sutherland(...) reads T: give an energy model, $_GIVES_T")
    nothing
end

"""
    check_algorithm(physics, algorithm)

Checks that `algorithm` solves the part of `physics` it is built on and takes its energy model.
"""
function check_algorithm(m::Physics, algorithm)
    A = typeof(algorithm)
    part = _algorithm_part(m, Val(built_on(A)))
    e, total = params(m.energy), :rhoE ∈ writes(A)
    e isa TotalEnergy && !total && _refuse("TotalEnergy() is advanced by an algorithm that writes rhoE: use " *
        join(("$(nameof(B))()" for B ∈ components().algorithms if :rhoE ∈ writes(B)), " or ") *
        "; $(nameof(A)) takes SensibleEnthalpy() or InternalEnergy()")
    total && !(e isa TotalEnergy) && _refuse("$(nameof(A)) advances the total energy: give `energy = TotalEnergy()`")
    accepts(A, part) && return nothing
    valid = ["$(nameof(B))()" for B ∈ components().algorithms if built_on(B) === built_on(A) && accepts(B, part)]
    _refuse("$(nameof(A)) does not solve the $(nameof(typeof(part))) $(built_on(A)) part: " *
        (isempty(valid) ? "no algorithm on the driver does" : "use " * join(valid, " or ")))
end
_refuse(msg) = throw(ArgumentError(msg))
_algorithm_part(m, ::Val{:flow}) = params(m.flow)
_algorithm_part(m, ::Val{:energy}) = params(m.energy)
_algorithm_part(m, _) = nothing
