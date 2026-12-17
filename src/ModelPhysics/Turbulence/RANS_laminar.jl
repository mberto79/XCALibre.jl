export Laminar

# Model type definition (hold fields)
"""
    Laminar <: AbstractTurbulenceModel

Laminar model definition for physics API.
"""
struct Laminar{SF} <: AbstractDummyTurbulenceModel
    nut::SF
end 
Adapt.@adapt_structure Laminar

# Model type definition (hold equation definitions and internal data)
struct LaminarModel{S1}
    state::S1 # required field for all turbulence models
end 
Adapt.@adapt_structure LaminarModel

# Model API constructor (pass user input as keyword arguments and process if needed)
RANS{Laminar}() = begin # Empty constructor
    args = (); ARG = typeof(args)
    RANS{Laminar,ARG}(args)
end

LES{Laminar}() = begin # Empty constructor
    args = (); ARG = typeof(args)
    LES{Laminar,ARG}(args)
end

# Functor as constructor (internally called by Physics API): Returns fields and user data
(model::RANS{Laminar, ARG})(mesh) where ARG = begin
    nut = ConstantScalar(mesh)
    Laminar(nut)
end

(model::LES{Laminar, ARG})(mesh) where ARG = begin
    nut = ConstantScalar(mesh)
    Laminar(nut)
end

# Model initialisation
"""
    function initialise(
        turbulence::Laminar, model::Physics{T,F,SO,M,Tu,E,D,BI}, mdotf, peqn, config; region
        ) where {T,F,SO,M,Tu,E,D,BI}
    return LaminarModel(), config
end

Initialisation of turbulent transport equations.

### Input
- `turbulence` -- turbulence model.
- `model`  -- Physics model defined by user.
- `mdtof`  -- Face mass flow.
- `peqn`   -- Pressure equation.
- `config` -- Configuration structure defined by user with solvers, schemes, runtime and 
          hardware structures set.

### Output
- `LaminarModel()`  -- Turbulence model structure.

"""
function initialise(
    turbulence::Laminar, model::Physics{T,F,SO,M,Tu,E,D,BI}, mdotf, peqn, config; region
    ) where {T,F,SO,M,Tu,E,D,BI}
    state = ModelState((), true) # stores residual and convergence information
    return LaminarModel(state), config
end

# Model solver call (implementation)
"""
    turbulence!(rans::LaminarModel, model, S, time, config)

Nothing to solve for laminar flow.
"""
turbulence!(rans::LaminarModel, model::Physics, S, time, config) = nothing
