export Production

"""
    Production(rho, field)
    Production(field)

The production of a transported quantity per unit mass (`Pk` of the k equation), the source `rho field`: a wall function
sets `field` in its cells before each assembly.
"""
struct Production{R,F,S} <: AbstractSourceTerm
    rho::R
    field::F
    sign::S
end
Adapt.@adapt_structure Production
Production(rho, f) = Production(rho, f, 1)
Production(f) = Production(ConstantScalar(one(value_type(f))), f)
source_field(s::Production) = Pointwise(*, s.rho, s.field)
