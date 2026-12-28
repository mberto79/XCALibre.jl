"""
    test_material(material; T=(300.0, 600.0), p=1e5)

Conformance tests of a material (`?AbstractMaterial` has the contract) at the temperatures `T` (the values given to
every field it reads: volume fractions for a `TwoPhaseMixture`) and pressure `p`. Checks:

- `fields` declares only properties (none solved), and a material that reads fields
  sets its varying properties from them in `derived!`, finite and positive;
- each law among its parameters reads what it declares and answers in the precision of its input;
- where it answers them, `temperature` inverts `enthalpy`, `specific_heat` is d`enthalpy`/dT,
  `psi` is ∂`density`/∂p and `sound_speed` is positive.
"""
function test_material(m::AbstractMaterial; T=(300.0, 600.0), p=1e5)
    @testset "test_material $(nameof(typeof(m)))" begin
        specs = ModelFramework.fields(m)
        @test specs isa NamedTuple && all(s -> s isa FieldSpec && !s.solved, specs)
        deps = _outside_names(m, specs)
        if !isempty(deps) || any(s -> !(s isa FieldSpec{ConstantScalar}), specs)
            mesh = test_mesh_2d(2, 2)
            own = getfield(ModelFramework.Declared(m, mesh), :fields) # constants set as at bind
            for t ∈ T
                read = NamedTuple{deps}(map(n -> (f = _read_field(n, mesh); f.values .= t; f), deps))
                foreach(f -> f isa Union{ScalarField,FaceScalarField} && (f.values .= 1), own) # a property the law does not set stays valid
                state = merge(own, read)
                region = Region(:test, mesh, Clock(Float64), state, (; schemes=(;), boundaries=(;)))
                ModelFramework.derived!(Driver.bind_component(m, region, own))
                @test all(f -> !(f isa Union{ScalarField,FaceScalarField}) || all(v -> isfinite(v) && v > 0, f.values), own)
            end
        end
        for law ∈ ModelPhysics.laws(m), t ∈ T
            x = map(_ -> t, ModelFramework.dependencies(law))
            @test law(x...) isa Float64 && isfinite(law(x...))
            @test law(Float32.(x)...) isa Float32
        end
        for t ∈ T
            if applicable(ModelPhysics.enthalpy, m, t)
                h = ModelPhysics.enthalpy(m, t)
                @test ModelPhysics.temperature(m, h) ≈ t
                δ = 1e-4t
                @test (ModelPhysics.enthalpy(m, t + δ) - ModelPhysics.enthalpy(m, t - δ))/2δ ≈
                    ModelPhysics.specific_heat(m, t) rtol=1e-6
            end
            if applicable(ModelPhysics.density, m, p, t)
                δ = 1e-4p
                @test (ModelPhysics.density(m, p + δ, t) - ModelPhysics.density(m, p - δ, t))/2δ ≈
                    ModelPhysics.psi(m, t) rtol=1e-6
                @test ModelPhysics.sound_speed(m, p, t) > 0
            end
        end
    end
end

# the fields of others that a material and its laws name
_outside_names(m, specs) = Tuple(n for n ∈ union(ModelFramework.dependencies(m), names_read(typeof(m)))
    if n !== :self && !haskey(specs, n) && !hasproperty(m, n))
# a name read as face values ends in f, the registry's convention (rhof, alphaf)
_read_field(n, mesh) = endswith(string(n), "f") ? FaceScalarField(mesh) : ScalarField(mesh)
