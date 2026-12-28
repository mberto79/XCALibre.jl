supports(::Type{<:CPISO}, ::PredictedScheme) = true
supports(::Type{<:CPISO}, ::SteadyState) = false

@maths function iterate!((; U, p, rho, rhof, mdotf, nu, nut, gamma, energy, p_limits, inner_loops, self)::CPISO)
    first_pass(self) && integrate!(Time(rho) == -div(mdotf)) # the density of the momentum from continuity, with the first flux of the step
    U_eqn = Time(rho, U) + Divergence(mdotf, U) - ViscousStress(rho*(nu + nut), U) == 0
    b = weight(self)
    solve!(U_eqn; force=-grad(p; beside=b))

    # the pass linearises ρ about that of the state equation, ρ⁰ = ψp⁰, with the χ = ∂ρ/∂p of the energy model
    state_density!(self)
    χ = pressure_compressibility.(energy, compressibility(self), gamma)
    ρ⁰, p⁰, ρ⁰f, p⁰f, ∂ρ∂t = similar(rho), similar(p), similar(rhof), similar(rhof), similar(rho)
    ρ⁰ .= rho
    p⁰ .= p
    ρ⁰f .= rhof
    p⁰f .= p
    ∂ρ∂t .= ddt(rho)
    lo, hi = something(p_limits, (0, Inf))
    for i ∈ 1:inner_loops
        # p above a tenth of p⁰ keeps the linear density positive
        correct_pressure!(self, U_eqn, b, pressure_convected(self) ? χ : false, Time(χ, p; from=p⁰), ∂ρ∂t; bounds=(max(lo, p⁰/10), hi),
            memory=face_memory(self), final=last_pass(self) && i == inner_loops)
        rho .= ρ⁰ + χ*(p - p⁰)
        rhof .= ρ⁰f + χ*(p - p⁰f)
    end
end

# after a midpoint advance of ρ, ρU and ρh: the pressure of the state equation
@maths function advanced!((; p, rho, rhof, self)::CPISO)
    ψ = compressibility(self)
    p .= rho/ψ
    rhof .= ψ*p
end
