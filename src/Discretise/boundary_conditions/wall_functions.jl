# NEW SECTION: log-law relations at the first cell

ω_vis(nu, y, beta1) = 6*nu/(beta1*y^2)
ω_log(k, y, cmu::T, kappa) where T = sqrt(k)/(cmu^T(0.25)*kappa*y)
y_plus(k, nu, y, cmu::T) where T = cmu^T(0.25)*y*sqrt(k)/nu
mag(vector) = sqrt(vector[1]^2 + vector[2]^2 + vector[3]^2)
nut_wall(nu, yplus, kappa, E::T) where T = max(nu*(yplus*kappa/log(max(E*yplus, T(1.0 + 1e-4))) - one(T)), zero(T))

import XCALibre.Mesh: wall_normal_distance
@inline wall_normal_distance(face::BoundaryFace) = face.delta

# parallel velocity difference over the wall distance
sngrad(Ui, Uw, delta, normal) = tangential(Ui - Uw, normal)/delta

# NEW SECTION: KWallFunction, the production in the wall cell

dependencies(::Type{<:KWallFunction}) = (rho=:rho, U=:U, Uf=:Uf, k=:k, nu=:nu)
@inline boundary_law(bc::KWallFunction, face, data, step) = Gradient(0)
law_reads_data(::Type{<:KWallFunction}) = false

@inline function cell_source(bc::KWallFunction, ::Production, face, data)
    (; kappa, cmu, E, yPlusLam) = bc.value
    T = _float(face)
    cID = face.cell
    k, nuc = data.k[cID], data.nu[cID]
    y = wall_normal_distance(face)
    dUdy = cmu^T(0.25)*sqrt(k)/(kappa*y)
    yplus = y_plus(k, nuc, y, cmu)
    nutw = nut_wall(nuc, yplus, kappa, E)
    mag_grad_U = mag(sngrad(data.U[cID], data.Uf[face.index], face.delta, face.normal))
    yplus > yPlusLam ? data.rho[cID]*(nuc + nutw)*mag_grad_U*dUdy : zero(T)
end

# NEW SECTION: OmegaWallFunction, ω fixed in the wall cell

dependencies(::Type{<:OmegaWallFunction}) = (k=:k, nu=:nu)
@inline boundary_law(bc::OmegaWallFunction, face, data, step) = LaggedValue()
law_reads_data(::Type{<:OmegaWallFunction}) = false

@inline function cell_constraint(bc::OmegaWallFunction, face, data)
    (; kappa, beta1, cmu, yPlusLam) = bc.value
    cID = face.cell
    k, nuc = data.k[cID], data.nu[cID]
    y = wall_normal_distance(face)
    y_plus(k, nuc, y, cmu) > yPlusLam ? ω_log(k, y, cmu, kappa) : ω_vis(nuc, y, beta1)
end

# NEW SECTION: NutWallFunction and NutMixingLengthWallFunction, νt at the wall face

dependencies(::Type{<:NutWallFunction}) = (k=:k, nu=:nu)

@inline function boundary_law(bc::NutWallFunction, face, data, step)
    (; kappa, cmu, E, yPlusLam) = bc.value
    cID = face.cell
    nuc = data.nu[cID]
    yplus = y_plus(data.k[cID], nuc, wall_normal_distance(face), cmu)
    Value(yplus > yPlusLam ? nut_wall(nuc, yplus, kappa, E) : zero(_float(face)))
end

dependencies(::Type{<:NutMixingLengthWallFunction}) = (U=:U, nu=:nu)

# νt from the friction velocity of the log law at the tangential cell velocity (wall at rest), by Newton
@inline function _mixing_length_nut(bc, face, data)
    (; kappa, E, yPlusLam) = bc.value
    T = _float(face)
    cID = face.cell
    n = face.normal
    delta = wall_normal_distance(face)
    nuc = data.nu[cID]
    Ucell = data.U[cID]
    U_tang_mag = mag(tangential(Ucell, n))
    u_tau = sqrt(nuc * U_tang_mag / delta + T(1e-20))
    for _ in 1:10
        yp  = u_tau * delta / nuc
        lv  = log(max(E * yp, T(1.0 + 1e-4)))
        f   = U_tang_mag * kappa - u_tau * lv
        df  = -(lv + one(T))
        u_tau = max(u_tau - f / df, T(1e-20))
    end
    yplus = u_tau * delta / nuc
    yplus > yPlusLam, nut_wall(nuc, yplus, kappa, E)
end

@inline function boundary_law(bc::NutMixingLengthWallFunction, face, data, step)
    log_layer, nutw = _mixing_length_nut(bc, face, data)
    Value(log_layer ? nutw : zero(_float(face)))
end

@inline function cell_value(bc::NutMixingLengthWallFunction, face, data)
    log_layer, nutw = _mixing_length_nut(bc, face, data)
    log_layer ? nutw : nothing
end
