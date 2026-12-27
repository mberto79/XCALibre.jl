# NEW SECTION: flexible Krylov solve of an operator given as functions

# GCR(memory): the directions Z and their images Q = K Z, Q orthonormal, so the preconditioner may change at each
# iteration (inner iterative solves); the vectors hold the owned rows only
struct FlexibleGCR{V,M}
    x::V
    r::V # the residual: the right-hand side when the solve starts
    Z::M
    Q::M
    h::V
end
function FlexibleGCR(like, n, memory)
    memory ≥ 1 || throw(ArgumentError("a flexible Krylov method keeps at least one direction: `memory` is $memory"))
    v(dims) = zeros_like(like, dims)
    FlexibleGCR(v(n), v(n), v((n, memory)), v((n, memory)), v(memory))
end

"""
    flexible_solve!(direction!, ws::FlexibleGCR, mesh; rtol, itmax)

Solves `K x = ws.r` from zero into `ws.x`. `direction!(z, q, r, ρ)` gives an approximate solution `z` of `K z = r`, of any size
(`ρ = ‖r‖₂`), and its image `q = K z`. Returns the iterations and the reduction of ‖r‖₂, taken over all ranks, at most
`rtol` when converged.
"""
function flexible_solve!(direction!, ws::FlexibleGCR, mesh; rtol, itmax)
    (; x, r, Z, Q) = ws
    memory = size(Z, 2)
    fill!(x, 0)
    images(q) = global_sum(collect(dot2(q, q, r)), mesh)
    ρ₀ = ρ = ρᵗ = global_norm(r, mesh) # ρᵗ: the last one summed from r, the others follow from α
    iterations = 0
    while iterations < itmax && ρ > rtol*ρ₀
        k = iterations % memory # restart: the basis is dropped, the residual is kept
        z, q = view(Z, :, k + 1), view(Q, :, k + 1)
        direction!(z, q, r, ρ)
        removed = k > 0 ? _orthogonalise!(z, q, ws, k, mesh) : zero(ρ)
        qq, qr = images(q)
        if qq < removed/100 # little is left of q: what round-off kept of Q is removed too
            _orthogonalise!(z, q, ws, k, mesh)
            qq, qr = images(q)
        end
        isfinite(qq) && isfinite(qr) && qq > (100*eps(typeof(ρ)))^2*removed || break # q depends on Q
        β = inv(sqrt(qq))
        α = qr*β
        foreach_cell(x) do i
            @inbounds begin
                q[i] *= β
                z[i] *= β
                x[i] += α*z[i]
                r[i] -= α*q[i]
            end
        end
        ρ² = ρ^2 - α^2 # q is of norm one and orthogonal to the new r
        ρ = ρ² > ρᵗ^2/100 ? sqrt(ρ²) : (ρᵗ = global_norm(r, mesh))
        iterations += 1
    end
    iterations, ρ/ifelse(ρ₀ > 0, ρ₀, one(ρ₀))
end

# q ← q - Q Qᵀq, z ← z - Z Qᵀq; returns ‖Qᵀq‖²
function _orthogonalise!(z, q, (; Z, Q, h), k, mesh)
    hk, Qk, Zk = view(h, 1:k), view(Q, :, 1:k), view(Z, :, 1:k)
    mul!(hk, Qk', q)
    global_sum!(hk, mesh)
    mul!(q, Qk, hk, -one(eltype(q)), true)
    mul!(z, Zk, hk, -one(eltype(z)), true)
    sum(abs2, hk)
end
