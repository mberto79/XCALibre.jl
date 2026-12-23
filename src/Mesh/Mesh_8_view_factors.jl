export face_polygons, view_factors, gauss_legendre

# NEW SECTION: view factors between flat faces, on the host

const Point = SVector{3,Float64}

"""
    face_polygons(mesh, faces)

The corners of the faces `faces` of `mesh`, each in order around its face (the two ends of a face of a 2D mesh).
"""
function face_polygons(mesh, faces)
    ranges, nodes, coords = Array(mesh.face_nodes_range), Array(mesh.face_nodes), Array(mesh.node_coords)
    [Point[coords[n] for n ∈ view(nodes, ranges[f])] for f ∈ faces]
end

"""
    view_factors(polygons, normals; closed=true) -> (F, area)

The fraction `F[i, j]` of what leaves face `i` diffusely that reaches face `j`, for flat faces given by their corners
([`face_polygons`](@ref)) and the unit normals of the sides that radiate; two corners make a strip of unit depth. The pair
integrals are exact for strips (crossed strings) and for polygons (over their edges, one of the two integrals in closed form), on the parts
of each face in front of the other. A face between two others hides them where it cuts the line between their centres.
`area[i] F[i, j]` is symmetric. In a `closed` enclosure every row is made to sum to one, otherwise to at most one; an error
where the faces leave more than a tenth of a closed one open.
"""
function view_factors(polygons, normals; closed=true)
    n = length(polygons)
    corners = [_wound(p, m) for (p, m) ∈ zip(polygons, normals)]
    centres = [sum(p)/length(p) for p ∈ corners]
    area = map(polygon_area, corners)
    tol = 1e-9*maximum(p -> maximum(norm(x - y) for x ∈ p, y ∈ p), corners; init=0.0)
    in_front(i, x) = (x - centres[i])⋅normals[i]
    convex = all(in_front(i, x) >= -1e3tol for i ∈ 1:n for p ∈ corners for x ∈ p)
    AF = zeros(n, n)
    Threads.@threads :dynamic for i ∈ 1:n
        for j ∈ i+1:n
            a = clip(x -> in_front(j, x), corners[i], tol)
            b = clip(x -> in_front(i, x), corners[j], tol)
            (isempty(a) || isempty(b)) && continue
            convex || !any(k -> k != i && k != j && cuts(corners[k], normals[k], centres[k], sum(a)/length(a), sum(b)/length(b)), 1:n) || continue
            AF[i, j] = AF[j, i] = exchange_area(a, b)
        end
    end
    seen = sum(AF)/sum(area)
    closed && seen < 0.9 && throw(ArgumentError("the faces do not close a space: they see one another over $(round(100seen; digits=1)) % " *
        "of what is in front of them; give the missing ones, or the surroundings (`T_environment`)"))
    F = scale_rows!(AF, area, closed)
    lost = closed ? findfirst(x -> abs(x - 1) > 1e-6, vec(sum(F; dims=2))) : nothing
    isnothing(lost) || throw(ArgumentError("the face at $(centres[lost]) sees none, or too little, of the others: its normal " *
        "points out of the space, or the faces are too coarse for those that hide one another"))
    F, area
end

polygon_area(p) = length(p) == 2 ? norm(p[2] - p[1]) : norm(_area_vector(p))
_area_vector(p) = area_vector(i -> p[i], length(p), first(p))
# the corners counterclockwise about the normal
_wound(p, n) = length(p) > 2 && _area_vector(p)⋅n < 0 ? reverse(p) : p

# the part of a polygon where `side` is positive (Sutherland and Hodgman)
function clip(side, polygon, tol)
    out, sides = Point[], map(side, polygon)
    for i ∈ eachindex(polygon)
        j = mod1(i + 1, length(polygon))
        (p, dp), (q, dq) = (polygon[i], sides[i]), (polygon[j], sides[j])
        dp > tol && push!(out, p)
        (dp > tol) == (dq > tol) || push!(out, p + clamp(dp/(dp - dq), 0, 1)*(q - p))
    end
    length(polygon) == 2 ? first(out, 2) : out
end

# whether the line from x to y passes through a convex polygon
function cuts(polygon, n, centre, x, y)
    dx, dy = (x - centre)⋅n, (y - centre)⋅n
    dx*dy < 0 || return false
    z = x + dx/(dx - dy)*(y - x)
    length(polygon) == 2 && return (z - polygon[1])⋅(z - polygon[2]) <= 1e-9*sum(abs2, polygon[2] - polygon[1])
    # a line through the edge two faces share is cut
    all(i -> (e = polygon[mod1(i + 1, length(polygon))] - polygon[i]; (e × (z - polygon[i]))⋅n >= -1e-9*(e⋅e)), eachindex(polygon))
end

# A_i F_ij of two faces that see all of each other
function exchange_area(a, b)
    length(a) == 2 && return abs(norm(a[1] - b[1]) + norm(a[2] - b[2]) - norm(a[1] - b[2]) - norm(a[2] - b[1]))/2
    edges(p) = ((p[i], p[mod1(i + 1, length(p))]) for i ∈ eachindex(p))
    max(sum(edge_integral(p, q) for p ∈ edges(a), q ∈ edges(b))/2π, 0.0)
end

# ∫∫ ln r dl₁⋅dl₂ over two edges, by Gauss points on the first
function edge_integral((p, p₂), (q, q₂))
    e₁, e₂ = p₂ - p, q₂ - q
    L = norm(e₂)
    (iszero(L) || abs(e₁⋅e₂) <= 1e-14*norm(e₁)*L) && return 0.0
    e₁⋅e₂/L*sum(w*line_integral(p + s*e₁ - q, e₂/L, L) for (s, w) ∈ zip(EDGE_POINTS...))
end
# ∫₀ᴸ ln|x - s u| ds
function line_integral(x, u, L)
    s₀ = x⋅u
    d = norm(x - s₀*u)
    I(t) = (r² = t^2 + d^2; (iszero(r²) ? 0.0 : t*log(r²)/2) - t + (iszero(d) ? 0.0 : d*atan(t/d)))
    I(L - s₀) - I(-s₀)
end
"""
    gauss_legendre(n) -> (points, weights)

The `n` points and weights of the Gauss-Legendre rule on [-1, 1].
"""
function gauss_legendre(n)
    (; values, vectors) = eigen(SymTridiagonal(zeros(n), [k/sqrt(4k^2 - 1) for k ∈ 1:n-1]))
    values, 2 .* vectors[1, :].^2
end
const EDGE_POINTS = map((x, w) -> ((x + 1)/2, w/2), gauss_legendre(8)...) |> ps -> (first.(ps), last.(ps)) # on [0, 1]

# F from the symmetric A_i F_ij, scaled on both sides so that it stays symmetric and the rows sum to one, those of an open
# enclosure only where they are above it
function scale_rows!(AF, area, closed)
    d = ones(length(area))
    for _ ∈ 1:200
        s = d.*(AF*d)./area
        r = [iszero(x) || !closed && x <= 1 ? 1.0 : 1/sqrt(x) for x ∈ s]
        d .*= r
        all(x -> abs(x - 1) <= 1e-14, r) && break
    end
    AF .*= d.*d'./area
end
