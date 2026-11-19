# =============================================================================
#  blockMeshDict generator - NASA K-Site LH2 tank, axisymmetric wedge
# =============================================================================
#
#  Emits system/blockMeshDict (and a minimal system/controlDict) for a wedge of
#  the K-Site ellipsoidal tank. Run this with Julia, then run `blockMesh` in
#  this directory (or `./run_blockMesh.sh` if the path contains spaces);
#  XCALibre loads the result with `FOAM3D_mesh`.
#
#      julia make_ksite_wedge.jl
#      blockMesh
#
#  ---------------------------------------------------------------------------
#  Geometry
#  ---------------------------------------------------------------------------
#  Fernandes et al. (2026), Sec. 2: the K-Site tank is "approximately an
#  ellipsoid, with a major diameter of 2.20 m, minor diameter of 1.93 m, a
#  surface area of 13.98 m^2 and volume of 4.89 m^3".
#
#  Taking the two diameters at face value, a = 1.100 m and b = 0.965 m, both
#  derived quantities reproduce the paper exactly:
#
#      V = (4/3) pi a^2 b            = 4.891 m^3   (paper: 4.89)
#      S = 2 pi a^2 (1 + (1-e^2)/e * atanh(e)) = 13.974 m^2  (paper: 13.98)
#
#  (An earlier revision of this file assumed a 1.2 major:minor axis ratio taken
#  from a secondary source. That is wrong - the true ratio is 2.20/1.93 = 1.14 -
#  and it produced a tank with b = 0.932 m.)
#
#  Surface area matters as much as volume here: the K-Site cases are specified
#  by wall heat FLUX, so S sets the total heat input (3.5 W/m^2 x 13.98 m^2 =
#  48.9 W, matching the paper's 49.0 W for case K(i)).
#
#  ---------------------------------------------------------------------------
#  Topology
#  ---------------------------------------------------------------------------
#  An O-grid in the (r,z) half-plane - a rectangular core plus north, east and
#  south blocks reaching the elliptical wall - with the core and east regions
#  each split into three rows, so that an EQUATORIAL BAND of flat,
#  uniform-height layers runs all the way from the axis to the wall:
#
#     z ^
#       |  O_top
#       |    |`-.
#       |    |    `-.     N
#       |  C3+---------+C2 `-.
#       |    | core_hi |  E_hi `O_ne
#       |A_hi+---------+B_hi-----+W_hi     z = +band_half  -.
#       |    |core_band|  E_band |                           } flat, uniform
#       |A_lo+---------+B_lo-----+W_lo     z = -band_half  -'  layers; a face
#       |    | core_lo |  E_lo .O_se                           lies on z = 0
#       |  C0+---------+C1 .-'
#       |    |    .-'     S
#       |    |.-'
#       |  O_bot
#       +-------------------------------> r
#
#  Why the band. Both K-Site cases are 50% full, so the liquid/vapour interface
#  sits at z = 0. In the plain O-grid the east block's layers fanned out towards
#  the wall: the cell layer straddling z = 0 was 2.0 cm tall at the axis and
#  4.0 cm at the wall. A VOF interface smeared across cells whose height varies
#  along it gives a density field that is not a function of z alone, so it
#  cannot be hydrostatic. Discretely, balance on the layer's top and bottom
#  faces needs p_rgh inside the layer to sit g*h*(rho_l - rho_m) above the
#  liquid, which varies with the layer half-height h(r) - and the faces BETWEEN
#  layer cells carry no density jump to balance the resulting radial gradient.
#  MEASURED on that mesh with no heat flux and no phase change: the predicted
#  p_rgh offset matched the solution at every radius (ratio 0.97-1.01; 3.3 Pa at
#  the axis, 6.8 Pa at the wall), and the ~0.14 m/s^2 it implies drove a
#  spurious inward current of up to 0.34 m/s along the interface of a tank that
#  should have stayed at rest.
#
#  Inside the band every layer is horizontal with the same height at every
#  radius, and the layer count is even so that a face lies exactly on z = 0: a
#  sharp initial interface then sits on faces where gh = 0. The band has to
#  contain the interface for the whole run. An upper bound on the K(i) level
#  drop - all 49 W going into boil-off for 17.5 hr - is ~2.6 cm.
#
#  The band is centred on the equator, so it serves 50% fill. A different fill
#  level would need it centred on that z_fill instead.
#
#  The wall arcs of the cap blocks (E_lo, E_hi) are graded so the wall cells
#  shrink to the band's spacing at the band edge; the size jump against the
#  north/south blocks is moved out to the 45 deg corners, well away from the
#  interface.
#
#  The r = 0 block faces have coincident vertex pairs, which blockMesh collapses
#  into prism cells (standard OpenFOAM wedge practice).
#
#  The two wedge planes are written as `symmetry` patches (not OpenFOAM
#  `wedge`), because XCALibre has no wedge type and the case assigns
#  `Symmetry(:wedgeFront)` / `Symmetry(:wedgeBack)`.
# =============================================================================

using Printf

# ----------------------------------------------------------------------------
# User parameters
# ----------------------------------------------------------------------------
const D_major     = 2.20        # [m] major (equatorial) diameter  - Fernandes et al. Sec. 2
const D_minor     = 1.93        # [m] minor (polar) diameter        - Fernandes et al. Sec. 2

const wedge_angle = 5.0         # [deg] total included angle
const core_frac   = 0.4         # core half-extent as a fraction of the semi-axes
const split_deg   = 45.0        # ellipse angle at which the core diagonal meets the wall

# Equatorial band of flat, uniform layers - see "Why the band" above.
const band_half   = 0.10        # [m] the band spans -band_half <= z <= +band_half
const h_band      = 0.005       # [m] layer height AT the interface (z = 0)

# Target-driven sizing. The mesh is specified by the places that have to be
# resolved - the tank wall, the interface, the axis - plus a cap on how fast
# cells may change between neighbours; counts and ratios are derived from those.
#
# The ratios are then applied PER EDGE (see "per-edge grading" below), which is
# the part that matters. A blockMesh expansion ratio is dimensionless, so giving
# one ratio to a whole direction sizes each of that direction's edges in
# proportion to its own length. In the cap blocks the wall arc is 0.68 m and the
# core-side edge beside it 0.29 m, so a shared ratio put a 30 mm cell against
# the 12.6 mm band cell it was supposed to continue - a 2.35x jump along the
# whole band/cap seam. Anchoring each edge on the cell it has to match removes
# it without touching the geometry.
const h_wall      = 0.00116     # [m] first cell at the tank wall (thermal BL ~0.76 mm)
const q_max       = 1.08        # target neighbour size ratio in the bulk
const q_hard      = 1.20        # ratio no edge may exceed (asserted below)
const core_axis_f = 0.37        # axis cell as a fraction of the core-side cell

# What is left, and what it would cost to remove it
# -------------------------------------------------
# After per-edge grading the only faces above a 1.2 extent ratio are the 2x14
# on the core box's flat top and bottom (z = +/- z_c), worst 1.43 nearest the
# axis. The cause is structural: the ring's polar run is 0.579 m and its
# 45 deg run 0.449 m, so at 50 cells they arrive at the core carrying 42.0 mm
# and 29.9 mm, while the cap edge between them is anchored on the 11.1 mm band
# cell and reaches 29.8 mm. It matches the 45 deg corner and misses the pole.
#
# It cannot be graded away. Reaching 42.0 mm from 11.1 mm in the 0.286 m the
# cap has needs a geometric run of 0.352 m, so ANY distribution that fits in
# 0.286 m with those two end cells has to exceed 1.2 somewhere inside it -
# a two-segment multi-grading included. `n_cap` is likewise already the best
# available: 14 would balance the two corners better but pushes the cap's wall
# arc to 1.205 per cell, and 16 makes the pole seam worse.
#
# The real lever is `n_rad`, which sets how coarse the ring is when it lands on
# the core. n_rad = 57 brings both corner seams under 1.2, but to stay near
# 5000 cells it has to be paid for with core_axis_f = 0.8, i.e. 10 cells across
# the core radius and effectively no refinement towards the axis. That trade
# was not taken: the tank axis carries the ullage return flow, so 14 cells
# grading 18.3 -> 49.2 mm is worth more than 22 smoothed faces out of 9848.

# ----------------------------------------------------------------------------
# Derived geometry
# ----------------------------------------------------------------------------
a = D_major/2      # equatorial semi-axis [m] = 1.100
b = D_minor/2      # polar semi-axis      [m] = 0.965

V_actual = 4/3*pi*a^2*b
# oblate spheroid surface area (b < a)
let e = sqrt(1 - (b/a)^2)
    global S_actual = 2pi*a^2*(1 + (1 - e^2)/e*atanh(e))
end

r_c = core_frac*a
z_c = core_frac*b

0 < band_half < z_c || error(
    "`band_half` = $band_half m must lie inside the core half-height z_c = $(round(z_c, sigdigits=4)) m")

phi = deg2rad(split_deg)
half = deg2rad(wedge_angle/2)

# Ellipse parameter of the wall point at the band edge, on (a cos t, b sin t).
t_band = asin(band_half/b)

"""Point on the tank wall at ellipse parameter `t`."""
wall_pt(t) = (a*cos(t), b*sin(t))

# The core stays a RECTANGLE. Pushing it out to a normal offset of the wall was
# tried, and does make every radial edge the same length - but it puts two
# adjacent sides of each cap block on the same smooth curve, so the block's
# corner cell collapses: measured 9.1x area jump at the 45 deg corner against
# 2.35x for the box. The box's 90 deg corner is worth more than equal radial
# runs, and per-edge grading recovers most of what the equal runs would buy.
#
# (r,z) points, indices match the vertex numbering used below
#   0:C0  1:C1  2:C2  3:C3  4:O_bot  5:O_se  6:O_ne  7:O_top
#   8:A_lo  9:B_lo  10:W_lo  11:A_hi  12:B_hi  13:W_hi   (band corners:
#                                                         axis, core edge, wall)
pts_rz = [
    (0.0,  -z_c),                        # 0  C0
    (r_c,  -z_c),                        # 1  C1
    (r_c,   z_c),                        # 2  C2
    (0.0,   z_c),                        # 3  C3
    wall_pt(-pi/2),                      # 4  O_bot   phi = -90
    wall_pt(-phi),                       # 5  O_se    phi = -45
    wall_pt( phi),                       # 6  O_ne    phi = +45
    wall_pt( pi/2),                      # 7  O_top   phi = +90
    (0.0,  -band_half),                  # 8  A_lo
    (r_c,  -band_half),                  # 9  B_lo
    wall_pt(-t_band),                    # 10 W_lo    z = -band_half, on the wall
    (0.0,   band_half),                  # 11 A_hi
    (r_c,   band_half),                  # 12 B_hi
    wall_pt( t_band),                    # 13 W_hi
]
const NV = length(pts_rz)      # vertices per wedge plane

# --- curved edges -----------------------------------------------------------
# Each entry is (v1, v2, interpolation point); blockMesh fits a circular arc.
arc_pts = Dict{Tuple{Int,Int}, Tuple{Float64,Float64}}()
for (v1, v2, p) in (
        (4,  5,  wall_pt(-(pi/2 + phi)/2)),     # south pole -> -45
        (5,  10, wall_pt(-(phi + t_band)/2)),   # -45 -> band
        (10, 13, wall_pt(0.0)),                 # across the band
        (13, 6,  wall_pt( (phi + t_band)/2)),   # band -> +45
        (6,  7,  wall_pt( (pi/2 + phi)/2)))     # +45 -> north pole
    arc_pts[(v1, v2)] = p
end

"""3D coordinates of an (r,z) point rotated to the back (-) or front (+) wedge plane."""
rotate(r, z, sgn) = (r*cos(half), sgn*r*sin(half), z)

# ----------------------------------------------------------------------------
# Edge lengths
# ----------------------------------------------------------------------------
"""
    elen(va, vb)

Length of the edge blockMesh will actually build between vertices `va` and `vb`:
the circular arc through the interpolation point if the pair is in `arc_pts`,
otherwise the straight chord. Grading is derived from these, which is the whole
reason they are computed here - a ratio applied to a 0.68 m arc and to the
0.29 m edge beside it lands very different cells on the two ends of one block.
"""
function elen(va, vb)
    pa, pb = pts_rz[va+1], pts_rz[vb+1]
    chord = hypot(pb[1] - pa[1], pb[2] - pa[2])
    key = haskey(arc_pts, (va, vb)) ? (va, vb) :
          haskey(arc_pts, (vb, va)) ? (vb, va) : return chord
    pm = arc_pts[key]
    ax, az = pa
    bx, bz = pm
    cx, cz = pb
    d = 2*(ax*(bz - cz) + bx*(cz - az) + cx*(az - bz))
    abs(d) < 1e-14 && return chord              # collinear: a straight edge
    ux = ((ax^2+az^2)*(bz-cz) + (bx^2+bz^2)*(cz-az) + (cx^2+cz^2)*(az-bz))/d
    uz = ((ax^2+az^2)*(cx-bx) + (bx^2+bz^2)*(ax-cx) + (cx^2+cz^2)*(bx-ax))/d
    R  = hypot(ax - ux, az - uz)
    unwrap(t, ref) = t - 2pi*round((t - ref)/(2pi))
    t0 = atan(az - uz, ax - ux)
    tm = unwrap(atan(bz - uz, bx - ux), t0)
    t1 = unwrap(atan(cz - uz, cx - ux), tm)
    return R*abs(t1 - t0)
end

# ----------------------------------------------------------------------------
# Cell counts and per-edge grading
# ----------------------------------------------------------------------------
"""Cells needed to span `L` from a first cell `c0` growing by `q` each step."""
ncells_grow(L, c0, q) = max(1, ceil(Int, log(1 + L*(q - 1)/c0)/log(q)))

"""
    growth_for(L, n, c_end) -> q

Per-cell growth of `n` cells spanning `L` with the cell at one end equal to
`c_end`, each subsequent cell `q` times the last. `q < 1` is allowed and means
the cells shrink as you move away from the anchored end.
"""
function growth_for(L, n, c_end)
    n == 1 && return 1.0
    total(q) = abs(q - 1) < 1e-12 ? n*c_end : c_end*(q^n - 1)/(q - 1)
    lo, hi = 0.2, 8.0
    total(lo) <= L <= total(hi) || error(
        "cannot span $(round(L, sigdigits=4)) m in $n cells " *
        "from an end cell of $(round(c_end, sigdigits=4)) m")
    for _ in 1:300
        mid = (lo + hi)/2
        total(mid) < L ? (lo = mid) : (hi = mid)
    end
    return (lo + hi)/2
end

# blockMesh's expansion ratio is (last cell)/(first cell) along the edge.
"""Expansion ratio for an edge of length `L` in `n` cells whose FIRST cell is `c0`."""
ratio_from(L, n, c0) = growth_for(L, n, c0)^(n - 1)

"""Expansion ratio for an edge of length `L` in `n` cells whose LAST cell is `cn`."""
ratio_to(L, n, cn) = 1/growth_for(L, n, cn)^(n - 1)

# --- radial: six edges from the core out to the wall, of three lengths ------
# The core is a rectangle inside an ellipse, so these are NOT equal: 0.653 m at
# the equator, 0.449 m on the 45 deg diagonal, 0.579 m at the pole. Each is
# graded separately from the wall inwards, so `h_wall` is the first cell on all
# of them and the core-side cell each lands on is simply what that edge's own
# length gives.
const RADIAL_EDGES = ((9, 10), (12, 13), (1, 5), (2, 6), (0, 4), (3, 7))
radial_edge_at = Dict(va => (va, vb) for (va, vb) in RADIAL_EDGES)

n_rad = maximum(ncells_grow(elen(va, vb), h_wall, q_max) for (va, vb) in RADIAL_EDGES)
g_rad(va, vb) = ratio_to(elen(va, vb), n_rad, h_wall)     # core -> wall (refines)

"""Radial cell where the ring meets the core at vertex `v`."""
c_core_at(v) = (e = radial_edge_at[v]; h_wall*growth_for(elen(e...), n_rad, h_wall)^(n_rad - 1))

c_core_eq   = c_core_at(9)
c_core_45   = c_core_at(1)
c_core_pole = c_core_at(0)

# --- band: fine at z = 0, coarsening to both edges --------------------------
# Even count so a face sits exactly on z = 0.
n_half = ncells_grow(band_half, h_band, q_max)
q_band = growth_for(band_half, n_half, h_band)
n_band = 2*n_half
c_band_edge = h_band*q_band^(n_half - 1)
dz_band = h_band

# --- caps: continue from the band-edge spacing to the core corner ----------
# Sized on the CORE-side edge, not the wall arc. Sizing on the wall arc was
# tried: it needs 22 cells rather than 15, which leaves the core-side edge
# almost uniform, so it no longer reaches the 30 mm radial cell waiting at the
# 45 deg corner and the core/cap seam goes from 1.14x to 2.16x. The wall arc
# instead takes a steeper ratio of its own, checked against `q_hard` below.
L_cap_core = elen(12, 2)      # band edge -> core corner, up the core side
L_cap_axis = elen(11, 3)      # band edge -> core corner, up the axis
L_cap_wall = elen(13, 6)      # band edge -> 45 deg split, along the wall
n_cap  = ncells_grow(L_cap_core, c_band_edge, q_max)
q_cap_wall   = growth_for(L_cap_wall, n_cap, c_band_edge)
c_cap_corner = c_band_edge*q_cap_wall^(n_cap - 1)   # wall cell at the 45 deg split

# --- core: anchored on the ring so nothing jumps at the core boundary -------
c_axis   = core_axis_f*c_core_eq
n_core_r = ncells_grow(r_c, c_axis, q_max)

n_cells_total = (n_core_r + n_rad)*(2*n_cap + n_band) + 2*n_core_r*n_rad

# --- the expansion ratio for each distinct edge -----------------------------
# The band is fine in the MIDDLE and coarsens to both edges, so it takes a
# two-segment multi-grading rather than a single ratio. Its three edges (axis,
# core side, wall arc) agree to 0.4% in length, so one string serves all three.
Rh = q_band^(n_half - 1)
band_mg = @sprintf("((0.5 0.5 %.10g) (0.5 0.5 %.10g))", 1/Rh, Rh)

cap_from(va, vb) = ratio_from(elen(va, vb), n_cap, c_band_edge)   # band end FIRST
cap_to(va, vb)   = ratio_to(  elen(va, vb), n_cap, c_band_edge)   # band end LAST
core_to(va, vb)  = ratio_to(  elen(va, vb), n_core_r, c_core_at(vb))
pole_to(va, vb)  = ratio_to(  elen(va, vb), n_core_r, c_cap_corner)

# ----------------------------------------------------------------------------
# Emit blockMeshDict
# ----------------------------------------------------------------------------
foam_header(class, object) = """
/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM                                        |
|  \\\\    /   O peration     |                                                 |
|   \\\\  /    A nd           | Generated by make_ksite_wedge.jl (XCALibre.jl)  |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    version     2.0;
    format      ascii;
    class       $class;
    object      $object;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
"""

io = IOBuffer()
print(io, foam_header("dictionary", "blockMeshDict"))

@printf(io, "\n// K-Site tank: a = %.4f m, b = %.4f m, V = %.4f m^3, S = %.4f m^2\n",
        a, b, V_actual, S_actual)
@printf(io, "// wedge = %.1f deg   cells = %d\n", wedge_angle, n_cells_total)
@printf(io, "// equatorial band |z| <= %.4f m: %d flat layers of %.4f m, a face on z = 0\n\n",
        band_half, n_band, dz_band)

println(io, "scale   1;\n")

# --- vertices: front plane 0..NV-1, back plane NV..2NV-1 ---------------------
#
# The FRONT plane (theta = +2.5 deg) must come first. With the in-plane quads
# ordered as below, the block-local axes are x = +r, y = +z, and z = plane0 ->
# plane1. Since x_hat cross z_hat = -y_hat, the third axis has to point in -y,
# i.e. from +theta to -theta. Listing the back plane first gives a left-handed
# block and blockMesh rejects it with "has inward-pointing faces".
const PLANES = ((+1, "front", 0), (-1, "back", NV))

println(io, "vertices")
println(io, "(")
for (sgn, label, off) in PLANES
    @printf(io, "    // %s plane (theta = %+.2f deg)\n", label, sgn*wedge_angle/2)
    for (i, (r, z)) in enumerate(pts_rz)
        x, y, zz = rotate(r, z, sgn)
        @printf(io, "    (%18.12f %18.12f %18.12f)   // %d\n", x, y, zz, i - 1 + off)
    end
end
println(io, ");\n")

# --- blocks -----------------------------------------------------------------
# Each entry: (name, front-plane vertex quad, (n1,n2), 12 edge expansion ratios)
#
# Ratios follow OpenFOAM's edge numbering for `edgeGrading`:
#   x: 1 (0 1)  2 (3 2)  3 (7 6)  4 (4 5)
#   y: 5 (0 3)  6 (1 2)  7 (5 6)  8 (4 7)
#   z: 9 (0 4) 10 (1 5) 11 (2 6) 12 (3 7)
# A block whose edges in each direction agree is written as `simpleGrading`.
#
# Each block names its two distinct edges per direction; the wedge's other two
# are the back-plane copies. `simpleGrading` is emitted automatically whenever a
# block's two edges in a direction happen to agree.
edges4(ga, gb) = (ga, gb, gb, ga)
grade(gxa, gxb, gya, gyb) =
    (edges4(gxa, gxb)..., edges4(gya, gyb)..., 1.0, 1.0, 1.0, 1.0)

# Read each row as: x from the axis outwards (or from the core to the wall),
# y from the south pole towards the north. Every shared edge appears in exactly
# two rows with the same vertices, count and anchor, so the two blocks agree
# because they are asking the same question - not because the two entries were
# written to match.
blocks = [
    ("core_lo",   (0, 1, 9, 8),    (n_core_r, n_cap),
     grade(core_to(0, 1),   core_to(8, 9),    cap_to(0, 8),     cap_to(1, 9))),
    ("core_band", (8, 9, 12, 11),  (n_core_r, n_band),
     grade(core_to(8, 9),   core_to(11, 12),  band_mg,          band_mg)),
    ("core_hi",   (11, 12, 2, 3),  (n_core_r, n_cap),
     grade(core_to(11, 12), core_to(3, 2),    cap_from(11, 3),  cap_from(12, 2))),
    ("east_lo",   (1, 5, 10, 9),   (n_rad, n_cap),
     grade(g_rad(1, 5),     g_rad(9, 10),     cap_to(1, 9),     cap_to(5, 10))),
    ("east_band", (9, 10, 13, 12), (n_rad, n_band),
     grade(g_rad(9, 10),    g_rad(12, 13),    band_mg,          band_mg)),
    ("east_hi",   (12, 13, 6, 2),  (n_rad, n_cap),
     grade(g_rad(12, 13),   g_rad(2, 6),      cap_from(12, 2),  cap_from(13, 6))),
    ("north",     (3, 2, 6, 7),    (n_core_r, n_rad),
     grade(core_to(3, 2),   pole_to(7, 6),    g_rad(3, 7),      g_rad(2, 6))),
    ("south",     (4, 5, 1, 0),    (n_core_r, n_rad),
     grade(pole_to(4, 5),   core_to(0, 1),    1/g_rad(0, 4),    1/g_rad(1, 5))),
]

# No edge may change size faster than `q_hard` per cell. The cap's wall arc is
# the one that gets close: it is 2.4x longer than the core-side edge it shares a
# cell count with, so it has to climb at ~1.17 per cell. That is the price of
# keeping the band/cap seam smooth, and this asserts it stays a price worth
# paying rather than quietly becoming a new problem.
for (name, q, (n1, n2), gr) in blocks
    for (dir, n, R) in (("x", n1, gr[1]), ("x", n1, gr[2]),
                        ("y", n2, gr[5]), ("y", n2, gr[6]))
        R isa AbstractString && continue        # multi-graded: checked via q_band
        n <= 1 && continue
        g = abs(R)^(1/(n - 1))
        g = max(g, 1/g)
        g <= q_hard || error(
            "block `$name` grows $(round(g, digits=4)) per cell along $dir, " *
            "over the $q_hard limit")
    end
end
q_band <= q_hard || error("band grows $q_band per cell, over the $q_hard limit")

hexverts(q) = (q[1], q[2], q[3], q[4], q[1]+NV, q[2]+NV, q[3]+NV, q[4]+NV)

# 3D coordinates of a global vertex id (0..NV-1 front plane, NV..2NV-1 back plane)
function vertex_xyz(id)
    sgn, _, off = id < NV ? PLANES[1] : PLANES[2]
    r, z = pts_rz[id - off + 1]
    return collect(rotate(r, z, sgn))
end

cross3(u, v) = [u[2]*v[3] - u[3]*v[2], u[3]*v[1] - u[1]*v[3], u[1]*v[2] - u[2]*v[1]]

# blockMesh requires each hex to be right-handed: (v0->v1) x (v0->v3) must point
# along (v0->v4). A left-handed block is rejected with "has inward-pointing
# faces", so assert it here rather than discovering it at meshing time.
#
# The local axes are averaged over all four parallel edges rather than taken at
# v0 alone: on the axis blocks v0 lies at r = 0, where the two wedge planes
# coincide, so the single v0->v4 edge there has zero length and the triple
# product degenerates to 0. Averaging keeps the test meaningful.
function assert_right_handed(name, v)
    p(i) = vertex_xyz(v[i])
    mean4(pairs) = sum(p(j) .- p(i) for (i, j) in pairs) ./ 4

    xa = mean4(((1,2), (4,3), (5,6), (8,7)))   # local x
    ya = mean4(((1,4), (2,3), (5,8), (6,7)))   # local y
    za = mean4(((1,5), (2,6), (3,7), (4,8)))   # local z

    handedness = sum(cross3(xa, ya) .* za)
    handedness > 0 || error(
        "block `$name` is left-handed (triple product = $handedness); " *
        "blockMesh would reject it as having inward-pointing faces")
    return handedness
end

# Every edge shared by two blocks must carry the same number of cells and the
# same point distribution, or blockMesh cannot merge the blocks. Checked here
# for the same reason as handedness: this file is often edited where blockMesh
# is not available to find out.
function assert_consistent_edges(blocks)
    # A multi-grading entry is carried as a STRING. The band's distribution is
    # symmetric about its midpoint, so reversing it gives the same string back -
    # asserted here, because that is the only case `inv_ratio` can invert.
    inv_ratio(R) = R isa AbstractString ? R : 1/R
    ratio_eq(x, y) = (x isa AbstractString || y isa AbstractString) ?
                     x == y : isapprox(x, y; rtol=1e-9)
    seen = Dict{Tuple{Int,Int}, Tuple{Int,Any,String}}()
    for (name, q, (n1, n2), gr) in blocks
        # the two wedge planes of a block must be graded identically
        (gr[1] == gr[4] && gr[2] == gr[3] && gr[5] == gr[8] && gr[6] == gr[7]) || error(
            "block `$name` is graded differently on its two wedge planes")
        v = hexverts(q)
        for (va, vb, n, R) in ((v[1], v[2], n1, gr[1]), (v[4], v[3], n1, gr[2]),
                               (v[1], v[4], n2, gr[5]), (v[2], v[3], n2, gr[6]))
            key = va < vb ? (va, vb) : (vb, va)
            Rk  = va < vb ? R : inv_ratio(R)   # ratio oriented low id -> high id
            if haskey(seen, key)
                n0, R0, other = seen[key]
                (n == n0 && ratio_eq(Rk, R0)) || error(
                    "edge $key: block `$name` has $n cells (ratio $Rk) but " *
                    "block `$other` has $n0 cells (ratio $R0)")
            else
                seen[key] = (n, Rk, name)
            end
        end
    end
    return nothing
end
assert_consistent_edges(blocks)

function grading_string(gr)
    fmt(x) = x isa AbstractString ? x : @sprintf("%.10g", x)
    same(i, j) = gr[i] isa AbstractString ? gr[i] == gr[j] : gr[i] == gr[j]
    uniform(r) = all(same(i, first(r)) for i in r)
    if uniform(1:4) && uniform(5:8) && uniform(9:12)
        return "simpleGrading ($(fmt(gr[1])) $(fmt(gr[5])) $(fmt(gr[9])))"
    end
    return "edgeGrading (" * join((fmt(x) for x in gr), " ") * ")"
end

println(io, "blocks")
println(io, "(")
for (name, q, (n1, n2), gr) in blocks
    v = hexverts(q)
    assert_right_handed(name, v)
    @printf(io, "    hex (%d %d %d %d %d %d %d %d) (%d %d 1) %s  // %s\n",
            v..., n1, n2, grading_string(gr), name)
end
println(io, ");\n")

# --- edges: elliptical arcs on the tank wall --------------------------------
# Arc interpolation points at the mid-parameter of each wall segment.
println(io, "edges")
println(io, "(")
for (v1, v2) in sort(collect(keys(arc_pts)))
    r_m, z_m = arc_pts[(v1, v2)]
    for (sgn, _, off) in PLANES
        x, y, z = rotate(r_m, z_m, sgn)
        @printf(io, "    arc %d %d (%18.12f %18.12f %18.12f)\n", v1+off, v2+off, x, y, z)
    end
end
println(io, ");\n")

# --- boundary ---------------------------------------------------------------
# Face quads follow OpenFOAM's hex-local convention:
#   x-min (0 4 7 3)  x-max (1 2 6 5)  y-min (0 1 5 4)
#   y-max (3 7 6 2)  z-min (0 3 2 1)  z-max (4 5 6 7)
face(v, idx) = (v[idx[1]+1], v[idx[2]+1], v[idx[3]+1], v[idx[4]+1])
V = Dict(name => hexverts(q) for (name, q, _, _) in blocks)

wall_faces = [face(V["east_lo"],   (1,2,6,5)),    # x-max -> arc
              face(V["east_band"], (1,2,6,5)),    # x-max -> arc
              face(V["east_hi"],   (1,2,6,5)),    # x-max -> arc
              face(V["north"],     (3,7,6,2)),    # y-max -> arc
              face(V["south"],     (0,1,5,4))]    # y-min -> arc

# The r = 0 faces of the blocks touching the axis. blockMesh does NOT collapse
# these into edges even though their vertex pairs are coincident: it emits them
# as genuine zero-area faces. Left unnamed they land in an auto-generated
# `defaultFaces` patch, so name them explicitly instead. They carry no flux
# (every kernel multiplies by area) and take an `Empty` BC in XCALibre, exactly
# like `frontAndBack` on a 2D-from-3D mesh.
axis_faces = [face(V[name], (0,4,7,3))            # x-min -> axis
              for name in ("core_lo", "core_band", "core_hi", "north", "south")]

# Vertices 0..NV-1 are the front plane, so the block-local z-min face lies on
# wedgeFront and z-max on wedgeBack (see PLANES above).
front_faces = [face(V[name], (0,3,2,1)) for (name, _, _, _) in blocks]
back_faces  = [face(V[name], (4,5,6,7)) for (name, _, _, _) in blocks]

function print_patch(io, name, type, faces)
    println(io, "    $name")
    println(io, "    {")
    println(io, "        type            $type;")
    println(io, "        faces")
    println(io, "        (")
    for f in faces
        @printf(io, "            (%d %d %d %d)\n", f...)
    end
    println(io, "        );")
    println(io, "    }")
end

println(io, "boundary")
println(io, "(")
print_patch(io, "tankWall",   "wall",     wall_faces)
print_patch(io, "wedgeBack",  "symmetry", back_faces)
print_patch(io, "wedgeFront", "symmetry", front_faces)
print_patch(io, "axis",       "empty",    axis_faces)
println(io, ");\n")

println(io, "mergePatchPairs\n(\n);\n")
println(io, "// ************************************************************************* //")

mkpath("system")
write(joinpath("system", "blockMeshDict"), String(take!(io)))

# --- minimal controlDict so blockMesh will run ------------------------------
cio = IOBuffer()
print(cio, foam_header("dictionary", "controlDict"))
print(cio, """
application     blockMesh;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         1;
deltaT          1;
writeControl    timeStep;
writeInterval   1;
writeFormat     ascii;
writePrecision  12;
runTimeModifiable true;

// ************************************************************************* //
""")
write(joinpath("system", "controlDict"), String(take!(cio)))

# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
println("Wrote system/blockMeshDict and system/controlDict\n")
@printf("  semi-axes         : a = %.4f m (equatorial), b = %.4f m (polar)\n", a, b)
@printf("  major diameter    : %.4f m   (paper: 2.20 m)\n", 2a)
@printf("  minor diameter    : %.4f m   (paper: 1.93 m)\n", 2b)
@printf("  volume            : %.4f m^3 (paper: 4.89 m^3)\n", V_actual)
@printf("  surface area      : %.4f m^2 (paper: 13.98 m^2)\n", S_actual)
@printf("  => total heat     : %.2f W at 3.5 W/m^2 (paper K(i): 49.0 W)\n", 3.5*S_actual)
@printf("                      %.2f W at 2.0 W/m^2 (paper K(ii): 28.0 W)\n", 2.0*S_actual)
@printf("  wedge angle       : %.1f deg\n", wedge_angle)
@printf("  cells             : %d  (core %d; z %d cap + %d band + %d cap; ring %d)
",
        n_cells_total, n_core_r, n_cap, n_band, n_cap, n_rad)
println()
println("  edge distributions (length, cells, first -> last cell, growth per cell):")

"""Report one edge: what blockMesh will build, given where its grading is anchored."""
function edge_report(lab, va, vb, n, c_anchor; anchor_last=false)
    L = elen(va, vb)
    q = growth_for(L, n, c_anchor)
    c_far = c_anchor*q^(n - 1)
    c0, c1 = anchor_last ? (c_far, c_anchor) : (c_anchor, c_far)
    @printf("    %-22s %6.3f m  %2d  %7.2f -> %7.2f mm  x%.4f
",
            lab, L, n, 1000*c0, 1000*c1, max(q, 1/q))
end

edge_report("ring, equator (x2)",  9, 10, n_rad,    h_wall;       anchor_last=true)
edge_report("ring, 45 deg  (x2)",  1,  5, n_rad,    h_wall;       anchor_last=true)
edge_report("ring, pole    (x2)",  0,  4, n_rad,    h_wall;       anchor_last=true)
@printf("    %-22s %6.3f m  %2d  %7.2f -> %7.2f mm  x%.4f  (symmetric)
",
        "band, z (x3)", elen(9, 12), n_band, 1000*h_band, 1000*c_band_edge, q_band)
edge_report("cap, core side",     12,  2, n_cap,    c_band_edge)
edge_report("cap, axis",          11,  3, n_cap,    c_band_edge)
edge_report("cap, wall arc",      13,  6, n_cap,    c_band_edge)
edge_report("core, at band",      11, 12, n_core_r, c_core_eq;    anchor_last=true)
edge_report("core, at corner",     3,  2, n_core_r, c_core_45;    anchor_last=true)
edge_report("pole, wall arc",      7,  6, n_core_r, c_cap_corner; anchor_last=true)
println()
@printf("  core-side radial cell: %.1f mm equator, %.1f mm 45 deg, %.1f mm pole
",
        1000*c_core_eq, 1000*c_core_45, 1000*c_core_pole)
println()
println("Fill levels (z of the flat interface, for setField_Box!):")
println("  Both K-Site cases K(i) and K(ii) use 50% fill, i.e. z_fill = 0 exactly")
println("  (the ellipsoid is symmetric about the equator), on a face of the band.")
println("  Other fill levels below lie OUTSIDE the band, which would need re-centring:")
for f in (0.25, 0.50, 0.90)
    target = 4/3*f - 2/3
    u = target
    for _ in 1:60; u -= (u - u^3/3 - target)/(1 - u^2); end
    @printf("  %2d%% by volume -> z_fill = %+.6f m\n", round(Int, f*100), u*b)
end
println("\nNext: run `blockMesh` here (or ./run_blockMesh.sh), then validate with")
println("  julia --project=. test/unit_test_ksite_wedge_mesh.jl")
