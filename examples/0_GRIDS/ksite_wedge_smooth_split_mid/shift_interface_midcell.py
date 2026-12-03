"""Build ksite_wedge_smooth_split_mid from ksite_wedge_smooth_split by moving POINTS only.

Why: in the parent, the 50% fill level z = 0 is a cell FACE (the equatorial band rows
are centred at z = +-2.5 mm). The cell row above the liquid therefore starts empty and
fills only as the liquid expands, and while it is a sliver (alpha < ~0.07) alpha, p_rgh
and Uz oscillate cell to cell near the wall. Moving the band's horizontal grid lines down
by half the interface-row height puts a cell CENTRE on z = 0, so the interface starts
mid-cell at exactly 50% fill.

What moves:
  z' = z + dz * w(|z|),  dz = -h0/2 (h0 = 5.000 mm, the row spanning 0 <= z <= h0)
    w = 1                                    for |z| <= Z_FLAT   (rows translate rigidly)
    w = (1 + cos(pi (|z| - Z_FLAT)/(Z_EDGE - Z_FLAT)))/2  up to |z| = Z_EDGE  (cosine taper)
    w = 0                                    beyond Z_EDGE (cap blocks bit-identical)
  r' = r * R(z')/R(z), R = the parent's OWN wall polyline (blockMesh arcs, up to ~1 mm
  off the analytic ellipse), so wall points slide along the existing wall, the axis stays
  at r = 0, and the near-wall layers keep their thickness.
Topology, cell count and cell ORDER are unchanged. One boundary face changes patch: the
wall face that now straddles z = 0 (the parent's first tankWallUllage face) joins
tankWallLiqLower, because a contact line cannot sit on a patch edge once it is mid-cell.

Usage: python shift_interface_midcell.py <parent polyMesh> <out polyMesh>
"""
import sys, os, re, shutil, numpy as np

def strip(t):
    t = re.sub(r'/\*.*?\*/', '', t, flags=re.S); return re.sub(r'//[^\n]*', '', t)
def body(t): t = strip(t); return t[t.index('}', t.index('FoamFile')) + 1:]

src, dst = sys.argv[1], sys.argv[2]
ptxt = open(f"{src}/points", newline='').read()
hdr = ptxt[:ptxt.index('}', ptxt.index('FoamFile')) + 1]
b = body(ptxt); n = int(re.search(r'(\d+)\s*\(', b).group(1))
P = np.array([[float(x) for x in m.split()] for m in re.findall(r'\(([^()]*)\)', b[b.index('(') + 1:])])
assert len(P) == n
fb = body(open(f"{src}/faces").read()); fb = fb[fb.index('(') + 1:]
F = [[int(x) for x in m.group(2).split()] for m in re.finditer(r'(\d+)\s*\(([^()]*)\)', fb)]
btxt = open(f"{src}/boundary", newline='').read()
pat = {m.group(1): (int(re.search(r'startFace\s+(\d+);', m.group(2)).group(1)),
                    int(re.search(r'nFaces\s+(\d+);', m.group(2)).group(1)))
       for m in re.finditer(r'(\w+)\s*\{([^}]*)\}', body(btxt))}

# --- the interface row: faces at z = 0 and the next level up --------------------------
z = P[:, 2]; r = np.hypot(P[:, 0], P[:, 1]); phi = np.arctan2(P[:, 1], P[:, 0])
assert np.abs(z[np.abs(z) < 1e-9]).max() == 0.0, "the parent's z = 0 level is not exactly flat"
above = z[(z > 1e-6) & (z < 0.0075)]
h0 = above.mean(); assert above.max() - above.min() < 5e-5, "row top not flat to 50 um"
DZ = -0.5*h0
Z_FLAT, Z_EDGE = 0.0225, 0.100            # rigid within +-22.5 mm; taper to the band edge
assert np.all(np.abs(np.abs(z[np.abs(np.abs(z) - Z_EDGE) < 1e-9]) - Z_EDGE) < 1e-12)

def w(zz):
    a = np.abs(zz); t = np.clip((a - Z_FLAT)/(Z_EDGE - Z_FLAT), 0.0, 1.0)
    return np.where(a <= Z_FLAT, 1.0, np.where(a >= Z_EDGE, 0.0, 0.5*(1.0 + np.cos(np.pi*t))))

# --- the parent's wall polyline R(z) ----------------------------------------------------
wall = set()
for name, (s, k) in pat.items():
    if name.startswith('tankWall'):
        for f in F[s:s + k]: wall.update(f)
wall = np.array(sorted(wall))
rz = np.unique(np.round(np.column_stack([r[wall], z[wall]]), 13), axis=0)
rz = rz[np.argsort(rz[:, 1])]
assert np.all(np.diff(rz[:, 1]) > 0), "wall polyline not single-valued in z"
R = lambda zz: np.interp(zz, rz[:, 1], rz[:, 0])

move = w(z) > 0
z2 = z.copy(); z2[move] = z[move] + DZ*w(z[move])
r2 = r.copy(); r2[move] = r[move]*R(z2[move])/R(z[move])
P2 = np.column_stack([r2*np.cos(phi), r2*np.sin(phi), z2])
P2[r < 1e-15] = P[r < 1e-15] + np.array([0, 0, 1.0])*(z2 - z)[r < 1e-15, None]   # axis: exact r = 0
assert np.all(np.diff(np.unique(np.round(z2[(np.abs(z) < Z_EDGE) & (r < 1e-15)], 9))) > 0), "levels crossed"

os.makedirs(dst, exist_ok=True)
for f in ('faces', 'owner', 'neighbour'):
    shutil.copyfile(f"{src}/{f}", f"{dst}/{f}")
nl = '\r\n' if '\r\n' in ptxt else '\n'
with open(f"{dst}/points", 'w', newline='') as o:
    o.write(hdr + nl + nl + f"{n}" + nl + "(" + nl)
    for p in P2: o.write(f"({p[0]:.15g} {p[1]:.15g} {p[2]:.15g})" + nl)
    o.write(")" + nl + nl)

# --- patch hand-over: the straddling wall face joins the liquid patch --------------------
sL, nL = pat['tankWallLiqLower']; sU, nU = pat['tankWallUllage']
assert sL + nL == sU, "liquid and ullage patches are not adjacent"
zc_first_ull = P2[F[sU]][:, 2].mean()
assert abs(zc_first_ull) < 1e-5, f"first ullage face is not the straddling one (z_c = {zc_first_ull})"
def setp(txt, name, key, val):
    i = txt.index(name); j = txt.index('}', i)
    blk = re.sub(rf'({key}\s+)\d+;', rf'\g<1>{val};', txt[i:j]); return txt[:i] + blk + txt[j:]
bt = setp(btxt, 'tankWallLiqLower', 'nFaces', nL + 1)
bt = setp(bt, 'tankWallUllage', 'startFace', sU + 1)
bt = setp(bt, 'tankWallUllage', 'nFaces', nU - 1)
open(f"{dst}/boundary", 'w', newline='').write(bt)

print(f"h0 = {h0*1e3:.4f} mm, shift = {DZ*1e3:.4f} mm, points moved: {move.sum()} of {n}")
print(f"wall points moved: {np.isin(np.arange(n), wall)[move].sum()}, max |r' - R(z')| on wall = "
      f"{np.abs(r2[wall] - R(z2[wall])).max():.2e} m")
print(f"tankWallLiqLower {nL} -> {nL+1} faces, tankWallUllage {nU} -> {nU-1} faces (startFace {sU} -> {sU+1})")
