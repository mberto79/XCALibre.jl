# Split a K-Site wedge mesh's `tankWall` patch into ullage-side and liquid-side
# patches, so the case can impose the paper's vapour/liquid wall heat split
# (Fernandes et al. 2026, Fig. 6(a)) without conjugate heat transfer.
#
#   julia --project=. examples/0_GRIDS/split_tankwall.jl <src_grid_dir> <dst_grid_dir>
#
# Split by height: faces with z > 0 become ullage-side, the rest liquid-side. A
# patch must occupy a CONTIGUOUS face range, so one patch is emitted per run of
# like-signed faces; the script reports the runs it found rather than assuming.
using XCALibre, Printf, LinearAlgebra

function contiguous_runs(flags)
    runs = Tuple{Int,Int,Bool}[]; st = 1
    for i in 2:length(flags)
        flags[i] == flags[i-1] || (push!(runs, (st, i-1, flags[i-1])); st = i)
    end
    push!(runs, (st, length(flags), flags[end]))
    return runs
end

"""
    face_area(mesh, f)

Polygon area by fan triangulation from the first node.

`mesh.faces[f].area` cannot be used here: the faces touching the tank axis have
two coincident nodes (blockMesh emits them as zero-area quads rather than
collapsing them to edges), and XCALibre's face routine returns NaN for those.
Two of them sit on `tankWall`, at the poles, so a straight sum of `.area` over
any run containing a pole comes back NaN. This is pre-existing and affects every
K-Site mesh, not just the current one.
"""
function face_area(mesh, f)
    ns = mesh.face_nodes[mesh.faces[f].nodes_range]
    p0 = mesh.nodes[ns[1]].coords
    A = 0.0
    for k in 2:length(ns)-1
        u = mesh.nodes[ns[k]].coords   - p0
        v = mesh.nodes[ns[k+1]].coords - p0
        A += 0.5*norm(cross(u, v))
    end
    return A
end

function main(src, dst)
    isdir(dst) && rm(dst; recursive=true)
    cp(src, dst)
    rm(joinpath(dst, "system"); force=true, recursive=true)

    mesh = FOAM3D_mesh(joinpath(src, "constant", "polyMesh"); scale=1.0,
                       integer_type=Int64, float_type=Float64)
    b = only(filter(x -> String(x.name) == "tankWall", mesh.boundaries))
    ids = collect(b.IDs_range)
    z = [mesh.faces[f].centre[3] for f in ids]
    runs = contiguous_runs([zi > 0 for zi in z])
    @printf("tankWall: %d faces in %d contiguous run(s)\n", length(ids), length(runs))

    bfile = joinpath(dst, "constant", "polyMesh", "boundary")
    txt = read(bfile, String)
    m = match(r"(\s+)tankWall\s*\{[^}]*nFaces\s+(\d+);[^}]*startFace\s+(\d+);[^}]*\}\n"s, txt)
    m === nothing && error("could not locate the tankWall entry in $bfile")
    nF, start0 = parse(Int, m.captures[2]), parse(Int, m.captures[3])
    nF == length(ids) || error("boundary says $nF faces, mesh reports $(length(ids))")

    nup = count(r -> r[3], runs); nlo = length(runs) - nup
    iu = 0; il = 0; buf = IOBuffer(); A_ull = 0.0; A_liq = 0.0
    for (a, bq, isup) in runs
        isup ? (iu += 1) : (il += 1)
        # Names match the BC lists in 3d_LH2_ksite_selfpressurisation.jl. The
        # expected layout is one ullage run bracketed by two liquid runs; any
        # other layout gets numbered names, and the case will then fail loudly
        # at `assign` on an unknown patch rather than silently mis-assigning.
        name = if isup
            nup == 1 ? "tankWallUllage" : "tankWallUllage$iu"
        elseif nlo == 2
            il == 1 ? "tankWallLiqLower" : "tankWallLiqUpper"
        else
            "tankWallLiq$il"
        end
        A = sum(face_area(mesh, ids[i]) for i in a:bq)*72
        isup ? (A_ull += A) : (A_liq += A)
        @printf("  %-18s n=%4d  area(full) %8.4f m2  z %+.4f .. %+.4f\n",
                name, bq-a+1, A, z[a], z[bq])
        # Leading newline is explicit: Julia strips the one after `"""`, and the
        # matched text consumed the newline that preceded `tankWall`.
        print(buf, "
")
        print(buf, """    $name
    {
        type            wall;
        inGroups        1(wall);
        nFaces          $(bq-a+1);
        startFace       $(start0 + a - 1);
    }
""")
    end
    txt = replace(txt, m.match => String(take!(buf)))
    npatch = length(mesh.boundaries) - 1 + length(runs)
    txt = replace(txt, r"(?m)^\d+\n\(" => "$npatch\n("; count=1)
    write(bfile, txt)
    @printf("\nA_ULL = %.4f   A_LIQ = %.4f   (m^2, full tank)\n", A_ull, A_liq)
    println("wrote $bfile  (tankWall -> $(length(runs)) patches)")
end

main(ARGS[1], ARGS[2])
