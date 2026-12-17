# Fingerprint matrix: each cell runs a few iterations; fields, face flux, run log and exact counts (halo exchanges,
# all-reduces, GPU launches) must equal the previous stage's reference bit for bit; time and allocations are reported.
# XCAL_FINGERPRINTS=<dir> compares (XCAL_FINGERPRINT_MAKE=1 writes); unset, cells must repeat bitwise. XCAL_CELLS=a,b.
# XCAL_FILES=<dir> also compares the files each cell writes (section below).

using Serialization, Printf
import XCALibre.Distribute as D

include(joinpath(@__DIR__, "cases.jl"))

# name => (case, iterations, keywords, distributed); a cell without a distributed path must refuse a
# distributed mesh with an error
cell(case, n, kw=(;); distributed=true) = (; case, n, kw, distributed)
const CELLS = [
    "heat_steady" => cell(conduction, 6),
    "heat_transient_tri" => cell(conduction, 6, (transient=true, mesh=channel_mesh(cells=:tri))),
    "heat_tet_orthogonal" => cell(conduction, 4, (mesh=test_mesh_3d(4, 3, 3; jitter=0.15, cells=:tet), laplacian=Orthogonal)),
    "heat_corrected" => cell(conduction, 4, (laplacian=Corrected,)),
    "simple_laminar" => cell(incompressible, 8),
    "simple_laminar_tri" => cell(incompressible, 8, (mesh=channel_mesh(cells=:tri),)),
    "simple_orthogonal" => cell(incompressible, 8, (laplacian=Orthogonal,)),
    "simple_corrected" => cell(incompressible, 8, (laplacian=Corrected,)),
    "simple_komega_variant" => cell(incompressible, 8, (turbulence=RANS{KOmega}(), variant=true)),
    "simple_komega_ts0" => cell(incompressible, 8, (turbulence=RANS{KOmega}(), transpose_stress=false)),
    "simplec_sst_wallfn" => cell(incompressible, 8, (turbulence=RANS{KOmegaSST}(walls=(:bottom,)), wallfn=true, consistent=true)),
    "simple_lke_variant" => cell(incompressible, 8, (turbulence=RANS{KOmegaLKE}(Tu=0.01, walls=(:bottom,)), variant=true); distributed=false),
    "simple_periodic" => cell(periodic_channel, 8),
    "simple_hex" => cell(channel_3d, 6),
    "simple_tet" => cell(channel_3d, 6, (cells=:tet,)),
    "piso_laminar_variant" => cell(incompressible, 6, (transient=true, variant=true)),
    "piso_komega" => cell(incompressible, 6, (turbulence=RANS{KOmega}(), transient=true)),
    "piso_outer2_relax" => cell(incompressible, 6, (transient=true, outer_loops=2, relax=(0.7, 0.9, 0.8))),
    "piso_cn" => cell(incompressible, 6, (transient=true, time_scheme=CrankNicolson)),
    "les_smagorinsky_nc0" => cell(les, 4; distributed=false),
    "les_wale" => cell(les, 4, (turbulence=LES{WALE}(),)),
    "les_kequation_variant" => cell(les, 4, (turbulence=LES{KEquation}(), variant=true); distributed=false),
    "csimple_he_variant" => cell(compressible, 8, (fluid=Compressible, transient=false, variant=true); distributed=false),
    "csimple_internal_nc0_pref" => cell(compressible, 8, (fluid=Compressible, transient=false, energy=InternalEnergy,
        ncorrectors=0, pref=100000.0); distributed=false),
    "csimplec_komega" => cell(compressible, 8, (transient=false, turbulence=RANS{KOmega}(), consistent=true); distributed=false),
    "cpiso_he" => cell(compressible, 6; distributed=false),
    "cpiso_outer2_relax" => cell(compressible, 6, (outer_loops=2, ncorrectors=1, relax=0.8); distributed=false),
    "cpiso_nc0_pref" => cell(compressible, 6, (pref=100000.0,); distributed=false),
    "mrf" => cell(mrf, 8; distributed=false),
    "godunov_laminar" => cell(godunov, 10),
    "godunov_sst" => cell(godunov, 10, (turbulence=RANS{KOmegaSST}(walls=(:bottom,)),)),
    "film" => cell(film, 6; distributed=false),
    "film_periodic" => cell(film, 6, (periodic=true,); distributed=false),
    "vof" => cell(multiphase, 6; distributed=false),
    "vof_periodic_variant" => cell(multiphase, 6, (periodic=true, variant=true); distributed=false),
    "mixture" => cell(multiphase, 6, (mixture=true,); distributed=false),
]

_host(v::AbstractArray) = Array(v)
_host(v) = v # a constant
_arrays(f::AbstractScalarField) = (_host(f.values),)
_arrays(f::AbstractVectorField) = (_host(f.x.values), _host(f.y.values), _host(f.z.values))
_arrays(f) = ()

function fingerprint(sim)
    fields = Dict{String,Any}(string(k) => _arrays(v) for (k, v) ∈ pairs(sim.region.fields))
    hasproperty(sim.algorithm, :mdotf) && (fields["mdotf"] = _arrays(sim.algorithm.mdotf))
    residuals = Dict{String,Any}(string(k) => (s.step, s.initial_residual) for (k, s) ∈ sim.log.series)
    solves = Dict{String,Any}(string(k) => s.iterations for (k, s) ∈ sim.log.series)
    Dict{String,Any}("fields" => fields, "residuals" => residuals, "solves" => solves,
        "clock" => (sim.clock.step, sim.clock.time))
end

devsync() = (KernelAbstractions.synchronize(TB.hardware.backend); is_distributed(TB) && D.MPI.Barrier(TB.comm))

function run_cell(case, n, kw)
    model, config, simkw = case(TB; iterations=n, kw...)
    sim = Simulation(model, config; simkw...)
    h0, a0 = D.HALO_COUNT[], D.ALLREDUCE_COUNT[]
    devsync()
    st = @timed (run!(sim); devsync())
    sim, (halo=D.HALO_COUNT[] - h0, allreduce=D.ALLREDUCE_COUNT[] - a0), st
end

# half the steps one by one, then run! continues to the end
function continued_cell(case, n, kw)
    model, config, simkw = case(TB; iterations=n, kw...)
    sim = start_run!(Simulation(model, config; simkw...))
    for _ ∈ 1:n÷2
        step!(sim)
    end
    finish!(sim)
    run!(sim)
end

const COMMIT = let d = pkgdir(XCALibre)
    sha = readchomp(`git -C $d rev-parse --short HEAD`)
    isempty(readchomp(`git -C $d status --porcelain -- src`)) ? sha : sha * "+src-changes"
end
_meta() = Dict{String,Any}("commit" => COMMIT, "julia" => string(VERSION), "backend" => string(TB.name), "threads" => Threads.nthreads(),
    "ranks" => is_distributed(TB) ? D.MPI.Comm_size(TB.comm) : 1, "workgroup" => TB.hardware.workgroup,
    "device" => DEVICE_VERSION)
const _MATCH_KEYS = ("julia", "threads", "ranks", "workgroup", "device")

_rank() = is_distributed(TB) ? D.MPI.Comm_rank(TB.comm) : 0
_ref_path(name) = joinpath(REF_DIR, string(TB.name), is_distributed(TB) ? "$(name)_rank$(_rank()).jls" : "$name.jls")

# every differing path with its relative size, so round-off reads at a glance
function differences(a, b, path="", out=String[])
    if a isa Dict && b isa Dict
        for k ∈ sort!(collect(union(keys(a), keys(b))))
            haskey(a, k) && haskey(b, k) ? differences(a[k], b[k], "$path/$k", out) : push!(out, "$path/$k missing on one side")
        end
    elseif a isa Tuple && b isa Tuple && length(a) == length(b)
        foreach(i -> differences(a[i], b[i], "$path[$i]", out), eachindex(a))
    elseif !isequal(a, b)
        push!(out, a isa AbstractArray{<:Number} && b isa AbstractArray{<:Number} && size(a) == size(b) ?
            "$path: max rel diff $(maximum(abs, a .- b) / max(maximum(abs, a), floatmin()))" : "$path: $(summary(a)) vs $(summary(b))")
    end
    out
end

const REF_DIR = get(ENV, "XCAL_FINGERPRINTS", "")
const MAKE = get(ENV, "XCAL_FINGERPRINT_MAKE", "0") == "1"
const ONLY = split(get(ENV, "XCAL_CELLS", ""), ',', keepempty=false) # cell names, for a partial run
const REPORT = Dict{Symbol,Any}[]

# NEW SECTION: written files
# XCAL_FILES=<dir>: each cell runs again writing every WRITE_EVERY steps (and its final write) in every format this
# backend writes; all files but log.txt (wall times) must equal <dir>/<backend>/<cell>/<format>/ byte for byte
# (XCAL_FILES_MAKE=1 writes them)
const FILES_DIR = get(ENV, "XCAL_FILES", "")
const FILES_MAKE = get(ENV, "XCAL_FILES_MAKE", "0") == "1"
const WRITE_EVERY = 3
const CL = Base.CoreLogging

# run-time post-processing written with the fields; PP_CELLS run in the file check only
function pp_2d(tb, model)
    (; U, p) = model.momentum
    host = tb.name === :cuda ? channel_mesh() : model.domain
    [FieldAverage(U; name="U_mean"), FieldRMS(p; name="p_rms", start=2e-4), ReynoldsStress(U), Qcriterion(U),
        Probe(U, host; location=[0.03, 0.01, 0.0], name="probe_U")]
end
pp_3d(tb, model) = [FieldAverage(model.momentum.U; name="U_mean"), FieldRMS(model.momentum.p; name="p_rms", start=2)]
const PP_CELLS = ["pp_piso" => (cell(incompressible, 6, (transient=true,); distributed=false), pp_2d),
    "pp_simple_hex" => (cell(channel_3d, 6), pp_3d)]

_is3d(m) = m isa Mesh3 || (m isa D.DistributedMesh && m.mesh isa Mesh3)
# VTK has no decomposed writer; OpenFOAM is 3D only
file_formats(model) = ((is_distributed(TB) ? () : (VTK(),))..., (_is3d(model.domain) ? (OpenFOAM(),) : ())...)
shared_dir() = is_distributed(TB) ? D.MPI.bcast(_rank() == 0 ? mktempdir() : "", TB.comm; root=0) : mktempdir()

function written_files(case, n, kw, format, pp)
    model, config, simkw = case(TB; iterations=n, kw...)
    r = config.runtime
    config = Configuration(config.schemes, config.solvers, Runtime(r.iterations, r.dt, WRITE_EVERY, r.mode, r.control),
        config.hardware, config.boundaries, pp === nothing ? nothing : pp(TB, model))
    dir = shared_dir()
    CL.with_logger(CL.NullLogger()) do
        cd(() -> run!(Simulation(model, config; simkw..., output=format)), dir)
    end
    is_distributed(TB) && D.MPI.Barrier(TB.comm)
    dir
end

files_in(dir) = Dict(relpath(joinpath(r, f), dir) => read(joinpath(r, f)) for (r, _, fs) ∈ walkdir(dir) for f ∈ fs if f != "log.txt")

function check_files(name, (; case, n, kw, distributed); pp=nothing)
    isempty(FILES_DIR) && return
    is_distributed(TB) && !distributed && return
    for format ∈ file_formats(case(TB; iterations=n, kw...)[1])
        dir = written_files(case, n, kw, format, pp)
        _rank() == 0 || continue
        ref = joinpath(FILES_DIR, string(TB.name), name, lowercase(string(nameof(typeof(format)))))
        got = files_in(dir)
        if FILES_MAKE
            rm(ref; force=true, recursive=true)
            for (p, bytes) ∈ got
                f = joinpath(ref, p)
                mkpath(dirname(f))
                write(f, bytes)
            end
            continue
        end
        want = isdir(ref) ? files_in(ref) : Dict{String,Vector{UInt8}}()
        diff = sort!([p for p ∈ union(keys(got), keys(want)) if get(got, p, nothing) != get(want, p, nothing)])
        foreach(p -> println("FILE $name $(basename(ref)) $p ", haskey(got, p) ? (haskey(want, p) ? "differs" : "extra") : "missing"), diff)
        @test !isempty(want) && isempty(diff)
    end
end

@testset "fingerprints" begin
    for (name, (; case, n, kw, distributed)) ∈ CELLS
        isempty(ONLY) || String(name) ∈ ONLY || continue
        @testset "$name" begin
            if is_distributed(TB) && !distributed
                @test_throws "Not supported on a distributed mesh" cd(() -> run_cell(case, n, kw), mktempdir())
                continue
            end
            t0 = time()
            dir = mktempdir()
            sim, counts, _ = cd(() -> run_cell(case, n, kw), dir) # compiles
            t_first = time() - t0
            @test isempty(readdir(dir)) # write_interval=-1 writes nothing
            fp = fingerprint(sim)
            sim2, counts2, st = cd(() -> run_cell(case, n, kw), mktempdir())
            repeats = isequal(fingerprint(sim2), fp)
            fp3 = fingerprint(cd(() -> continued_cell(case, n, kw), mktempdir()))
            continued = isequal(fp3, fp)
            ran = sim.status ∈ (:max_iterations, :converged)
            # all NaN: a flux not stored yet (momentum.mdotf); partly non-finite is a failure
            finite = all(f -> all(a -> all(isfinite, a) || all(isnan, a), f), values(fp["fields"]))
            @test repeats
            @test continued
            @test ran
            @test finite
            kernels = count_kernels(() -> cd(() -> run_cell(case, n, kw), mktempdir()))
            c = Dict{String,Any}("halo" => counts2.halo, "allreduce" => counts2.allreduce, "kernels" => kernels)
            push!(REPORT, Dict(:name => name, :first => t_first, :s => st.time/n, :bytes => st.bytes/n, :ref_s => NaN, :c => c))
            check_files(name, (; case, n, kw, distributed))
            isempty(REF_DIR) && continue
            path = _ref_path(name)
            if MAKE
                repeats && ran && finite && continued || continue # only a green cell is a reference
                mkpath(dirname(path))
                serialize(path, Dict{String,Any}("meta" => _meta(), "fingerprint" => fp, "counts" => c,
                    "seconds_per_iteration" => st.time/n, "bytes_per_iteration" => st.bytes/n))
                continue
            end
            @test isfile(path)
            isfile(path) || continue
            ref = deserialize(path)
            for k ∈ _MATCH_KEYS
                ref["meta"][k] == _meta()[k] || error("$name: reference $k $(ref["meta"][k]) differs from this run's $(_meta()[k])")
            end
            d = differences(ref["fingerprint"], fp)
            foreach(x -> println("FINGERPRINT $name $x"), d)
            @test isempty(d)
            for k ∈ ("halo", "allreduce", "kernels")
                ref["counts"][k] === nothing && continue
                c[k] <= ref["counts"][k] || println("COUNT $name $k $(c[k]) > reference $(ref["counts"][k])")
                @test c[k] <= ref["counts"][k]
            end
            REPORT[end][:ref_s] = ref["seconds_per_iteration"]
        end
    end
    for (name, (c, pp)) ∈ PP_CELLS
        (isempty(FILES_DIR) || !(isempty(ONLY) || String(name) ∈ ONLY)) && continue
        @testset "$name files" check_files(name, c; pp)
    end
end

if _rank() == 0
    println("cell                     first s  s/iter     ref s/iter  MB/iter  halo  allred kernels")
    for r ∈ REPORT
        @printf("%-24s %-8.1f %-10.4f %-11.4f %-8.2f %-5d %-6d %s\n", r[:name], r[:first], r[:s], r[:ref_s], r[:bytes]/1e6,
            r[:c]["halo"], r[:c]["allreduce"], something(r[:c]["kernels"], "-"))
    end
end
