# Fingerprints: fields, flux, run log and counts (halo, all-reduce, GPU launches) of each cell equal the reference bitwise.
# XCAL_FINGERPRINTS=<dir> compares (XCAL_FINGERPRINT_MAKE=1 writes), unset cells must repeat; XCAL_CELLS=a,b;
# XCAL_FILES=<dir> also compares the written files (section below).

using Serialization, Printf
import XCALibre.Distribute as D

include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))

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

# cell fields in the serial cell order; off the CPU each equals the cpu run's within rtol of its size (2 ranks: 5e-9 at most,
# the compressible cells at the linear-solver tolerance)
cell_fields(sim) = Dict(string(k) => host_cells(TB, sim.region.domain, f) for (k, f) ∈ pairs(sim.region.fields)
    if f isa Union{ScalarField,VectorField})
function matches_serial(sim; rtol)
    r, path = cell_fields(sim), serial_path()
    TB.name === :cpu && (isempty(path) || serialize(path, r); return String[])
    isfile(path) || return String[] # no cpu run in this gate: the fingerprint references still apply
    s = deserialize(path)
    [@sprintf("%s %.1e", k, maxdiff(r[k], v)/scale(v)) for (k, v) ∈ s if maxdiff(r[k], v) > rtol*scale(v)]
end

devsync() = (KernelAbstractions.synchronize(TB.backend); is_distributed(TB) && D.MPI.Barrier(TB.comm))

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
    "ranks" => is_distributed(TB) ? D.MPI.Comm_size(TB.comm) : 1,
    "device" => DEVICE_VERSION)
const _MATCH_KEYS = ("julia", "threads", "ranks", "device")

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
const SERIAL_RTOL = 1e-7
# off the CPU one cell per kernel family (algorithm, model, energy form, mesh kind): the device and halo paths
const DEVICE_CELLS = ("heat_steady", "simple_laminar", "simple_komega_variant", "simplec_sst_wallfn", "simple_lke_variant",
    "simple_periodic", "simple_hex", "piso_komega", "piso_cn", "les_smagorinsky_nc0", "les_wale", "les_kequation_variant",
    "csimple_he_variant", "csimple_internal_nc0_pref", "cpiso_he", "mrf", "godunov_sst", "film", "vof", "mixture")

# NEW SECTION: written files
# XCAL_FILES=<dir>: each cell reruns writing every WRITE_EVERY steps in each format of this backend; every file but
# log.txt (wall times) equals <dir>/<backend>/<cell>/<format>/ byte for byte (XCAL_FILES_MAKE=1 writes them)
const FILES_DIR = get(ENV, "XCAL_FILES", "")
const FILES_MAKE = get(ENV, "XCAL_FILES_MAKE", "0") == "1"
const WRITE_EVERY = 3
const CL = Base.CoreLogging

# PP_CELLS run in the file check only
const PP_CELLS = ["pp_piso" => (cell(incompressible, 6, (transient=true,)), pp_2d),
    "pp_simple_hex" => (cell(channel_3d, 6), pp_3d)]

_is3d(m) = m isa Mesh3 || (m isa D.DistributedMesh && m.mesh isa Mesh3)
# VTK has no decomposed writer; OpenFOAM on the 3D cells (2D files: io_postprocess)
file_formats(model) = ((is_distributed(TB) ? () : (VTK(),))..., (_is3d(model.domain) ? (OpenFOAM(),) : ())...)
shared_dir() = is_distributed(TB) ? D.MPI.bcast(_rank() == 0 ? mktempdir() : "", TB.comm; root=0) : mktempdir()

function written_files(case, n, kw, format, pp)
    model, config, simkw = case(TB; iterations=n, kw...)
    dir = shared_dir()
    CL.with_logger(CL.NullLogger()) do
        cd(() -> run!(Simulation(model, config; simkw..., output=Output(; format, every=Iterations(WRITE_EVERY)),
            monitors=something(pp, ()))), dir)
    end
    is_distributed(TB) && D.MPI.Barrier(TB.comm)
    dir
end

# the collections (results.pvd, results.vtk.series) and case.json (commit) postdate the references: io_postprocess.jl checks them
listed(f) = f ∉ ("log.txt", "case.json") && !startswith(f, "results.")
files_in(dir) = Dict(relpath(joinpath(r, f), dir) => read(joinpath(r, f)) for (r, _, fs) ∈ walkdir(dir) for f ∈ fs if listed(f))

function check_files(name, (; case, n, kw); pp=nothing)
    isempty(FILES_DIR) && return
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
    for (name, (; case, n, kw)) ∈ CELLS
        isempty(ONLY) || String(name) ∈ ONLY || continue
        TB.name === :cpu || name ∈ DEVICE_CELLS || continue
        @testset "$name" begin
            t0 = time()
            dir = mktempdir()
            sim, counts, _ = cd(() -> run_cell(case, n, kw), dir) # compiles
            t_first = time() - t0
            @test isempty(readdir(dir)) # output=nothing writes nothing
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
            off = matches_serial(sim; rtol=SERIAL_RTOL)
            _rank() == 0 && foreach(x -> println("SERIAL $name $x"), off)
            @test isempty(off)
            kernels = count_kernels(() -> cd(() -> run_cell(case, n, kw), mktempdir()))
            c = Dict{String,Any}("halo" => counts2.halo, "allreduce" => counts2.allreduce, "kernels" => kernels)
            push!(REPORT, Dict(:name => name, :first => t_first, :s => st.time/n, :bytes => st.bytes/n, :ref_s => NaN, :c => c))
            check_files(name, (; case, n, kw))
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
