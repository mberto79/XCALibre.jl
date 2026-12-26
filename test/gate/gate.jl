# Fast gate on every backend in turn (one heavy job at a time): per-theme results and wall times in <out>/<backend>.txt.
#   julia --project=<env> test/gate/gate.jl [--out=dir] [backends...] [-- theme files...]
# Backends default to cpu cuda mpi; the env needs XCALibre, MPI, PETSc and CUDA.
using MPI, Printf

args = copy(ARGS)
i = findfirst(==("--"), args)
themes = i === nothing ? String[] : args[i+1:end]
i === nothing || (args = args[1:i-1])
o = findfirst(a -> startswith(a, "--out="), args)
out = o === nothing ? mktempdir() : args[o][7:end]
backends = filter(a -> !startswith(a, "--"), args)
isempty(backends) && (backends = ["cpu", "cuda", "mpi"])
mkpath(out)
serial = joinpath(out, "serial") # cpu results of on_backend rows, read by the later backends
rm(serial; force=true, recursive=true); mkpath(serial)
ENV["XCAL_GATE_SERIAL"] = serial

runner = joinpath(@__DIR__, "run.jl")
julia = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no`
cmd(bk) = bk == "mpi" ? `$(MPI.mpiexec()) -n 2 $julia -t 4 $runner mpi $themes` : `$julia -t 8 $runner $bk $themes`

# the failed rows of a log, for a run whose files are not kept
failed_rows(lines) = [l for i ∈ findall(contains(r"Test Failed|Error During Test|signal|LoadError"), lines) for l ∈ lines[i:min(i+4, end)]]

total, failed = 0.0, String[]
for bk ∈ backends
    logfile = joinpath(out, "$bk.txt")
    t = @elapsed ok = open(io -> success(pipeline(cmd(bk); stdout=io, stderr=io)), logfile, "w") # one handle: two would overwrite each other
    global total += t
    ok || push!(failed, bk)
    foreach(println, filter(l -> startswith(l, "GATE ") || startswith(l, "FINGERPRINT ") || startswith(l, "COUNT "), readlines(logfile)))
    ok || foreach(println, failed_rows(readlines(logfile)))
    @printf("BACKEND %-5s %s %8.1f s  (%s)\n", bk, ok ? "passed" : "FAILED", t, logfile)
end
label = isempty(themes) ? "FAST GATE" : "THEMES $(join(themes, " ")) (not the full gate)"
@printf("%s %s, %.1f min (target 20 min, reported only)\n", label, isempty(failed) ? "passed" : "FAILED on $(join(failed, ", "))", total/60)
isempty(failed) || exit(1)
