# Fast gate on every backend in turn (one heavy job at a time): per-theme results and wall times in <out>/<backend>.txt.
#   julia --project=<env> test/gate/gate.jl [--out=dir] [--warm] [backends...] [-- theme files...]
# Backends default to cpu cuda mpi; the env needs XCALibre, MPI, PETSc and CUDA. --warm sends each backend's run to its
# persistent session (dev/scripts/jlserver.jl; sockets dev/jl.sock, dev/jl_cuda.sock, dev/jl_mpi.sock) instead of a new process.
using MPI, Printf, Sockets

args = copy(ARGS)
i = findfirst(==("--"), args)
themes = i === nothing ? String[] : args[i+1:end]
i === nothing || (args = args[1:i-1])
o = findfirst(a -> startswith(a, "--out="), args)
out = o === nothing ? mktempdir() : args[o][7:end]
warm = "--warm" ∈ args
backends = filter(a -> !startswith(a, "--"), args)
isempty(backends) && (backends = ["cpu", "cuda", "mpi"])
mkpath(out)
# cpu results of on_backend rows, read by the later backends; XCAL_GATE_SERIAL reuses an earlier run's
serial = get(ENV, "XCAL_GATE_SERIAL", joinpath(out, "serial"))
haskey(ENV, "XCAL_GATE_SERIAL") || (rm(serial; force=true, recursive=true); mkpath(serial))
ENV["XCAL_GATE_SERIAL"] = serial

runner = joinpath(@__DIR__, "run.jl")
julia = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no`
cmd(bk) = bk == "mpi" ? `$(MPI.mpiexec()) -n 2 $julia -t 4 $runner mpi $themes` : `$julia -t 8 $runner $bk $themes`

sock(bk) = joinpath(@__DIR__, "..", "..", "dev", bk == "cpu" ? "jl.sock" : "jl_$bk.sock")
# one request to a persistent session: the run's output goes to `logfile` (rank 0's), XCAL_* settings go with it
function warm_run(bk, logfile)
    s = connect(sock(bk))
    env = ["$k=$v" for (k, v) ∈ ENV if startswith(k, "XCAL_")]
    write(s, join([abspath(logfile); env; themes], "\n"), "\n\n")
    reply = readline(s); close(s)
    startswith(reply, "OK")
end

total, failed = 0.0, String[]
for bk ∈ backends
    logfile = joinpath(out, "$bk.txt")
    t = @elapsed ok = warm ? warm_run(bk, logfile) :
        open(io -> success(pipeline(cmd(bk); stdout=io, stderr=io)), logfile, "w") # one handle: two would overwrite each other
    global total += t
    ok || push!(failed, bk)
    foreach(println, filter(l -> startswith(l, "GATE ") || startswith(l, "FINGERPRINT ") || startswith(l, "COUNT "), readlines(logfile)))
    @printf("BACKEND %-5s %s %8.1f s  (%s)\n", bk, ok ? "passed" : "FAILED", t, logfile)
end
label = isempty(themes) ? "FAST GATE" : "THEMES $(join(themes, " ")) (not the full gate)"
@printf("%s %s, %.1f min (target 20 min, reported only)\n", label, isempty(failed) ? "passed" : "FAILED on $(join(failed, ", "))", total/60)
isempty(failed) || exit(1)
