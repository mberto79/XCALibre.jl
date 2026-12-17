# Fast gate on every backend in turn (one heavy job at a time): per-theme results and wall times in <out>/<backend>.txt.
#   julia --project=<env> test/gate/gate.jl [--out=dir] [--warm] [backends...] [-- theme files...]
# Backends default to cpu cuda mpi; the env needs XCALibre, MPI, PETSc and CUDA. --warm sends the cpu run to the warm session
# (dev/scripts/jlserver.jl, socket dev/jl.sock); there each theme file has a budget of 60 s and the cpu run one of 180 s.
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

const FILE_BUDGET, CPU_BUDGET = 60.0, 180.0 # s, warm cpu: tests that outgrow them are fixed like failures
# one request to the warm session: the run's output goes to `logfile`, XCAL_* settings go with it
function warm_run(logfile)
    s = connect(joinpath(@__DIR__, "..", "..", "dev", "jl.sock"))
    env = ["$k=$v" for (k, v) ∈ ENV if startswith(k, "XCAL_")]
    write(s, join([abspath(logfile); env; themes], "\n"), "\n\n")
    reply = readline(s); close(s)
    startswith(reply, "OK")
end

total, failed = 0.0, String[]
for bk ∈ backends
    logfile = joinpath(out, "$bk.txt")
    w = warm && bk == "cpu"
    t = @elapsed ok = w ? warm_run(logfile) :
        open(io -> success(pipeline(cmd(bk); stdout=io, stderr=io)), logfile, "w") # one handle: two would overwrite each other
    global total += t
    ok || push!(failed, bk)
    lines = readlines(logfile)
    foreach(println, filter(l -> startswith(l, "GATE ") || startswith(l, "FINGERPRINT ") || startswith(l, "COUNT "), lines))
    if w
        for l ∈ filter(startswith("GATE "), lines)
            f, s = split(l)[3], parse(Float64, split(l)[end-1])
            s > FILE_BUDGET && @printf("OVER BUDGET %-28s %6.1f s (budget %.0f s warm cpu)\n", f, s, FILE_BUDGET)
        end
        t > CPU_BUDGET && @printf("OVER BUDGET cpu run %.1f s (budget %.0f s warm)\n", t, CPU_BUDGET)
    end
    @printf("BACKEND %-5s %s %8.1f s  (%s)\n", bk, ok ? "passed" : "FAILED", t, logfile)
end
label = isempty(themes) ? "FAST GATE" : "THEMES $(join(themes, " ")) (not the full gate)"
@printf("%s %s, %.1f min \n", label, isempty(failed) ? "passed" : "FAILED on $(join(failed, ", "))", total/60)
isempty(failed) || exit(1)
