# Fast gate: cpu, then the other backends together (default cpu cuda mpi); results in <out>/<backend>.txt.
#   julia --project=<env> test/gate/gate.jl [--out=dir] [--warm] [backends...] [-- theme files...]
# --warm sends the cpu run to the warm session (dev/jl.sock); budgets 60 s per theme file, 180 s per run.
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

# the failed rows of a log, for a run whose files are not kept
failed_rows(lines) = [l for i ∈ findall(contains(r"Test Failed|Error During Test|signal|LoadError"), lines) for l ∈ lines[i:min(i+4, end)]]

# cpu first (its serial results are the later backends' references), then cuda and mpi together
function run_backend(bk)
    logfile = joinpath(out, "$bk.txt")
    w = warm && bk == "cpu"
    t = @elapsed ok = w ? warm_run(logfile) :
        open(io -> success(pipeline(cmd(bk); stdout=io, stderr=io)), logfile, "w") # one handle: two would overwrite each other
    lines = readlines(logfile)
    foreach(println, filter(l -> startswith(l, "GATE ") || startswith(l, "FINGERPRINT ") || startswith(l, "COUNT "), lines))
    if w
        for l ∈ filter(startswith("GATE "), lines)
            f, s = split(l)[3], parse(Float64, split(l)[end-1])
            s > FILE_BUDGET && @printf("OVER BUDGET %-28s %6.1f s (budget %.0f s warm cpu)\n", f, s, FILE_BUDGET)
        end
        t > CPU_BUDGET && @printf("OVER BUDGET cpu run %.1f s (budget %.0f s warm)\n", t, CPU_BUDGET)
    end
    ok || foreach(println, failed_rows(lines))
    @printf("BACKEND %-5s %s %8.1f s  (%s)\n", bk, ok ? "passed" : "FAILED", t, logfile)
    ok
end

available_gb() = Sys.islinux() ?
    parse(Int, split(only(filter(startswith("MemAvailable"), readlines("/proc/meminfo"))))[2])/2^20 : Sys.free_memory()/2^30

failed = String[]
t0 = time()
others = filter(!=("cpu"), backends)
# package images for the other backends' processes, built while the warm cpu run compiles in its own session
pre = isempty(others) ? nothing : run(pipeline(`$julia -e "using XCALibre, MPI, PETSc; $("cuda" ∈ others ? "using CUDA" : "")"`;
    stdout=devnull, stderr=joinpath(out, "precompile.txt")); wait=false)
"cpu" ∈ backends && (run_backend("cpu") || push!(failed, "cpu"))
isnothing(pre) || wait(pre)
low = Ref(Inf) # least available memory while the backends run together
sampler = @async while low[] >= 0
    low[] = min(low[], available_gb()); sleep(2)
end
tasks = [bk => (@async run_backend(bk)) for bk ∈ others]
foreach(((bk, t),) -> fetch(t) || push!(failed, bk), tasks)
isempty(others) || @printf("MEMORY least available %.1f GB with %s together\n", low[], join(others, " and "))
low[] = -1
total = time() - t0
label = isempty(themes) ? "FAST GATE" : "THEMES $(join(themes, " ")) (not the full gate)"
@printf("%s %s, %.1f min \n", label, isempty(failed) ? "passed" : "FAILED on $(join(failed, ", "))", total/60)
isempty(failed) || exit(1)
