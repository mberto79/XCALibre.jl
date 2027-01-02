# Fast gate: every theme file on every backend (default cpu cuda mpi), each in a process of its own, as many at a time as fit in memory.
#   julia --project=<env> test/gate/gate.jl [--out=dir] [backends...] [-- theme files...]
# Results in <out>/<backend>/<file>.txt and, all of a backend together, <out>/<backend>.txt.
using MPI, Printf

args = copy(ARGS)
i = findfirst(==("--"), args)
themes = i === nothing ? String[] : args[i+1:end]
i === nothing || (args = args[1:i-1])
o = findfirst(a -> startswith(a, "--out="), args)
out = o === nothing ? mktempdir() : args[o][7:end]
backends = filter(a -> !startswith(a, "--"), args)
isempty(backends) && (backends = ["cpu", "cuda", "mpi"])
foreach(bk -> (rm(joinpath(out, bk); force=true, recursive=true); mkpath(joinpath(out, bk))), backends)
# cpu results of on_backend rows, read by the other backends; XCAL_GATE_SERIAL reuses an earlier run's
serial = get(ENV, "XCAL_GATE_SERIAL", joinpath(out, "serial"))
haskey(ENV, "XCAL_GATE_SERIAL") || "cpu" ∉ backends || (rm(serial; force=true, recursive=true); mkpath(serial))
ENV["XCAL_GATE_SERIAL"] = serial

include("themes.jl")
# most of the time of a test is compilation, so the host code is not optimised, but for the fingerprints, which compare
# results bit for bit and record the time of an iteration, and the restarts, which compute for longer than they compile
const OPTIMISED = ("fingerprints.jl", "restart.jl")
const MEMORY = Dict("cpu" => 1.3, "cuda" => 2.1, "mpi" => 2.8) # GB that a job grows to, and half as much again where it runs every algorithm
const SPARE, FLOOR = 2.5, 1.2 # GB left to the rest of the machine and to the files of the packages, which every process maps
const STALLED = 10.0 # % of the last 10 s that every process waited for memory
const SLOTS = max(2, Sys.CPU_THREADS ÷ 4)
const FILE_BUDGET, BUDGET = 180.0, 1800.0 # s: a file and the gate; tests that outgrow them are fixed like failures
const HUNG = 1200.0 # s after which a file is stopped as failed
const FAST_COMPILE = `-O0 -g0`

available_gb() = Sys.islinux() ?
    parse(Int, split(only(filter(startswith("MemAvailable"), readlines("/proc/meminfo"))))[2])/2^20 : Sys.free_memory()/2^30

# what counts as available can be in use: reading it back from the disk again and again is the sign of too little memory
function stalled()
    isfile("/proc/pressure/memory") || return 0.0
    parse(Float64, match(r"full avg10=([\d.]+)", read("/proc/pressure/memory", String))[1])
end
short_of_memory() = available_gb() < FLOOR || stalled() > STALLED

mutable struct Job
    backend::String
    file::String
    process::Union{Nothing,Base.Process}
    start::Float64
    seconds::Float64
    hung::Bool
end
Job(backend, file) = Job(backend, file, nothing, 0.0, 0.0, false)
passed(j) = !j.hung && success(j.process)
logfile(bk, f) = joinpath(out, bk, replace(f, ".jl" => ".txt"))
logfile(j) = logfile(j.backend, j.file)

julia_with(flags) = `$(Base.julia_cmd()) $flags --project=$(Base.active_project()) --startup-file=no`
function command(j)
    optimise = j.file ∈ OPTIMISED ? `` : FAST_COMPILE
    julia = julia_with(optimise)
    runner = joinpath(@__DIR__, "run.jl")
    j.backend == "mpi" ? `$(MPI.mpiexec()) -n 2 $julia -t 4 $runner mpi $(j.file)` : `$julia -t 8 $runner $(j.backend) $(j.file)`
end
function start!(j)
    j.start = time()
    io = open(logfile(j), "w") # one handle: two would overwrite each other
    j.process = run(pipeline(command(j); stdout=io, stderr=io); wait=false)
    close(io)
end

function stop!(j) # a process deep in a library can ignore the first signal
    kill(j.process)
    timedwait(() -> process_exited(j.process), 10.0) === :ok || kill(j.process, Base.SIGKILL)
    wait(j.process)
end

function finish!(j)
    j.seconds = time() - j.start
    foreach(println, filter(l -> any(p -> startswith(l, p), ("GATE ", "FINGERPRINT ", "COUNT ")), readlines(logfile(j))))
    passed(j) || println(j.hung ? "HUNG " : "FAILED ", "$(j.backend) $(j.file) ($(logfile(j)))")
    j.seconds > FILE_BUDGET && @printf("OVER BUDGET %s %s %.0f s (budget %.0f s)\n", j.backend, j.file, j.seconds, FILE_BUDGET)
end

# compiled now: when memory is short it would take minutes
stop!(Job("cpu", "", run(`$(Base.julia_cmd()) --startup-file=no -e "sleep(60)"`; wait=false), 0.0, 0.0, false))

t0 = time()
# package images once, before the jobs ask for them together
packages = filter(!isnothing ∘ Base.find_package, ["XCALibre", "MPI", "PETSc", "ForwardDiff", "Enzyme"])
"cuda" ∈ backends && push!(packages, "CUDA")
open(joinpath(out, "precompile.txt"), "w") do io
    for flags ∈ (``, FAST_COMPILE) # each has its own images
        run(pipeline(`$(julia_with(flags)) -e "using $(join(packages, ", "))"`; stdout=devnull, stderr=io))
    end
end

files = isempty(themes) ? ALL_THEMES : themes
pending = [Job(bk, f) for f ∈ files for bk ∈ backends]
running, done = Job[], Job[]
limit, low, stopped = available_gb() - SPARE, available_gb(), 0.0
memory(j) = MEMORY[j.backend]*(j.file ∈ OPTIMISED ? 1.5 : 1.0)
used() = sum(memory, running; init=0.0)
fits(j) = isempty(running) || length(running) < SLOTS && used() + memory(j) ≤ limit && !short_of_memory()
# the other backends read what the cpu run of the file wrote
ready(j) = j.backend == "cpu" || !any(k -> k.backend == "cpu" && k.file == j.file, [pending; running])
while !isempty(pending) || !isempty(running)
    foreach(j -> time() - j.start > HUNG && (j.hung = true; stop!(j)), running)
    for j ∈ filter(j -> process_exited(j.process), running)
        finish!(j); push!(done, j)
        filter!(!=(j), running)
    end
    global low = min(low, available_gb())
    if short_of_memory() && length(running) > 1 && time() - stopped > 15 # the pressure is an average of 10 s
        j = argmax(j -> j.start, running)
        println("MEMORY short: $(j.backend) $(j.file) stopped and queued again")
        stop!(j)
        filter!(!=(j), running); pushfirst!(pending, j)
        global limit, stopped = used(), time()
    end
    k = findfirst(j -> ready(j) && fits(j), pending)
    flush(stdout)
    k === nothing ? sleep(0.5) : (start!(pending[k]); push!(running, popat!(pending, k)))
end

for bk ∈ backends # one file per backend, in the order of the themes
    write(joinpath(out, "$bk.txt"), join(read(logfile(bk, f), String) for f ∈ files))
    jobs = filter(j -> j.backend == bk, done)
    @printf("BACKEND %-5s %s %8.1f s of processes  (%s)\n", bk, all(passed, jobs) ? "passed" : "FAILED",
        sum(j -> j.seconds, jobs), joinpath(out, "$bk.txt"))
end
failed = unique(j.backend for j ∈ done if !passed(j))
total = time() - t0
@printf("MEMORY least available %.1f GB\n", low)
label = isempty(themes) ? "FAST GATE" : "THEMES $(join(themes, " ")) (not the full gate)"
@printf("%s %s, %.1f min%s\n", label, isempty(failed) ? "passed" : "FAILED on $(join(failed, ", "))", total/60,
    total > BUDGET ? " OVER BUDGET ($(BUDGET/60) min)" : "")
isempty(failed) || exit(1)
