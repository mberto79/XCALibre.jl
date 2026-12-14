# Ctrl-C in a real process: the iteration in progress completes, the run ends :interrupted
const SIGINT_CHILD = """
using XCALibre
model, config = XCALibre.Testing.conduction_case(iterations=10^8)
sim = start_run!(Simulation(model, config))
step!(sim)
touch("ready")
try
    while sim.status === :running
        step!(sim)
    end
catch e
    e isa InterruptException || rethrow()
    sim.status = :interrupted
finally
    finish!(sim)
end
write("status", string(sim.status, " ", sim.clock.step))
"""

Sys.iswindows() || @testset "SIGINT ends the run cleanly" begin
    cd(mktempdir()) do
        cmd = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) --startup-file=no -e $SIGINT_CHILD`
        proc = run(pipeline(cmd; stdout=devnull, stderr=devnull); wait=false)
        t0 = time()
        while !isfile("ready") && process_running(proc) && time() - t0 < 600
            sleep(0.2)
        end
        @test isfile("ready")
        sleep(1)
        kill(proc, Base.SIGINT)
        wait(proc)
        @test success(proc)
        status, step = split(read("status", String))
        @test status == "interrupted" && parse(Int, step) > 1
    end
end
